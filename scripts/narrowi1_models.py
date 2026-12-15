"""NARROW-I1 G5: CPU arithmetic models of the narrowings whose operands do not fit the device.

  python3 -B -P scripts/narrowi1_models.py <fixed tensor_cuda tree> <out.json>

For each model the refusal predicate is read from the fixed tree's source: the check_int_value calls in the entry's
body, in order, evaluated in Python, with the helper's bound read from check_int_value itself. (i) For every sampled
value of the swept operand (2^31 - 1, 2^31, 2^32 - 1, 2^32, 2^32 + 5) whose int32 value differs from its int64 value,
the predicate refuses; at 2^31 - 1 the swept operand's own check passes. (ii) The model's effect class for Build B on
the GPU-fit cases (D6c, D8c, D10c and the other staged lines) is compared with the lead's GPU line verdicts when
artifacts/narrowi1/gpu/<line>/VERDICT.json exists; until then the comparison is "provisional".
The effect model follows each kernel's int guards: a tile thread writes iff row < (int)M and col < (int)N, its k loop
runs while k < (int)K; a GEMV warp writes iff n < (int)N; a blend row loops j < (int)S; the gather's binary search
runs while lo < (int)nb.
Prior art: two's-complement modular narrowing (ISO C++20 [conv.integral]); CERT C INT31-C. No prior art known to me
for the models themselves.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT_MAX = (1 << 31) - 1
SAMPLE = [INT_MAX, 1 << 31, (1 << 32) - 1, 1 << 32, (1 << 32) + 5]
TILE = 16
GRID_Y_MAX = 65535  # NARROW-F1 R-F7: CUDA grid y-dimension limit (CUDA C++ Programming Guide; kernels.cu kMaxGridY)


def i32(v):
    return ((v + (1 << 31)) % (1 << 32)) - (1 << 31)


def body(src, signature):
    i = src.index(signature)
    j = src.index("{", i)
    depth, k = 0, j
    while True:
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j:k]
        k += 1


def helper_bound(src):
    b = body(src, "static void check_int_value(")
    m = re.search(r"if \(v < 0 \|\| v > std::numeric_limits<int>::max\(\)\)", b)
    assert m, "check_int_value's bound is not `v < 0 || v > INT_MAX`"
    return lambda v: v < 0 or v > INT_MAX


def unconditional(b, pos):
    line_start = b.rfind("\n", 0, pos) + 1
    if b[line_start:pos].strip():
        return False
    if b[:pos].count("{") - b[:pos].count("}") != 1:
        return False
    prev = [re.sub(r"\s*//.*$", "", ln).strip() for ln in b[:line_start].split("\n")]
    prev = [ln for ln in prev if ln]
    return not prev or prev[-1].endswith((";", "{", "}"))


def checks(src, signature, entry_arg, with_pos=False):
    b = body(src, signature)
    cut = b.find("NDArray out(")
    b = b[:cut] if cut >= 0 else b
    out = []
    for m in re.finditer(r'check_int_value\(' + re.escape(entry_arg) + r', "([^"]+)", ([^;]+)\);', b):
        out.append((m.group(1), m.group(2).strip()) + ((unconditional(b, m.start()),) if with_pos else ()))
    return out


def pyexpr(expr, ops):
    e = expr.replace("/", "//")
    return eval(e, {"__builtins__": {}}, dict(ops))


def tile_effect(M, N, K, G, gs):
    gy, gx = (M + TILE - 1) // TILE, (N + TILE - 1) // TILE
    if gy > INT_MAX or gx > INT_MAX:
        return "refused (launch grid)"
    if gy > GRID_Y_MAX:
        return "invalid launch"
    rows = min(M, max(i32(M), 0)) if i32(M) != M else M
    cols = min(N, max(i32(N), 0)) if i32(N) != N else N
    if rows == 0 or cols == 0:
        return "unwritten"
    if rows < M or cols < N:
        return "partially unwritten"
    if i32(K) <= 0:
        return "zero"
    if i32(K) < K:
        return "k loop truncated"
    if i32(G) != G:
        return "wrong scale index"
    return "correct"


def gemv_effect(N, K, G):
    n = min(N, max(i32(N), 0)) if i32(N) != N else N
    if n == 0:
        return "unwritten"
    if n < N:
        return "partially unwritten"
    if i32(K) <= 0:
        return "zero"
    return "correct" if i32(G) == G else "wrong scale index"


def blend_effect(S):
    s = i32(S)
    if s <= 0:
        return "unwritten"
    return "wrong row stride" if s != S else "correct"


def gather_effect(nb):
    return "codebook[0]" if i32(nb) <= 0 else ("search over a prefix" if i32(nb) != nb else "correct")


def int4_ops(M=1, N=1, K=2, gs=2):
    return {"M": M, "N": N, "K": K, "group_size": gs, "G": K // gs}


def intn_ops(M=1, N=1, K=1, gs=1, bits=2):
    return {"M": M, "N": N, "K": K, "group_size": gs, "G": K // gs, "bytes": (K * bits + 7) // 8}


def mx_ops(M=1, N=1, G=1):
    return {"M": M, "N": N, "G": G, "K": 32 * G}


def k_for_bytes3(v):
    k = -(-(8 * v - 7) // 3)
    assert (3 * k + 7) // 8 == v
    return k


def intn_bytes3_ops(v):
    for k in range(k_for_bytes3(v), k_for_bytes3(v) + 3):
        if (3 * k + 7) // 8 != v:
            continue
        for gs in range(max(1, -(-k // INT_MAX)), 1 << 21):
            if k % gs == 0:
                return intn_ops(K=k, gs=gs, bits=3)
    raise ValueError(f"no divisible K with bytes {v}")


I4 = ("NDArray int4_linear_fused(", '"int4_linear_fused"')
IN = ("NDArray intn_linear_fused(", '"intn_linear_fused"')
MXL = ("static NDArray mxfp4_linear_launch(", "where")
MODELS = {
    "D2": ("NDArray apa_blend_softmax(const NDArray& bulk", '"apa_blend_softmax"', "S",
           lambda v: {"S": v, "rows": 1}, lambda o: blend_effect(o["S"])),
    "D3": ("NDArray apa_blend_softmax_sink(", '"apa_blend_softmax_sink"', "S",
           lambda v: {"S": v, "rows": 1, "B": 1, "H": 1, "L": 1}, lambda o: blend_effect(o["S"])),
    "D4": (*I4, "G", lambda v: int4_ops(K=v, gs=1), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 1)),
    "D5": (*I4, "N", lambda v: int4_ops(N=v, K=8, gs=8), lambda o: gemv_effect(o["N"], o["K"], o["G"])),
    "D6a": (*I4, "M", lambda v: int4_ops(M=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 2)),
    "D6b": (*I4, "N", lambda v: int4_ops(N=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 2)),
    "D6c": (*I4, "K", lambda v: int4_ops(K=v, gs=1 << 30) if v % (1 << 30) == 0 else int4_ops(K=v, gs=1),
            lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], o["group_size"])),
    "D7": (*IN, "N", lambda v: intn_ops(N=v), lambda o: gemv_effect(o["N"], o["K"], o["G"])),
    "D8a": (*IN, "M", lambda v: intn_ops(M=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 1)),
    "D8b": (*IN, "N", lambda v: intn_ops(M=2, N=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 1)),
    "D8c": (*IN, "K", lambda v: intn_ops(K=v, gs=1 << 30) if v % (1 << 30) == 0 else intn_ops(K=v, gs=1),
            lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], o["group_size"])),
    "D8d": (*IN, "bytes", intn_bytes3_ops,
            lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 1)),
    "D8e": (*IN, "G", lambda v: intn_ops(K=v, gs=1), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 1)),
    "D9": (*MXL, "N", lambda v: mx_ops(N=v), lambda o: gemv_effect(o["N"], o["K"], o["G"])),
    "D10a": (*MXL, "M", lambda v: mx_ops(M=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 32)),
    "D10b": (*MXL, "N", lambda v: mx_ops(M=2, N=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 32)),
    "D10c": (*MXL, "K", lambda v: mx_ops(G=v // 32) if v % 32 == 0 else None,
             lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 32)),
    "D10d": (*MXL, "G", lambda v: mx_ops(G=v), lambda o: tile_effect(o["M"], o["N"], o["K"], o["G"], 32)),
}
REGISTERED = ["D2", "D3", "D4", "D5", "D6a", "D8b", "D8d", "D8e", "D9", "D10a", "D10b", "D10d"]
REACH_REQUIRED = {"D8d"}
GPU_FIT = {"D6c": ("D6c", 1 << 31), "D8c": ("D8c", 1 << 31), "D10c": ("D10c", 1 << 31), "D6b": ("D6b", 1 << 31),
           "D7": ("D7", 1 << 31), "D8a": ("D8a", 1 << 31)}
def label_for(chks, operand):
    for lab, expr, unc in chks:
        if lab.split()[0] == operand:
            return lab, expr, unc
    return None, None, None


def run_model(src, mid):
    sig, entry_arg, operand, mkops, effect = MODELS[mid]
    refuses = helper_bound(src)
    chks = checks(src, sig, entry_arg, with_pos=True)
    lab, expr, unc = label_for(chks, operand)
    rows, ok = [], lab is not None and bool(unc)
    for v in SAMPLE:
        ops = mkops(v)
        if ops is None:
            rows.append({"value": v, "skipped": "operand not representable (K = 32 * G)"})
            continue
        evaluated = [(l, pyexpr(e, ops)) for l, e, _ in chks]
        first = next(((l, x) for l, x in evaluated if refuses(x)), None)
        own = pyexpr(expr, ops) if expr else None
        differs = i32(v) != v
        earlier = [l for l, x in evaluated[:[l for l, _ in evaluated].index(lab)] if refuses(x)] if lab else []
        divisible = ops["K"] % ops["group_size"] == 0 if "group_size" in ops else True
        r = {"value": v, "int32": i32(v), "differs": differs, "refused": first is not None,
             "refused_by": first[0] if first else None, "own_check_value": own,
             "own_check_refuses": refuses(own) if own is not None else None, "effect_on_B": effect(ops),
             "own_check_unconditional": unc, "reaches_own_check": not earlier and divisible,
             "operands": {k: ops[k] for k in sorted(ops)}}
        if differs and not (own is not None and refuses(own) and unc):
            ok = False
            r["violation"] = "int32 differs but the target check itself does not refuse unconditionally"
        if mid in REACH_REQUIRED and not r["reaches_own_check"]:
            ok = False
            r["violation"] = "the modelled input does not reach the target check (an earlier check or divisibility)"
        if v == INT_MAX and (own is None or refuses(own)):
            ok = False
            r["violation"] = "the operand's own check refuses INT_MAX"
        rows.append(r)
    return {"model": mid, "entry_signature": sig, "operand": operand, "check_label": lab, "check_expr": expr,
            "check_unconditional": unc, "checks_in_order": chks, "rows": rows, "i_pass": ok}


def gpu_compare(mid):
    line, v = GPU_FIT[mid]
    _, _, _, mkops, effect = MODELS[mid]
    pred = effect(mkops(v))
    vp = os.path.join(ROOT, "artifacts/narrowf1/gpu", line.lower(), "VERDICT.json")
    if not os.path.exists(vp):
        return {"model": mid, "line": line, "value": v, "predicted_B_effect": pred, "status": "provisional"}
    got = json.load(open(vp)).get("B_effect")
    return {"model": mid, "line": line, "value": v, "predicted_B_effect": pred, "observed_B_effect": got,
            "status": "reproduced" if got == pred else "NOT reproduced"}


def main():
    tree, out = sys.argv[1], sys.argv[2]
    src = open(os.path.join(tree, "src", "kernels.cu")).read()
    models = [run_model(src, m) for m in REGISTERED + ["D6c", "D8c", "D10c", "D6b", "D7", "D8a"]]
    gpu = [gpu_compare(m) for m in GPU_FIT]
    res = {"tree": os.path.abspath(tree), "sample": SAMPLE, "models": models, "gpu_fit_comparison": gpu,
           "i_all_pass": all(m["i_pass"] for m in models),
           "ii_status": "provisional" if any(g["status"] == "provisional" for g in gpu) else
           ("reproduced" if all(g["status"] == "reproduced" for g in gpu) else "NOT reproduced")}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for m in models:
        print(m["model"], m["operand"], "PASS" if m["i_pass"] else "FAIL", m["check_label"],
              [(r["value"], r.get("refused_by"), r.get("effect_on_B")) for r in m["rows"]])
    for g in gpu:
        print("ii", g)
    print("i_all_pass", res["i_all_pass"], "ii", res["ii_status"])


if __name__ == "__main__":
    main()
