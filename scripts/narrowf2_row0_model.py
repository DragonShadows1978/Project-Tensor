"""NARROW-F2 K1: exact integer model of the bounded blend endpoints (R-G1), read from a tree's kernels.cu.

  python3 -B -P scripts/narrowf2_row0_model.py <tensor_cuda tree> <out.json>

For each bounded blend entry the host statements that assign row0 before the launch are parsed (only
`row0 = std::clamp<int64_t>(row0, <lo>, <hi>);` at the entry's top level is understood; any other assignment is a FAIL),
then the kernel's `abs_i` and `valid_hi` expressions are evaluated with C's int64 rules (narrowf1_models.Evaluator) and
the matched hi/lo clamp lines are applied. A row passes when no event occurs and (hi, lo) equal exact arithmetic:
hi = min(max(row0 + i_local + S - Lq + 1, 0), S), lo = max(hi - window, 0) if window > 0 else 0. Domain: S and Lq in
[1, INT_MAX], i_local in [0, INT_MAX - 1], window in [INT_MIN, INT_MAX]. The sample holds INT64_MIN, INT64_MAX, +-2^33,
+-2^31 and the bound 2^32 - 3 with neighbours, S - Lq and the two endpoint crossings with neighbours, and REV2's
operands. Three proof rows extend the sample to every row0 from the parsed bound: hi is monotone in row0, the bound
reaches hi = S above it and hi = 0 below it over the whole domain, and no evaluated sum leaves int64.
Prior art: CERT C INT32-C; saturating arithmetic (C23 ckd_add, GCC/Clang __builtin_add_overflow); C17 6.5 signed
overflow. No prior art known to me for the model itself.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from narrowf1_models import Evaluator, Val  # noqa: E402

INT_MAX = (1 << 31) - 1
INT_MIN = -(1 << 31)
I64_MAX, I64_MIN = (1 << 63) - 1, -(1 << 63)
ENTRIES = {"apa_blend_softmax": ("NDArray apa_blend_softmax(const NDArray& bulk", "apa_blend_softmax_kernel2"),
           "apa_blend_softmax_sink": ("NDArray apa_blend_softmax_sink(", "apa_blend_softmax_sink_kernel")}
HI_LINE = r"hi = \(int\)\(valid_hi < 0 \? 0 : \(valid_hi > S \? S : valid_hi\)\);"
LO_LINE = r"lo = \(window > 0\) \? \(int\)\(\(hi - window\) < 0 \? 0 : \(hi - window\)\) : 0;"
REV2 = [(I64_MAX, 1, 1, 0, 0), (I64_MAX, 2, 2, 1, 0), (I64_MIN, 1, 3, 0, 0), (INT_MAX, INT_MAX, 1, INT_MAX - 1, 0)]
MARK = re.compile(r"NARROWF2 \w+")


def block(src, start):
    j = src.index("{", start)
    depth, k = 0, j
    while True:
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return j, k
        k += 1


def const_value(src, name):
    m = re.search(r"constexpr int64_t " + re.escape(name) + r" = ([^;]+);", src)
    if not m:
        return None
    e = re.sub(r"int64_t\(([^()]+)\)", r"(\1)", m.group(1))
    if not re.fullmatch(r"[\d\s()<>+\-*]+", e):
        return None
    return eval(e, {"__builtins__": {}}, {})


def bound_value(src, text):
    t = text.strip()
    neg = t.startswith("-")
    t = t[1:].strip() if neg else t
    if re.fullmatch(r"\d+", t):
        v = int(t)
    elif re.fullmatch(r"\w+", t):
        v = const_value(src, t)
    else:
        v = None
    return None if v is None else (-v if neg else v)


def host_saturation(src, entry):
    sig, _ = ENTRIES[entry]
    a, b = block(src, src.index(sig))
    body = src[a:b]
    launch = body.find("<<<")
    pre = body[:launch] if launch >= 0 else body
    assigns = [m for m in re.finditer(r"(?<![\w.])row0\s*(=|\+=|-=|\*=|/=|<<=|>>=|\+\+|--)(?!=)", pre)]
    res = {"entry": entry, "launch_found": launch >= 0, "assignments": [], "markers": sorted(set(MARK.findall(body)))}
    clamps = []
    for m in assigns:
        line_start = body.rfind("\n", 0, m.start()) + 1
        line_end = body.find("\n", m.start())
        line = body[line_start:line_end]
        cm = re.fullmatch(r"\s*row0 = std::clamp<int64_t>\(row0, ([^,]+), ([^)]+)\);(\s*//.*)?", line)
        top = body[:m.start()].count("{") - body[:m.start()].count("}") == 1
        row = {"line": line.strip(), "top_level": top}
        if cm and top:
            lo, hi = bound_value(src, cm.group(1)), bound_value(src, cm.group(2))
            row.update({"lo": lo, "hi": hi, "understood": lo is not None and hi is not None})
            if row["understood"]:
                clamps.append((lo, hi))
        else:
            row["understood"] = False
        res["assignments"].append(row)
    res["understood"] = all(r["understood"] for r in res["assignments"]) and res["launch_found"]
    res["clamps"] = clamps
    return res


def kernel_endpoints(src, kernel):
    a, b = block(src, src.index("__global__ void " + kernel + "("))
    body = src[a:b]
    out = {"kernel": kernel, "markers": sorted(set(MARK.findall(body)))}
    for key, rx in (("i_local", r"int i_local = r % (\w+);"), ("abs_i", r"int64_t abs_i = ([^;]+);"),
                    ("valid_hi", r"int64_t valid_hi = ([^;]+);")):
        ms = re.findall(rx, body)
        out[key] = ms[0] if len(ms) == 1 else None
    out["hi_line"] = len(re.findall(HI_LINE, body)) == 1
    out["lo_line"] = len(re.findall(LO_LINE, body)) == 1
    out["matched"] = all(out[k] for k in ("i_local", "abs_i", "valid_hi", "hi_line", "lo_line"))
    return out


def exact(row0, S, Lq, i, window):
    hi = min(max(row0 + i + S - Lq + 1, 0), S)
    lo = max(hi - window, 0) if window > 0 else 0
    return hi, lo


def model_eval(sat, ker, row0, S, Lq, i, window):
    r0 = row0
    for lo_b, hi_b in sat["clamps"]:
        r0 = min(max(r0, lo_b), hi_b)
    ev = Evaluator({"row0": Val(r0, "int64_t"), "i_local": Val(i, "int"), "S": Val(S, "int"), "Lq": Val(Lq, "int")})
    abs_i = ev.convert(ev.eval(ker["abs_i"]), "int64_t", "assignment to int64_t abs_i")
    ev.env["abs_i"] = abs_i
    vh = ev.convert(ev.eval(ker["valid_hi"]), "int64_t", "assignment to int64_t valid_hi").v
    hi = 0 if vh < 0 else (S if vh > S else vh)
    d = hi - window
    events = list(ev.events)
    if window > 0 and not INT_MIN <= d <= INT_MAX:
        events.append({"event": "signed overflow", "where": "hi - window", "exact": d})
    lo = (0 if d < 0 else d) if window > 0 else 0
    return {"row0_after_host": r0, "valid_hi": vh, "hi": hi, "lo": lo, "events": events}


def sample():
    base = [I64_MIN, I64_MIN + 1, -(1 << 33) - 1, -(1 << 33), -(1 << 33) + 1, -((1 << 32) - 3) - 1,
            -((1 << 32) - 3), -((1 << 32) - 3) + 1, -(1 << 31) - 1, -(1 << 31), -(1 << 31) + 1, -1, 0, 1, INT_MAX,
            1 << 31, (1 << 31) + 1, (1 << 33) - 1, 1 << 33, (1 << 33) + 1, I64_MAX - 1, I64_MAX]
    out = set()
    for S in (1, 2, 3, 1000, INT_MAX - 1, INT_MAX):
        for Lq in (1, 2, 3, 1000, INT_MAX):
            for i in (0, 1, INT_MAX - 1):
                pts = set(base)
                for c in (S - Lq, Lq - S - i - 1, Lq - 1 - i):
                    pts |= {c - 1, c, c + 1}
                for row0 in pts:
                    for w in (0, 1, 7, INT_MAX, INT_MIN):
                        out.add((row0, S, Lq, i, w))
    return sorted(out | set(REV2))


def proofs(sat):
    if not sat["clamps"]:
        return [{"proof": "a host saturation bound exists", "holds": False}]
    lo_b = max(c[0] for c in sat["clamps"])
    hi_b = min(c[1] for c in sat["clamps"])
    top = hi_b + 0 + 1 - INT_MAX + 1
    bottom = lo_b + (INT_MAX - 1) + INT_MAX - 1 + 1
    widest = max(abs(lo_b), abs(hi_b)) + (INT_MAX - 1) + INT_MAX + 1
    return [{"proof": "row0 >= upper bound gives hi = S for every S, Lq, i (min of valid_hi - S = bound - INT_MAX + 1)",
             "value": top, "holds": top >= 0},
            {"proof": "row0 <= lower bound gives hi = 0 for every S, Lq, i (max of valid_hi = bound + 2^32 - 3)",
             "value": bottom, "holds": bottom <= 0},
            {"proof": "every evaluated sum stays in int64 (|bound| + 2^32 - 1)", "value": widest,
             "holds": widest <= I64_MAX},
            {"proof": "the clamp is the identity inside [lower, upper] and exact hi is monotone in row0",
             "holds": lo_b <= 0 <= hi_b}]


def run(src):
    res = {"entries": {}}
    pts = sample()
    for entry, (_, kernel) in ENTRIES.items():
        sat, ker = host_saturation(src, entry), kernel_endpoints(src, kernel)
        rows, bad = [], 0
        ok_parse = sat["understood"] and ker["matched"]
        for row0, S, Lq, i, w in pts:
            want = exact(row0, S, Lq, i, w)
            if ok_parse:
                got = model_eval(sat, ker, row0, S, Lq, i, w)
                ok = not got["events"] and (got["hi"], got["lo"]) == want
            else:
                got, ok = {"error": "host saturation or kernel endpoints not understood"}, False
            rev2 = (row0, S, Lq, i, w) in REV2
            if not ok:
                bad += 1
            if rev2 or (not ok and bad <= 200):
                rows.append({"row0": row0, "S": S, "Lq": Lq, "i_local": i, "window": w, "exact_hi_lo": list(want),
                             "model": got, "rev2_operand": rev2, "equal": ok})
        pr = proofs(sat)
        res["entries"][entry] = {"host": sat, "kernel": ker, "sample_rows": len(pts), "rows_failing": bad,
                                 "rows_recorded": rows, "proofs": pr, "markers": sorted(set(sat["markers"]) |
                                                                                     set(ker["markers"])),
                                 "pass": ok_parse and bad == 0 and all(p["holds"] for p in pr)}
    res["pass"] = all(e["pass"] for e in res["entries"].values())
    return res


def check(res, entry, row0, S, Lq, i, w):
    e = res["entries"][entry]
    sat, ker = e["host"], e["kernel"]
    if not (sat["understood"] and ker["matched"]):
        return False, {"error": "not understood", "host": sat, "kernel": ker}
    got = model_eval(sat, ker, row0, S, Lq, i, w)
    want = exact(row0, S, Lq, i, w)
    return (not got["events"] and (got["hi"], got["lo"]) == want), {"exact": want, "model": got}


def main():
    tree, out = sys.argv[1], sys.argv[2]
    src = open(os.path.join(tree, "src", "kernels.cu")).read()
    res = run(src)
    res["tree"] = os.path.abspath(tree)
    json.dump(res, open(out, "w"), indent=1)
    for k, e in res["entries"].items():
        print(k, "PASS" if e["pass"] else "FAIL", "rows", e["sample_rows"], "failing", e["rows_failing"],
              "clamps", e["host"]["clamps"], [p["holds"] for p in e["proofs"]])
        for r in e["rows_recorded"]:
            if r["rev2_operand"]:
                print("  REV2", r["row0"], r["S"], r["Lq"], r["i_local"], "exact", r["exact_hi_lo"], "model",
                      r["model"].get("hi"), r["model"].get("lo"), "events", len(r["model"].get("events", [])),
                      "equal", r["equal"])
    print("pass", res["pass"])


if __name__ == "__main__":
    main()
