"""ENG8H-F3 multi-call census (R-HH5, GHH3): ENG8H-F2's MULTI_CALL_CENSUS re-taken on Build H and completed with
REV3's three sequences and a fresh sweep of the paths the F2 and F3 diffs touch (the INT4 profiler and its workspace,
apa_selective_bwd and its variants, cross_entropy, accumulate_grad and backward's edges), each configuration called
all CUDA and with each operand in turn on the host, under scripts/eng8hf3_rows.py's sequence-logging stand-in.

Usage (worktree root):
  python3 -B -P scripts/eng8hf3_census.py sweep <package parent> <out.json> [--only config,config]
  python3 -B -P scripts/eng8hf3_census.py assemble <out MULTI_CALL_CENSUS.json> [--arm H2 --g-sweep G_A1]

assemble reads census/SEQ_{G,H}.json (scripts/eng8hf3_seqprobe.py), ghh2/F2ROWS_{G,H}.json (F2's path rows),
census/SWEEP_{G,H}.json and artifacts/eng8h_f2/MULTI_CALL_CENSUS.json. Work = launches (kernel named), fills, copies,
cuBLAS calls and cudaFuncSetAttribute (F2's definition). GHH3 passes when every row carries its full ordered
sequence and no storage refusal comes after a work call.

Prior art: call-site censuses (ENG3/ENG5/ENG8 S0/ENG8H-F1/F2, this repo); combinatorial (one-factor) input sweeps as
in pairwise/all-pairs test design (unverified -- lead to check "all-pairs testing"). No other prior art known to me.
"""
import itertools
import json
import textwrap
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8hf3_rows as R  # noqa: E402

WORK = {"cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync", "cudaMemset", "cudaMemsetAsync", "cudaFuncSetAttribute"}
REFUSAL = "must be a CUDA tensor (got host storage)"
OPS = r'''
import os
MIX = int(os.environ.get("ENG8HF3_MIXED", "-1"))
rec["ops"] = []
def op(name, shape, dtype="float32", rg=False):
    i = len(rec["ops"])
    rec["ops"].append(name)
    t = H(shape, dtype)
    if i != MIX:
        t = tc._C._core_to(t, "cuda")
    if rg:
        t.requires_grad = True
    rec["_n_last_op"] = L.eng8hf2_seq_n()
    return t
'''


def is_work(x):
    return x.startswith("launch ") or x in WORK or (x.startswith("cublas") and "Status" not in x and
                                                     x not in ("cublasGetVersion_v2",))


def work_seq(s):
    return [x for x in s if is_work(x)]


CONFIGS = {}


def cfg(name, entry, code, env=None):
    CONFIGS[name] = {"entry": entry, "code": code, "env": env or {}}


PROFILE_ENVS = {"default": {}, "path2": {"TC_APA_SELECTIVE_PATH": "2"},
                "path2_dfv4": {"TC_APA_SELECTIVE_PATH": "2", "TC_APAMQ_DF_V4": "1"}}
WS = {"uptodate": "ws = tc._C.apa_int4_workspace(K0, 0)\n",
      "reset": "ws = tc._C.apa_int4_workspace(K0, 0)\nws.reset()\n",
      "partial": "ws = tc._C.apa_int4_workspace(A([[[[1, 0]]]], device='cuda'), 2)\n"}
for (ename, env), (wname, wcode), append, warmup, L in itertools.product(
        PROFILE_ENVS.items(), WS.items(), (0, 1), (0, 1), (1, 0)):
    cfg(f"profile_{ename}_{wname}_a{append}_w{warmup}_L{L}", "C._apa_int4_profile_stages",
        "K0 = A([[[[1, 0], [3, 0]]]], device='cuda')\n" + wcode +
        f"q, k, v = op('q', (1, 1, {L}, 2)), op('k', (1, 1, 2, 2)), op('v', (1, 1, 2, 1))\n"
        "rec['valid_rows_before'] = int(ws.valid_rows)\n"
        f"call(lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, {warmup}, 1, {append}, ws)))\n"
        "rec['valid_rows_after'] = int(ws.valid_rows)\n", env)
for ename, env in PROFILE_ENVS.items():
    for wname, wcode in WS.items():
        cfg(f"int4_workspace_call_{ename}_{wname}", "C.apa_selective_attention_int4_workspace",
            "K0 = A([[[[1, 0], [3, 0]]]], device='cuda')\n" + wcode +
            "q, k, v = op('q', (1, 1, 1, 2)), op('k', (1, 1, 2, 2)), op('v', (1, 1, 2, 1))\n"
            "call(lambda: tc._C.apa_selective_attention_int4_workspace(q, k, v, ws, 1.0, 0.0, False))\n", env)
for dt, rows in itertools.product(("float32", "float16", "bfloat16"), (1, 0)):
    cfg(f"apa_bwd_{dt}_rows{rows}", "C.apa_selective_bwd",
        f"q = op('q', (1, 1, {rows}, 64), '{dt}')\n"
        f"k, kq, v = op('k', (1, 1, 2, 64), '{dt}'), op('kq', (1, 1, 2, 64), '{dt}'), op('v', (1, 1, 2, 64), '{dt}')\n"
        f"dO, lse, thr = op('dO', (1, 1, {rows}, 64), '{dt}'), op('lse', (1, 1, {rows})), op('thr', (1, 1, {rows}))\n"
        "call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 0.125))\n")
for var, dt in itertools.product(("a", "b", "c", "d", "f", "f_pass_a", "g1", "g2"), ("float32", "float16", "bfloat16")):
    cfg(f"apa_bwd_variant_{var}_{dt}", "C.apa_selective_bwd_variant",
        f"q, k, kq, v = (op(n, (1, 1, 1, 64), '{dt}') for n in ('q', 'k', 'kq', 'v'))\n"
        f"dO, out = op('dO', (1, 1, 1, 64), '{dt}'), op('out', (1, 1, 1, 64), '{dt}')\n"
        "lse, thr = op('lse', (1, 1, 1)), op('thr', (1, 1, 1))\n"
        f"call(lambda: tc._C.apa_selective_bwd_variant(q, k, kq, v, dO, lse, thr, out, 0.125, False, '{var}'))\n")
for shape, dt in itertools.product(((2, 1), (2, 3), (1, 1), (3,), (2, 0), (0, 3)), ("float32", "float16")):
    tag = "x".join(str(s) for s in shape)
    cfg(f"cross_entropy_{tag}_{dt}", "C.cross_entropy",
        f"lg, oh = op('logits', {shape!r}, '{dt}'), op('onehot', {shape!r}, '{dt}')\n"
        "call(lambda: tc._C.cross_entropy(lg, oh))\n")
for (ls, os_), dt in itertools.product((((2, 1), (1, 0)), ((0,), (0,)), ((2, 3), (2, 0)), ((1, 0), (1, 0)),
                                         ((3, 0), (1, 0)), ((2, 0), (2, 1))), ("float32", "float16")):
    tag = "x".join(str(v) for v in ls) + "_" + "x".join(str(v) for v in os_)
    cfg(f"cross_entropy_pair_{tag}_{dt}", "C.cross_entropy",
        f"lg, oh = op('logits', {ls!r}, '{dt}'), op('onehot', {os_!r}, '{dt}')\n"
        "call(lambda: tc._C.cross_entropy(lg, oh))\n")
cfg("cross_entropy_pair_2x0_2x0_dtype_mismatch", "C.cross_entropy",
    "lg, oh = op('logits', (2, 0), 'float32'), op('onehot', (2, 0), 'float16')\n"
    "call(lambda: tc._C.cross_entropy(lg, oh))\n")
for dt in ("float32", "float16"):
    cfg(f"accum_first_{dt}", "Variable::accumulate_grad (first)",
        f"a = op('a', (2,), '{dt}', rg=True)\ncall(lambda: a.backward())\n")
    cfg(f"accum_equal_{dt}", "Variable::accumulate_grad (equal)",
        f"a = op('a', (2,), '{dt}', rg=True)\na.backward()\ncall(lambda: a.backward())\n")
    cfg(f"accum_broadcast_{dt}", "Variable::accumulate_grad (broadcast)",
        f"b = op('b', (1,), '{dt}', rg=True)\nb.backward()\na = op('a', (2,), '{dt}')\ncall(lambda: (a + b).backward())\n")
    cfg(f"accum_empty_contribution_{dt}", "Variable::accumulate_grad (empty contribution)",
        f"b = op('b', (1,), '{dt}', rg=True)\nb.backward()\na = op('a', (0,), '{dt}', rg=True)\n"
        "call(lambda: (a + b).backward())\n")
for frozen_at, thaw in itertools.product(("attach", "never"), (True, False)):
    cfg(f"backward_attach_edge_frozen_{frozen_at}_thaw{int(thaw)}", "Tensor::backward (attach_vjp edges)",
        "x = op('x', (1,), rg=True)\np = x.reshape([1])\n" +
        ("p.requires_grad = False\n" if frozen_at == "attach" else "") +
        "a = op('a', (1,), rg=True)\n"
        "z = tc._C.attach_vjp(A([1.0], device='cuda'), [a, p], lambda dy, m: (dy, dy if m[1] else None), name='c')\n" +
        ("p.requires_grad = True\n" if thaw else "") + "call(lambda: z.backward())\n")
    cfg(f"backward_op_edge_frozen_{frozen_at}_thaw{int(thaw)}", "Tensor::backward (op edges)",
        "x = op('x', (1,), rg=True)\np = x.reshape([1])\n" +
        ("p.requires_grad = False\n" if frozen_at == "attach" else "") +
        "b = op('b', (1,), rg=True)\ny = p * b\n" + ("p.requires_grad = True\n" if thaw else "") +
        "call(lambda: y.backward())\n")
REVIEW = {
    "r3_05_profile_uptodate_append0_splitk": ("C._apa_int4_profile_stages",
        "K0 = A([[[[1, 0], [3, 0]]]], device='cuda')\nws = tc._C.apa_int4_workspace(K0, 0)\n"
        "q, k, v = op('q', (1, 1, 1, 2)), op('k', (1, 1, 2, 2)), op('v', (1, 1, 2, 1))\n"
        "rec['valid_rows_before'] = int(ws.valid_rows)\n"
        "call(lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, 0, 1, 0, ws)))\n"
        "rec['valid_rows_after'] = int(ws.valid_rows)\n",
        {"TC_APA_SELECTIVE_PATH": "2", "TC_APAMQ_DF_V4": "1"},
        "REV3 R3-05: profiler with an up-to-date workspace, append_rows=0, L=1, S=2, TC_APA_SELECTIVE_PATH=2, "
        "TC_APAMQ_DF_V4=1"),
    "r3_05_cross_entropy_2x1_fp32": ("C.cross_entropy",
        "lg, oh = op('logits', (2, 1)), op('onehot', (2, 1))\ncall(lambda: tc._C.cross_entropy(lg, oh))\n", {},
        "REV3 R3-05: cross_entropy with matching CUDA FP32 [2,1] tensors (extent 1)"),
    "r3_05_bwd_variant_b_fp16": ("C.apa_selective_bwd_variant",
        "q, k, kq, v = (op(n, (1, 1, 1, 64), 'float16') for n in ('q', 'k', 'kq', 'v'))\n"
        "dO, out = op('dO', (1, 1, 1, 64), 'float16'), op('out', (1, 1, 1, 64), 'float16')\n"
        "lse, thr = op('lse', (1, 1, 1)), op('thr', (1, 1, 1))\n"
        "call(lambda: tc._C.apa_selective_bwd_variant(q, k, kq, v, dO, lse, thr, out, 0.125, False, 'b'))\n", {},
        "REV3 R3-05: attention backward variant b, FP16, all extents 1 except D=VD=64"),
}
for n, (entry, code, env, note) in REVIEW.items():
    CONFIGS[n] = {"entry": entry, "code": code, "env": env, "note": note}


def wrap(code):
    return ("try:\n" + textwrap.indent(code, "    ") + "except BaseException as _e:\n"
            "    rec['setup_raised'] = {'outcome': 'raised_before_the_call', 'exc_type': type(_e).__name__, "
            "'message': str(_e)[:400], 'sequence': seq(rec.get('_n_last_op', 0), L.eng8hf2_seq_n())}\n")


def sweep(pkg, out, only=None):
    if only:
        for n in [n for n in CONFIGS if n not in only]:
            CONFIGS.pop(n)
    seq_so, _ = R.build_seq_shim()
    prelude = R.PRELUDE + OPS
    rows = {n: dict(group="census", finding="R-HH5", code=wrap(c["code"]), env=c["env"],
                    note=c.get("note", c["entry"])) for n, c in CONFIGS.items()}
    first = R.run_rows(pkg, rows, list(rows), prelude, seq_so)
    res = {"package_parent": pkg, "configs": {}}
    mixed_rows, owners = {}, {}
    for n, r in first.items():
        for i in range(len(r.get("ops", []))):
            m = f"{n}@mixed:{i}"
            mixed_rows[m] = dict(rows[n], env=dict(rows[n]["env"], ENG8HF3_MIXED=str(i)))
            owners[m] = (n, i)
    mixed = R.run_rows(pkg, mixed_rows, list(mixed_rows), prelude, seq_so)
    for n, c in CONFIGS.items():
        r = first[n]
        res["configs"][n] = {"entry": c["entry"], "env": c["env"], "note": c.get("note"), "ops": r.get("ops"),
                             "child_exit": r.get("child_exit"), "all_cuda": r.get("call") or r.get("setup_raised"),
                             "valid_rows": [r.get("valid_rows_before"), r.get("valid_rows_after")], "mixed": {}}
    for m, (n, i) in owners.items():
        res["configs"][n]["mixed"][f"mixed:{i}"] = {"host_operand": res["configs"][n]["ops"][i],
                                                    "child_exit": mixed[m].get("child_exit"),
                                                    "call": mixed[m].get("call") or mixed[m].get("setup_raised")}
    json.dump(res, open(out, "w"), indent=1)
    print("configs", len(CONFIGS), "mixed rows", len(mixed_rows))


def summarize(call):
    call = call or {}
    s = call.get("sequence") or []
    msg = call.get("message") or ""
    return {"outcome": call.get("outcome"), "message": call.get("message"), "sequence": s, "work_order": work_seq(s),
            "pack_ranges": call.get("pack_ranges"), "storage_refusal": msg.endswith(REFUSAL)}


def assemble(dest, arm="H", g_sweep="G"):
    a = lambda p: json.load(open(os.path.join(ROOT, p)))
    F2C = a("artifacts/eng8h_f2/MULTI_CALL_CENSUS.json")
    SG, SH = a("artifacts/eng8h_f3/census/SEQ_G.json")["rows"], a(f"artifacts/eng8h_f3/census/SEQ_{arm}.json")["rows"]
    SGk = {(r["key"], r["mode"]): r for r in SG}
    by = {}
    for r in SH:
        by.setdefault(r["key"], {})[r["mode"]] = r
    entries, bad = [], []
    for k, modes in sorted(by.items()):
        c = modes.get("cuda")
        if c is None or len(work_seq(c["sequence"])) <= 1:
            continue
        mixed = {}
        for m, r in sorted(modes.items()):
            if m.startswith("mixed:"):
                mixed[m] = {"outcome": r["outcome"], "message": r.get("message"), "sequence_before_outcome": r["sequence"],
                            "work_before": work_seq(r["sequence"]),
                            "storage_refusal": (r.get("message") or "").endswith(REFUSAL)}
        ok = all(not v["work_before"] for v in mixed.values() if v["storage_refusal"])
        entries.append({"entry": k, "operands": c.get("operands"), "all_cuda_outcome": c["outcome"],
                        "all_cuda_sequence": c["sequence"], "all_cuda_work_order": work_seq(c["sequence"]),
                        "G_all_cuda_sequence_equal": SGk.get((k, "cuda"), {}).get("sequence") == c["sequence"],
                        "mixed": mixed, "every_storage_refusal_zero_work": ok})
        if not ok:
            bad.append(k)
    FG, FH = a("artifacts/eng8h_f3/ghh2/F2ROWS_G.json")["rows"], a(f"artifacts/eng8h_f3/ghh2/F2ROWS_{arm}.json")["rows"]
    variants = []
    for v in F2C["path_variants"]:
        r, g = FH[v["row"]]["call"], FG[v["row"]]["call"]
        s = summarize(r)
        variants.append({**{k: v[k] for k in ("entry", "row", "env", "path_selection", "check_placement")}, **s,
                         "G_sequence_equal": g["sequence"] == r["sequence"]})
        if s["storage_refusal"] and s["work_order"]:
            bad.append(v["row"])
    SW = {"G": a(f"artifacts/eng8h_f3/census/SWEEP_{g_sweep}.json")["configs"],
          "H": a(f"artifacts/eng8h_f3/census/SWEEP_{arm}.json")["configs"]}
    sweep_rows, distinct = [], {}
    f2_orders = {tuple(v["work_order"]) for v in F2C["path_variants"]} | \
        {tuple(e["all_cuda_work_order"]) for e in F2C["observed_entries"]}
    for n, c in SW["H"].items():
        g = SW["G"][n]
        allc = summarize(c["all_cuda"])
        mixed = {m: {"host_operand": x["host_operand"], **summarize(x["call"]), "child_exit": x["child_exit"]}
                 for m, x in sorted(c["mixed"].items())}
        refusals_after_work = [m for m, x in mixed.items() if x["storage_refusal"] and x["work_order"]]
        if allc["storage_refusal"] and allc["work_order"]:
            refusals_after_work.append("all_cuda")
        complete = c["child_exit"] is None and c["all_cuda"] is not None and all(
            x["child_exit"] is None and x["outcome"] is not None for x in mixed.values())
        row = {"config": n, "entry": c["entry"], "env": c["env"], "note": c.get("note"), "operands": c["ops"],
               "valid_rows": c["valid_rows"], "all_cuda": allc, "mixed": mixed,
               "G_all_cuda_sequence_equal": (g["all_cuda"] or {}).get("sequence") == allc["sequence"],
               "G_all_cuda_pack_ranges": (g["all_cuda"] or {}).get("pack_ranges"),
               "G_mixed_sequences_equal": all((g["mixed"][m]["call"] or {}).get("sequence") == x["sequence"]
                                              for m, x in mixed.items()),
               "full_sequence_recorded": complete, "refusals_after_work": refusals_after_work}
        sweep_rows.append(row)
        if refusals_after_work or not complete:
            bad.append(n)
        key = (c["entry"], tuple(allc["work_order"]))
        d = distinct.setdefault(key, {"entry": c["entry"], "work_order": allc["work_order"], "configs": [],
                                      "in_F2_census": key[1] in f2_orders})
        d["configs"].append(n)
    review = {n: next(r for r in sweep_rows if r["config"] == n) for n in REVIEW}
    multi = {"order": "orders/ENG8H_F3_REV3_FIXES.md R-HH5" + ("" if arm == "H" else " (and A1-2/A1-4, Build " + arm + ")"),
             "build": arm, "base": "artifacts/eng8h_f2/MULTI_CALL_CENSUS.json "
             "(ENG8H-F2, R-HG6), re-taken on Build H and completed",
             "method": "call sequences observed under the sequence-logging stand-in (scripts/eng8hf3_seqprobe.py over "
                       "every catalogued entry, all CUDA and every mixed:<i>; F2's path rows via scripts/eng8hf3_rows.py "
                       "--set f2; scripts/eng8hf3_census.py sweep over the paths the F2 and F3 diffs touch); work = "
                       "launches (kernel named), fills, copies, cuBLAS, cudaFuncSetAttribute; pack ranges recorded "
                       "for every apa_int4_pack_rows_kernel launch",
             "observed_entries": entries, "observed_multi_call_entries": len(entries),
             "path_variants": variants, "review_sequences_R3_05": review,
             "sweep": sweep_rows, "sweep_configs": len(sweep_rows),
             "sweep_mixed_rows": sum(len(r["mixed"]) for r in sweep_rows),
             "distinct_all_cuda_work_sequences": sorted(({**d, "configs": d["configs"]} for d in distinct.values()),
                                                        key=lambda d: (d["entry"], d["work_order"])),
             "new_against_F2_census": [d for d in distinct.values() if not d["in_F2_census"] and d["work_order"]],
             "rows_failing": bad, "verdict": "PASS" if not bad else "FAIL"}
    json.dump(multi, open(dest, "w"), indent=1)
    print("MULTI_CALL", multi["verdict"], "entries", len(entries), "variants", len(variants), "sweep", len(sweep_rows),
          "mixed", multi["sweep_mixed_rows"], "distinct", len(distinct), "new vs F2", len(multi["new_against_F2_census"]),
          "bad", bad[:20])


def main():
    if sys.argv[1] == "sweep":
        sweep(os.path.abspath(sys.argv[2]), sys.argv[3],
              sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None)
    else:
        assemble(sys.argv[2], sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else "H",
                 sys.argv[sys.argv.index("--g-sweep") + 1] if "--g-sweep" in sys.argv else "G")


if __name__ == "__main__":
    main()
