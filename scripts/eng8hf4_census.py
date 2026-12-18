"""ENG8H-F4 multi-call census (R-HI2, GHI2): ENG8H-F3's MULTI_CALL_CENSUS re-taken on Build H3 and completed with
REV4's R4-03 sequences and a sweep of cross_entropy's broadcast shapes, each configuration called all CUDA and with
each operand in turn on the host, under a sequence-logging stand-in with pack-range capture.

Usage (worktree root):
  python3 -B -P scripts/eng8hf4_census.py sweep <package parent> <out.json> --group f3|r4 [--part i/n]
  python3 -B -P scripts/eng8hf4_census.py seq <package parent> <out.json>      catalogue entries, cuda and mixed
  python3 -B -P scripts/eng8hf4_census.py f2rows <package parent> <out.json>   ENG8H-F2's path rows
  python3 -B -P scripts/eng8hf4_census.py assemble <out MULTI_CALL_CENSUS.json>

The stand-in: scripts/eng8hf3_rows.py's shim recipe (one logging line per cuda* / cublas* function and the pack-range
capture for apa_int4_pack_rows_kernel), built here under /tmp/eng8hf4_shim/eng8hf4_census_seqfake.so (patch written to
artifacts/eng8h_f4/copied/eng8hf4_census_seqfake.c.diff). Group f3 = ENG8H-F3's 155 sweep configurations
(scripts/eng8hf3_census.py CONFIGS, imported unchanged); group r4 = REV4's three R4-03 sequences plus every pair of
logits and onehot shapes from BCAST (FP32; FP16 for the rank-2 pairs). The catalogue probe reuses
scripts/eng8hf3_seqprobe.py's run() on this shim. Work = launches (kernel named), fills, copies, cuBLAS,
cudaFuncSetAttribute. GHI2 passes when every row carries its full ordered sequence and no storage refusal comes after a
work call. Build H2's references are ENG8H-F3's receipts (census/SEQ_H2.json, ghh2/F2ROWS_H2.json,
census/SWEEP_H2.json) and, for group r4, a run of group r4 on H2.

Prior art: call-site censuses (ENG3/ENG5/ENG8 S0/ENG8H-F1 to F3, this repo); combinatorial input sweeps as in
pairwise/all-pairs test design (unverified -- lead to check "all-pairs testing"). No other prior art known to me.
"""
import itertools
import json
import os
import re
import subprocess
import sys

os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf4"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8h_probe as probe  # noqa: E402
import eng8hf2_rows as f2  # noqa: E402
import eng8hf3_census as C3  # noqa: E402
import eng8hf3_seqprobe as SP  # noqa: E402

os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf4"
A = os.path.join(ROOT, "artifacts/eng8h_f4")
FAKE_SRC = os.path.join(ROOT, "tensor_cuda", "tests", "support", "eng8h_fakert.c")
SEQ_C = os.path.join(probe.SHIM_DIR, "eng8hf4_census_seqfake.c")
SEQ_SO = os.path.join(probe.SHIM_DIR, "eng8hf4_census_seqfake.so")
PACK_C = C3.R.PACK_C
PRELUDE = C3.R.PRELUDE + C3.OPS
work_seq, summarize, wrap, REFUSAL = C3.work_seq, C3.summarize, C3.wrap, C3.REFUSAL


def build_seq_shim():
    src = open(FAKE_SRC).read()
    out, pos = [], 0
    for m in re.finditer(r"\n(cudaError_t|cublasStatus_t) (\w+)\(", src):
        brace = src.index("{", m.end())
        name = m.group(2)
        extra = " eng8hf3_pack(f, a);" if name == "cudaLaunchKernel" else ""
        arg = "f" if name == "cudaLaunchKernel" else "0"
        out.append(src[pos:brace + 1] + f' eng8hf2_seq("{name}", {arg});' + extra)
        pos = brace + 1
    body = "".join(out) + src[pos:]
    inc = body.index("#include <stdint.h>")
    patched = body[:inc] + "#include <stdint.h>\n" + f2.SEQ_HEADER + PACK_C + body[inc + len("#include <stdint.h>"):]
    os.makedirs(probe.SHIM_DIR, exist_ok=True)
    with open(SEQ_C, "w") as f:
        f.write(patched)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + probe.CUDA_INC, "-o", SEQ_SO, SEQ_C], check=True,
                   timeout=120)
    os.makedirs(os.path.join(A, "copied"), exist_ok=True)
    d = subprocess.run(["diff", "-u", FAKE_SRC, SEQ_C], capture_output=True, text=True)
    with open(os.path.join(A, "copied/eng8hf4_census_seqfake.c.diff"), "w") as f:
        f.write(d.stdout)
    return SEQ_SO


def run_rows(pkg, rows, names, seq_so):
    eng3, eng5, _fake = probe.build_shims()
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    out = {}
    for n in names:
        r = rows[n]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TC_APA_SP="1", LD_PRELOAD=f"{eng3}:{eng5}:{seq_so}",
                   PYTHONDONTWRITEBYTECODE="1", TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"), **r["env"])
        p = subprocess.run([sys.executable, "-B", "-P", "-c", PRELUDE + r["code"] + "\nprint('ROW ' + json.dumps(rec))",
                            pkg, n], env=env, capture_output=True, text=True, timeout=600, cwd=probe.SCRATCH + "_tmp")
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
        rec = json.loads(lines[-1][4:]) if lines else {"row": n, "child_exit": p.returncode,
                                                         "stderr_tail": p.stderr[-1500:]}
        out[n] = f2.shorten(rec)
    return out


R4 = {}
R4["r4_03_cross_entropy_2x1_2x3_fp32"] = {
    "entry": "C.cross_entropy", "env": {},
    "code": "lg, oh = op('logits', (2, 1)), op('onehot', (2, 3))\ncall(lambda: tc._C.cross_entropy(lg, oh))\n",
    "note": "REV4 R4-03: all-CUDA FP32 cross_entropy, logits [2,1], onehot [2,3]"}
R4["r4_03_cross_entropy_1x3_0x3_fp32"] = {
    "entry": "C.cross_entropy", "env": {},
    "code": "lg, oh = op('logits', (1, 3)), op('onehot', (0, 3))\ncall(lambda: tc._C.cross_entropy(lg, oh))\n",
    "note": "REV4 R4-03: all-CUDA FP32 cross_entropy, logits [1,3], onehot [0,3]"}
R4["r4_03_profile_no_workspace_splitk"] = {
    "entry": "C._apa_int4_profile_stages", "env": {"TC_APA_SELECTIVE_PATH": "2", "TC_APAMQ_DF_V4": "1"},
    "code": "q, k, v = op('q', (1, 1, 1, 64)), op('k', (1, 1, 2, 64)), op('v', (1, 1, 2, 64))\n"
            "call(lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, 0, 1, 0, None)))\n",
    "note": "REV4 R4-03: profiler without a workspace, B=H=KVH=L=1, S=2, D=VD=64, warmup=append=0, repeats=1, "
            "TC_APA_SELECTIVE_PATH=2, TC_APAMQ_DF_V4=1"}
BCAST = [(3,), (1,), (0,), (2, 3), (2, 1), (1, 3), (1, 1), (2, 0), (0, 3), (1, 0), (0, 1), (2, 2, 3), (2, 1, 3)]
for ls, os_ in itertools.product(BCAST, BCAST):
    for dt in (("float32", "float16") if len(ls) == len(os_) == 2 else ("float32",)):
        tag = "x".join(map(str, ls)) + "_" + "x".join(map(str, os_))
        R4[f"xent_bcast_{tag}_{dt}"] = {
            "entry": "C.cross_entropy", "env": {},
            "code": f"lg, oh = op('logits', {ls!r}, '{dt}'), op('onehot', {os_!r}, '{dt}')\n"
                    "call(lambda: tc._C.cross_entropy(lg, oh))\n",
            "note": f"broadcast sweep: logits {list(ls)}, onehot {list(os_)}, {dt}"}


def sweep(pkg, out, group, part):
    cfgs = C3.CONFIGS if group == "f3" else R4
    names = sorted(cfgs)
    i, n = part
    names = names[i - 1::n]
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    seq_so = build_seq_shim()
    rows = {k: dict(code=wrap(cfgs[k]["code"]), env=cfgs[k]["env"]) for k in names}
    first = run_rows(pkg, rows, names, seq_so)
    mixed_rows, owners = {}, {}
    for k, r in first.items():
        for j in range(len(r.get("ops", []))):
            m = f"{k}@mixed:{j}"
            mixed_rows[m] = dict(rows[k], env=dict(rows[k]["env"], ENG8HF3_MIXED=str(j)))
            owners[m] = (k, j)
    mixed = run_rows(pkg, mixed_rows, list(mixed_rows), seq_so)
    res = {"package_parent": pkg, "group": group, "part": f"{i}/{n}", "configs": {}}
    for k in names:
        r, c = first[k], cfgs[k]
        res["configs"][k] = {"entry": c["entry"], "env": c["env"], "note": c.get("note"), "ops": r.get("ops"),
                             "child_exit": r.get("child_exit"), "all_cuda": r.get("call") or r.get("setup_raised"),
                             "valid_rows": [r.get("valid_rows_before"), r.get("valid_rows_after")], "mixed": {}}
    for m, (k, j) in owners.items():
        res["configs"][k]["mixed"][f"mixed:{j}"] = {"host_operand": res["configs"][k]["ops"][j],
                                                    "child_exit": mixed[m].get("child_exit"),
                                                    "call": mixed[m].get("call") or mixed[m].get("setup_raised")}
    json.dump(res, open(out, "w"), indent=1)
    print("group", group, "part", f"{i}/{n}", "configs", len(names), "mixed rows", len(mixed_rows))


def seq(pkg, out):
    import eng8h_catalogue as cat
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    seq_so = build_seq_shim()
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    keys = [k for k, r in cat.ROWS.items() if r["call"] is not None]
    res = {"package_parent": pkg, "rows": SP.run(pkg, keys, "cuda", seq_so)}
    per = {}
    for k in keys:
        for j in range(len(cat.ROWS[k]["ops"])):
            per.setdefault(f"mixed:{j}", []).append(k)
    for m in sorted(per):
        res["rows"] += SP.run(pkg, per[m], m, seq_so)
    json.dump(res, open(out, "w"), indent=1)
    print("rows", len(res["rows"]))


def f2rows(pkg, out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    seq_so = build_seq_shim()
    res = {"package_parent": pkg, "row_set": "f2", "rows": run_rows(pkg, f2.ROWS, list(f2.ROWS), seq_so)}
    json.dump(res, open(out, "w"), indent=1)
    print("f2 rows", len(res["rows"]))


def merged(paths):
    cfg = {}
    for p in paths:
        cfg.update(json.load(open(os.path.join(ROOT, p)))["configs"])
    return cfg


def assemble(dest):
    a = lambda p: json.load(open(os.path.join(ROOT, p)))
    F3C = a("artifacts/eng8h_f3/MULTI_CALL_CENSUS_H2.json")
    SR, SX = a("artifacts/eng8h_f3/census/SEQ_H2.json")["rows"], a("artifacts/eng8h_f4/census/SEQ_H3.json")["rows"]
    SRk = {(r["key"], r["mode"]): r for r in SR}
    by = {}
    for r in SX:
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
                            "storage_refusal": (r.get("message") or "").endswith(REFUSAL),
                            "H2_equal": all(SRk.get((k, m), {}).get(f) == r.get(f) for f in ("outcome", "message",
                                                                                            "sequence"))}
        ok = all(not v["work_before"] for v in mixed.values() if v["storage_refusal"])
        entries.append({"entry": k, "operands": c.get("operands"), "all_cuda_outcome": c["outcome"],
                        "all_cuda_sequence": c["sequence"], "all_cuda_work_order": work_seq(c["sequence"]),
                        "H2_all_cuda_sequence_equal": SRk.get((k, "cuda"), {}).get("sequence") == c["sequence"],
                        "mixed": mixed, "every_storage_refusal_zero_work": ok})
        if not ok:
            bad.append(k)
    seq_rows_equal = sum(1 for r in SX if all(SRk.get((r["key"], r["mode"]), {}).get(f) == r.get(f)
                                              for f in ("outcome", "message", "sequence")))
    FR, FX = a("artifacts/eng8h_f3/ghh2/F2ROWS_H2.json")["rows"], a("artifacts/eng8h_f4/census/F2ROWS_H3.json")["rows"]
    variants = []
    for v in F3C["path_variants"]:
        r, g = FX[v["row"]]["call"], FR[v["row"]]["call"]
        s = summarize(r)
        variants.append({**{k: v[k] for k in ("entry", "row", "env", "path_selection", "check_placement")}, **s,
                         "H2_sequence_equal": g["sequence"] == r["sequence"]})
        if s["storage_refusal"] and s["work_order"]:
            bad.append(v["row"])
    X = merged([f"artifacts/eng8h_f4/census/SWEEP_H3_{g}.json" for g in ("f3_1", "f3_2", "r4_1", "r4_2")])
    REF = dict(a("artifacts/eng8h_f3/census/SWEEP_H2.json")["configs"])
    REF.update(merged([f"artifacts/eng8h_f4/census/SWEEP_H2_r4_{i}.json" for i in (1, 2)]))
    sweep_rows, distinct = [], {}
    f3_orders = {tuple(d["work_order"]) for d in F3C["distinct_all_cuda_work_sequences"]} | \
        {tuple(v["work_order"]) for v in F3C["path_variants"]} | \
        {tuple(e["all_cuda_work_order"]) for e in F3C["observed_entries"]}
    for n, c in sorted(X.items()):
        g = REF[n]
        allc = summarize(c["all_cuda"])
        mixed = {m: {"host_operand": x["host_operand"], **summarize(x["call"]), "child_exit": x["child_exit"],
                     "H2": summarize(g["mixed"][m]["call"])}
                 for m, x in sorted(c["mixed"].items())}
        for x in mixed.values():
            h = x.pop("H2")
            x["H2_equal"] = all(h[f] == x[f] for f in ("outcome", "message", "sequence"))
            x["H2_message"], x["H2_work_order"] = h["message"], h["work_order"]
        refusals_after_work = [m for m, x in mixed.items() if x["storage_refusal"] and x["work_order"]]
        if allc["storage_refusal"] and allc["work_order"]:
            refusals_after_work.append("all_cuda")
        complete = c["child_exit"] is None and c["all_cuda"] is not None and all(
            x["child_exit"] is None and x["outcome"] is not None for x in mixed.values())
        ga = summarize(g["all_cuda"])
        row = {"config": n, "entry": c["entry"], "env": c["env"], "note": c.get("note"), "operands": c["ops"],
               "valid_rows": c["valid_rows"], "all_cuda": allc, "mixed": mixed,
               "H2_all_cuda_equal": all(ga[f] == allc[f] for f in ("outcome", "message", "sequence")),
               "H2_valid_rows_equal": g["valid_rows"] == c["valid_rows"],
               "H2_all_cuda_pack_ranges_equal": ga["pack_ranges"] == allc["pack_ranges"],
               "full_sequence_recorded": complete, "refusals_after_work": refusals_after_work}
        sweep_rows.append(row)
        if refusals_after_work or not complete:
            bad.append(n)
        key = (c["entry"], tuple(allc["work_order"]))
        d = distinct.setdefault(key, {"entry": c["entry"], "work_order": allc["work_order"], "configs": [],
                                      "in_F3_census": key[1] in f3_orders})
        d["configs"].append(n)
    xent_changes = [{"config": r["config"], "mixed": m, "H2_message": x["H2_message"], "H2_work_order": x["H2_work_order"],
                     "H3_message": x["message"], "H3_work_order": x["work_order"]}
                    for r in sweep_rows for m, x in r["mixed"].items() if not x["H2_equal"]]
    other_changes = [r["config"] for r in sweep_rows if not r["H2_all_cuda_equal"] or not r["H2_valid_rows_equal"]]
    review = {n: next(r for r in sweep_rows if r["config"] == n) for n in list(C3.REVIEW) + list(R4)[:3]}
    multi = {"order": "orders/ENG8H_F4_REV4_FIXES.md R-HI2", "build": "H3",
             "base": "artifacts/eng8h_f3/MULTI_CALL_CENSUS_H2.json (ENG8H-F3, R-HH5), re-taken on Build H3 and completed",
             "method": "call sequences observed under the sequence-logging stand-in (scripts/eng8hf3_seqprobe.py's run() "
                       "over every catalogued entry, all CUDA and every mixed:<i>; ENG8H-F2's path rows; "
                       "scripts/eng8hf4_census.py sweep: ENG8H-F3's 155 configurations plus REV4's three R4-03 sequences "
                       "and the cross_entropy broadcast sweep); work = launches (kernel named), fills, copies, cuBLAS, "
                       "cudaFuncSetAttribute; pack ranges recorded for every apa_int4_pack_rows_kernel launch",
             "observed_entries": entries, "observed_multi_call_entries": len(entries),
             "catalogue_rows": len(SX), "catalogue_rows_equal_H2": seq_rows_equal,
             "path_variants": variants, "review_sequences_R3_05_and_R4_03": review,
             "sweep": sweep_rows, "sweep_configs": len(sweep_rows),
             "sweep_mixed_rows": sum(len(r["mixed"]) for r in sweep_rows),
             "distinct_all_cuda_work_sequences": sorted(distinct.values(), key=lambda d: (d["entry"], d["work_order"])),
             "new_against_F3_census": [d for d in distinct.values() if not d["in_F3_census"] and d["work_order"]],
             "rows_differing_from_H2_mixed": xent_changes, "rows_differing_from_H2_all_cuda_or_valid_rows": other_changes,
             "rows_failing": bad, "verdict": "PASS" if not bad else "FAIL"}
    json.dump(multi, open(dest, "w"), indent=1)
    print("MULTI_CALL", multi["verdict"], "entries", len(entries), "catalogue rows", len(SX), "equal H2", seq_rows_equal,
          "variants", len(variants), "sweep", len(sweep_rows), "mixed", multi["sweep_mixed_rows"], "distinct",
          len(distinct), "new vs F3", len(multi["new_against_F3_census"]), "mixed rows differing from H2",
          len(xent_changes), "all-cuda/valid_rows differing", other_changes, "bad", bad[:20])


def main():
    cmd = sys.argv[1]
    if cmd == "sweep":
        part = tuple(int(x) for x in sys.argv[sys.argv.index("--part") + 1].split("/")) if "--part" in sys.argv else (1, 1)
        sweep(os.path.abspath(sys.argv[2]), sys.argv[3], sys.argv[sys.argv.index("--group") + 1], part)
    elif cmd == "seq":
        seq(os.path.abspath(sys.argv[2]), sys.argv[3])
    elif cmd == "f2rows":
        f2rows(os.path.abspath(sys.argv[2]), sys.argv[3])
    else:
        assemble(sys.argv[2])


if __name__ == "__main__":
    main()
