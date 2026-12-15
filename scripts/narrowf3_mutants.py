"""NARROW-F3 L5 mutants: register | run <id>... | results (in-memory source substitutions, each with its marker)."""
# Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/narrowf2_mutants.py (this repo).
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts/narrowf3")
REG = os.path.join(ART, "MUTANTS.json")
MUT = "/tmp/narrowf3_mut"
K = "tensor_cuda/src/kernels.cu"
CASES = "scripts/narrowf3_gpu_cases.py"
U0 = "    for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {\n      float a = fabsf(ld<T>(brow, j)); sum += a;"
TEST = "tensor_cuda/tests/test_narrow_f3_counter.py"
MUTANTS = [
    {"id": "u1", "file": K, "find": U0,
     "replace": "    for (int j = lo + tid; j < hi; j += nt) {  // NARROWF3 u1\n      float a = fabsf(ld<T>(brow, j)); sum += a;",
     "mutation": "U's counter is signed 32-bit again (apa_blend_softmax_kernel2 loop #0)",
     "killing_row": f"{TEST}::test_l3_kill_row_s_int_max[apa_blend_softmax_kernel2#0]",
     "killing_assertion": "the exact model at S = INT_MAX (lo = 0, hi = S, and lo = S - 1) records no event and the "
                          "registered visited set: fails with a signed overflow event",
     "expected_failure": "signed overflow of j += nt (or lo + tid) in int at S = INT_MAX"},
    {"id": "u2", "file": K, "find": U0,
     "replace": "    for (unsigned j = (unsigned)lo + tid; (int)j < hi; j += nt) {  // NARROWF3 u2\n      float a = "
                "fabsf(ld<T>(brow, j)); sum += a;",
     "mutation": "U's bound compared with signed/unsigned mixing: the unsigned counter converted to int for the "
                 "comparison (apa_blend_softmax_kernel2 loop #0)",
     "killing_row": f"{TEST}::test_l3_kill_row_lo0_hiS[apa_blend_softmax_kernel2#0]",
     "killing_assertion": "the exact model at lo = 0, hi = S = INT_MAX records no event and the registered visited "
                          "set: fails (the comparison converts 2^31 to int and the loop does not stop at hi)",
     "expected_failure": "out-of-range conversion (int)j at j = 2^31 and a visited set beyond [lo, hi)"},
    {"id": "nc", "file": CASES, "find": '    elif line == "n2":\n',
     "replace": '    elif line == "n2_nc":  # NARROWF3 nc\n',
     "mutation": "a staged line with no case: the cases module's n2 branch renamed, the staged lines unchanged",
     "killing_row": "scripts/narrowf3_case_check.py check(['n2'], <mutated cases>) row n2 (the L1 host check)",
     "killing_assertion": "every staged line has a branch in prepare: row n2 has_case false, check ok false",
     "expected_failure": "the host check reports n2 NO CASE"},
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def register():
    if os.path.exists(REG):
        raise SystemExit("REFUSED: MUTANTS.json exists")
    rec = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "order": "orders/NARROW_F3_N2_G5_COUNTER_AB.md L5", "mutants": MUTANTS,
           "kernels_cu_sha256_at_register": sha(open(os.path.join(ROOT, K), "rb").read()),
           "cases_sha256_at_register": sha(open(os.path.join(ROOT, CASES), "rb").read())}
    json.dump(rec, open(REG, "w"), indent=1)
    print("registered", [m["id"] for m in MUTANTS], sha(open(REG, "rb").read()))


def apply(m):
    src = open(os.path.join(ROOT, m["file"])).read()
    if src.count(m["find"]) != 1:
        return None, src.count(m["find"])
    return src.replace(m["find"], m["replace"]), 1


def run(ids):
    reg = json.load(open(REG))
    out = {}
    for m in reg["mutants"]:
        if m["id"] not in ids:
            continue
        text, n = apply(m)
        d = os.path.join(MUT, m["id"])
        os.makedirs(d, exist_ok=True)
        r = {"id": m["id"], "find_count": n, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        if text is None:
            r["verdict"] = "ERROR (find text not unique)"
            out[m["id"]] = r
            continue
        if m["file"] == K:
            tree = os.path.join(d, "tree")
            os.makedirs(os.path.join(tree, "src"), exist_ok=True)
            open(os.path.join(tree, "src", "kernels.cu"), "w").write(text)
            rec_dir = os.path.join(d, "records")
            os.makedirs(rec_dir, exist_ok=True)
            env = dict(os.environ, NARROWF3_PACKAGE_PARENT=tree, NARROWF3_RECORD_DIR=rec_dir,
                       CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/narrowf3_tmp")
            test = m["killing_row"].split("::")[0]
            node = m["killing_row"]
            p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q",
                                "--basetemp", f"/tmp/narrowf3_tmp/pt_{m['id']}", node],
                               cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
            recs = []
            for fn in sorted(os.listdir(rec_dir)):
                recs.append(json.load(open(os.path.join(rec_dir, fn))))
            marked = [x for x in recs if f"NARROWF3 {m['id']}" in x.get("markers", [])]
            r.update({"test": test, "node": node, "pytest_exit": p.returncode, "stdout_tail": p.stdout[-2500:],
                      "records_with_marker": [x["row"] for x in marked],
                      "killed": p.returncode == 1 and bool(marked)})
        else:
            sys.path.insert(0, os.path.join(ROOT, "scripts"))
            import narrowf3_case_check as cc
            path = os.path.join(d, "narrowf3_gpu_cases.py")
            open(path, "w").write(text)
            res = cc.check(["n2"], path)
            row = res["rows"][0]
            r.update({"check": res, "killed": (not res["ok"]) and row["line"] == "n2" and not row["has_case"]
                      and f"NARROWF3 {m['id']}" in row["cases_markers"]})
        r["verdict"] = "killed" if r["killed"] else "SURVIVED"
        out[m["id"]] = r
        print(m["id"], r["verdict"], r.get("pytest_exit"), r.get("records_with_marker", ""))
    p = os.path.join(ART, "mutants", "runs.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    allr = json.load(open(p)) if os.path.exists(p) else {}
    allr.update(out)
    json.dump(allr, open(p, "w"), indent=1)


def results():
    reg = json.load(open(REG))
    runs = json.load(open(os.path.join(ART, "mutants", "runs.json")))
    rows = [{"id": m["id"], "mutation": m["mutation"], "killing_row": m["killing_row"],
             "verdict": runs.get(m["id"], {}).get("verdict", "not run")} for m in reg["mutants"]]
    res = {"mutants_json_sha256": sha(open(REG, "rb").read()), "rows": rows,
           "killed": sum(r["verdict"] == "killed" for r in rows), "total": len(rows)}
    json.dump(res, open(os.path.join(ART, "MUTANT_RESULTS.json"), "w"), indent=1)
    for r in rows:
        print(r)


if __name__ == "__main__":
    {"register": lambda: register(), "run": lambda: run(sys.argv[2:]), "results": lambda: results()}[sys.argv[1]]()
