"""ENG9B-F1 L79 host proof and L191 verdict fixtures, CUDA hidden.

  python3 -B -P scripts/eng9b_f1_host_proof.py proof       -> artifacts/eng9b_f1/HOST_PROOF.json
  python3 -B -P scripts/eng9b_f1_host_proof.py fixtures    -> artifacts/eng9b_f1/VERDICT_FIXTURES.json

proof: the step's two children (eng9b_f1_gpu_child.py; one suite part, lane gpu, group tcs, on this round's test
file) under the runtime stand-in.
fixtures: eng9b_f1_gpu_verdict.py on hand-made receipt trees (pass, fail, missing receipt, wrong module sha256).

Prior art: scripts/eng9b_host_proof.py (round 1). No other prior art known to me.
"""
import datetime
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9b_f1_rows as rows  # noqa: E402

OUT = rows.OUT
SCRATCH = rows.SCRATCH
ONLY = ["tc_signal/tests/test_eng9b_f1_exit.py"]


def fresh(d):
    if os.path.exists(d):
        os.rename(d, d + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    return d


def proof():
    T = rows.load("tc_signal/tests/test_eng9b_f1_exit.py", "eng9b_f1_exit_proof")
    env = dict(os.environ, LD_PRELOAD=T.build_fakert(SCRATCH), PYTHONDONTWRITEBYTECODE="1", TMPDIR=SCRATCH)
    d = fresh(os.path.join(SCRATCH, "host_proof"))
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_f1_gpu_child.py"),
                        rows.package("E")[0], rows.package("SF")[0], d], env=env, capture_output=True, text=True, timeout=120)
    child = json.load(open(os.path.join(d, "CHILD.json"))) if p.returncode == 0 else {"stderr": p.stderr[-1500:]}
    series = "hostproof_tcs_F"
    fresh(os.path.join(OUT, "suite", series))
    q = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_f1_suite.py"), "run", series, "F",
                        "--lane", "gpu", "--group", "tcs", "--budget", "200", "--only", *ONLY], env=env, cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    o = json.load(open(os.path.join(OUT, "suite", series, "outcomes.json")))
    want = {k for k in json.load(open(os.path.join(OUT, "EXPECTED_CHANGES.json")))["intended"]["new_ids_F_only"][
        "expected_F_outcome_gpu"] if k.startswith("tc_signal/")}
    rec = {"child_exit": p.returncode, "child": child, "suite_exit": q.returncode, "suite_stdout_tail": q.stdout[-600:],
           "suite_counts": o["counts"], "suite_modules": o["modules"], "suite_collection_errors": o["collection_errors"],
           "registered_new_tcs_ids_collected": want <= set(o["outcomes"]), "files": ONLY}
    rec["verdict"] = "PASS" if p.returncode == 0 and q.returncode == 0 and not o["collection_errors"] and \
        rec["registered_new_tcs_ids_collected"] and set(o["counts"]) == {"passed"} and child["build_info"]["current_device"] == 0 and \
        child["synchronize"] is None else "FAIL"
    json.dump(rec, open(os.path.join(OUT, "HOST_PROOF.json"), "w"), indent=1)
    print("host proof", rec["verdict"], rec["suite_counts"], child.get("synchronize"))


def make_tree(root, kind):
    a, b = os.path.join(root, "artifacts/eng9b"), os.path.join(root, "artifacts/eng9b_f1")
    for d, names in ((a, ("E", "SE")), (b, ("SF",))):
        os.makedirs(os.path.join(d, "build"))
        for n in names:
            shutil.copyfile(os.path.join(ROOT, os.path.relpath(d, root), "build", f"BUILD_{n}.json"),
                            os.path.join(d, "build", f"BUILD_{n}.json"))
    for n in ("EXPECTED_CHANGES.json", "GPU_LINES.json"):
        shutil.copyfile(os.path.join(OUT, n), os.path.join(b, n))
    sha = {n: json.load(open(os.path.join(d, "build", f"BUILD_{n}.json")))["module_sha256"]
           for n, d in (("E", a), ("SE", a), ("SF", b))}
    os.makedirs(os.path.join(a, "suite/gpu_tcs_E"))
    e = json.load(open(os.path.join(ROOT, "artifacts/eng9b/suite/gpu_tcs_E/outcomes.json")))
    json.dump(e, open(os.path.join(a, "suite/gpu_tcs_E/outcomes.json"), "w"))
    new = json.load(open(os.path.join(OUT, "EXPECTED_CHANGES.json")))["intended"]["new_ids_F_only"]["expected_F_outcome_gpu"]
    ids = dict(e["outcomes"], **{k: v for k, v in new.items() if k.startswith("tc_signal/")})
    if kind == "fail":
        ids[next(k for k in ids if "closes_when_synchronize_raises_anything[RuntimeError]" in k)] = "failed"
    os.makedirs(os.path.join(b, "suite/gpu_tcs_F"))
    mods = {"tensor_cuda": sha["E"], "tc_signal": sha["SF"]}
    json.dump({"complete": True, "parts": 1, "counts": {}, "outcomes": ids, "failures": e["failures"], "collection_errors": e["collection_errors"],
               "modules": mods, "l58_excluded_files": []}, open(os.path.join(b, "suite/gpu_tcs_F/outcomes.json"), "w"))
    os.makedirs(os.path.join(b, "gpu/tcs_F_01"))
    if kind != "missing":
        json.dump({"runner_exit": 0, "runner_timeout_420s": False, "child": {"exit": 0},
                   "modules": {"E": sha["E"], "SF": "0" * 64 if kind == "wrong_sha" else sha["SF"]}},
                  open(os.path.join(b, "gpu/tcs_F_01/RESULT.json"), "w"))


def fixtures():
    base = fresh(os.path.join(SCRATCH, "fixtures"))
    out = {}
    for kind, want in (("pass", "PASS"), ("fail", "FAIL"), ("missing", "FAIL"), ("wrong_sha", "FAIL")):
        root = os.path.join(base, kind)
        make_tree(root, kind)
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_f1_gpu_verdict.py"), "--root",
                            root], capture_output=True, text=True, timeout=120)
        v = json.load(open(os.path.join(root, "artifacts/eng9b_f1/GPU_VERDICT.json")))
        out[kind] = {"want": want, "got": v["verdict"], "exit": p.returncode, "ok": v["verdict"] == want,
                     "failed_checks": [c["check"] for c in v["checks"] if not c["ok"]]}
    rec = {"verdict": "PASS" if all(r["ok"] for r in out.values()) else "FAIL", "rows": out,
           "note": "hand-made rows in the recorded format; approved only in this receipt"}
    json.dump(rec, open(os.path.join(OUT, "VERDICT_FIXTURES.json"), "w"), indent=1)
    print("fixtures", rec["verdict"], {k: (r["want"], r["got"], r["failed_checks"]) for k, r in out.items()})


if __name__ == "__main__":
    {"proof": proof, "fixtures": fixtures}[sys.argv[1]]()
