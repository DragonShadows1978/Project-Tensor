"""ENG8A-F3 GK1 receipts, adapted from scripts/eng8af2_cpu_rows.py: run the new rows of
tensor_cuda/tests/test_eng8a_stand_in.py (-k gk1) on Build G's and Build H's packages (CUDA_VISIBLE_DEVICES=99, stand-in
plus AUX_EV and AUX_BP preloaded per child row), keep every child record, and tabulate.

  python3 -B -P scripts/eng8af3_cpu_rows.py    -> artifacts/eng8a_f3/cpu_rows/{G,H}/ and artifacts/eng8a_f3/GK1_CPU_ROWS.json

Prior art: scripts/eng8af2_cpu_rows.py (ENG8A-F2, this repo). No other prior art known to me beyond tabulating test records.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tensor_cuda/tests/test_eng8a_stand_in.py"


def run(arm):
    out = os.path.join(ROOT, "artifacts/eng8a_f3/cpu_rows", arm)
    os.makedirs(out)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"),
               ENG8A_ROW_RECORD_DIR=os.path.join(out, "rows"), CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng8af3_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af3_pt/cpu_rows_{arm}", "--rootdir=" + ROOT, "-k", "gk1",
                        "--junitxml=" + os.path.join(out, "junit.xml"), os.path.join(ROOT, TEST)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=1700)
    with open(os.path.join(out, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    status = {}
    for line in p.stdout.splitlines():
        for word in ("PASSED", "FAILED", "SKIPPED", "ERROR"):
            if line.startswith(word + " "):
                status[line.split(" ", 1)[1].split(" - ")[0].split("::", 1)[1]] = word
    rd = os.path.join(out, "rows")
    recs = {n[:-5]: json.load(open(os.path.join(rd, n))) for n in sorted(os.listdir(rd))} if os.path.isdir(rd) else {}
    return {"pytest_exit": p.returncode, "summary": p.stdout.strip().splitlines()[-1], "tests": status, "rows": recs}


def brief(r):
    c = r.get("call") or {}
    return {"child_exit": r.get("child_exit"), "outcome": c.get("outcome"), "exc_type": c.get("exc_type"),
            "message": c.get("message"), "slot_after": c.get("slot_after"), "calls": (c.get("counts") or {}).get("calls"),
            "injected": (c.get("counts") or {}).get("injected"), "bp_rows_after": r.get("bp_rows_after"),
            "configure_off": (r.get("configure_off") or {}).get("outcome"), "cause": c.get("cause"),
            "child_events": r.get("child_events"), "later_tokens": r.get("later_tokens"),
            "child_token": (r.get("child") or {}).get("token"), "child_end": (r.get("child") or {}).get("end"),
            "end_child_token": (r.get("end_child_token") or {}).get("outcome"),
            "end_child_token_message": (r.get("end_child_token") or {}).get("message"),
            "after_upload_add": (r.get("after_upload_add") or {}).get("outcome"),
            "stderr_tail": (r.get("stderr_tail") or "")[-160:] or None}


def main():
    res = {"G": run("G"), "H": run("H")}
    rows = {k: {"H": brief(res["H"]["rows"][k]), "G": brief(res["G"]["rows"].get(k, {}))} for k in sorted(res["H"]["rows"])}
    out = {"G_summary": res["G"]["summary"], "H_summary": res["H"]["summary"], "H_tests": res["H"]["tests"],
           "G_tests": res["G"]["tests"], "rows": rows, "H_raw": {k: res["H"]["rows"][k] for k in sorted(res["H"]["rows"])},
           "G_failed": sorted(k for k, v in res["G"]["tests"].items() if v != "PASSED"),
           "H_failed": sorted(k for k, v in res["H"]["tests"].items() if v != "PASSED")}
    with open(os.path.join(ROOT, "artifacts/eng8a_f3/GK1_CPU_ROWS.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(out["G_summary"], "|", out["H_summary"], "| H failed:", out["H_failed"])


if __name__ == "__main__":
    main()
