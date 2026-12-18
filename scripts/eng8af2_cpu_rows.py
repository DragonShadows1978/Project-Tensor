"""ENG8A-F2 GG1 / GG2 receipts: run the new rows of tensor_cuda/tests/test_eng8a_stand_in.py (-k "gg1 or gg2") on
Build F's and Build G's packages (CUDA_VISIBLE_DEVICES=99, stand-in plus AUX_BP preloaded per child row), keep every
child record, and tabulate.

  python3 -B -P scripts/eng8af2_cpu_rows.py    -> artifacts/eng8a_f2/cpu_rows/{F,G}/ and artifacts/eng8a_f2/GG_CPU_ROWS.json

Prior art: scripts/eng8af1_cpu_rows.py (ENG8A-F1, this repo). No other prior art known to me beyond tabulating test records.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tensor_cuda/tests/test_eng8a_stand_in.py"


def run(arm):
    out = os.path.join(ROOT, "artifacts/eng8a_f2/cpu_rows", arm)
    os.makedirs(out)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"),
               ENG8A_ROW_RECORD_DIR=os.path.join(out, "rows"), CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng8af2_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af2_pt/cpu_rows_{arm}", "--rootdir=" + ROOT, "-k", "gg1 or gg2",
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
            "configure_off": (r.get("configure_off") or {}).get("outcome"),
            "after_upload_add": (r.get("after_upload_add") or {}).get("outcome"),
            "stderr_tail": (r.get("stderr_tail") or "")[-160:] or None}


def main():
    res = {"F": run("F"), "G": run("G")}
    rows = {k: {"G": brief(res["G"]["rows"][k]), "F": brief(res["F"]["rows"].get(k, {}))} for k in sorted(res["G"]["rows"])}
    out = {"F_summary": res["F"]["summary"], "G_summary": res["G"]["summary"], "G_tests": res["G"]["tests"],
           "F_tests": res["F"]["tests"], "rows": rows,
           "F_failed": sorted(k for k, v in res["F"]["tests"].items() if v != "PASSED"),
           "G_failed": sorted(k for k, v in res["G"]["tests"].items() if v != "PASSED")}
    with open(os.path.join(ROOT, "artifacts/eng8a_f2/GG_CPU_ROWS.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(out["F_summary"], "|", out["G_summary"], "| G failed:", out["G_failed"])


if __name__ == "__main__":
    main()
