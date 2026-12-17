"""ENG8A-F4 GL1 receipts, adapted from scripts/eng8af3_cpu_rows.py: run the new rows of
tensor_cuda/tests/test_eng8a_stand_in.py (-k gl1) on Builds G, H and I (CUDA_VISIBLE_DEVICES=99, stand-in preloaded per
child row), keep every child record, and tabulate.

  python3 -B -P scripts/eng8af4_cpu_rows.py    -> artifacts/eng8a_f4/cpu_rows/{G,H,I}/ and artifacts/eng8a_f4/GL1_CPU_ROWS.json

Prior art: scripts/eng8af3_cpu_rows.py (ENG8A-F3, this repo). No other prior art known to me beyond tabulating test records.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tensor_cuda/tests/test_eng8a_stand_in.py"
ARMS = ("G", "H", "I")


def run(arm):
    out = os.path.join(ROOT, "artifacts/eng8a_f4/cpu_rows", arm)
    os.makedirs(out)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"),
               ENG8A_ROW_RECORD_DIR=os.path.join(out, "rows"), CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng8af4_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af4_pt/cpu_rows_{arm}", "--rootdir=" + ROOT, "-k", "gl1",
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
    c = r.get("call") or r.get("backward") or {}
    return {"child_exit": r.get("child_exit"), "outcome": c.get("outcome"), "exc_type": c.get("exc_type"),
            "message": c.get("message"), "cause": c.get("cause"), "slot_after": c.get("slot_after"),
            "calls": (c.get("counts") or {}).get("calls"), "launch_dev0": (c.get("counts") or {}).get("launch_dev0"),
            "x_shape": r.get("x_shape"), "grad_shape": r.get("grad_shape"), "grad_dtype": r.get("grad_dtype"),
            "markers": r.get("markers"), "stderr_tail": (r.get("stderr_tail") or "")[-160:] or None}


def main():
    res = {a: run(a) for a in ARMS}
    rows = {k: {a: brief(res[a]["rows"].get(k, {})) for a in ARMS} for k in sorted(res["I"]["rows"])}
    out = {f"{a}_summary": res[a]["summary"] for a in ARMS}
    out.update({f"{a}_tests": res[a]["tests"] for a in ARMS})
    out["rows"] = rows
    out["I_raw"] = {k: res["I"]["rows"][k] for k in sorted(res["I"]["rows"])}
    out.update({f"{a}_failed": sorted(k for k, v in res[a]["tests"].items() if v != "PASSED") for a in ARMS})
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/GL1_CPU_ROWS.json"), "w") as f:
        json.dump(out, f, indent=1)
    for a in ARMS:
        print(a, out[f"{a}_summary"], "| failed:", out[f"{a}_failed"])


if __name__ == "__main__":
    main()
