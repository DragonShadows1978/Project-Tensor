"""ENG8-A GA1 / GA2 / GA5 (CPU) receipts: run tensor_cuda/tests/test_eng8a_stand_in.py on Build B's and Build E's
packages (CUDA_VISIBLE_DEVICES=99, the stand-in preloaded per row), keep every row record, and tabulate.

  python3 -B -P scripts/eng8a_cpu_rows.py        -> artifacts/eng8a/cpu_rows/{B,E}/ and artifacts/eng8a/GA_CPU_ROWS.json

GA2's message rule: for each raise row, E's message equals B's message byte for byte (B is run with the same
injection; its slot is left set, which is the defect). R-A3 cudaFuncSetAttribute rows are new raises (R-A3), so B's
message is shown, not compared.

Prior art: no prior art known to me beyond tabulating the test records.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tensor_cuda/tests/test_eng8a_stand_in.py"


def run(arm):
    out = os.path.join(ROOT, "artifacts/eng8a/cpu_rows", arm)
    os.makedirs(out)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"),
               ENG8A_ROW_RECORD_DIR=os.path.join(out, "rows"), CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng8a_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8a_pt/cpu_rows_{arm}", "--rootdir=" + ROOT,
                        "--junitxml=" + os.path.join(out, "junit.xml"), os.path.join(ROOT, TEST)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=1700)
    with open(os.path.join(out, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    status = {}
    for line in p.stdout.splitlines():
        for word in ("PASSED", "FAILED", "SKIPPED", "ERROR"):
            if line.startswith(word + " "):
                status[line.split(" ", 1)[1].split(" - ")[0].split("::", 1)[1]] = word
    recs = {}
    for n in sorted(os.listdir(os.path.join(out, "rows"))):
        recs[n[:-5]] = json.load(open(os.path.join(out, "rows", n)))
    return {"pytest_exit": p.returncode, "summary": p.stdout.strip().splitlines()[-1], "tests": status, "rows": recs}


def brief(r, key="call"):
    c = r.get(key) or {}
    return {"outcome": c.get("outcome"), "message": c.get("message"), "slot_after": c.get("slot_after"),
            "counts": c.get("counts"), "after_upload_add": (r.get("after_upload_add") or {}).get("outcome"),
            "after_slot": (r.get("after_upload_add") or {}).get("slot_after"),
            "current_device_after": r.get("current_device_after")}


def main():
    res = {"B": run("B"), "E": run("E")}
    table = {}
    for row in sorted(res["E"]["rows"]):
        e, b = res["E"]["rows"][row], res["B"]["rows"].get(row, {})
        t = {"E": brief(e), "B": brief(b)}
        if row.startswith("ga2_") or row.endswith("_unwind") or row == "ra3_eb3_ticket_free":
            t["message_equal_B"] = t["E"]["message"] == t["B"]["message"]
        table[row] = t
    out = {"B_summary": res["B"]["summary"], "E_summary": res["E"]["summary"], "B_tests": res["B"]["tests"],
           "E_tests": res["E"]["tests"], "rows": table,
           "GA2_messages_all_equal": all(v.get("message_equal_B", True) for v in table.values())}
    with open(os.path.join(ROOT, "artifacts/eng8a/GA_CPU_ROWS.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(out["B_summary"], "|", out["E_summary"], "| GA2 messages equal:", out["GA2_messages_all_equal"])


if __name__ == "__main__":
    main()
