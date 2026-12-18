"""ENG8A-F1 GF1 / GF2 / GF3 / GF8 receipts: run tensor_cuda/tests/test_eng8a_stand_in.py on Build E's and Build F's
packages (CUDA_VISIBLE_DEVICES=99, the stand-in preloaded per row; F1 rows also preload the row-support interposer),
keep every row record, and tabulate. GF1's message rule: each F message (or returned detail) equals E's byte for byte.

  python3 -B -P scripts/eng8af1_cpu_rows.py    -> artifacts/eng8a_f1/cpu_rows/{E,F}/ and artifacts/eng8a_f1/GF_CPU_ROWS.json

Prior art: scripts/eng8a_cpu_rows.py (ENG8-A, this repo). No other prior art known to me beyond tabulating test records.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tensor_cuda/tests/test_eng8a_stand_in.py"


def run(arm):
    out = os.path.join(ROOT, "artifacts/eng8a_f1/cpu_rows", arm)
    os.makedirs(out)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"),
               ENG8A_ROW_RECORD_DIR=os.path.join(out, "rows"), CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng8af1_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af1_pt/cpu_rows_{arm}", "--rootdir=" + ROOT,
                        "--junitxml=" + os.path.join(out, "junit.xml"), os.path.join(ROOT, TEST)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=1700)
    with open(os.path.join(out, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    status = {}
    for line in p.stdout.splitlines():
        for word in ("PASSED", "FAILED", "SKIPPED", "ERROR"):
            if line.startswith(word + " "):
                status[line.split(" ", 1)[1].split(" - ")[0].split("::", 1)[1]] = word
    recs = {n[:-5]: json.load(open(os.path.join(out, "rows", n))) for n in sorted(os.listdir(os.path.join(out, "rows")))}
    return {"pytest_exit": p.returncode, "summary": p.stdout.strip().splitlines()[-1], "tests": status, "rows": recs}


def brief(r):
    c = r.get("call") or {}
    det = ((r.get("returned") or {}).get("checks") or {}).get("current-device", {}).get("detail")
    return {"outcome": c.get("outcome"), "exc_type": c.get("exc_type"), "message": c.get("message"),
            "returned_detail": det, "slot_after": c.get("slot_after"), "calls": (c.get("counts") or {}).get("calls"),
            "injected": (c.get("counts") or {}).get("injected"),
            "after_upload_add": (r.get("after_upload_add") or {}).get("outcome"),
            "after_slot": (r.get("after_upload_add") or {}).get("slot_after"),
            "current_device_after": r.get("current_device_after"), "capture": r.get("capture"),
            "misaligned": (sum(1 for p in r["pointers"] if p["mod256"]) if "pointers" in r else None)}


def main():
    res = {"E": run("E"), "F": run("F")}
    table = {}
    for row in sorted(res["F"]["rows"]):
        if not row.startswith(("gf", "f02_")):
            continue
        f, e = res["F"]["rows"][row], res["E"]["rows"].get(row, {})
        t = {"F": brief(f), "E": brief(e)}
        if row.startswith("gf1_"):
            t["message_equal_E"] = (t["F"]["message"], t["F"]["returned_detail"]) == (t["E"]["message"], t["E"]["returned_detail"])
        table[row] = t
    new = {k: v for k, v in res["F"]["tests"].items() if k.startswith(("test_gf", "test_f02", "test_tc_max"))}
    out = {"E_summary": res["E"]["summary"], "F_summary": res["F"]["summary"], "F_new_tests": new,
           "E_new_tests": {k: res["E"]["tests"].get(k) for k in new}, "E_tests": res["E"]["tests"],
           "F_tests": res["F"]["tests"], "rows": table,
           "GF1_messages_equal_E": {k: v["message_equal_E"] for k, v in table.items() if k.startswith("gf1_")}}
    with open(os.path.join(ROOT, "artifacts/eng8a_f1/GF_CPU_ROWS.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(out["E_summary"], "|", out["F_summary"], "| GF1 messages equal:", out["GF1_messages_equal_E"])


if __name__ == "__main__":
    main()
