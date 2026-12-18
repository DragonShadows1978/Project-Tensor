"""ENG8A-F5 GM0/GM1 receipts, adapted from scripts/eng8af4_cpu_rows.py: run this round's stand-in rows
(tensor_cuda/tests/test_eng8a_stand_in.py -k gm1) on the named arms' packages (CUDA_VISIBLE_DEVICES=99, the stand-in
preloaded per child row), keep every child record, and tabulate per test ID from the junit report.

  python3 -B -P scripts/eng8af5_cpu_rows.py <series> <arm> [<arm> ...]
      -> artifacts/eng8a_f5/cpu_rows/<series>/<arm>/ and artifacts/eng8a_f5/<SERIES>_CPU_ROWS.json
Arms: I, J (tensor_cuda/build-eng8a/<arm>/pkg), I_hooked, J_hooked (/tmp/eng8af5_repro/<arm>/pkg).

Prior art: scripts/eng8af4_cpu_rows.py (ENG8A-F4, this repo). No other prior art known to me beyond tabulating test records.
"""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "tensor_cuda/tests/test_eng8a_stand_in.py"
PKG = {"I": os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg"), "J": os.path.join(ROOT, "tensor_cuda/build-eng8a/J/pkg"),
       "I_hooked": "/tmp/eng8af5_repro/I_hooked/pkg", "J_hooked": "/tmp/eng8af5_repro/J_hooked/pkg"}


def junit(path):
    out = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        kids = {c.tag: c for c in tc}
        if "failure" in kids or "error" in kids:
            k = kids.get("failure", kids.get("error"))
            out[tc.get("name")] = {"outcome": "failed" if "failure" in kids else "error",
                                   "message": (k.get("message") or "")[:600]}
        elif "skipped" in kids:
            out[tc.get("name")] = {"outcome": "skipped", "message": (kids["skipped"].get("message") or "")[:200]}
        else:
            out[tc.get("name")] = {"outcome": "passed"}
    return out


def run(series, arm):
    out = os.path.join(ROOT, "artifacts/eng8a_f5/cpu_rows", series, arm)
    os.makedirs(out)
    env = dict(os.environ, PYTHONPATH=PKG[arm], ENG8A_ROW_RECORD_DIR=os.path.join(out, "rows"), CUDA_VISIBLE_DEVICES="99",
               TMPDIR="/tmp/eng8af5_tmp")
    env.pop("ENG8AF5_HOOK", None)
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af5_pt/cpu_rows_{series}_{arm}", "--rootdir=" + ROOT, "-k", "gm1",
                        "--junitxml=" + os.path.join(out, "junit.xml"), os.path.join(ROOT, TEST)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=500)
    with open(os.path.join(out, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    rd = os.path.join(out, "rows")
    recs = {n[:-5]: json.load(open(os.path.join(rd, n))) for n in sorted(os.listdir(rd))} if os.path.isdir(rd) else {}
    return {"pkg": PKG[arm], "pytest_exit": p.returncode, "summary": p.stdout.strip().splitlines()[-1],
            "tests": junit(os.path.join(out, "junit.xml")), "rows": recs}


def brief(r):
    f, b = r.get("forward") or {}, r.get("backward")
    return {"child_exit": r.get("child_exit"), "y_requires_grad": f.get("y_requires_grad"), "mode_after": f.get("mode_after"),
            "forward_launches": f.get("launches"), "forward_allocs": f.get("allocs"),
            "mask_taken": None if not f else (f.get("launches"), f.get("allocs")) == (2, 2),
            "backward": None if b is None else {k: b.get(k) for k in ("outcome", "exc_type", "message", "child_exit",
                                                                       "slot_after", "launches")},
            "grad_shape": r.get("grad_shape"), "hook_lines": r.get("hook_lines"), "markers": r.get("markers")}


def main():
    series, arms = sys.argv[1], sys.argv[2:]
    res = {a: run(series, a) for a in arms}
    out = {"series": series, "arms": {a: {"pkg": res[a]["pkg"], "pytest_exit": res[a]["pytest_exit"],
                                          "summary": res[a]["summary"], "tests": res[a]["tests"]} for a in arms}}
    keys = sorted({k for a in arms for k in res[a]["rows"]})
    out["rows"] = {k: {a: brief(res[a]["rows"][k]) for a in arms if k in res[a]["rows"]} for k in keys}
    out["raw"] = {a: res[a]["rows"] for a in arms}
    with open(os.path.join(ROOT, f"artifacts/eng8a_f5/{series.upper()}_CPU_ROWS.json"), "w") as f:
        json.dump(out, f, indent=1)
    for a in arms:
        print(a, res[a]["summary"], {t: v["outcome"] for t, v in res[a]["tests"].items()})


if __name__ == "__main__":
    main()
