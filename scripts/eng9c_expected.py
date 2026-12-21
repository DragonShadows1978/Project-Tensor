"""ENG9-C EXPECTED_CHANGES.json: the new test IDs (collected, not run) with their expected outcome per lane."""
# Prior art: none known to me (a registration table written before the gated runs).
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["tensor_cuda/tests/test_eng9c_saved_revision.py", "tensor_cuda/tests/test_eng9c_verdict_import.py"]


def main():
    pkg = sys.argv[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONPATH=pkg, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9c_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        *FILES], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    ids = [l.strip() for l in p.stdout.splitlines() if "::" in l]
    exp = {}
    for lane in ("cpu99", "cpuempty", "gpu"):
        e = {}
        for i in ids:
            gpu_row = "::test_gpu_" in i
            stand_in_row = "test_eng9c_saved_revision.py" in i and not gpu_row
            if lane == "gpu":
                e[i] = "skipped" if stand_in_row else "passed"
            else:
                e[i] = "skipped" if gpu_row else "passed"
        exp[lane] = e
    out = os.path.join(ROOT, "artifacts/eng9c/EXPECTED_CHANGES.json")
    rec = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "rule": "GC5: per test ID, Build B's series (artifacts/eng9c/suite/cpu99_B, cpuempty_B) against Build C's; "
                   "GC6 gpu lane: ENG9A-F1's gpu_F series (module 6220d493..., Build B) against gpu_C. Every "
                   "difference must be an ID listed here for that lane, and each listed ID's C outcome must equal its "
                   "expected outcome for the lane. Written before the first Build C suite or gate run; no existing "
                   "ID is registered (L38 census: no inherited test pins completion where C refuses).",
           "collect_exit": p.returncode,
           "changes": [{"name": "new IDs (ENG9-C tests)", "ids": ids, "lanes": ["cpu99", "cpuempty", "gpu"],
                        "expected": exp, "why": "GC1/GC2 rows and GPU value rows (test_eng9c_saved_revision.py), "
                                                "the L191 import test (test_eng9c_verdict_import.py)"}]}
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print("registered", len(ids), "new IDs; collect exit", p.returncode)


if __name__ == "__main__":
    main()
