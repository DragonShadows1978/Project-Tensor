"""ENG9C-F1 EXPECTED_CHANGES.json: the new and R-C2-changed test IDs (collected, not run) with their expected outcome per lane."""
# Prior art: none known to me (a registration table written before the gated runs).
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["tensor_cuda/tests/test_eng9c_saved_revision.py"]
C_SERIES = "artifacts/eng9c/suite/cpu99_C/outcomes.json"


def main():
    pkg = sys.argv[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONPATH=pkg, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/mnt/ForgeRealm/tmp/eng9cf1_tmp")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        *FILES], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    known = set(json.load(open(os.path.join(ROOT, C_SERIES)))["outcomes"])
    known = {k[k.index("tensor_cuda/tests/"):] if "tensor_cuda/tests/" in k else k for k in known}
    collected = [l.strip() for l in p.stdout.splitlines() if "::" in l]
    ids = [i for i in collected if i not in known]
    gone = sorted(k for k in known if k.startswith(FILES[0] + "::") and k not in collected)
    changed = [i for i in collected if i in known and "[refuse-apa_selective_train_variant-" in i]
    exp = {}
    for lane in ("cpu99", "cpuempty", "gpu"):
        e = {}
        for i in ids + changed:
            gpu_row = "::test_gpu_" in i
            stand_in_row = "test_eng9c_saved_revision.py" in i and not gpu_row
            if lane == "gpu":
                e[i] = "skipped" if stand_in_row else "passed"
            else:
                e[i] = "skipped" if gpu_row else "passed"
        exp[lane] = e
    out = os.path.join(ROOT, "artifacts/eng9c_f1/EXPECTED_CHANGES.json")
    rec = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "rule": "GCF5: per test ID, Build C's series (artifacts/eng9c_f1/suite/cpu99_C, cpuempty_C, run this round) "
                   "against Build D's, outcome and normalised failure message; gpu_D lines: ENG9-C's gpu_C series "
                   "(module a060bd4a..., Build C) against gpu_D. Every difference must be an ID listed here for that "
                   "lane, and each listed ID's D outcome must equal its expected outcome for the lane. Written before "
                   "the first Build D run (IDs collected with Build C's package, not run). Normaliser and message rule: "
                   "scripts/eng9c_f1_compare.py.",
           "ids_of_the_file_in_C_series_not_collected_now": gone,
           "collect_exit": p.returncode,
           "changes": [{"name": "new IDs (ENG9C-F1 rows)", "ids": ids, "lanes": ["cpu99", "cpuempty", "gpu"],
                        "expected": {lane: {i: e[i] for i in ids} for lane, e in exp.items()},
                        "why": "GCF1 and GCF2 rows (R-C1, R-C2 controls, R-C3)"},
                       {"name": "R-C2-changed IDs", "ids": changed, "lanes": ["cpu99", "cpuempty", "gpu"],
                        "expected": {lane: {i: e[i] for i in changed} for lane, e in exp.items()},
                        "why": "the apa_selective_train/variant builder moves from variant b to f; the assertions and "
                               "the expected outcomes are unchanged"}]}
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print("registered", len(ids), "new IDs,", len(changed), "R-C2-changed; gone", gone, "collect exit", p.returncode)


if __name__ == "__main__":
    main()
