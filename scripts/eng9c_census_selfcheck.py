"""ENG9-C GC3 self-check: the census run on mutant sources mC3 and mC4 (a slot dropped) must report misses."""
# Prior art: mutation testing of the checker itself (DeMillo, Lipton and Sayward, 1978). No other prior art known to me.
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9c_census as census  # noqa: E402
import eng9c_mutants as mut  # noqa: E402


def main():
    res = {}
    for mid in ("mC3", "mC4", "mC7"):
        d = f"/tmp/eng9c_tmp/census_selfcheck/{mid}"
        if not os.path.exists(d):
            shutil.copytree(mut.C_SRC, d, ignore=shutil.ignore_patterns("*.so", "__pycache__", "*.py"))
        for f, edits in mut.MUTANTS[mid]["edits"].items():
            text = open(os.path.join(mut.C_SRC, f)).read()
            open(os.path.join(d, f), "w").write(mut.mutate(text, edits))
        rec = census.run(d, mid)
        res[mid] = {"misses_total": rec["misses_total"], "closures_with_misses": rec["closures_with_misses"],
                    "expect_misses": mid != "mC7"}
    res["verdict"] = "PASS" if res["mC3"]["misses_total"] > 0 and res["mC4"]["misses_total"] > 0 else "FAIL"
    res["note"] = ("mC3/mC4 drop a declared slot: the census must report it. mC7 changes only the recording rule in "
                   "autograd.cpp, which the census does not read (it is killed by row rs7-a_frozen-input_1)")
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9c/GC3_SELFCHECK.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
