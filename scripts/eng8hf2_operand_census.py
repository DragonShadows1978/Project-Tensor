"""ENG8H-F2 operand census (order: Mechanism & scope, L118): callers of the changed entries in the package, the engine
sources, the tests and the three consumer roots (grep only), and every test file that calls a changed entry.

Usage (worktree root): python3 -B -P scripts/eng8hf2_operand_census.py <out.json>

Changed entries: _apa_int4_profile_stages (R-HG1), apa_selective_bwd (R-HG2/R-HG3), cross_entropy (R-HG2/R-HG3),
accumulate_grad and backward (R-HG4/R-HG5; Tensor::from_op's parent list feeds backward's snapshot).

Prior art: grep-style call-site inventories (ENG3/ENG5/ENG8-H/ENG8H-F1 censuses, this repo); no other prior art known
to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSUMERS = ["/mnt/ForgeRealm/GraftRepository/core", "/mnt/ForgeRealm/GRAPA-Native-LLM",
             "/mnt/ForgeRealm/Project-Voice/engine"]
PATTERNS = {
    "_apa_int4_profile_stages": r"_apa_int4_profile_stages\|apa_selective_attention_int4_profile",
    "apa_selective_bwd": r"apa_selective_bwd\b\|apa_selective_bwd(",
    "cross_entropy": r"cross_entropy",
    "accumulate_grad": r"accumulate_grad",
    "backward": r"\.backward(",
}


def grep(pattern, roots, includes):
    out = []
    for r in roots:
        if not os.path.isdir(r):
            out.append({"root": r, "missing": True})
            continue
        cmd = ["timeout", "120", "/usr/bin/grep", "-rn", "--exclude-dir=.git", "--exclude-dir=WorkTree",
               "--exclude-dir=Fork", "--exclude-dir=build", "--exclude-dir=__pycache__", "--exclude-dir=node_modules",
               "--exclude-dir=.venv", "--exclude-dir=venv"]
        cmd += [f"--include={i}" for i in includes] + [pattern, r]
        p = subprocess.run(cmd, capture_output=True, text=True)
        hits = [ln for ln in p.stdout.splitlines() if ln]
        out.append({"root": r, "exit": p.returncode, "hits": len(hits), "lines": [h[:220] for h in hits[:400]],
                    "files": sorted({h.split(":", 1)[0] for h in hits})})
    return out


def main():
    res = {"method": __doc__, "entries": {}}
    pkg = [os.path.join(ROOT, d) for d in ("tensor_cuda/tensor_cuda", "tensor_cuda/src")]
    tests = [os.path.join(ROOT, d) for d in ("tensor_cuda/tests", "tests")]
    for name, pat in PATTERNS.items():
        res["entries"][name] = {
            "package_and_sources": grep(pat, pkg, ["*.py", "*.cpp", "*.cu", "*.cuh", "*.h"]),
            "tests": grep(pat, tests, ["*.py"]),
            "consumers": grep(pat, CONSUMERS, ["*.py"]),
        }
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for name, e in res["entries"].items():
        print(name, {k: sum(x.get("hits", 0) for x in v) for k, v in e.items()},
              {k: sum(len(x.get("files", [])) for x in v) for k, v in e.items()})


if __name__ == "__main__":
    main()
