"""ENG8H-F4 operand census (copy of scripts/eng8hf3_operand_census.py, patterns changed; order: Mechanism & scope, L118): callers of the changed entries in the package, the engine
sources, the tests and the three consumer roots (grep only), and every test file that calls a changed entry.

Usage (worktree root): python3 -B -P scripts/eng8hf4_operand_census.py <out.json>

Changed entries: cross_entropy (R-HI1: CrossEntropyLoss and functional callers included by name); DeferredStorageCheck
(R-HI1's include_empty argument; its users are cross_entropy, apa_selective_bwd and Variable::accumulate_grad, which
keep the default).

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
    "cross_entropy": r"cross_entropy\|CrossEntropyLoss",
    "DeferredStorageCheck": r"DeferredStorageCheck",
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
