"""ENG6 L64: summarize the read audit of the cpu_E suite run (PEP 578 open hook in scripts/eng6_suite.py) by top-level
location, with counts, into artifacts/eng6/READ_AUDIT.json. Home paths are written as $HOME/... (L21).

  python3 -B -P scripts/eng6_readaudit.py artifacts/eng6/g4/cpu_E/part_1/outcomes.json artifacts/eng6/READ_AUDIT.json

Prior art: PEP 578 audit hooks (Python 3.8+); no other prior art known to me.
"""
import json
import os
import sys


def bucket(p):
    home = os.path.expanduser("~")
    if p.startswith(home + "/"):
        p = "$HOME/" + p[len(home) + 1:]
    parts = p.split("/")
    depth = 4 if p.startswith(("$HOME/", "/mnt/")) else 3
    return "/".join(parts[:depth])


def main():
    rows = json.load(open(sys.argv[1]))["read_audit_outside_worktree"]["rows"]
    agg = {}
    for path, mode, count in rows:
        k = (bucket(path), mode)
        a = agg.setdefault(k, {"location": k[0], "mode": k[1], "paths": 0, "opens": 0})
        a["paths"] += 1
        a["opens"] += count
    out = sorted(agg.values(), key=lambda r: (-r["opens"], r["location"]))
    json.dump({"run": "cpu_E (Build E suite, CUDA hidden), this process only; child processes not seen",
               "distinct_paths": len(rows), "by_location": out}, open(sys.argv[2], "w"), indent=1)
    for r in out:
        print(r["mode"], r["opens"], r["paths"], r["location"])


if __name__ == "__main__":
    main()
