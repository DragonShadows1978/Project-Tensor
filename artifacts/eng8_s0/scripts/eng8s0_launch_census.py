"""ENG8 S0 item-1 sizing census: every kernel launch statement in the engine sources at 6b5c257a5 with the tensor
names whose .data_ptr() it passes, and whether it also passes pointers computed before the statement. Writes
artifacts/eng8_s0/LAUNCH_CENSUS.json.

Usage (worktree root): python3 -B -P artifacts/eng8_s0/scripts/eng8s0_launch_census.py /tmp/eng8s0_src/tensor_cuda

A static text rule (comments and string literals removed; a statement runs from `<<<` to the first `;` at bracket
depth 0). It sizes the launch-site guard the draft order proposes; it is not a proof of coverage.
Prior art: no prior art known to me beyond grep-style call-site inventories (ENG3/ENG5 censuses, this repo).
"""
import collections
import json
import os
import re
import sys


def strip(text):
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', text)


def main():
    src = sys.argv[1]
    rows, per_file = [], collections.Counter()
    for d, _, names in os.walk(os.path.join(src, "src")):
        for n in sorted(names):
            if not n.endswith((".cu", ".cpp", ".cuh")):
                continue
            p = os.path.join(d, n)
            rel = os.path.relpath(p, os.path.dirname(src))
            text = strip(open(p).read())
            for m in re.finditer(r"<<<", text):
                line = text.count("\n", 0, m.start()) + 1
                depth, i = 0, m.end()
                while i < len(text):
                    c = text[i]
                    if c in "([{":
                        depth += 1
                    elif c in ")]}":
                        depth -= 1
                    elif c == ";" and depth <= 0:
                        break
                    i += 1
                stmt = text[m.start():i]
                args = stmt.split(">>>", 1)[1] if ">>>" in stmt else stmt
                tensors = sorted(set(re.findall(r"([A-Za-z_][\w]*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*\.data_ptr\(\)", args)))
                raw = "data_ptr" not in args or bool(re.search(r"\(\s*[A-Za-z_]\w*\s*[,)]", args))
                rows.append({"site": f"{rel}:{line}", "tensors": tensors, "has_other_pointer_args": raw})
                per_file[rel] += 1
    res = {"source": src, "method": __doc__, "launch_statements": len(rows), "per_file": dict(per_file),
           "statements_passing_no_data_ptr": sum(1 for r in rows if not r["tensors"]), "rows": rows}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "LAUNCH_CENSUS.json"), "w"),
              indent=1)
    print(res["launch_statements"], json.dumps(res["per_file"]), "no data_ptr:", res["statements_passing_no_data_ptr"])


if __name__ == "__main__":
    main()
