"""ENG9-M1 M2/M6: make the scripts/eng9m1_* copies from substitution tables and list every changed line -> COPIED_SCRIPTS.json."""
# Prior art: difflib line diffs; ENG8-M1's copy_tools.py (this repo). No other prior art known to me.
import datetime
import difflib
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
CENSUS = re.compile(r'eng9cf1|eng9bf1|eng9c_f1|eng9b_f1|"[BCDEF]"|SE|SF')
LEFT = re.compile(r"eng9cf1_|eng9bf1_")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def hits(text, pat, name):
    return [f"{name}:{i}: {l.strip()[:200]}" for i, l in enumerate(text.splitlines(), 1) if pat.search(l)]


def main():
    sys.path.insert(0, HERE)
    import copy_tables
    only = sys.argv[1:]
    out_path = os.path.join(ROOT, "artifacts/eng9m1/COPIED_SCRIPTS.json")
    rec = json.load(open(out_path)) if os.path.exists(out_path) else {
        "rule": "each copy is its source with the listed substitutions; 'literal' changes a literal (path, arm, label, "
                "count, text), 'adaptation' changes or adds code and says what for", "census_pattern": CENSUS.pattern, "files": {}}
    for dst, (src, subs) in copy_tables.TABLES.items():
        if only and dst not in only:
            continue
        old = open(os.path.join(ROOT, src)).read()
        new, used = old, []
        for s in subs:
            a, b, kind, why = (list(s) + ["literal", ""])[:4] if len(s) == 2 else (list(s) + [""])[:4]
            n = new.count(a)
            if n == 0:
                raise SystemExit(f"{dst}: anchor absent: {a!r}")
            new = new.replace(a, b)
            used.append({"kind": kind, "count": n, "old": a, "new": b, **({"for": why} if why else {})})
        compile(new, dst, "exec")
        path = os.path.join(ROOT, dst)
        with open(path, "w") as f:
            f.write(new)
        la, lb = old.splitlines(), new.splitlines()
        ch = [{"src": f"{src}:{i1 + 1}-{i2}", "dst": f"{dst}:{j1 + 1}-{j2}", "old": la[i1:i2], "new": lb[j1:j2]}
              for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, la, lb, autojunk=False).get_opcodes() if t != "equal"]
        rec["files"][dst] = {"source": src, "sha256_source": sha(old.encode()), "sha256_copy": sha(new.encode()),
                             "census_source_count": len(hits(old, CENSUS, src)), "census_source": hits(old, CENSUS, src),
                             "census_left_in_copy": hits(new, CENSUS, dst), "scratch_prefix_left_in_copy": hits(new, LEFT, dst),
                             "substitutions": used, "adaptations": [u for u in used if u["kind"] == "adaptation"],
                             "changed_lines": ch}
        print(dst, "changed blocks", len(ch), "adaptations", sum(u["kind"] == "adaptation" for u in used), "left", rec["files"][dst]["scratch_prefix_left_in_copy"])
    rec["written_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
