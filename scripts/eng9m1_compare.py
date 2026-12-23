"""ENG9-M1 compare: scripts/eng9c_f1_compare.py plus one normaliser rule for git's not-a-repository texts (artifacts/eng9m1/COPIED_SCRIPTS.json)."""
# Prior art: a keyed diff of two outcome maps (ENG3/ENG5/ENG8-H compares, this repo); no other prior art known to me.
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng8h_compare import norm  # noqa: E402


NORMAL = [(re.compile(p), r) for p, r in (
    (r"(?:/tmp/eng9c_|/tmp/eng9af1_|/mnt/ForgeRealm/tmp/eng9cf1_|/mnt/ForgeRealm/tmp/eng9bf1_|/mnt/ForgeRealm/tmp/eng9m1_)tree_[A-Z]+\b", "<TREE>"),
    (r"(?:/tmp/eng9c_|/tmp/eng9af1_|/mnt/ForgeRealm/tmp/eng9cf1_|/mnt/ForgeRealm/tmp/eng9bf1_|/mnt/ForgeRealm/tmp/eng9m1_)pt/\w+", "<BASETEMP>"),
    (r"(?:/tmp/eng9c_|/tmp/eng9af1_|/mnt/ForgeRealm/tmp/eng9cf1_|/mnt/ForgeRealm/tmp/eng9bf1_|/mnt/ForgeRealm/tmp/eng9m1_)tmp/\w+", "<TMP>"),
    (r"/tmp/tmp\w+", "<TMPFILE>"), (r"\b0x[0-9a-fA-F]+\b", "<ADDR>"), (r"\bpid[= ]\d+", "<PID>"),
    (r"\b\d+\.\d+ ?s(?:econds)?\b", "<SECONDS>"),
    (r"(?: returncode=128, stdout='', stderr=')?fatal: not a git repository \(or any of the parent directories\): \.git"
     r"|(?:fatal: not a git repository \(or any pa|[ \w=]*\.\.\.)rent up to mount point [^)\n]*\)(?:\\n|\nE +)"
     r"Stopping at filesystem boundary \(GIT_DISCOVERY_ACROSS_FILESYSTEM not set\)\.", "<NOT_A_GIT_REPOSITORY>"))]


def same_tail(a, b):
    if not a or not b:
        return a == b
    n = min(len(a), len(b), 400)
    return a[-n:] == b[-n:]


def messages(series):
    out, i = {}, 1
    while os.path.exists(p := os.path.join(ROOT, series, f"part_{i}", "outcomes.json")):
        for k, v in json.load(open(p))["failures"].items():
            for pat, rep in NORMAL:
                v = pat.sub(rep, v)
            out[norm(k)] = v
        i += 1
    return out


def main():
    de, df, out = sys.argv[1], sys.argv[2], sys.argv[3]
    gate = "--gate" in sys.argv
    lane = sys.argv[sys.argv.index("--lane") + 1] if "--lane" in sys.argv else None
    oe = json.load(open(os.path.join(ROOT, de, "outcomes.json")))
    of = json.load(open(os.path.join(ROOT, df, "outcomes.json")))
    reg = set()
    want = {}
    ipath = os.path.join(ROOT, "artifacts/eng9c_f1/EXPECTED_CHANGES.json")
    if gate:
        intended = json.load(open(ipath))
        for c in intended["changes"]:
            if lane is None or lane in c.get("lanes", [lane]):
                reg |= set(c["ids"])
                want.update(c.get("expected", {}).get(lane or "", {}))
    e = {norm(k): v for k, v in oe["outcomes"].items()}
    f = {norm(k): v for k, v in of["outcomes"].items()}
    diffs = [{"id": t, "E": e.get(t), "F": f.get(t), "registered": t in reg} for t in sorted(set(e) | set(f))
             if e.get(t) != f.get(t)]
    coll = {"E": sorted(norm(k) for k in oe["collection_errors"]), "F": sorted(norm(k) for k in of["collection_errors"])}
    unexpected = [d for d in diffs if not d["registered"]]
    me, mf = messages(de), messages(df)
    bad = {t for t in set(e) & set(f) if e[t] == f[t] and e[t] in ("failed", "error")}
    msg = [{"id": t, "E": me.get(t), "F": mf.get(t)} for t in sorted(bad) if not same_tail(me.get(t), mf.get(t))]
    wrong = [{"id": t, "want": w, "F": f.get(t)} for t, w in sorted(want.items()) if f.get(t) != w]
    ok = oe.get("complete", True) and of.get("complete", True) and not unexpected and not msg and coll["E"] == coll["F"] and not wrong
    rec = {"E": de, "F": df, "lane": lane, "E_counts": oe["counts"], "F_counts": of["counts"], "ids_E": len(e),
           "ids_F": len(f), "complete": {"E": oe.get("complete"), "F": of.get("complete")}, "collection_errors": coll,
           "differences": diffs, "n_differences": len(diffs), "unexpected_differences": unexpected,
           "failures_compared_by_message": len(bad), "failures_with_a_message": {"E": len(me), "F": len(mf)},
           "message_differences": msg, "registered_outcome_mismatches": wrong, "registered_outcomes_checked": len(want),
           "tree_writes_by_tests": {"E": oe.get("tree_writes_by_tests"), "F": of.get("tree_writes_by_tests")},
           "mode": "gate" if gate else "observation", "verdict": ("PASS" if ok else "FAIL") if gate else "observed"}
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("compare", de, "vs", df, rec["verdict"], "ids", len(e), len(f), "differences", len(diffs), "unexpected",
          len(unexpected), "messages", len(bad), "differing", len(msg), "collection errors equal", coll["E"] == coll["F"])
    for d in diffs[:60]:
        print("  ", d["id"], d["E"], "->", d["F"])
    return 0 if (ok or not gate) else 1


if __name__ == "__main__":
    sys.exit(main())
