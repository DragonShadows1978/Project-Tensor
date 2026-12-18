"""NARROW-S0 lineage: carry ENG6-F2's 375 narrowing rows (F1-A1 tree) to this base through a chain of difflib line maps
over the merged rounds, and name the round that introduced every base site.

  python3 -B -P artifacts/narrow_s0/narrows0_lineage.py <repo> <base scan json> <F2 census json> <F3 census json> <out>

Reads files with `git show <commit>:<path>` (read-only git). Prior art: difflib's SequenceMatcher (Ratcliff/Obershelp
pattern matching, 1988) for line maps, as ENG6-F3's eng6_narrow_census_f3.py did; no prior art known to me for the chain.
"""
import difflib
import json
import subprocess
import sys

CHAIN = [("211c8d8fd", "ENG6-F1-A1 (F2's scanned tree)"), ("16dc96c2b", "ENG6-F2"), ("1f0e52713", "ENG6-F3"),
         ("d92d6108b", "ENG6 merge to main (post-F3 commits)"), ("ed346be0a", "TV1 merge"),
         ("2ae7d04ff", "ENG7 merge"), ("6010c96ec", "DS1 merge"), ("6b5c257a5", "DS1DEF merge (this base)")]


def show(repo, commit, path):
    r = subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"], capture_output=True, text=True)
    return r.stdout.split("\n") if r.returncode == 0 else None


def lmap(a, b):
    if a is None or b is None:
        return {}
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = {}
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            out[i + k + 1] = j + k + 1
    return out


def main():
    repo, scanp, f2p, f3p, outp = sys.argv[1:6]
    scan = json.load(open(scanp))["sites"]
    f2 = json.load(open(f2p))["rows"]
    f3 = json.load(open(f3p))["rows"]
    f3_by_f2 = {}
    for r in f3:
        if r.get("pattern") == "narrowing" and r.get("f2_site"):
            f3_by_f2.setdefault((r["f2_site"], r["col"], r["kind"]), r)
    files = sorted({r["file"] for r in scan} | {r["site"].rsplit(":", 1)[0] for r in f2})
    snaps, fwd = {}, {}
    for f in files:
        snaps[f] = [show(repo, c, f) for c, _ in CHAIN]
        fwd[f] = [lmap(snaps[f][i], snaps[f][i + 1]) for i in range(len(CHAIN) - 1)]
    base_rows = {}
    for r in scan:
        base_rows.setdefault((r["file"], r["line"], r["kind"]), []).append(r)
    out_f2, matched_ids = [], set()
    text_mismatch = 0
    for row in f2:
        f, ln = row["site"].rsplit(":", 1)
        ln = int(ln)
        s0 = snaps[f][0]
        ok_text = s0 is not None and ln <= len(s0) and s0[ln - 1].strip()[:220] == row["text"]
        text_mismatch += not ok_text
        cur, lost = ln, None
        for i in range(len(CHAIN) - 1):
            cur = fwd[f][i].get(cur)
            if cur is None:
                lost = i + 1
                break
        rec = {"f2_site": row["site"], "col": row["col"], "kind": row["kind"], "f2_text": row["text"],
               "f2_class": row["class"], "f2_reason": row["check_or_reason"], "s0_text_matches": ok_text}
        f3r = f3_by_f2.get((row["site"], row["col"], row["kind"]))
        if f3r:
            rec["f3_class"], rec["f3_reason"], rec["f3_site"] = f3r["class"], f3r["check_or_reason"], f3r["site"]
        if lost is not None:
            rec["status"] = "gone"
            rec["gone_in"] = CHAIN[lost][1]
            rec["gone_commit"] = CHAIN[lost][0]
        else:
            cands = [c for c in base_rows.get((f, cur, row["kind"]), []) if c["col"] == row["col"]]
            if not cands:
                cands = [c for c in base_rows.get((f, cur, row["kind"]), []) if c["id"] not in matched_ids]
            if cands:
                rec["status"] = "present"
                rec["base_id"] = cands[0]["id"]
                matched_ids.add(cands[0]["id"])
            else:
                rec["status"] = "gone"
                rec["gone_in"] = "line unchanged at this base, site no longer reported by the scan"
                rec["base_line"] = cur
        out_f2.append(rec)
    base_out = []
    for r in scan:
        f = r["file"]
        cur, intro = r["line"], 0
        for i in range(len(CHAIN) - 2, -1, -1):
            back = {v: k for k, v in fwd[f][i].items()}
            prev = back.get(cur)
            if prev is None:
                intro = i + 1
                break
            cur = prev
        rec = {"id": r["id"], "in_f2": r["id"] in matched_ids,
               "line_introduced_in": CHAIN[intro][1], "line_introduced_commit": CHAIN[intro][0],
               "f1a1_line": cur if intro == 0 else None}
        base_out.append(rec)
    counts = {"f2_rows": len(f2), "f2_present": sum(r["status"] == "present" for r in out_f2),
              "f2_gone": sum(r["status"] == "gone" for r in out_f2), "f2_text_mismatch_at_S0": text_mismatch,
              "base_sites": len(scan), "base_new": sum(not r["in_f2"] for r in base_out)}
    json.dump({"chain": CHAIN, "counts": counts, "f2_rows": out_f2, "base_sites": base_out}, open(outp, "w"), indent=1)
    print(counts)


if __name__ == "__main__":
    main()
