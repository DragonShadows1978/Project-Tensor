"""ENG8A-F4 R-L4: the cleanup census at Build I. Carries ENG8A-F3's 46 rows (artifacts/eng8a_f3/CLEANUP_CENSUS.json) with
every tensor_cuda/src/ops.cpp locator moved to Build I (R-L1 added 3 lines at ops.cpp:251-263, above each of them): the
bp::Scope instantiation (REV4-F05: 1014 at G, 1017 at H, 1020 at I), the ~BackwardGemm row and the backward_gemm()
initialize() locator inside it. No other census file differs between Builds H and I (checked by byte compare).

  python3 -B -P scripts/eng8af4_census.py      -> artifacts/eng8a_f4/CLEANUP_CENSUS.json

Each moved locator's anchor text is checked at Build I, and F3's anchors in the other files are re-checked at Build I.

Prior art: ENG8A-F3's census (R-K4, artifacts/eng8a_f3/CLEANUP_CENSUS.json); the CUDA Runtime error model. No other prior
art known to me.
"""
import copy
import datetime
import filecmp
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_I = "/tmp/eng8af4_src_I"
SRC_H = "/tmp/eng8af3_src_H"
OPS = "tensor_cuda/src/ops.cpp"


def lines(src, rel, a, b):
    with open(os.path.join(src, rel)) as f:
        return "".join(f.readlines()[a - 1:b])


def anchor(rel, a, b, text):
    if text not in lines(SRC_I, rel, a, b):
        raise SystemExit(f"anchor not found at Build I {rel}:{a}-{b}: {text!r}")
    return True


def replace_once(s, old, new):
    if s.count(old) != 1:
        raise SystemExit(f"REFUSED: {old!r} occurs {s.count(old)} times in {s[:80]!r}")
    return s.replace(old, new)


def main():
    f3 = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f3/CLEANUP_CENSUS.json")))
    rows = copy.deepcopy(f3["rows"])
    same = {}
    for d, _, ns in os.walk(os.path.join(SRC_I, "tensor_cuda")):
        for n in ns:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, SRC_I)
            if rel.startswith(("tensor_cuda/src/", "tensor_cuda/include/")):
                same[rel] = filecmp.cmp(p, os.path.join(SRC_H, rel), shallow=False)
    differ = sorted(k for k, v in same.items() if not v)
    if differ != [OPS]:
        raise SystemExit(f"REFUSED: C++ sources differing H vs I are {differ}, expected only {OPS}")
    checks = [(OPS, 1020, 1020, "tc::bp::Scope scope(replay?\"bk4_apa_replay\":\"bk4_apa_initial\");"),
              (OPS, 697, 707, "~BackwardGemm()"),
              (OPS, 789, 791, "created->initialize();")] + [
        (a["file"], int(a["lines"].split("-")[0]), int(a["lines"].split("-")[1]), a["text"])
        for a in f3["anchors"] if a["file"] != OPS]
    anchors = [{"file": r, "lines": f"{a}-{b}", "text": t, "found_at_I": anchor(r, a, b, t)} for r, a, b, t in checks]
    if "tc::bp::Scope scope(replay" not in lines(SRC_H, OPS, 1017, 1017):
        raise SystemExit("REFUSED: Build H's Scope is not at ops.cpp:1017")
    moved = {}
    for r in rows:
        if "ops.cpp:1014" in r["kind"]:
            old = r["kind"]
            r["kind"] = replace_once(old, "ops.cpp:1014", "ops.cpp:1020 (1017 at Build H, 1014 at Build G)")
            r["source"] += "; R-L4 (REV4-F05): Scope locator moved to Build I"
            moved["kind: " + old] = r["kind"]
        if r["site"].startswith(OPS + ":694-704"):
            old = r["site"]
            r["site"] = OPS + ":697-707 (:694-704 at Build H, :691-701 at Build G; R-K1 and R-L1 each added 3 lines above)"
            moved[old] = r["site"]
            oldk = r["kind"]
            r["kind"] = replace_once(oldk, "ops.cpp:776-778", "ops.cpp:789-791 (786-788 at Build H; the carried 776-778 "
                                                              "named an earlier build's lines)")
            moved["kind: " + oldk] = r["kind"]
    fbr = copy.deepcopy(f3["fixed_by_round"])
    fbr["ENG8A-F1"] = [replace_once(x, "(694-704 at H)", "(694-704 at H, 697-707 at I)") if "ops.cpp:691-701" in x else x
                       for x in fbr["ENG8A-F1"]]
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    rec = {"written": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "order": "ENG8A-F4 R-L4 (REV4-F05)",
           "base": "Build I sources (/tmp/eng8af4_src_I: a732b1a14 plus this round's ops.cpp and functional.py)",
           "method": ("ENG8A-F3's census carried row by row (its method and search terms below). Build I's C++ sources "
                      "differ from Build H's only in tensor_cuda/src/ops.cpp (byte compare of every file under src/ and "
                      "include/); R-L1 added 3 lines at ops.cpp:251-263, so every ops.cpp locator after line 251 moved by "
                      "+3: the bp::Scope instantiation (REV4-F05), the ~BackwardGemm row and its backward_gemm() "
                      "initialize() locator, which still named an earlier build's 776-778 (Build H 786-788). R-L1's "
                      "forward-time mask is an NDArray owned by nan_to_num's backward closure; its release reaches "
                      "Storage::~Storage, the carried kernels.cu:601-633 row (consumes on failure); no new site class. "
                      "Every moved locator's anchor text was checked at Build I, and F3's other anchors re-checked at "
                      "Build I (anchors)."),
           "search_terms": f3["search_terms"], "search_roots": f3["search_roots"],
           "files_read": f3["files_read"] + ["tensor_cuda/src/ops.cpp (:245-265, :683-707, :783-795, :1008-1024, Build I)"],
           "anchors": anchors, "moved_sites": moved, "classes": f3["classes"], "rows": rows, "counts": counts,
           "fixed_this_round": [],
           "fixed_this_round_note": "ENG8A-F4 fixes no cleanup site; R-L4 corrects locators only",
           "fixed_by_round": fbr,
           "fixed_this_round_correction": f3["fixed_this_round_correction"],
           "review_paths_covered": f3["review_paths_covered"] + ["ops.cpp:1020 Scope locator (REV4-F05)"]}
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/CLEANUP_CENSUS.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(len(rows), counts, json.dumps(moved, indent=1))


if __name__ == "__main__":
    main()
