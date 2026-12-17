"""ENG8A-F3 R-K4: the cleanup census at Build H. Carries ENG8A-F2's 45 rows (artifacts/eng8a_f2/CLEANUP_CENSUS.json) with
line numbers moved to Build H where this round's edits shifted them, adds the attached-VJP deleter's indirect Storage
release (REV3-F04), records this round's R-K5 change to the bp rows, and corrects fixed_this_round (REV3-F06) so it lists
only this round's sites; earlier rounds' fixes move to fixed_by_round.

  python3 -B -P scripts/eng8af3_census.py      -> artifacts/eng8a_f3/CLEANUP_CENSUS.json

Each carried row's text is checked at Build H (the anchor text named below must occur in the file at the stated lines).

Prior art: ENG8A-F2's census (R-G3, artifacts/eng8a_f2/CLEANUP_CENSUS.json); the CUDA Runtime error model. No other
prior art known to me.
"""
import copy
import datetime
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/tmp/eng8af3_src_H"


def lines(rel, a, b):
    with open(os.path.join(SRC, rel)) as f:
        return "".join(f.readlines()[a - 1:b])


def anchor(rel, a, b, text):
    got = lines(rel, a, b)
    if text not in got:
        raise SystemExit(f"anchor not found at Build H {rel}:{a}-{b}: {text!r}")
    return True


def main():
    f2 = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f2/CLEANUP_CENSUS.json")))
    rows = copy.deepcopy(f2["rows"])
    moved = {}
    bp = "tensor_cuda/include/tc/bp_op_timing.h"
    checks = [
        (bp, 92, 117, "inline void drop(size_t index) noexcept"),
        (bp, 34, 48, "inline void check(cudaError_t e)"),
        (bp, 68, 91, "inline void end(size_t index)"),
        (bp, 49, 60, "inline void wall_begin()"),
        ("tensor_cuda/src/ops.cpp", 694, 704, "~BackwardGemm()"),
        ("tensor_cuda/src/bindings.cpp", 2743, 2749, "auto callback = std::shared_ptr<py::object>("),
        ("tensor_cuda/src/autograd.cpp", 150, 167, "auto callback = state->take_callback();"),
        ("tensor_cuda/src/autograd.cpp", 194, 196, "v->attached_vjp->take_callback();"),
        ("tensor_cuda/src/kernels.cu", 601, 633, "note_storage_free_failure(e);"),
        ("tensor_cuda/src/kernels.cu", 586, 592, "(void)cudaGetLastError();"),
    ]
    anchors = [{"file": r, "lines": f"{a}-{b}", "text": t, "found_at_H": anchor(r, a, b, t)} for r, a, b, t in checks]
    for r in rows:
        s = r["site"]
        if s.startswith(bp + ":89-114"):
            r["site"] = bp + ":92-117 (quiet, drop, Scope::~Scope; :89-114 at Build G)"
            r["action"] = ("FIXED (R-G4), then CHANGED (R-K5): drop() pops every stack row above and including the "
                           "dropped scope's, destroys each popped row's still-live (non-null) event handles with quiet() "
                           "(consuming each failure) and erases the popped rows; tokens returned by begin() are row ids "
                           "from a per-session counter, never reused, so no surviving token names a different row")
            r["source"] += "; R-K5 (REV3-F05)"
            moved[s] = r["site"]
        elif s.startswith(bp + ":31-46, 66-88"):
            r["site"] = bp + ":34-48, 68-91 (check, sample, begin, end; :31-46, 66-88 at Build G)"
            r["action"] += ("; R-K5: begin() returns the row's id; end() matches the top row's id and nulls each event "
                            "handle right after its successful destroy, so drop() never destroys it again")
            moved[s] = r["site"]
        elif s.startswith(bp + ":47-58"):
            r["site"] = bp + ":49-60 (wall_begin, wall_end; :47-58 at Build G)"
            moved[s] = r["site"]
        elif s == "tensor_cuda/src/ops.cpp:691-701":
            r["site"] = "tensor_cuda/src/ops.cpp:694-704 (:691-701 at Build G; R-K1 added 3 lines above)"
            moved[s] = r["site"]
    rows.append({
        "site": "tensor_cuda/src/bindings.cpp:2743-2749 (attach_vjp's callback owner: shared_ptr<py::object> with a custom "
                "deleter that takes the GIL and deletes the Python callable); released at tensor_cuda/src/autograd.cpp:"
                "150-167 (the VJP invocation moves the only owner out with take_callback(); a stale saved revision "
                "throws at :158-165 after the move and before the call, so the unwind releases it) and at :194-196 "
                "(clear_attached_vjp_gc_ref)",
        "kind": "indirect Storage release: the deleter drops the callable; a callable holding the last reference to a CUDA "
                "tensor releases its Variable, NDArray and Storage (include/tc/autograd.h:34-58)",
        "cuda_calls": ["none in the deleter itself", "via Storage::~Storage (kernels.cu:601-633): cudaFreeAsync / cudaFree"],
        "classification": "consumes on failure",
        "why": "the deleter calls no CUDA API; the last Storage release reaches ~Storage, whose failed free calls "
               "note_storage_free_failure (kernels.cu:586-592), which ends with cudaGetLastError(); an external (DLPack) "
               "Storage takes the drain path, carried row kernels.cu:375-407",
        "action": "unchanged (receipt only, R-K4)",
        "source": "REV3-F04 (ENG8A-F3); the F2 census's custom-deleter search term stopped at the inner closing "
                  "parenthesis of std::move(vjp) before the deleter's comma"})
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    rec = {"written": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "order": "ENG8A-F3 R-K4 (REV3-F04, REV3-F06)",
           "base": "Build H sources (/tmp/eng8af3_src_H: 033ab9636 plus this round's three product files)",
           "method": ("ENG8A-F2's census carried row by row (its method and search terms below), with Build H line "
                      "numbers where this round's edits moved them (moved_sites), plus the attached-VJP deleter row. "
                      "Added search term 'shared_ptr<|unique_ptr<' over tensor_cuda/src and tensor_cuda/include at "
                      "Build H: 13 hits, each read; two construct with a custom deleter: bindings.cpp:2743 (this round's "
                      "new row) and packed_launcher.cuh:97 (apa_session_release, carried row 14); the rest are "
                      "declarations, comments, default deleters or pybind holders. Every changed row's anchor text was "
                      "checked at Build H (anchors)."),
           "search_terms": f2["search_terms"] + ["shared_ptr<|unique_ptr<  (every hit read; custom deleters with nested "
                                                 "parentheses in the first argument)"],
           "search_roots": f2["search_roots"], "files_read": f2["files_read"] + [
               "tensor_cuda/src/bindings.cpp (:2735-2770)", "tensor_cuda/src/autograd.cpp (:70-84, :126-200)",
               "tensor_cuda/include/tc/autograd.h (:30-60)", "tensor_cuda/src/kernels.cu (:580-640)",
               "tensor_cuda/include/tc/bp_op_timing.h (whole file, Build H)"],
           "anchors": anchors, "moved_sites": moved, "classes": f2["classes"], "rows": rows, "counts": counts,
           "fixed_this_round": [bp + ":92-117 (drop: destroys every popped row's live handles; rows dropped by id, "
                                     "tokens never reused) and :68-91 (begin returns the row id; end matches the id and "
                                     "nulls each handle after its successful destroy) (R-K5, REV3-F05)"],
           "fixed_by_round": {
               "ENG8A-F1": ["tensor_cuda/src/kernels.cu:6681-6684", "tensor_cuda/src/ops.cpp:691-701 (694-704 at H)",
                            "tensor_cuda/src/bwd_selftest.cpp:64-71", "tensor_cuda/src/bwd_selftest.cpp:114-116",
                            "tensor_cuda/src/bwd_selftest.cpp:147-161"],
               "ENG8A-F2": f2["fixed_this_round"][:3],
               "ENG8A-F3": [bp + ":92-117, :68-91 (R-K5)"]},
           "fixed_this_round_correction": ("REV3-F06: ENG8A-F2's fixed_this_round listed eight sites; five of them "
                                           "(kernels.cu:6681-6684, ops.cpp:691-701, bwd_selftest.cpp:64-71, :114-116, "
                                           ":147-161) were ENG8A-F1's R-F3 fixes carried unchanged. They are now under "
                                           "fixed_by_round.ENG8A-F1; F2's own three bp sites are under ENG8A-F2."),
           "review_paths_covered": f2["review_paths_covered"] + ["bindings.cpp:2743-2749 (REV3-F04)"]}
    with open(os.path.join(ROOT, "artifacts/eng8a_f3/CLEANUP_CENSUS.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(len(rows), counts, sorted(moved.values()))


if __name__ == "__main__":
    main()
