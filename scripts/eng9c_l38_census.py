"""ENG9-C L38 census: inherited tests that write a storage between a forward and its backward, with the slot and C's outcome."""
# Prior art: none known to me (a grep listing with a hand classification of each hit).
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = r"scale_\(|fill_\(|axpy_\(|mark_modified|data_ptr|write_rows|_step\("
READ = {
    "tensor_cuda/tests/test_eng8a_gpu.py:472": ("forward nan_to_num(x); write x through a detach view; backward of "
                                                "(y * up).sum()", "x: saved by no closure (nan_to_num, R-S5); mul "
                                                "saves up (y active) and not y (up frozen, R-S7)", "completes"),
    "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:51": ("write_first() on a checkpoint input after the forward",
                                                                "checkpoint's own guard (R-S6); no op closure saves "
                                                                "the input", "checkpoint refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:77": ("a.mark_modified() on a checkpoint input",
                                                                "checkpoint's own guard (R-S6)",
                                                                "checkpoint refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:109": ("x.fill_ after loss = (checkpoint(square, x) * seed)"
                                                                 ".sum()", "mul saves the checkpoint output (seed "
                                                                 "frozen: not recorded, R-S7) and seed; x is saved "
                                                                 "only by checkpoint (R-S6)", "checkpoint refusal "
                                                                 "slot 0 unchanged"),
    "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:116": ("optimizer.step() writes w between the checkpointed "
                                                                 "forward and its backward", "w saved only by "
                                                                 "checkpoint (R-S6); mul saves seed and not the "
                                                                 "checkpoint output (seed frozen, R-S7)",
                                                                 "checkpoint refusal slot 1 unchanged"),
    "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:191": ("fresh tensor written inside fn before "
                                                                 "attach_vjp", "not in any graph yet", "completes"),
    "tensor_cuda/tests/test_bwd_r1_hook.py:155": ("alias.mark_modified() after attach_vjp", "attach_vjp's own guard "
                                                  "(R-S6)", "attach_vjp refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r1_hook.py:250": ("x.fill_ after attach_vjp", "attach_vjp's own guard (R-S6)",
                                                  "attach_vjp refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r1_hook.py:255": ("DLPack alias fill_ then x.mark_modified()", "attach_vjp's own "
                                                  "guard (R-S6)", "attach_vjp refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r1_review.py:107": ("saved.mark_modified() inside the VJP callback",
                                                    "attach_vjp's own guard (R-S6)", "attach_vjp refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r1_review.py:121": ("x.mark_modified() after attach_vjp", "attach_vjp's own guard "
                                                    "(R-S6)", "attach_vjp refusal unchanged"),
    "tensor_cuda/tests/test_bwd_r1_review.py:133": ("value.mark_modified() before attach_vjp", "not in any graph yet",
                                                    "completes"),
    "tc_signal/tests/test_bwd_r3_paths.py:130": ("mark_modified on a leaf or on y after the tracked forward; backward "
                                                 "of (y * seed).sum()", "leaves and y: attach_vjp's own guard (R-S6); "
                                                 "mul records seed only (y's slot is read by seed's gradient, seed "
                                                 "frozen, R-S7)", "attach_vjp refusal text unchanged"),
    "tc_signal/tests/test_bwd_r2_paths.py:181": ("x.mark_modified() after a tracked op", "attach_vjp's own guard (R-S6)",
                                                 "attach_vjp refusal unchanged"),
    "tc_signal/tests/test_bwd_r2_paths.py:192": ("scale.fill_ after instance_norm1d", "attach_vjp's own guard (R-S6)",
                                                 "attach_vjp refusal unchanged"),
    "tc_signal/tests/test_bwd_r2_paths.py:196": ("y.mark_modified(); y.sum().backward()", "sum saves nothing; "
                                                 "attach_vjp's own guard (R-S6)", "attach_vjp refusal unchanged"),
}
IDENTITY = {"tc_signal/tests/test_bwd_r2_paths.py:166", "tc_signal/tests/test_bwd_r3_paths.py:172",
            "tensor_cuda/tests/test_bwd_r1_hook.py:30", "tensor_cuda/tests/test_bwd_r1_hook.py:254",
            "tensor_cuda/tests/test_bwd_r1_hook.py:274", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:49",
            "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:72"}
SAME_AS = {"tensor_cuda/tests/test_bwd_r1_hook.py:258": "tensor_cuda/tests/test_bwd_r1_hook.py:255",
           "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:50":
               "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:51",
           "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:192":
               "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py:191"}
NO_GRAPH = {"tensor_cuda/tests/test_bwdf1_zero_extent.py:177": "axpy_ on a host operand inside a refusal-path row",
            "tensor_cuda/tests/test_eng8h_host_guard.py:280": "axpy_ on int64 operands in a refusal-path row"}


def main():
    p = subprocess.run(["git", "-C", ROOT, "grep", "-nE", PATTERN, "--", "tensor_cuda/tests", "tc_signal/tests"],
                       capture_output=True, text=True)
    hits = []
    for line in p.stdout.splitlines():
        path, num, text = line.split(":", 2)
        body = open(os.path.join(ROOT, path)).read().splitlines()
        tail = "\n".join(body[int(num) - 1:int(num) + 25])
        hits.append({"hit": f"{path}:{num}", "text": text.strip()[:200],
                     "backward_within_25_lines": bool(re.search(r"\.backward\(", tail))})
    files = sorted({h["hit"].split(":")[0] for h in hits if h["backward_within_25_lines"]})
    res = {"pattern": PATTERN, "grep_exit": p.returncode, "hits": len(hits), "hits_rows": hits,
           "files_with_a_backward_after_a_hit": files,
           "read_and_classified": {k: {"what": v[0], "slot": v[1], "on_C": v[2]} for k, v in READ.items()},
           "identity_checks_or_comments_no_write": sorted(IDENTITY), "same_block_as": SAME_AS,
           "outside_any_graph": NO_GRAPH,
           "unclassified_with_later_backward": [h["hit"] for h in hits if h["backward_within_25_lines"] and h["hit"]
                                                not in READ and h["hit"] not in IDENTITY and h["hit"] not in SAME_AS
                                                and h["hit"] not in NO_GRAPH],
           "pins_completion_where_C_refuses": [],
           "note": "every hit with a later backward was read; hits not classified above write no storage between a "
                   "forward and its backward (refusal-path rows, identity checks, guards on host storage, optimizer "
                   "kernels outside any graph)"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9c/L38_CENSUS.json"), "w"), indent=1)
    print("L38", res["hits"], "hits;", len(files), "files with a later backward;", len(READ), "classified;",
          "pins where C refuses:", res["pins_completion_where_C_refuses"], "unclassified",
          res["unclassified_with_later_backward"])


if __name__ == "__main__":
    main()
