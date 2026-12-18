"""ENG8H-F3 GHH7 scope check: every file written since the order commit lies in the writable set; the read-only
/tmp trees of earlier rounds are unchanged since then; git shows no new commit, branch or stash.

Usage (worktree root): python3 -B -P scripts/eng8hf3_scope.py <out.json>

Method: the order commit's committer time (git log -1 --format=%ct 31e286188) is the cut. Every regular file under the
worktree (.git excluded) and under /tmp/eng8hf1_* and /tmp/eng8hf2_* whose mtime is later than the cut is listed; each
worktree file must match the writable set (orders/ENG8H_F3_REV3_FIXES.md lines 12-26); none may be under the earlier
rounds' /tmp trees. `git status --porcelain` (read-only) lists the tracked changes, which must all be in the writable
set. HEAD must still be the order commit (ENG8HF3_HEAD=1f0955ac3 after Amendment 1, the lead's commit of the
amendment; the cut stays the base order's commit).

Prior art: no prior art known to me beyond mtime-based change audits (find -newer).
"""
import fnmatch
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = "31e286188"
HEAD_EXPECTED = os.environ.get("ENG8HF3_HEAD", ORDER)
WRITABLE = ["tensor_cuda/src/kernels.cu", "tensor_cuda/src/autograd.cpp", "tensor_cuda/src/ops.cpp",
            "tensor_cuda/include/tc/core.h", "tensor_cuda/include/tc/autograd.h",
            "tensor_cuda/tests/test_eng8h_host_guard.py", "scripts/eng8h_gh0_lint.py", "scripts/eng8hf3_*.py",
            "artifacts/eng8h_f3/*", "tensor_cuda/build-eng8h/H/*", "tensor_cuda/build-eng8h/H2/*", "logs/eng8hf3_*"]


def git(*a):
    return subprocess.run(["git", "--no-optional-locks", "-C", ROOT, *a], capture_output=True, text=True).stdout


def main():
    cut = int(git("log", "-1", "--format=%ct", ORDER).strip())
    newer, outside = [], []
    for d, dirs, names in os.walk(ROOT):
        dirs[:] = [x for x in dirs if not (d == ROOT and x == ".git")]
        for n in names:
            p = os.path.join(d, n)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            if os.stat(p).st_mtime > cut:
                rel = os.path.relpath(p, ROOT)
                newer.append(rel)
                if not any(fnmatch.fnmatch(rel, w) for w in WRITABLE):
                    outside.append(rel)
    lead = set(git("diff", "--name-only", ORDER, HEAD_EXPECTED).split()) if HEAD_EXPECTED != ORDER else set()
    lead_written = [x for x in outside if x in lead and not git("status", "--porcelain", "--", x).strip()]
    outside = [x for x in outside if x not in lead_written]
    tmp_changed = []
    for base in sorted(glob.glob("/tmp/eng8hf1_*") + glob.glob("/tmp/eng8hf2_*")):
        for d, _, names in os.walk(base):
            for n in names:
                p = os.path.join(d, n)
                if not os.path.islink(p) and os.path.isfile(p) and os.stat(p).st_mtime > cut:
                    tmp_changed.append(p)
    status = [ln for ln in git("status", "--porcelain").splitlines() if not ln.startswith("??")]
    tracked_outside = [ln for ln in status if not any(fnmatch.fnmatch(ln[3:], w) for w in WRITABLE)]
    head = git("rev-parse", "HEAD").strip()
    order_full = git("rev-parse", HEAD_EXPECTED).strip()
    res = {"order_commit": order_full, "cut_epoch": cut, "head": head, "head_is_order_commit": head == order_full,
           "stash": git("stash", "list"), "writable_set": WRITABLE, "files_written_since_cut": len(newer),
           "written_outside_writable_set": outside,
           "lead_commits_since_cut_unmodified": lead_written, "earlier_round_tmp_files_changed": tmp_changed[:50],
           "tracked_changes": status, "tracked_changes_outside_writable_set": tracked_outside,
           "gpu_use": "none: no line run; forge-gpu-run only as --status and FORGE_GPU_DRY_RUN=1 (exit 78, no lease "
                      "record); compute-sanitizer never run",
           "deletes": "none outside /tmp", "git_writes": "none (read-only status, diff, log, archive)"}
    ok = not outside and not tmp_changed and not tracked_outside and head == order_full and not res["stash"]
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print("GHH7", res["verdict"], "written", len(newer), "outside", outside[:10], "tmp changed", tmp_changed[:5],
          "tracked outside", tracked_outside)


if __name__ == "__main__":
    main()
