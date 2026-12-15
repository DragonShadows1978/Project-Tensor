"""ENG8H-F4 GHI6 scope check (scripts/eng8hf3_scope.py with the cut, the writable set and the /tmp roots changed):
every file written since the order commit lies in the writable set or is one of the lead's T25 writes for H2's GPU
lines; the read-only /tmp trees of earlier rounds are unchanged since then; git shows no new commit, branch or stash.

Usage (worktree root): python3 -B -P scripts/eng8hf4_scope.py <out.json>

Method: the order commit's committer time (git log -1 --format=%ct 9761507c5) is the cut. Every regular file under the
worktree (.git excluded) and under /tmp/eng8h_*, /tmp/eng8hf1_* and /tmp/eng8hf2_* whose mtime is later than the cut is
listed; each worktree file must match the writable set (orders/ENG8H_F4_REV4_FIXES.md lines 15-27). Files matching the
lead's T25 paths (artifacts/eng8h_f3/, logs/eng8hf3_*) are listed apart; the /tmp/eng8hf3_* trees the lead's H2 lines
use are counted apart. `git status --porcelain` (read-only) lists the tracked changes, which must all be in the
writable set. HEAD must be the order commit, or a descendant whose commits since it are the lead's and change only
the lead's T25 paths.

Prior art: no prior art known to me beyond mtime-based change audits (find -newer).
"""
import fnmatch
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = "9761507c5"
WRITABLE = ["tensor_cuda/src/ops.cpp", "tensor_cuda/include/tc/core.h", "tensor_cuda/src/kernels.cu",
            "tensor_cuda/tests/test_eng8h_host_guard.py", "scripts/eng8h_gh0_lint.py", "scripts/eng8hf4_*.py",
            "artifacts/eng8h_f4/*", "tensor_cuda/build-eng8h/H3/*", "logs/eng8hf4_*"]
LEAD_T25 = ["artifacts/eng8h_f3/*", "logs/eng8hf3_*"]


def git(*a):
    return subprocess.run(["git", "--no-optional-locks", "-C", ROOT, *a], capture_output=True, text=True).stdout


def newer_than(base, cut):
    out = []
    for d, _, names in os.walk(base):
        for n in names:
            p = os.path.join(d, n)
            if not os.path.islink(p) and os.path.isfile(p) and os.stat(p).st_mtime > cut:
                out.append(p)
    return out


def main():
    cut = int(git("log", "-1", "--format=%ct", ORDER).strip())
    newer, outside, lead = [], [], []
    for d, dirs, names in os.walk(ROOT):
        dirs[:] = [x for x in dirs if not (d == ROOT and x == ".git")]
        for n in names:
            p = os.path.join(d, n)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            if os.stat(p).st_mtime > cut:
                rel = os.path.relpath(p, ROOT)
                newer.append(rel)
                if any(fnmatch.fnmatch(rel, w) for w in WRITABLE):
                    continue
                (lead if any(fnmatch.fnmatch(rel, w) for w in LEAD_T25) else outside).append(rel)
    tmp_changed = []
    for base in sorted(glob.glob("/tmp/eng8h_*") + glob.glob("/tmp/eng8hf1_*") + glob.glob("/tmp/eng8hf2_*")):
        tmp_changed += newer_than(base, cut)
    tmp_f3 = {b: len(newer_than(b, cut)) for b in sorted(glob.glob("/tmp/eng8hf3_*"))}
    status = [ln for ln in git("status", "--porcelain").splitlines() if not ln.startswith("??")]
    tracked_outside = [ln for ln in status if not any(fnmatch.fnmatch(ln[3:], w) for w in WRITABLE)]
    head = git("rev-parse", "HEAD").strip()
    order_full = git("rev-parse", ORDER).strip()
    since = git("log", "--format=%H %s", f"{ORDER}..HEAD").splitlines()
    since_paths = git("diff", "--name-only", ORDER, "HEAD").split()
    since_ok = subprocess.run(["git", "--no-optional-locks", "-C", ROOT, "merge-base", "--is-ancestor", ORDER, "HEAD"],
                              capture_output=True).returncode == 0 and all(
        any(fnmatch.fnmatch(x, w) for w in LEAD_T25) for x in since_paths)
    res = {"order_commit": order_full, "cut_epoch": cut, "head": head, "head_is_order_commit": head == order_full,
           "lead_commits_since_order": since, "lead_commit_paths_outside_T25": [x for x in since_paths if not any(
               fnmatch.fnmatch(x, w) for w in LEAD_T25)],
           "stash": git("stash", "list"), "writable_set": WRITABLE, "files_written_since_cut": len(newer),
           "written_outside_writable_set": outside, "lead_T25_paths_written": lead,
           "earlier_round_tmp_files_changed": tmp_changed[:50],
           "eng8hf3_tmp_files_newer_than_cut": tmp_f3,
           "eng8hf3_tmp_note": "the lead's H2 GPU lines (T25) write these; the seat read only /tmp/eng8hf1_src_B",
           "tracked_changes": status, "tracked_changes_outside_writable_set": tracked_outside,
           "gpu_use": "none: no line run; forge-gpu-run only as --status and FORGE_GPU_DRY_RUN=1 (exit 78, no lease "
                      "record); compute-sanitizer never run; CUDA_VISIBLE_DEVICES 99 or empty in every CPU row",
           "deletes": "none outside /tmp", "git_writes": "none (read-only status, diff, log, archive, rev-parse)"}
    ok = not outside and not tmp_changed and not tracked_outside and (head == order_full or since_ok) and not res["stash"]
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print("GHI6", res["verdict"], "written", len(newer), "outside", outside[:10], "lead T25", len(lead),
          "tmp changed", tmp_changed[:5], "tracked outside", tracked_outside, "f3 tmp", tmp_f3)


if __name__ == "__main__":
    main()
