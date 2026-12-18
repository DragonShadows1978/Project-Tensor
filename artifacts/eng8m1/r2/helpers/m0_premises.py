"""ENG8-M1 r2 M0 premises + reuse proof -> artifacts/eng8m1/r2/M0_PREMISES.json (scratch helper, read-only git)."""
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "artifacts/eng8m1/r2/M0_PREMISES.json")
ASM, F1, AMEND = "b966fce66", "1c4594080", "f234e6825"
ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, env=ENV)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


rec = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "worktree": ROOT}
head = git("rev-parse", "HEAD").stdout.strip()
rec["HEAD"] = head
rec["HEAD_is_amendment_commit_f234e6825"] = head.startswith(AMEND)
rec["amendment_commit_full"] = git("rev-parse", AMEND).stdout.strip()
rec["ENG8P_F1_1c4594080_full"] = git("rev-parse", F1).stdout.strip()
rec["arm_P_commit_b966fce66_full"] = git("rev-parse", ASM).stdout.strip()
rec["F1_is_ancestor_of_HEAD"] = git("merge-base", "--is-ancestor", F1, "HEAD").returncode == 0
rec["head_chain_F1_to_HEAD"] = git("rev-list", "--format=%H %s", "--no-commit-header", f"{F1}..HEAD").stdout.splitlines()
names = git("diff", "--name-only", F1, "HEAD").stdout.split()
rec["diff_names_F1_to_HEAD"] = names
rec["diff_names_only_order_files"] = bool(names) and all(n.startswith("orders/") for n in names)

# git status: only held-back files and the untracked build tree
st = git("status", "--porcelain", "-uall").stdout.splitlines()
held = {}
for tsv in ("artifacts/eng8m1/HELD_BACK_M1.tsv", "artifacts/eng8p_f1/HELD_BACK_F1.tsv"):
    for ln in open(os.path.join(ROOT, tsv)).read().splitlines()[1:]:
        p, h, b, why = ln.split("\t")
        held[p] = {"sha256_recorded": h, "bytes_recorded": int(b), "tsv": tsv}
rows = []
for p, v in held.items():
    ap = os.path.join(ROOT, p)
    ok = os.path.exists(ap) and sha(ap) == v["sha256_recorded"] and os.path.getsize(ap) == v["bytes_recorded"]
    rows.append({"path": p, "tsv": v["tsv"], "exists": os.path.exists(ap), "sha256_matches": ok})
rec["held_back_files_checked"] = rows
rec["held_back_all_match"] = all(r["sha256_matches"] for r in rows)
untracked, other = [], []
for l in st:
    code, path = l[:2], l[3:]
    if code != "??":
        other.append(l)
    elif path in held:
        untracked.append(path)
    elif path.startswith("tensor_cuda/build-eng8h/"):
        pass
    else:
        other.append(l)
rec["status_lines_total"] = len(st)
rec["status_untracked_held_back"] = sorted(untracked)
rec["status_untracked_build_tree_lines"] = sum(1 for l in st if l[3:].startswith("tensor_cuda/build-eng8h/"))
rec["status_other_lines"] = other
rec["status_only_held_back_and_build_tree"] = not other

# retired IDs still absent; engine unchanged; module hash
RET = ["test_f3_cross_entropy_empty_host_onehot_refused_before_any_call", "test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept"]
txt = git("show", f"{F1}:tensor_cuda/tests/test_eng8h_host_guard.py").stdout
rec["retired_names_absent_at_F1"] = {n: (n not in txt) for n in RET}
# the first function name is the parametrised one; its three retired params are checked by id string
rec["retired_param_ids_absent_at_F1"] = all(("xent_2x0_2x0_fp32" not in l and "xent_2x0_2x0_fp16" not in l and "xent_2x1_1x0_fp32" not in l)
                                            or "test_f3_cross_entropy_empty_host_onehot_refused_before_any_call" not in txt for l in [txt])
# tests that differ between the assembly and F1
rec["files_changed_b966fce66_to_1c4594080"] = git("diff", "--name-only", ASM, F1).stdout.split()
ENGINE = ["tensor_cuda/src", "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tensor_cuda/CMakeLists.txt", "tc_signal"]
p = git("diff", "--quiet", ASM, F1, "--", *ENGINE)
rec["reuse_proof"] = {"command": f"git diff --quiet {ASM} {F1} -- " + " ".join(ENGINE), "exit": p.returncode}
bp = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/build/BUILD_P.json")))
mod = os.path.join(ROOT, "tensor_cuda/build-eng8h/P/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so")
mod2 = os.path.join(ROOT, "tensor_cuda/build-eng8h/P/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so")
rec["module_recheck"] = {"expected_in_order": "557187c14bc2bf6dd250cdd7961ff5302d7a64119e71ba91e7d2b73a455b7bf1",
                         "BUILD_P_json_module_sha256": bp["module_sha256"],
                         "pkg_module_path": os.path.relpath(mod, ROOT), "pkg_module_sha256": sha(mod),
                         "build_module_path": os.path.relpath(mod2, ROOT), "build_module_sha256": sha(mod2)}
rec["module_recheck"]["all_equal"] = len({rec["module_recheck"][k] for k in ("expected_in_order", "BUILD_P_json_module_sha256", "pkg_module_sha256", "build_module_sha256")}) == 1
# L167: lane records unchanged since the lane commits
l167 = {}
for lane_c, d in (("29e7f2b28", "artifacts/eng8h_f4"), ("859a408e7", "artifacts/eng8a_f*"), ("17c10062c", "artifacts/narrowf*")):
    pathspecs = [d] if "*" not in d else [f":(glob){d}"]
    q = git("diff", "--name-only", lane_c, F1, "--", *pathspecs)
    l167[f"{lane_c} -> {F1} {d}"] = {"exit": q.returncode, "names": q.stdout.split()}
rec["L167_lane_record_diffs"] = l167
rec["Q_tree_hash_from_order"] = "49831aee13c51f314ee59704ea715ae2df95c14b (not re-derived: git merge-tree --write-tree writes objects; round 1 derived it in a scratch clone)"
rec["production_main_now"] = subprocess.run(["git", "-C", "/mnt/ForgeRealm/Project-Tensor", "rev-parse", "main"], capture_output=True, text=True, env=ENV).stdout.strip()
rec["verdict"] = "PASS" if (rec["HEAD_is_amendment_commit_f234e6825"] and rec["diff_names_only_order_files"] and rec["held_back_all_match"]
                           and rec["status_only_held_back_and_build_tree"] and p.returncode == 0 and rec["module_recheck"]["all_equal"]) else "FAIL"
with open(OUT, "x") as f:
    json.dump(rec, f, indent=1)
print(json.dumps({k: rec[k] for k in ("HEAD", "HEAD_is_amendment_commit_f234e6825", "diff_names_F1_to_HEAD", "diff_names_only_order_files", "held_back_all_match", "status_only_held_back_and_build_tree", "status_other_lines", "reuse_proof", "module_recheck", "files_changed_b966fce66_to_1c4594080", "L167_lane_record_diffs", "verdict")}, indent=1))
