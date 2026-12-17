"""ENG8-M1 M0 premises -> artifacts/eng8m1/M0_PREMISES.json (scratch helper, read-only git)."""
import datetime
import json
import os
import subprocess
import sys

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "artifacts/eng8m1/M0_PREMISES.json")
ASM, MAIN = "b966fce66", "6b5c257a5"
LANES = {"eng8a": "859a408e7", "narrowi1": "17c10062c", "eng8h": "29e7f2b28"}
ORDER_MAP = {
    "eng8a": ["tensor_cuda/tests/test_eng8a_gpu.py", "tensor_cuda/tests/test_eng8a_stand_in.py",
              "tensor_cuda/tests/support/eng8_fakert.c"],
    "narrowi1": ["tensor_cuda/tests/" + n for n in (
        "test_narrow_f1_models.py", "test_narrow_f1_refusals.py", "test_narrow_f2_models.py",
        "test_narrow_f2_refusals.py", "test_narrow_f2_row0.py", "test_narrow_f3_counter.py",
        "test_narrow_f3_models.py", "test_narrow_f3_refusals.py", "test_narrow_i1_models.py",
        "test_narrow_i1_refusals.py")],
    "eng8h": ["tensor_cuda/tests/support/eng8h_fakert.c", "tensor_cuda/tests/test_bwdf1_zero_extent.py",
              "tensor_cuda/tests/test_bwdf2_fixes.py", "tensor_cuda/tests/test_eng4_matmul.py",
              "tensor_cuda/tests/test_eng6_operand_contracts.py", "tensor_cuda/tests/test_eng8h_host_guard.py"],
}
RETIRED = ["test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x0_2x0_fp32]",
           "test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x0_2x0_fp16]",
           "test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x1_1x0_fp32]",
           "test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept"]


def git(*a, check=True):
    p = subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    if check and p.returncode:
        raise SystemExit(f"git {a} rc {p.returncode}: {p.stderr}")
    return p


def blob(c, path):
    p = git("rev-parse", f"{c}:{path}", check=False)
    return p.stdout.strip() if p.returncode == 0 else None


def main():
    rec = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "worktree": ROOT}
    rec["HEAD"] = git("rev-parse", "HEAD").stdout.strip()
    rec["assembly_b966fce66"] = git("rev-parse", ASM).stdout.strip()
    rec["head_subject"] = git("log", "-1", "--format=%s", "HEAD").stdout.strip()
    rec["assembly_is_ancestor_of_HEAD"] = git("merge-base", "--is-ancestor", ASM, "HEAD", check=False).returncode == 0
    rec["head_chain_to_assembly"] = git("rev-list", "--format=%H %s", "--no-commit-header", f"{ASM}..HEAD").stdout.splitlines()
    rec["diff_quiet_excluding_orders_exit"] = git("diff", "--quiet", ASM, "HEAD", "--", ":!orders", check=False).returncode
    rec["diff_names_assembly_to_HEAD"] = git("diff", "--name-only", ASM, "HEAD").stdout.split()
    rec["git_status_porcelain_before_writes"] = sys.argv[2] if len(sys.argv) > 2 else None
    rec["arm_P_commit"] = rec["assembly_b966fce66"]
    rec["main_6b5c257a5"] = git("rev-parse", MAIN).stdout.strip()
    rec["production_main_now"] = subprocess.run(["git", "-C", "/mnt/ForgeRealm/Project-Tensor", "rev-parse", "main"],
                                                capture_output=True, text=True).stdout.strip()
    rec["main_ancestor_of_lanes"] = {k: git("merge-base", "--is-ancestor", MAIN, c, check=False).returncode == 0
                                     for k, c in LANES.items()}
    changed = git("diff", "--name-only", MAIN, ASM, "--", "tensor_cuda/tests", "tc_signal/tests", "tests").stdout.split()
    own, derived = {}, {}
    for path in changed:
        b = blob(ASM, path)
        eq = sorted(k for k, c in LANES.items() if blob(c, path) == b)
        own[path] = {"assembly_blob": b, "main_blob": blob(MAIN, path),
                     "lane_blobs": {k: blob(c, path) for k, c in LANES.items()}, "equal_to_lanes": eq}
    expected_owner = {p: k for k, ps in ORDER_MAP.items() for p in ps}
    mism = []
    for path, r in own.items():
        want = expected_owner.get(path)
        if want is None or want not in r["equal_to_lanes"]:
            mism.append({"path": path, "order_owner": want, "equal_to": r["equal_to_lanes"]})
        elif path != "tensor_cuda/tests/test_eng8h_host_guard.py" and len(r["equal_to_lanes"]) > 1 and \
                path != "tensor_cuda/tests/test_narrow_i1_refusals.py":
            mism.append({"path": path, "order_owner": want, "equal_to": r["equal_to_lanes"], "note": "multiple"})
    hg = "tensor_cuda/tests/test_eng8h_host_guard.py"
    missing = sorted(set(expected_owner) - set(changed))
    rec["ownership"] = {"changed_test_files": len(changed), "files": own, "order_map": ORDER_MAP,
                        "missing_from_diff": missing, "mismatches": mism}
    hg_asm = git("show", f"{ASM}:{hg}").stdout
    hg_h = git("show", f"{LANES['eng8h']}:{hg}").stdout
    diff = subprocess.run(["bash", "-c", f"diff <(git -C {ROOT} show {LANES['eng8h']}:{hg}) <(git -C {ROOT} show {ASM}:{hg})"],
                          capture_output=True, text=True).stdout
    rec["host_guard_vs_eng8h"] = {"diff_added_lines": [l for l in diff.splitlines() if l.startswith(">")],
                                  "diff_removed_lines_count": sum(1 for l in diff.splitlines() if l.startswith("<"))}
    removed = [l[2:] for l in diff.splitlines() if l.startswith("<")]
    rec["host_guard_vs_eng8h"]["removed_lines"] = removed
    ok_hg = (not rec["host_guard_vs_eng8h"]["diff_added_lines"] and
             all(l.strip() == "" or "test_f3_cross_entropy_empty_host_onehot" in l or l.startswith(("    ", "@pytest"))
                 for l in removed) and len(removed) == 11)
    rec["host_guard_vs_eng8h"]["equals_eng8h_minus_retired"] = ok_hg
    mism = [m for m in mism if not (m["path"] == hg and ok_hg and m["equal_to"] == [])]
    rec["ownership"]["mismatches"] = mism
    rec["retired_ids"] = {}
    for rid in RETIRED:
        fn = rid.split("[")[0]
        rec["retired_ids"][rid] = {"function_name_occurs_in_assembly_file": fn in hg_asm,
                                   "function_name_occurs_in_eng8h_file": fn in hg_h}
    rec["L167"] = {}
    for c, spec in (("29e7f2b28", "artifacts/eng8h_f4"), ("859a408e7", "artifacts/eng8a_f*"),
                    ("17c10062c", "artifacts/narrowf*")):
        p = git("diff", "--name-only", c, ASM, "--", spec, check=False)
        rec["L167"][f"git diff --name-only {c} {ASM} -- {spec}"] = {"exit": p.returncode, "output": p.stdout}
    q = git("merge-tree", "--write-tree", LANES["eng8a"], LANES["narrowi1"], check=False)
    rec["Q_tree"] = {"command": "git merge-tree --write-tree 859a408e7 17c10062c", "exit": q.returncode,
                     "output_first_line": q.stdout.splitlines()[0] if q.stdout else None,
                     "equals_order": q.stdout.splitlines()[0] == "49831aee13c51f314ee59704ea715ae2df95c14b"}
    rec["assembly_pre_S4_tree"] = git("rev-parse", "3be5de6f7^{tree}").stdout.strip()
    ok = (rec["assembly_is_ancestor_of_HEAD"] and rec["diff_quiet_excluding_orders_exit"] == 0
          and all(n.startswith("orders/") for n in rec["diff_names_assembly_to_HEAD"]) and not mism and not missing
          and len(changed) == 19 and rec["Q_tree"]["equals_order"]
          and all(not v["function_name_occurs_in_assembly_file"] for v in rec["retired_ids"].values())
          and all(v["exit"] == 0 and v["output"] == "" for v in rec["L167"].values()))
    rec["verdict"] = "PASS" if ok else "CHECK"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=1)
    print(rec["verdict"], "changed", len(changed), "mismatches", mism, "missing", missing, "Q", rec["Q_tree"])
    print(json.dumps(rec["retired_ids"], indent=1))
    print(json.dumps(rec["host_guard_vs_eng8h"]["diff_removed_lines_count"]))


if __name__ == "__main__":
    main()
