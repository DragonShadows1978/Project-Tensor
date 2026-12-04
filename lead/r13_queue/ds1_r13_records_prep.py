"""Stage r13's stopped-run receipts: neutral runner log, diagnostic null, B-arm records; hold P records and logs by sha256."""
import hashlib
import os
import shutil

S = "<lead-scratch>"
W = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
GPU = "artifacts/apa_ds1port_impl/gpu"
Q = "lead/r13_queue"
NEUTRAL = "<lead-scratch>"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def neutral_copy(src, dst):
    text = open(src).read().replace(S, NEUTRAL)
    with open(os.path.join(W, dst), "w") as f:
        f.write(text)
    return dst


commit, held = [], []
commit.append(neutral_copy(f"{S}/t7_chain.log", f"{Q}/RUNNER_R13.jsonl"))
commit.append(neutral_copy(f"{S}/ds1_r13_diag/null/compact-tri-null.json", f"{Q}/COMPACT_TRI_NULL_R13_DIAG.json"))
commit.append(neutral_copy(f"{S}/ds1_r13_lines_forge_16_18.tsv", f"{Q}/FORGE_ROWS_LINES_16_18.tsv"))
shutil.copy(f"{S}/t7_watch.py", os.path.join(W, Q, "t7_watch.py"))
neutral_copy(f"{S}/ds1_r13_records_prep.py", f"{Q}/ds1_r13_records_prep.py")
commit += [f"{Q}/t7_watch.py", f"{Q}/ds1_r13_records_prep.py"]

for d in sorted(os.listdir(os.path.join(W, GPU))):
    if not d.endswith("-r13"):
        continue
    for name in sorted(os.listdir(os.path.join(W, GPU, d))):
        rel = f"{GPU}/{d}/{name}"
        p = os.path.join(W, rel)
        if name.startswith("P-") or name.endswith(".log"):
            reason = "log" if name.endswith(".log") else "P record, unopened (run stopped before scoring)"
            held.append((rel, sha(p), os.path.getsize(p), reason))
        else:
            commit.append(rel)

with open(os.path.join(W, Q, "HELD_BACK_R13_GPU.tsv"), "w") as f:
    f.write("path\tsha256\tbytes\treason\n")
    for row in held:
        f.write("\t".join(map(str, row)) + "\n")
commit.append(f"{Q}/HELD_BACK_R13_GPU.tsv")
with open(f"{S}/ds1_r13_commit.list", "w") as f:
    f.write("\n".join(commit) + "\n")
print("commit", len(commit), "held", len(held),
      "P held", sum(1 for r in held if r[3] != "log"))
