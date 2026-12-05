"""Stage r14's completed-run receipts: neutral runner logs, both scores, runner and gate scripts, every line's records (P opened by the registered scorer); hold logs by sha256."""
import hashlib
import os
import shutil

S = "<lead-scratch>"
W = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
GPU = "artifacts/apa_ds1port_impl/gpu"
Q = "lead/r14_queue"
NEUTRAL = "<lead-scratch>"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def neutral_copy(src, dst):
    text = open(src).read().replace(S, NEUTRAL)
    with open(os.path.join(W, dst), "x") as f:
        f.write(text)
    return dst


commit, held = [], []
commit.append(neutral_copy(f"{S}/r14_chain.log", f"{Q}/RUNNER_R14_T10.jsonl"))
commit.append(neutral_copy(f"{S}/r14_chain2.log", f"{Q}/RUNNER_R14_RESUME_T12.jsonl"))
commit.append(neutral_copy(f"{S}/ds1_r14_scores/compact-tri-null/compact-tri-null.json", f"{Q}/COMPACT_TRI_NULL_R14.json"))
commit.append(neutral_copy(f"{S}/ds1_r14_scores/compact-tri/compact-tri.json", f"{Q}/COMPACT_TRI_R14.json"))
for name in ("ds1_lead_lines_r14.py", "tensor_blocks.py", "r14_relaunch.py", "r14_watch.py", "ds1_r14_records_prep.py"):
    commit.append(neutral_copy(f"{S}/{name}", f"{Q}/{name}"))

logs = os.path.join(W, Q, "line_logs")
os.makedirs(logs)
for name in sorted(os.listdir(f"{S}/ds1_r14_lines")):
    shutil.copy2(f"{S}/ds1_r14_lines/{name}", os.path.join(logs, name))
    rel = f"{Q}/line_logs/{name}"
    held.append((rel, sha(os.path.join(W, rel)), os.path.getsize(os.path.join(W, rel)), "runner line log (scratch paths)"))

for d in sorted(os.listdir(os.path.join(W, GPU))):
    if not d.endswith("-r14"):
        continue
    for name in sorted(os.listdir(os.path.join(W, GPU, d))):
        rel = f"{GPU}/{d}/{name}"
        p = os.path.join(W, rel)
        if name.endswith(".log"):
            held.append((rel, sha(p), os.path.getsize(p), "log"))
        else:
            commit.append(rel)

with open(os.path.join(W, Q, "HELD_BACK_R14_GPU.tsv"), "x") as f:
    f.write("path\tsha256\tbytes\treason\n")
    for row in held:
        f.write("\t".join(map(str, row)) + "\n")
commit.append(f"{Q}/HELD_BACK_R14_GPU.tsv")
with open(f"{S}/ds1_r14_commit.list", "w") as f:
    f.write("\n".join(commit) + "\n")
print("commit", len(commit), "held", len(held), "P records", sum(1 for c in commit if "/P-compact-block.json" in c))
