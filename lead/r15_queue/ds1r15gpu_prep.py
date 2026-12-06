"""Write r15's completed-run receipts into lead/r15_queue: neutral runner log, the three scores, runner and chain scripts; copy line logs (held)."""
import json
import os
import shutil

S = "<lead-scratch>"
W = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
Q = os.path.join(W, "lead/r15_queue")
HOME = os.path.expanduser("~")


def neutral(text):
    return text.replace(S, "<lead-scratch>").replace(HOME, "$HOME")


def neutral_copy(src, dst):
    with open(os.path.join(Q, dst), "x") as f:
        f.write(neutral(open(src).read()))


with open(os.path.join(Q, "RUNNER_R15.jsonl"), "x") as out:
    for line in open(os.path.join(S, "ds1_r15_runner.log")):
        line = line.rstrip("\n")
        if line.startswith("{"):
            out.write(neutral(line) + "\n")
        elif line.startswith(("PRE-TRI ", "SUMMARY_R15 ")):
            tag, rest = line.split(" ", 1)
            out.write(json.dumps({tag.lower().replace("-", "_"): json.loads(rest)}) + "\n")
        elif line.strip():
            raise SystemExit(f"unexpected runner line: {line[:120]}")
neutral_copy(f"{S}/ds1_r15_scores/speed/speed.json", "SPEED_R15.json")
neutral_copy(f"{S}/ds1_r15_scores/compact-tri-null/compact-tri-null.json", "COMPACT_TRI_NULL_R15.json")
neutral_copy(f"{S}/ds1_r15_scores/compact-tri/compact-tri.json", "COMPACT_TRI_R15.json")
for name in ("ds1_lead_lines_r15.py", "ds1_r15_chain.py", "tensor_blocks.py", "ds1r15gpu_prep.py"):
    neutral_copy(f"{S}/{name}", name)
logs = os.path.join(Q, "line_logs")
os.makedirs(logs)
for name in sorted(os.listdir(f"{S}/ds1_r15_lines")):
    shutil.copy2(f"{S}/ds1_r15_lines/{name}", os.path.join(logs, name))
print(sorted(os.listdir(Q)), len(os.listdir(logs)))
