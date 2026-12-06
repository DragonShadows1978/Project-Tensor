"""Write the r11 GPU record into lead/r11_queue: runner log (scratch paths neutral), lead verdict, record check, lead scripts."""
import json
import os
import shutil

S = os.path.dirname(os.path.abspath(__file__))
WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
Q = os.path.join(WT, "lead/r11_queue")
HOME = os.path.expanduser("~")


def neutral(text):
    return text.replace(S, "$LEAD_SCRATCH").replace("$LEAD_R11", "$LEAD_R11").replace(HOME, "$HOME")


with open(os.path.join(Q, "RUNNER_R11.jsonl"), "x") as out:
    for line in open(os.path.join(S, "ds1_gpu_r11.log")):
        line = line.rstrip("\n")
        if line.startswith("{"):
            out.write(neutral(line) + "\n")
        elif line.startswith("SUMMARY_R11 "):
            out.write(json.dumps({"summary_r11": json.loads(line[len("SUMMARY_R11 "):])}) + "\n")
        elif line.strip():
            raise SystemExit(f"unexpected runner line: {line[:120]}")
for name in ("R11_VERDICT.json", "R11_RECORD_CHECK.json"):
    with open(os.path.join(Q, name), "x") as f:
        f.write(neutral(open(os.path.join("$LEAD_R11", name)).read()))
for name in ("ds1_lead_lines_r11.py", "ds1_r11_verdict.py", "ds1_r11_watch.py", "ds1_r11_record_check.py", "ds1r11gpu_prep.py"):
    with open(os.path.join(Q, name), "x") as f:
        f.write(neutral(open(os.path.join(S, name)).read()))
print(sorted(os.listdir(Q)))
