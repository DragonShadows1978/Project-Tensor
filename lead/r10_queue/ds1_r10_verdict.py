"""Lead verdict for the DS1 r10 GPU lines: registered exits for every re-run line, A12's MD6 logit rule from the logs."""
import glob
import hashlib
import json
import os
import re
import sys

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
MAN = os.path.join(WT, "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")
SEAL = "d149f2e2c4073aa4ce238776bf376a5cbedcbc0bd448d6015270a7f3cf8f6550"
RUNLOG = sys.argv[1]
OUT = sys.argv[2]


def last_traceback(text):
    i = text.rfind("Traceback (most recent call last):")
    if i < 0:
        return None
    block = text[i:].splitlines()
    exc = next((l for l in reversed(block) if l and not l.startswith(" ")), "")
    frames = [l.strip() for l in block if l.startswith("  File ")]
    return {"frames": frames, "exception": exc}


def md6_rule(entry, rc):
    if rc == 1:
        return {"killed": True, "how": "exit 1"}
    if rc != 2:
        return {"killed": False, "how": f"exit {rc}"}
    logs = glob.glob(os.path.join(WT, entry["out"], "MD6-*.log"))
    if len(logs) != 1:
        return {"killed": False, "how": f"MD6 arm logs found: {len(logs)}"}
    tb = last_traceback(open(logs[0], errors="replace").read())
    if tb is None:
        return {"killed": False, "how": "exit 2, no traceback in MD6 log"}
    through = [f for f in tb["frames"] if re.search(r"\bappend_pitched\b", f)]
    cuda = re.search(r"cuda[A-Za-z]*Error|CUDA error", tb["exception"]) is not None
    return {"killed": bool(through) and cuda, "how": "exit 2", "exception": tb["exception"],
            "append_pitched_frames": through, "log": os.path.relpath(logs[0], WT),
            "log_sha256": hashlib.sha256(open(logs[0], "rb").read()).hexdigest()}


def b_arm(entry):
    logs = glob.glob(os.path.join(WT, entry["out"], "B-*.log"))
    tbs = [last_traceback(open(p, errors="replace").read()) for p in logs]
    return {"logs": len(logs), "tracebacks": sum(t is not None for t in tbs)}


raw = open(MAN, "rb").read()
assert hashlib.sha256(raw).hexdigest() == SEAL
m = json.loads(raw)
lines, groups = m["lines"], m["a12"]
runs = {}
for l in open(RUNLOG):
    l = l.strip()
    if l.startswith("{"):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        if "rc" in d:
            runs.setdefault(d["line"], []).append(d)

base = groups["first"] + groups["remaining"]
rows, problems = [], []
for k in base + groups["mutants"]:
    e = lines[k]
    folder = os.path.join(WT, e["out"], "exit.json")
    fx = json.load(open(folder))["exit"] if os.path.exists(folder) else None
    last = runs.get(k, [])[-1:] or [None]
    rc = last[0]["rc"] if last[0] else None
    row = {"line": k, "group": "mutant" if k in groups["mutants"] else "base", "rc": rc, "folder_exit": fx,
           "expected": e.get("expected_live"), "attempts": len(runs.get(k, []))}
    if rc is None or fx != rc:
        row["ok"] = False
        row["why"] = "not run or folder exit differs from runner rc"
    elif e.get("mutant") == "MD6" and e.get("step", "").startswith("logit"):
        row["md6_rule"] = md6_rule(e, rc)
        row["b_arm"] = b_arm(e)
        row["ok"] = row["md6_rule"]["killed"]
    else:
        row["ok"] = rc == e.get("expected_live")
    rows.append(row)
    if not row["ok"]:
        problems.append(k)

summary = {
    "seal": SEAL,
    "base": {"n": len(base), "ok": sum(r["ok"] for r in rows if r["group"] == "base")},
    "mutants": {"n": len(groups["mutants"]), "ok": sum(r["ok"] for r in rows if r["group"] == "mutant")},
    "md6_logit": {"n": sum("md6_rule" in r for r in rows),
                  "killed_exit1": sum(r.get("md6_rule", {}).get("how") == "exit 1" for r in rows),
                  "killed_exit2_cuda_append_pitched": sum(r.get("md6_rule", {}).get("killed", False)
                                                          and r["md6_rule"]["how"] == "exit 2" for r in rows),
                  "b_arm_tracebacks": sum(r.get("b_arm", {}).get("tracebacks", 0) for r in rows)},
    "problems": problems,
    "rows": rows,
}
json.dump(summary, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
for r in rows:
    if r["group"] == "mutant" and "md6_rule" not in r:
        print(r["line"], r["rc"], r["expected"], r["ok"])
print("exceptions:", sorted({r["md6_rule"].get("exception", "") for r in rows if "md6_rule" in r}))
