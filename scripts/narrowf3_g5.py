"""NARROW-F3 L2: evaluate NARROW-I1's G5 (ii) once against artifacts/narrowf2/gpu (usage: narrowf3_g5.py <out.json>)."""
# Prior art: none known to me.
import hashlib
import json
import os
import subprocess
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "a8ff126a8"
TREE = "tensor_cuda/build-narrowf2/G/src_root/tensor_cuda"
FULL = "artifacts/narrowf3/G5_MODELS_G.json"


def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, timeout=120)
    return r.stdout.decode().strip() if r.returncode == 0 else None


def blob(path):
    data = open(os.path.join(ROOT, path), "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def base_module():
    mod = types.ModuleType("narrowi1_models_base")
    mod.__file__ = os.path.join(ROOT, "scripts/narrowi1_models.py")
    exec(compile(git("show", f"{BASE}:scripts/narrowi1_models.py"), mod.__file__, "exec"), mod.__dict__)
    return mod


def main():
    out = sys.argv[1]
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowi1_models.py"), TREE, FULL],
                       cwd=ROOT, capture_output=True, text=True, timeout=1200)
    full = json.load(open(os.path.join(ROOT, FULL)))
    base = base_module()
    i1 = json.loads(git("show", f"{BASE}:artifacts/narrowi1/G5_MODELS_E.json"))
    i1_pred = {g["model"]: g["predicted_B_effect"] for g in i1["gpu_fit_comparison"]}
    rows = []
    for g in full["gpu_fit_comparison"]:
        mid, line = g["model"], g["line"].lower()
        vp = f"artifacts/narrowf2/gpu/{line}/VERDICT.json"
        committed = git("rev-parse", f"{BASE}:{vp}")
        v = json.load(open(os.path.join(ROOT, vp)))
        _, _, _, mk, eff = base.MODELS[mid]
        base_pred = eff(mk(base.GPU_FIT[mid][1]))
        rows.append({"case": mid, "line": line, "value": g["value"], "predicted_effect": g.get("predicted_B_effect"),
                     "observed_effect": g.get("observed_B_effect"), "status": g["status"],
                     "reproduced": g["status"] == "reproduced",
                     "prediction_at_base_model": base_pred,
                     "prediction_unchanged_from_base": base_pred == g.get("predicted_B_effect"),
                     "prediction_in_NARROW_I1_receipt": i1_pred.get(mid),
                     "line_verdict_predicted_B_effect": v.get("predicted_B_effect"),
                     "line_verdict_status": v.get("status"),
                     "verdict_file": vp, "verdict_blob_matches_commit": committed == blob(vp),
                     "verdict_blob": committed})
    res = {"evaluated_once": True, "tree": TREE, "models_exit": r.returncode, "full_receipt": FULL,
           "reads": "artifacts/narrowf2/gpu/<line>/VERDICT.json (committed at 3d5f1472e, unchanged at a8ff126a8)",
           "ii_status": full["ii_status"], "i_all_pass": full["i_all_pass"], "rows": rows,
           "reproduced": [x["case"] for x in rows if x["reproduced"]],
           "not_reproduced": [x["case"] for x in rows if not x["reproduced"]],
           "every_prediction_unchanged": all(x["prediction_unchanged_from_base"] for x in rows),
           "every_verdict_is_the_committed_file": all(x["verdict_blob_matches_commit"] for x in rows),
           "models_stdout_tail": r.stdout[-1500:]}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for x in rows:
        print(x["case"], "predicted", x["predicted_effect"], "observed", x["observed_effect"], x["status"],
              "I1 receipt", x["prediction_in_NARROW_I1_receipt"], "unchanged", x["prediction_unchanged_from_base"])
    print("ii", res["ii_status"], "i_all_pass", res["i_all_pass"], "committed", res["every_verdict_is_the_committed_file"])


if __name__ == "__main__":
    main()
