"""ENG8A-F5 GM1 forward-work receipt, a copy of scripts/eng8af4_nograd_probe.py's child (unchanged) run on Builds I, J and
J's hooked copy: CUDA launches and allocations made by nan_to_num's forward under the runtime stand-in (GPU hidden), for
an input that requires grad, one that does not, and one that does under no_grad; compared with ENG8A-F4's
RL1_FORWARD_WORK.json (Build I).

  python3 -B -P scripts/eng8af5_forward_work.py      -> artifacts/eng8a_f5/GM1_FORWARD_WORK.json

Prior art: LD_PRELOAD interposition (tests/support/eng8_fakert.c, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = {"I": os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg"), "J": os.path.join(ROOT, "tensor_cuda/build-eng8a/J/pkg"),
       "J_hooked": "/tmp/eng8af5_repro/J_hooked/pkg"}
SO = "/tmp/eng8af5_tmp/forward_work/fakert.so"


def main():
    probe = open(os.path.join(ROOT, "scripts/eng8af4_nograd_probe.py")).read()
    child = probe.split("CHILD = r'''", 1)[1].split("'''", 1)[0]
    os.makedirs(os.path.dirname(SO), exist_ok=True)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", SO,
                    os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")], check=True, timeout=120)
    res = {}
    for arm, pkg in PKG.items():
        env = dict(os.environ, LD_PRELOAD=SO, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1")
        env.pop("ENG8AF5_HOOK", None)
        p = subprocess.run([sys.executable, "-B", "-P", "-c", child, pkg], env=env, capture_output=True, text=True,
                           timeout=120)
        line = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF4NG ")]
        res[arm] = json.loads(line[-1][10:]) if line else {"error": p.returncode, "stderr": p.stderr[-1500:]}
    f4 = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/RL1_FORWARD_WORK.json")))["I"]
    cases = ("requires_grad", "no_requires_grad", "requires_grad_under_no_grad")
    cmp = {c: {"F4_receipt_I": f4[c], **{a: res[a][c] for a in PKG}} for c in cases}
    same = {a: all(res[a][c] == f4[c] for c in cases) for a in PKG}
    out = {"arms": res, "compare": cmp, "equal_to_F4_I_receipt": same,
           "verdict": "PASS" if all(same.values()) else "FAIL"}
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/GM1_FORWARD_WORK.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(cmp, indent=1), same, out["verdict"])


if __name__ == "__main__":
    main()
