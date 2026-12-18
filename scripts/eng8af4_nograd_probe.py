"""ENG8A-F4 R-L1 receipt: CUDA launches made by nan_to_num's forward under the runtime stand-in (GPU hidden), for an input
that requires grad, one that does not, and one that does under no_grad, on Builds H and I.

  python3 -B -P scripts/eng8af4_nograd_probe.py      -> artifacts/eng8a_f4/RL1_FORWARD_WORK.json

Prior art: LD_PRELOAD interposition (tests/support/eng8_fakert.c, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_launch", "eng8_alloc"):
    getattr(L, n).restype = ctypes.c_ulong
out = {"module": tc._C.__file__}
for case in ("requires_grad", "no_requires_grad", "requires_grad_under_no_grad"):
    x = tc.tensor(np.array([1.0, np.nan, 2.0], np.float32), device="cuda", requires_grad=case != "no_requires_grad")
    L.eng8_reset()
    if case == "requires_grad_under_no_grad":
        with tc.no_grad():
            y = x.nan_to_num()
    else:
        y = x.nan_to_num()
    out[case] = {"launches": L.eng8_launch(0), "allocs": L.eng8_alloc(0), "y_requires_grad": y.requires_grad}
print("ENG8AF4NG " + json.dumps(out))
'''


def main():
    so = "/tmp/eng8af4_tmp/host_proof/fakert.so"
    res = {}
    for arm in ("H", "I"):
        env = dict(os.environ, LD_PRELOAD=so, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg")],
                           env=env, capture_output=True, text=True, timeout=120)
        line = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF4NG ")]
        res[arm] = json.loads(line[-1][10:]) if line else {"error": p.returncode, "stderr": p.stderr[-1500:]}
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/RL1_FORWARD_WORK.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
