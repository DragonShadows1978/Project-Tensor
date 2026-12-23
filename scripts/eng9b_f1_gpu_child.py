"""ENG9B-F1 GBF8 child: the modules a staged line loads and the device they see (run by eng9b_f1_gpu_step.py).

  python3 -B -P scripts/eng9b_f1_gpu_child.py <engine E package parent> <tc_signal SF package parent> <out dir>

Prior art: scripts/eng9b_gpu_child.py (round 1, copied and edited). No other prior art known to me.
"""
import hashlib
import json
import os
import sys


def attempt(f):
    try:
        return f()
    except RuntimeError as e:
        return {"raised": str(e)}


def main():
    engine, signal, out = sys.argv[1:4]
    sys.path[:0] = [engine, signal]
    import tc_signal as ts
    import tensor_cuda as tc
    os.makedirs(out, exist_ok=True)
    rec = {"modules": {n: {"path": m._C.__file__, "sha256": hashlib.sha256(open(m._C.__file__, "rb").read()).hexdigest()}
                       for n, m in (("tensor_cuda", tc), ("tc_signal", ts))},
           "build_info": attempt(ts._C.build_info), "synchronize": attempt(ts.synchronize)}
    with open(os.path.join(out, "CHILD.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("ENG9BF1_CHILD_DONE", flush=True)


if __name__ == "__main__":
    main()
