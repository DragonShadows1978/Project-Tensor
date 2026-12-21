"""ENG9-C GC9 stand-in host time: the gc9_cost line's process sequence on the CPU host with the stand-in preloaded."""
# Prior art: none known to me beyond interleaved A/B process timing with an A/A null (ordinary benchmarking practice).
import datetime
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9c_gpu_step as step  # noqa: E402

STAND_IN = "/tmp/eng9c_standin/eng8h_fakert.so"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8h_fakert.c")


def main():
    if not os.path.exists(STAND_IN):
        os.makedirs(os.path.dirname(STAND_IN), exist_ok=True)
        subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", STAND_IN, FAKERT],
                       check=True, timeout=120)
    os.makedirs("/tmp/eng9c_gpu", exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=STAND_IN, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9c_tmp/gc9")
    os.makedirs("/tmp/eng9c_tmp/gc9", exist_ok=True)
    t0 = time.perf_counter()
    res = step.gc9(env)
    res["line_wall_s"] = time.perf_counter() - t0
    res["stand_in"] = STAND_IN
    res["what"] = ("host time only: under the stand-in a kernel launch is recorded and not executed, so these times "
                   "are the host work of forward plus backward (from_op, slot recording, the check, dispatch)")
    res["time"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(ROOT, "artifacts/eng9c/GC9_STANDIN.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("GC9 stand-in", "quiet", res["quiet_gate"]["quiet"], "median C/B", res["median_C_over_B"], "median B2/B1",
          res["median_B2_over_B1"], "line wall", round(res["line_wall_s"], 1), "complete", res["complete"])


if __name__ == "__main__":
    main()
