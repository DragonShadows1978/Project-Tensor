"""ENG8A-F5 GM0 reproduction detail: rerun the stand-in row "A1:0:1" (grad mode off at entry, the hook turns it on between
nan_to_num's grad-mode read and from_op's) on the hooked reproduction of Build I, once with Python's faulthandler and once
under gdb (batch: run, then the native backtrace of the faulting thread), GPU hidden, the stand-in preloaded.

  python3 -B -P scripts/eng8af5_gm0.py <arm>     -> artifacts/eng8a_f5/GM0_REPRODUCE_<arm>.json

Prior art: gdb batch backtraces and CPython's faulthandler (standard tools). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = {"I_hooked": "/tmp/eng8af5_repro/I_hooked/pkg", "J_hooked": "/tmp/eng8af5_repro/J_hooked/pkg"}
SO = "/tmp/eng8af5_tmp/gm0/fakert.so"


def child_src():
    text = open(os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_stand_in.py")).read()
    return text.split("CHILD_F5 = r'''", 1)[1].split("'''", 1)[0]


def main():
    arm = sys.argv[1]
    os.makedirs(os.path.dirname(SO), exist_ok=True)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", SO,
                    os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")], check=True, timeout=120)
    script = os.path.join(os.path.dirname(SO), "child_f5.py")
    with open(script, "w") as f:
        f.write(child_src())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng8af5_tmp")
    env.pop("ENG8AF5_HOOK", None)
    argv = [sys.executable, "-B", "-P", "-X", "faulthandler", script, PKG[arm], "A1:0:1"]
    p = subprocess.run(argv, env=dict(env, LD_PRELOAD=SO), capture_output=True, text=True, timeout=300)
    gdb = ["gdb", "-q", "-batch", "-ex", f"set environment LD_PRELOAD={SO}", "-ex", "set pagination off",
           "-ex", "run", "-ex", "bt 12", "--args"] + argv
    g = subprocess.run(gdb, env=env, capture_output=True, text=True, timeout=600)
    frames = [l for l in g.stdout.splitlines() if l.startswith("#")]
    rec = {"arm": arm, "pkg": PKG[arm], "row": "A1:0:1", "argv": argv,
           "faulthandler_run": {"exit": p.returncode, "stdout": p.stdout[-1500:], "stderr": p.stderr[-2500:]},
           "gdb_run": {"argv": gdb, "exit": g.returncode,
                       "signal_lines": [l for l in g.stdout.splitlines() if "signal" in l.lower()],
                       "backtrace": frames, "stdout_tail": g.stdout[-3000:]}}
    with open(os.path.join(ROOT, f"artifacts/eng8a_f5/GM0_REPRODUCE_{arm}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("faulthandler exit", p.returncode)
    print("\n".join(rec["gdb_run"]["signal_lines"] + frames[:12]))


if __name__ == "__main__":
    main()
