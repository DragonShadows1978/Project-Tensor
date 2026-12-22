"""ENG9B-REV2 independent adversarial probes for Questions 1-5 on scratch copies of SB, SE, SF, and engine E.

Prior art: CUDA 12.6 Runtime error-slot semantics; CPython atexit and daemon-thread lifecycle; ENG8-A LD_PRELOAD
stand-in (this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

SCR = "/tmp/eng9brev2_scratch"
SB_PKG = f"{SCR}/pkgs/SB/pkg"
SE_PKG = f"{SCR}/pkgs/SE/pkg"
SF_PKG = f"{SCR}/pkgs/SF/pkg"
E_PKG = f"{SCR}/pkgs/E/pkg"
SUP_DIR = f"{SCR}/tests_support"
FAKERT_SO = f"{SCR}/eng8_fakert.so"
EXT_SO = f"{SCR}/rev2_ext_fakert.so"


def run_py(code, pkg=SF_PKG, preload=None, extra_args=()):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="99",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=SCR,
        PYTHONPATH=f"{pkg}:{E_PKG}:{SUP_DIR}",
    )
    env.pop("LD_PRELOAD", None)
    if preload:
        env["LD_PRELOAD"] = preload
    r = subprocess.run(
        [sys.executable, "-B", "-P", "-c", code, *map(str, extra_args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr}


def main():
    out = {}

    # 1. Deterministic barrier-ordered daemon thread calling public tc_signal.synchronize()
    #    at three points inside ExitDeviceWaitWindow:
    #    (a) before _exit_release(C), (b) during stderr write after _exit_release(C),
    #    (c) after C._exit_report_written() before raw_exit_hook_runner returns.
    daemon_code = r'''
import json, os, sys, threading
import tc_signal as ts
from tc_signal import _tc_signal as _C

point = sys.argv[1]
go, done = threading.Event(), threading.Event()

def emit(obj):
    os.write(1, (json.dumps(obj) + "\n").encode())

def worker():
    go.wait(10)
    try:
        ret = ts.synchronize()
        emit({"daemon_raised": False, "ret": repr(ret)})
    except RuntimeError as e:
        emit({"daemon_raised": True, "has_nodevice": "cudaErrorNoDevice" in str(e)})
    done.set()

threading.Thread(target=worker, daemon=True).start()
fired = []
def trigger():
    if not fired:
        fired.append(1)
        go.set()
        assert done.wait(10)

if point == "before_release":
    class P:
        def __getattr__(self, n):
            if n == "synchronize":
                trigger()
            return getattr(_C, n)
    ts._C = P()
elif point == "during_stderr":
    ts._RELEASE_EXIT_DIAG_S = "bad"
    class S:
        def __init__(self, r): self.r = r
        def write(self, s):
            trigger()
            return self.r.write(s)
        def flush(self): return self.r.flush()
    sys.stderr = S(sys.stderr)
elif point == "after_report_written":
    class P:
        def __getattr__(self, n):
            if n == "_exit_report_written":
                def wrap():
                    res = _C._exit_report_written()
                    trigger()
                    return res
                return wrap
            return getattr(_C, n)
    ts._C = P()
'''
    out["daemon_window_SF"] = {
        pt: run_py(daemon_code, pkg=SF_PKG, extra_args=(pt,))
        for pt in ("before_release", "during_stderr", "after_report_written")
    }

    # 2. absent_device_code() truth table with cudaDriverGetVersion interposed (v=0 vs v=12060)
    drv_code = r'''
import atexit, ctypes, json, sys
import tc_signal as ts
from tc_signal import _tc_signal as _C

mode, before, count, drv_rc, drv_ver = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
L = ctypes.CDLL(None)
L.rev2_set_driver_version(drv_rc, drv_ver)
if before:
    L.eng8_arm(b"cudaMemset", 1, before)
    L.cudaMemset(0, 0, 0)
if drv_rc != 0:
    # Make cudaDriverGetVersion also set slot if desired; here test clean/dirty slot around absent_device_code
    pass
L.eng8_arm(b"cudaGetDeviceCount", 0, count)
L.eng8_arm(b"cudaGetDevice", 0, count)
slot_before = L.cudaPeekAtLastError()
if mode == "noop":
    atexit.unregister(_C._exit_hook_runner)
    _C._exit_hook_runner(lambda: None)
    print(json.dumps({"slot_before": slot_before, "slot_after": L.cudaPeekAtLastError()}), flush=True)
else:
    print(json.dumps({"slot_before": slot_before}), flush=True)
'''
    both_preload = f"{EXT_SO}:{FAKERT_SO}"
    out["drv_truth_table_SF"] = {
        "noop_clean_drv0": run_py(drv_code, SF_PKG, both_preload, ("noop", 0, 35, 0, 0)),
        "exit_clean_drv0_quiet": run_py(drv_code, SF_PKG, both_preload, ("exit", 0, 35, 0, 0)),
        "exit_slot35_drv0_quiet": run_py(drv_code, SF_PKG, both_preload, ("exit", 35, 35, 0, 0)),
        "noop_clean_drv12060": run_py(drv_code, SF_PKG, both_preload, ("noop", 0, 35, 0, 12060)),
        "exit_clean_drv12060_loud": run_py(drv_code, SF_PKG, both_preload, ("exit", 0, 35, 0, 12060)),
        "exit_slot35_drv12060_loud": run_py(drv_code, SF_PKG, both_preload, ("exit", 35, 35, 0, 12060)),
    }

    # 3. Device-present parity across SB, SE, SF under stand-in (cudaGetDeviceCount -> 0, n=2)
    dev_present_code = r'''
import ctypes, json, sys
import tc_signal as ts
from tc_signal import _tc_signal as C
from tcs_producer import Producer

case = sys.argv[1]
L = ctypes.CDLL(None)

class Base:
    def __init__(self, address):
        self.address = address
        self.device = type("D", (), {"index": 0})
        self.freed = 0
    def data_ptr(self): return self.address
    def element_size(self): return 4

if case == "import_only":
    print("OK", flush=True)
elif case == "public_sync":
    ret = ts.synchronize()
    print(json.dumps({"ret": repr(ret)}), flush=True)
elif case in ("pending_release_at_exit", "pending_fail_at_exit"):
    b1, b2 = Base(0x10000000), Base(0x20000000)
    p1, p2 = Producer(b1, (4,)), Producer(b2, (4,))
    xc, _ = C.rint_plan(p1)
    C.rint_run(xc, p2)
    if case == "pending_fail_at_exit":
        C._test_inject(["cuda:sync"])
    print(json.dumps({"pending_before_exit": C.pending_stats()["entries"]}), flush=True)
elif case == "prior_slot_error_no_op":
    L.eng8_arm(b"cudaMemset", 1, 1)
    L.cudaMemset(0, 0, 0)
    print(json.dumps({"slot": L.cudaPeekAtLastError()}), flush=True)
'''
    out["device_present_parity"] = {}
    for case in ("import_only", "public_sync", "pending_release_at_exit", "pending_fail_at_exit", "prior_slot_error_no_op"):
        out["device_present_parity"][case] = {
            arm: run_py(dev_present_code, pkg, both_preload, (case,))
            for arm, pkg in (("SB", SB_PKG), ("SE", SE_PKG), ("SF", SF_PKG))
        }

    # 4. Pure host-validation refusals (0 CUDA calls) keep exit quiet under R-S1 (a)
    host_refusal_code = r'''
import json, sys
import numpy as np
import tensor_cuda as tc
import tc_signal as ts
from tc_signal import _tc_signal as C

which = sys.argv[1]
raised = None
try:
    if which == "scratch_ok":
        C._conv_backward_scratch(False, [1, 1, 4], [1, 1, 2], [1, 1, 3], [1, 0, 0, 0, 1, 1])
        raised = "ok"
    elif which == "pending_stats":
        C.pending_stats()
        raised = "ok"
    elif which == "m4_tuning":
        C.m4_tuning()
        raised = "ok"
    elif which == "conv1d_bwd_cpu_tensors":
        x = tc.tensor(np.ones((1, 1, 4), dtype=np.float32), device="cpu")
        w = tc.tensor(np.ones((1, 1, 2), dtype=np.float32), device="cpu")
        dy = tc.tensor(np.ones((1, 1, 3), dtype=np.float32), device="cpu")
        ts.conv1d_backward(x, w, dy)
    elif which == "cublas_config_bad_arg":
        C.cublas_config("bad")
    elif which == "lstm_cublas_config_bad_arg":
        C.lstm_cublas_config("bad")
    elif which == "build_info_bad_arg":
        C.build_info(0)
except Exception as e:
    raised = f"{type(e).__name__}: {e}"
print(json.dumps({"which": which, "outcome": raised}), flush=True)
'''
    out["host_non_device_paths_stay_quiet_SF"] = {
        w: run_py(host_refusal_code, SF_PKG, None, (w,))
        for w in (
            "scratch_ok",
            "pending_stats",
            "m4_tuning",
            "conv1d_bwd_cpu_tensors",
            "cublas_config_bad_arg",
            "lstm_cublas_config_bad_arg",
            "build_info_bad_arg",
        )
    }

    # 5. Injected exit error + OOM retry at exit when !device_requested() on SF
    oom_exit_code = r'''
import tc_signal as ts
from tc_signal import _tc_signal as C
C._test_inject(["cuda:current_device", "alloc:error_message"])
print("ARMED", flush=True)
'''
    out["injected_oom_at_exit_SF"] = run_py(oom_exit_code, SF_PKG)

    out_path = f"{SCR}/rev2_new_defects.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
