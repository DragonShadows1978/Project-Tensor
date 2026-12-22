"""ENG9B-REV1 CPU probes P1-P3 for tc_signal R-S1 exit guard (CUDA_VISIBLE_DEVICES=99).
Prior art: CUDA 12.6 Runtime error-slot semantics (cudaPeekAtLastError / cudaGetLastError); CPython atexit and daemon
thread shutdown. No other prior art known to me.
"""
import ctypes
import json
import os
import subprocess
import sys

SE_PKG = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/build-eng9b/SE/pkg"
TC_PKG = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/build-eng9b/E/pkg"
FAKERT_SRC = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tests/support/eng8_fakert.c"
FAKERT_SO = "/mnt/ForgeRealm/tmp/eng9bf1_probe/eng8_fakert.so"


def run_child(code, extra_env=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/mnt/ForgeRealm/tmp/eng9bf1_probe", PYTHONPATH=f"{SE_PKG}:{TC_PKG}")
    if extra_env:
        env.update(extra_env)
    r = subprocess.run([sys.executable, "-B", "-P", "-c", code], env=env,
                       capture_output=True, text=True, timeout=60)
    return {"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr}


# P1a: Measure real libcudart.so.12 error-slot transitions with CUDA_VISIBLE_DEVICES=99
p1a = run_child(r'''
import ctypes, json
rt = ctypes.CDLL("libcudart.so.12")
s0 = rt.cudaPeekAtLastError()
rc_ver = rt.cudaRuntimeGetVersion(None)
s1 = rt.cudaPeekAtLastError()
n = ctypes.c_int(0)
rc_cnt = rt.cudaGetDeviceCount(ctypes.byref(n))
s2 = rt.cudaPeekAtLastError()
s3 = rt.cudaGetLastError()
s4 = rt.cudaPeekAtLastError()
print(json.dumps({"before_any": s0, "cudaRuntimeGetVersion_NULL": rc_ver, "slot_after_ver": s1,
                  "cudaGetDeviceCount": rc_cnt, "slot_after_cnt": s2, "get_last": s3, "slot_after_get": s4}))
''')

# P1b: Pre-existing cudaErrorInvalidValue (1) in thread slot before exit vs before explicit synchronize()
p1b_exit = run_child(r'''
import ctypes
import tc_signal as ts
rt = ctypes.CDLL("libcudart.so.12")
rc = rt.cudaRuntimeGetVersion(None)
slot = rt.cudaPeekAtLastError()
print(f"rc={rc} slot_before_exit={slot}", flush=True)
''')

p1b_explicit_sync = run_child(r'''
import ctypes
import tc_signal as ts
rt = ctypes.CDLL("libcudart.so.12")
rc = rt.cudaRuntimeGetVersion(None)
slot = rt.cudaPeekAtLastError()
try:
    ts.synchronize()
except RuntimeError as e:
    print(f"explicit_sync_raised={e}", flush=True)
''')

# P2a: Daemon thread calling public tc_signal.synchronize() during normal interpreter exit
p2a_daemon = run_child(r'''
import json, sys, threading, time
import tc_signal as ts

sys.setswitchinterval(1e-6)
results = []
stop = False

def daemon_worker():
    # Spin lightly in Python until main starts exiting, then call public ts.synchronize()
    while not stop:
        pass
    for _ in range(50):
        try:
            ret = ts.synchronize()
            results.append(("RETURNED_SUCCESS", repr(ret)))
            # Print immediately to fd 1 so we observe it before process exit
            import os
            os.write(1, b"DAEMON_SYNC_RETURNED_NONE\n")
            return
        except RuntimeError as e:
            results.append(("RAISED", str(e)[:60]))

t = threading.Thread(target=daemon_worker, daemon=True)
t.start()
# Trigger stop via an atexit callback registered AFTER tc_signal (so it runs right BEFORE _exit_hook_runner)
import atexit
def release_daemon():
    global stop
    stop = True
atexit.register(release_daemon)
''')

# P2b: Deterministic call to public tc_signal.synchronize() while ExitDeviceWaitWindow is open (via stderr wrapper)
p2b_reentrant = run_child(r'''
import os, sys
import tc_signal as ts

# Force _release_pending_at_exit to write one knob-warning line to sys.stderr while inside ExitDeviceWaitWindow
ts._RELEASE_EXIT_DIAG_S = "not_a_float"

class StderrObserver:
    def __init__(self, real):
        self.real = real
        self.tested = False
    def write(self, s):
        if not self.tested:
            self.tested = True
            try:
                ret = ts.synchronize()
                os.write(1, f"PUBLIC_SYNC_DURING_EXIT_RETURNED={ret!r}\n".encode())
            except RuntimeError as e:
                os.write(1, f"PUBLIC_SYNC_DURING_EXIT_RAISED={e}\n".encode())
        return self.real.write(s)
    def flush(self):
        return self.real.flush()

sys.stderr = StderrObserver(sys.stderr)
''')

# P3a: Non-marking C++ entry points (_conv_backward_config, cublas_config, lstm_cublas_config, build_info)
p3a_entries = {}
for expr in ["_C._conv_backward_config(0)", "_C.cublas_config(0)", "_C.lstm_cublas_config(0)", "_C.build_info()"]:
    p3a_entries[expr] = run_child(f'''
import tc_signal as ts
from tc_signal import _tc_signal as _C
try:
    {expr}
    print("OK", flush=True)
except Exception as e:
    print("RAISED", type(e).__name__, str(e), flush=True)
''')

# Compile eng8_fakert.so in /mnt/ForgeRealm/tmp/eng9bf1_probe for P3b & P3c
subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include",
                "-o", FAKERT_SO, FAKERT_SRC], check=True, timeout=60)

# P3b: absent_device_code() leaving cudaErrorNoDevice in the thread's error slot when hook doesn't call synchronize
p3b_slot_dirty = run_child(r'''
import ctypes, json
import tc_signal as ts
from tc_signal import _tc_signal as _C
import atexit
atexit.unregister(_C._exit_hook_runner)
L = ctypes.CDLL(None)
L.eng8_arm(b"cudaGetDeviceCount", 1, 100)  # 100 = cudaErrorNoDevice
slot_before = L.cudaPeekAtLastError()
_C._exit_hook_runner(lambda: "noop")
slot_after = L.cudaPeekAtLastError()
print(json.dumps({"slot_before": slot_before, "slot_after": slot_after}), flush=True)
''', extra_env={"LD_PRELOAD": FAKERT_SO})

# P3c: conv1d_backward failing at _current_cuda_device() (cudaErrorNoDevice), leaving slot dirty and g_device_requested=false
p3c_conv_bwd = run_child(r'''
import ctypes, json
import numpy as np
import tensor_cuda as tc
import tc_signal as ts
L = ctypes.CDLL(None)
x = tc._C.tensor(np.ones((1, 1, 4), dtype=np.float32), "cuda", False)
w = tc._C.tensor(np.ones((1, 1, 2), dtype=np.float32), "cuda", False)
dy = tc._C.tensor(np.ones((1, 1, 3), dtype=np.float32), "cuda", False)
L.cudaGetLastError()
# Arm cudaGetDevice to fail with cudaErrorNoDevice (100) from now on, and cudaGetDeviceCount too
L.eng8_arm(b"cudaGetDevice", 0, 100)
L.eng8_arm(b"cudaGetDeviceCount", 0, 100)
try:
    ts.conv1d_backward(x, w, dy)
except RuntimeError as e:
    print("CONV1D_BWD_RAISED:", str(e), flush=True)
print("SLOT_AFTER_CONV1D_BWD:", L.cudaPeekAtLastError(), flush=True)
''', extra_env={"LD_PRELOAD": FAKERT_SO})

out = {
    "p1a": p1a,
    "p1b_exit": p1b_exit,
    "p1b_explicit_sync": p1b_explicit_sync,
    "p2a_daemon": p2a_daemon,
    "p2b_reentrant": p2b_reentrant,
    "p3a_entries": p3a_entries,
    "p3b_slot_dirty": p3b_slot_dirty,
    "p3c_conv_bwd": p3c_conv_bwd,
}
print(json.dumps(out, indent=2))
