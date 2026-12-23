"""ENG9B-F1 R-B1 to R-B3: only the exit runner's own release is quiet, the absent-device test keeps the error slot, and
every device route marks the device as requested.

Prior art: CUDA Runtime error model (cudaGetDeviceCount -> cudaErrorNoDevice; the per-thread last-error slot); CPython
atexit; LD_PRELOAD interposition with ENG8-A's runtime stand-in (this repo). No other prior art known to me.
"""
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

SPEC = importlib.util.find_spec('tc_signal')
PKG_PARENT = os.path.dirname(os.path.dirname(SPEC.origin)) if SPEC else None
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
FAKERT_SRC = os.path.join(TESTS_DIR, '..', '..', 'tensor_cuda', 'tests', 'support', 'eng8_fakert.c')
CUDA_INCLUDE = next((d for d in ('/usr/local/cuda-12.6/include', '/usr/local/cuda/include')
                     if os.path.exists(os.path.join(d, 'cuda_runtime_api.h'))), None)
LINE = 'tc_signal: synchronize() at exit failed (RuntimeError'
RUNNER_LINE = 'synchronize() at exit (run by the exit runner) failed'
NO_DEVICE = 100
INSUFFICIENT_DRIVER = 35
INVALID_VALUE = 1


def _no_device():
    try:
        rt = ctypes.CDLL('libcudart.so.12')
    except OSError:
        return True
    n = ctypes.c_int(0)
    return rt.cudaGetDeviceCount(ctypes.byref(n)) != 0 or n.value == 0


pytestmark = [pytest.mark.skipif(PKG_PARENT is None, reason='tc_signal is not importable'),
              pytest.mark.skipif(not _no_device(), reason='exit rows run only when no CUDA device is visible')]

PUBLIC_IN_WINDOW = r'''
import json, os, sys, threading
import tc_signal as ts
from tc_signal import _tc_signal as _C
who, when = sys.argv[1], sys.argv[2]
go, done = threading.Event(), threading.Event()
def emit(tag, res):
    os.write(1, (tag + ' ' + json.dumps(res) + '\n').encode())
def public():
    try:
        emit('RESULT', {'raised': False, 'returned': repr(ts.synchronize())})
    except RuntimeError as e:
        emit('RESULT', {'raised': True, 'msg': str(e)})
def daemon():
    go.wait()
    public()
    done.set()
seen = []
def in_window():
    if seen:
        return
    seen.append(1)
    if who == 'reentrant':
        return public()
    go.set()
    emit('ORDERED', done.wait(60))
if who == 'daemon':
    threading.Thread(target=daemon, daemon=True).start()
if when == 'before_release':
    class Proxy:
        def __getattr__(self, n):
            if n == 'synchronize':
                in_window()
            return getattr(_C, n)
    ts._C = Proxy()
else:
    ts._RELEASE_EXIT_DIAG_S = 'not a number'
    class Stderr:
        def __init__(self, real): self.real = real
        def write(self, s):
            in_window()
            return self.real.write(s)
        def flush(self): return self.real.flush()
    sys.stderr = Stderr(sys.stderr)
'''

EXIT_ONLY = r'''
import atexit, sys, _thread
import tc_signal as ts
from tc_signal import _tc_signal as _C
if sys.argv[1] == 'interrupted':
    atexit.register(_thread.interrupt_main)
elif sys.argv[1] == 'replaced':
    class Proxy:
        def __getattr__(self, n): return getattr(_C, n)
        def synchronize(self): raise {'RuntimeError': RuntimeError, 'MemoryError': MemoryError}[sys.argv[2]]('injected')
    ts._C = Proxy()
print('RESULT {}', flush=True)
'''

SLOT = r'''
import atexit, ctypes, json, sys
import tc_signal as ts
from tc_signal import _tc_signal as _C
mode, before, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
L = ctypes.CDLL(None)
if before:
    L.eng8_arm(b'cudaMemset', 1, before)
    L.cudaMemset(0, 0, 0)
L.eng8_arm(b'cudaGetDeviceCount', 0, count)
L.eng8_arm(b'cudaGetDevice', 0, count)
res = {'before': L.cudaPeekAtLastError()}
if mode == 'noop_hook':
    atexit.unregister(_C._exit_hook_runner)
    _C._exit_hook_runner(lambda: None)
    res['after'] = L.cudaPeekAtLastError()
print('RESULT ' + json.dumps(res), flush=True)
'''

ROUTE = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[2])
import tc_signal as ts
from tc_signal import _tc_signal as C
from tcs_producer import Producer
class Base:
    def __init__(self, address): self.address, self.device = address, type('D', (), {'index': 0})
    def data_ptr(self): return self.address
    def element_size(self): return 4
_next = [1 << 32]
def P(*shape):
    _next[0] += 1 << 24
    return Producer(Base(_next[0]), shape)
KEEP = []
def keep(values):
    KEEP.append(values)
    return values
def K(*shape):
    return keep(P(*shape)._export(False))
def tensors():
    import numpy as np, tensor_cuda as tc
    out = [tc._C.tensor(np.ones(s, dtype=np.float32), 'cuda', False) for s in ((1, 1, 4), (1, 1, 2), (1, 1, 3))]
    L = ctypes.CDLL(None)
    for name in (b'cudaGetDevice', b'cudaGetDeviceCount', b'cudaEventCreateWithFlags'):
        L.eng8_arm(name, 0, 100)
    return out
AT = (1, 0, 0, 0, 1, 1)
ROUTES = {
    'conv1d_plan': lambda: C.conv1d_plan(P(1, 1, 4), P(1, 1, 1), None, 1, 0, 0, 1, 1),
    'conv1d_run': lambda: C.conv1d_run(*keep(C.conv1d_plan(P(1, 1, 4), P(1, 1, 1), None, 1, 0, 0, 1, 1))[:3], P(1, 1, 4), None, 1, 0, 0, 1, 1),
    'conv_transpose1d_plan': lambda: C.conv_transpose1d_plan(P(1, 1, 4), P(1, 1, 1), None, 1, 0, 0, 0, 1, 1),
    'conv_transpose1d_run': lambda: C.conv_transpose1d_run(*keep(C.conv_transpose1d_plan(P(1, 1, 4), P(1, 1, 1), None, 1, 0, 0, 0, 1, 1))[:3], P(1, 1, 4), 1, 0, 0, 0, 1, 1),
    '_conv_backward_run': lambda: C._conv_backward_run(False, P(1, 1, 4), P(1, 1, 2), P(1, 1, 3), P(1, 1, 4), None, None, None, None, AT),
    '_conv_backward_config': lambda: C._conv_backward_config(0),
    'fp32_divide_probe': lambda: C.fp32_divide_probe(P(4), P(4), P(4)),
    'cublas_config': lambda: C.cublas_config(0),
    'build_info': lambda: C.build_info(),
    'synchronize': lambda: C.synchronize(),
    'lstm_plan': lambda: C.lstm_plan(P(2, 1, 3), P(1, 8, 3), P(1, 8, 2), None, None, None, 2, 0),
    'lstm_run': lambda: C.lstm_run(*keep(C.lstm_plan(P(2, 1, 3), P(1, 8, 3), P(1, 8, 2), None, None, None, 2, 0))[:6], P(2, 1, 1, 2), P(1, 1, 2), P(1, 1, 2), P(24), 2, 0),
    'lstm_cublas_config': lambda: C.lstm_cublas_config(0),
    'instance_norm1d_plan': lambda: C.instance_norm1d_plan(P(1, 2, 4), None, None, 1e-5),
    'instance_norm1d_run': lambda: C.instance_norm1d_run(K(1, 2, 4), None, None, P(1, 2, 4), 1e-5),
    'layer_norm_plan': lambda: C.layer_norm_plan(P(2, 4), None, None, -1, 1e-5),
    'layer_norm_run': lambda: C.layer_norm_run(K(2, 4), None, None, P(2, 4), -1, 1e-5),
    'group_norm_plan': lambda: C.group_norm_plan(P(1, 2, 4), 1, None, None, 1e-5),
    'group_norm_run': lambda: C.group_norm_run(K(1, 2, 4), 1, None, None, P(1, 2, 4), 1e-5),
    'upsample_nearest1d_plan': lambda: C.upsample_nearest1d_plan(P(1, 1, 4), 2),
    'upsample_nearest1d_run': lambda: C.upsample_nearest1d_run(K(1, 1, 4), P(1, 1, 8), 2),
    'reflection_pad1d_plan': lambda: C.reflection_pad1d_plan(P(1, 1, 4), 1, 1),
    'reflection_pad1d_run': lambda: C.reflection_pad1d_run(K(1, 1, 4), P(1, 1, 6), 1, 1),
    'rint_plan': lambda: C.rint_plan(P(4)),
    'rint_run': lambda: C.rint_run(K(4), P(4)),
    '_test_rint_then_raise': lambda: C._test_rint_then_raise(K(4), P(4)),
    'py:conv1d_backward': lambda: ts.conv1d_backward(*tensors()),
    'py:conv_transpose1d_backward': lambda: ts.conv_transpose1d_backward(*(lambda x, w, g: (g, w, x))(*tensors())),
}
try:
    ROUTES[sys.argv[1]]()
    res = {'raised': False}
except Exception as e:
    res = {'raised': True, 'type': type(e).__name__, 'msg': str(e)}
print('RESULT ' + json.dumps(res), flush=True)
'''
ROUTE_NAMES = [ln.split("'")[1] for ln in ROUTE.splitlines() if ln.startswith("    '")]
NEEDS_NO_DEVICE_CALL = {n for n in ROUTE_NAMES if n.endswith('_plan')}


def child(script, *args, pkg=None, path=(), preload=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join([pkg or PKG_PARENT, *path]))
    env.pop('LD_PRELOAD', None)
    if preload:
        env['LD_PRELOAD'] = preload
    r = subprocess.run([sys.executable, '-B', '-P', '-c', script, *map(str, args)], capture_output=True, text=True,
                       timeout=120, env=env)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith('RESULT ')]
    assert r.returncode == 0 and lines, f'rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}'
    return r, json.loads(lines[-1][7:])


def build_fakert(directory):
    so = os.path.join(str(directory), 'eng8_fakert.so')
    subprocess.run(['gcc', '-O1', '-fPIC', '-shared', '-I' + CUDA_INCLUDE, '-o', so, FAKERT_SRC], check=True, timeout=120)
    return so


@pytest.fixture(scope='module')
def fakert(tmp_path_factory):
    if CUDA_INCLUDE is None or shutil.which('gcc') is None or not os.path.exists(FAKERT_SRC):
        pytest.skip('the runtime stand-in cannot be built here')
    return build_fakert(tmp_path_factory.mktemp('eng9b_f1_fakert'))


@pytest.mark.parametrize('when', ['before_release', 'after_release'])
@pytest.mark.parametrize('who', ['daemon', 'reentrant'])
def test_public_synchronize_raises_inside_the_exit_window(who, when):
    r, res = child(PUBLIC_IN_WINDOW, who, when)
    assert who == 'reentrant' or 'ORDERED true' in r.stdout, r.stdout
    assert res['raised'] is True and 'cudaErrorNoDevice' in res['msg'], res
    if when == 'after_release':
        assert LINE not in r.stderr and '_RELEASE_EXIT_DIAG_S' in r.stderr, r.stderr


@pytest.mark.parametrize('how', ['plain', 'interrupted'])
def test_the_exit_runners_own_release_is_quiet(how):
    r, _ = child(EXIT_ONLY, how)
    assert LINE not in r.stderr and RUNNER_LINE not in r.stderr and 'CUDA' not in r.stderr, r.stderr


@pytest.mark.parametrize('kind', ['RuntimeError', 'MemoryError'])
def test_the_exit_hook_calls_a_replaced_synchronize(kind):
    r, _ = child(EXIT_ONLY, 'replaced', kind)
    assert f'tc_signal: synchronize() at exit failed ({kind}: injected)' in r.stderr, r.stderr
    assert ('called again after the close' in r.stderr) == (kind == 'MemoryError'), r.stderr


def test_a_slot_error_from_before_the_exit_is_reported(fakert):
    r, res = child(SLOT, 'exit', INVALID_VALUE, NO_DEVICE, preload=fakert)
    assert res['before'] == INVALID_VALUE, res
    assert LINE in r.stderr and 'cudaErrorInvalidValue' in r.stderr, r.stderr


def test_an_absent_device_code_the_probe_replaced_is_not_quiet(fakert):
    r, res = child(SLOT, 'exit', INSUFFICIENT_DRIVER, NO_DEVICE, preload=fakert)
    assert res['before'] == INSUFFICIENT_DRIVER and LINE in r.stderr, (res, r.stderr)


@pytest.mark.parametrize('before', [0, NO_DEVICE])
def test_exit_is_quiet_with_a_clean_or_absent_device_slot(fakert, before):
    r, res = child(SLOT, 'exit', before, NO_DEVICE, preload=fakert)
    assert res['before'] == before and 'tc_signal:' not in r.stderr, (res, r.stderr)


@pytest.mark.parametrize('count', [NO_DEVICE, INSUFFICIENT_DRIVER])
def test_the_absent_device_test_leaves_a_clean_slot_clean(fakert, count):
    _, res = child(SLOT, 'noop_hook', 0, count, preload=fakert)
    assert res == {'before': 0, 'after': 0}, res


@pytest.mark.parametrize('route', ROUTE_NAMES)
def test_exit_is_not_quiet_after_a_device_route(route, request):
    path, preload = (), None
    if route.startswith('py:'):
        spec = importlib.util.find_spec('tensor_cuda')
        if spec is None:
            pytest.skip('tensor_cuda is not importable')
        path, preload = (os.path.dirname(os.path.dirname(spec.origin)),), request.getfixturevalue('fakert')
    r, res = child(ROUTE, route, TESTS_DIR, path=path, preload=preload)
    if route not in NEEDS_NO_DEVICE_CALL:
        assert res['raised'] and ('NoDevice' in res['msg'] or 'cudaError 100' in res['msg']), res
    assert LINE in r.stderr and 'cudaErrorNoDevice' in r.stderr, r.stderr
