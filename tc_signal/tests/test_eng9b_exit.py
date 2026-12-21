"""ENG9-B R-S1: the exit guard is quiet when no device exists and none was asked for; every other exit failure is logged.

Prior art: CUDA Runtime error model (cudaGetDeviceCount -> cudaErrorNoDevice); CPython atexit; P1T-FIX2 N1 (this
repo). No other prior art known to me.
"""
import ctypes
import importlib.util
import json
import os
import subprocess
import sys

import pytest

SPEC = importlib.util.find_spec('tc_signal')
PKG_PARENT = os.path.dirname(os.path.dirname(SPEC.origin)) if SPEC else None
LINE = 'tc_signal: synchronize() at exit failed (RuntimeError'


def _no_device():
    try:
        rt = ctypes.CDLL('libcudart.so.12')
    except OSError:
        return True
    n = ctypes.c_int(0)
    return rt.cudaGetDeviceCount(ctypes.byref(n)) != 0 or n.value == 0


pytestmark = [pytest.mark.skipif(PKG_PARENT is None, reason='tc_signal is not importable'),
              pytest.mark.skipif(not _no_device(), reason='exit rows run only when no CUDA device is visible')]

CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import tc_signal as ts
from tc_signal import _tc_signal as _C
mode = sys.argv[2]
res = {}
if mode == 'inject':
    res['armed'] = int(_C._test_inject(['cuda:current_device']))
elif mode == 'public':
    try:
        ts.synchronize()
        res['raised'] = False
    except RuntimeError as e:
        res['raised'], res['msg'] = True, str(e)
print('RESULT ' + json.dumps(res), flush=True)
'''


def run(mode):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-c', CHILD, PKG_PARENT, mode], capture_output=True, text=True, timeout=120,
                       env=env)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith('RESULT ')]
    assert r.returncode == 0 and lines, f'rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}'
    return r, json.loads(lines[-1][7:])


def test_import_only_exit_is_quiet():
    r, _ = run('import')
    assert 'tc_signal:' not in r.stderr, r.stderr


def test_injected_exit_failure_is_still_logged():
    r, res = run('inject')
    assert res['armed'] != 0, res
    assert LINE in r.stderr and 'cudaErrorLaunchFailure' in r.stderr, r.stderr


def test_public_synchronize_still_raises_and_exit_still_logs():
    r, res = run('public')
    assert res['raised'] is True and 'cudaErrorNoDevice' in res['msg'], res
    assert LINE in r.stderr and 'cudaErrorNoDevice' in r.stderr, r.stderr
