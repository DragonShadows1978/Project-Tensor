"""Record the worker argv and let the lease parent visit later arms after a host stop."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PYTEST_STEPS = {'suite', 'tickets', 'status'}
NO_DEVICE = re.compile(
    r'^RuntimeError: (?:CUDA error at [^:]+: no CUDA-capable device is detected'
    r'|cudaMalloc(?:Async)? failed: no CUDA-capable device is detected'
    r'|[^\n]*cudaErrorNoDevice[^\n]*'
    r'|Found no NVIDIA driver on your system\.[^\n]*'
    r'|No CUDA GPUs are available\.?'
    r'|No CUDA-capable device is detected\.?)$', re.MULTILINE)
run = subprocess.run


def traced(argv, *args, **kwargs):
    # CPython 3.12 (Python Software Foundation, 2023), sitecustomize and subprocess.
    env = kwargs.get('env') or {}
    if 'DS1PORT_ARM' not in env:
        return run(argv, *args, **kwargs)
    trace = Path(env['DS1PORT_HOST_TRACE'])
    event = dict(arm=env['DS1PORT_ARM'], argv=argv, cwd=str(kwargs['cwd']),
                 log=Path(kwargs['stdout'].name).name)
    with (trace/'launches.jsonl').open('a') as journal:
        journal.write(json.dumps(event)+'\n')
    pytest_step = env['DS1PORT_STEP'] in PYTEST_STEPS
    if pytest_step:
        plugin_dir = str(Path(__file__).parent/'collector')
        env = dict(env, PYTEST_ADDOPTS='--collect-only', PYTEST_PLUGINS='ds1port_a7_collect',
                   PYTHONPATH=plugin_dir + os.pathsep + env['PYTHONPATH'])
        kwargs['env'] = env
    result = run(argv, *args, **kwargs)
    kwargs['stdout'].flush()
    log = Path(kwargs['stdout'].name).read_text(errors='replace')
    event['exit'] = result.returncode
    event['stop'] = log.rstrip().splitlines()[-1] if log.strip() else None
    event['no_device'] = bool(NO_DEVICE.fullmatch(event['stop'] or '')) and result.returncode == 2
    with (trace/'results.jsonl').open('a') as journal:
        journal.write(json.dumps(event)+'\n')
    if not pytest_step and event['no_device'] and env['DS1PORT_HOST_RUN_LIST'] == 'all':
        return subprocess.CompletedProcess(result.args, 0)
    return result


if os.environ.get('DS1PORT_HOST_TRACE') and '--worker' not in sys.argv:
    subprocess.run = traced
