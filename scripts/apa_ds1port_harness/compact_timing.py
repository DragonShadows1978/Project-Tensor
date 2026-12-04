"""Time only the compact EB3 and EB4 calls."""
import hashlib
import os
from pathlib import Path
import time

CELLS = {'q17': (2048, 8192, 32768), 'q4': (2048, 8192)}
MODELS = {'q17': 'Qwen3-1.7B', 'q4': 'Qwen3-4B'}
ENTRIES = ('eb3', 'eb4')


def operands(tc, np, geom, length, tensor_device):
    rng = np.random.default_rng(20261130)
    shapes = ((1, geom['H'], 1, geom['D']), (1, geom['KVH'], length, geom['D']))
    inputs = [rng.standard_normal(shape, dtype=np.float32) for shape in (shapes[0], *[shapes[1]]*2)]
    tensors = tuple(tc.tensor(array, dtype='bfloat16', device=tensor_device) for array in inputs)
    return tensors, hashlib.sha256(b''.join(a.tobytes() for a in inputs)).hexdigest()


def measure(call, synchronize, repeats, warmup_min_ms, sub_loops):
    # Project-Tensor DS1PORT A6.1 (2026), synchronized wall time with A14's warmup and sub-loops.
    batch = repeats // sub_loops
    warmup_calls = 0
    warmup_ms = 0.0
    start = time.perf_counter()
    while warmup_ms < warmup_min_ms:
        for _ in range(batch):
            call()
        synchronize()
        warmup_calls += batch
        warmup_ms = (time.perf_counter() - start) * 1000

    synchronize()
    sub_ms = []
    for _ in range(sub_loops):
        start = time.perf_counter()
        for _ in range(batch):
            call()
        synchronize()
        sub_ms.append((time.perf_counter() - start) * 1000)
    return dict(steps=repeats, warmup=warmup_calls, warmup_calls=warmup_calls, warmup_ms=warmup_ms,
                sub_ms=sub_ms, ms_per_call=sum(sub_ms)/repeats)


def diagnostics():
    # Linux procfs (1992; proc_pid_stat(5), proc_loadavg(5)), sampled at the A14r3 boundaries.
    cpu = loadavg = None
    try:
        cpu = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[36])
    except (OSError, IndexError, ValueError):
        pass
    try:
        loadavg = Path('/proc/loadavg').read_text().strip()
    except OSError:
        pass
    return dict(cpu=cpu, loadavg=loadavg)


def run(key, role, registration):
    from port_runtime import OUT, arm, boot, build_record, put

    entry, model, length, block, *variant = key.split('/')
    length = int(length)
    tri = variant == ['tri']
    limit = registration['tri_blocks'] if tri else registration['blocks']
    assert entry in ENTRIES and length in CELLS[model] and 1 <= int(block) <= limit
    tc, torch, np, _, common, _ = boot()
    start = diagnostics() if tri else None
    device = torch.cuda.get_device_name(0)
    assert '4070 SUPER' in device
    geom = common.GEOM[MODELS[model]]
    (q, k, v), digest = operands(tc, np, geom, length, 'cuda')
    workspace = tc.ApaSpq1Workspace(k, length, fmt='tq4')
    args = (q, k, v, workspace, geom['D']**-.5, common.T.DELTA)
    if entry == 'eb4':
        vi, vs = tc.apa_eb2b_quantize(v)
        fraction = common.T.TK8_CAPTURED[MODELS[model]][min(common.T.TK8_CAPTURED[MODELS[model]])]
        args = (*args[:3], vi, vs, *args[3:], fraction)
    kernel = getattr(tc, f'apa_{entry}')
    def call():
        kernel(*args, carry='row')

    repeats = registration['repeats'][f'{entry}/{model}/{length}']
    timing = measure(call, torch.cuda.synchronize, repeats, registration['warmup_min_ms'], registration['sub_loops'])
    extra = dict(diagnostics=dict(start=start, end=diagnostics())) if tri else {}
    name = '-'.join(filter(None, (arm(), role, 'compact-block.json')))
    put(OUT/name, dict(entry=entry, model=model, length=length, block=int(block), geometry=geom,
        input_sha256=digest, device=device, module=build_record()['module_sha256'], role=role, pid=os.getpid(),
        **timing, **extra))
