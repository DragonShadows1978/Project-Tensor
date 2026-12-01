"""Time only the compact EB3 and EB4 calls."""
import hashlib
import time

CELLS = {'q17': (2048, 8192, 32768), 'q4': (2048, 8192)}
MODELS = {'q17': 'Qwen3-1.7B', 'q4': 'Qwen3-4B'}
ENTRIES = ('eb3', 'eb4')
# Project-Tensor DS1PORT speed harness (2026), eight warmups and 64 timed calls.
WARMUP, REPEATS = 8, 64


def operands(tc, np, geom, length, tensor_device):
    rng = np.random.default_rng(20261130)
    shapes = ((1, geom['H'], 1, geom['D']), (1, geom['KVH'], length, geom['D']))
    inputs = [rng.standard_normal(shape, dtype=np.float32) for shape in (shapes[0], *[shapes[1]]*2)]
    tensors = tuple(tc.tensor(array, dtype='bfloat16', device=tensor_device) for array in inputs)
    return tensors, hashlib.sha256(b''.join(a.tobytes() for a in inputs)).hexdigest()


def run(key):
    from port_runtime import OUT, arm, boot, build_record, put

    entry, model, length, block = key.split('/')
    length = int(length)
    assert entry in ENTRIES and length in CELLS[model] and 1 <= int(block) <= 12
    tc, torch, np, _, common, _ = boot()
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
    for _ in range(WARMUP):
        kernel(*args, carry='row')
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(REPEATS):
        kernel(*args, carry='row')
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start)*1000/REPEATS
    put(OUT/f'{arm()}-compact-block.json', dict(entry=entry, model=model, length=length, block=int(block),
        geometry=geom, input_sha256=digest, steps=REPEATS, warmup=WARMUP, ms_per_call=ms, device=device,
        module=build_record()['module_sha256']))
