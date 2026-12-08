"""APA-AB1-T1 common pieces: paths, create-only receipts, corpus windows, f_L table, NVML own-PID sampler, metrics.

Prior art: wikitext-2 perplexity on disjoint windows (standard HF recipe); KL/top-1/NLL next-token metrics (standard);
paired percentile bootstrap over windows (Efron 1979); NVML process queries (NVIDIA NVML API, as SP4G A7's
ResidentPeak, Project-Tensor 2026). Taken: those. Ours: the plumbing only; no new statistic.
"""
import ctypes as ct, hashlib, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
import apa_ab1_tuning as T

from port_runtime import ROOT, OUT, build_record, INPUTS

ART = OUT
BUILD = (ROOT / build_record()['module']).parent


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(p, obj):
    """Create-only JSON receipt."""
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        json.dump(obj, f, indent=1, allow_nan=False); f.write('\n')
    return p


def save_npz(p, **arrays):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise FileExistsError(p)
    with p.open('xb') as f:
        np.savez(f, **arrays)
    return p


def load_json(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ corpus
TOKENS_NPY = INPUTS / 'tokens_test.npy'


def corpus_ids():
    ids = np.load(TOKENS_NPY)
    assert ids.dtype == np.int32
    return ids


def build_corpus():
    """Tokenize wikitext-2 test once (joined with '', no special tokens) with both tokenizers; must agree."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    assert sha(T.WIKITEXT_TEST) == T.WIKITEXT_TEST_SHA256
    text = ''.join(pq.read_table(T.WIKITEXT_TEST).column('text').to_pylist())
    out = {}
    for m, path in T.MODELS.items():
        ids = AutoTokenizer.from_pretrained(path, local_files_only=True)(text, add_special_tokens=False)['input_ids']
        out[m] = np.asarray(ids, dtype=np.int32)
    a, b = out['Qwen3-1.7B'], out['Qwen3-4B']
    assert a.shape == b.shape and np.array_equal(a, b)
    return a


def windows(ctx):
    """[(window_id, start)] for a quality context. 8K windows carry one extra target token (decode mode)."""
    n = len(corpus_ids())
    if ctx == T.WIN8K:
        return [(i, i * T.WIN8K) for i in T.WIN8K_INDICES]
    if ctx == T.WIN2K:
        return [(i, i * T.WIN8K) for i in T.WIN8K_INDICES]
    if ctx == T.WIN32K:
        return [(i, i * T.WIN32K) for i in range(n // T.WIN32K)]
    raise ValueError(ctx)


def window_ids(ctx, wid):
    ids = corpus_ids()
    start = dict(windows(ctx))[wid]
    extra = 1 if ctx == T.WIN8K else 0      # decode-mode target after the last consumed token
    w = ids[start:start + ctx + extra]
    assert len(w) == ctx + extra
    return w


def window_hash(ctx, wid):
    return sha_bytes(np.ascontiguousarray(window_ids(ctx, wid)).astype(np.int64).tobytes())


# ------------------------------------------------------------------ SP-tk8 f table
def tk8_table(model, n_layers):
    """Per-layer f_L. Prior art: EB2b/EB4 registered values (Project-Tensor 2026); nearest-captured-layer fill is the
    order's rule (tie -> larger f). No prior art known to me for this fill rule beyond the order."""
    cap = T.TK8_CAPTURED[model]
    table = {0: None}
    for l in range(1, n_layers):
        best = min(abs(l - c) for c in cap)
        table[l] = max(cap[c] for c in cap if abs(l - c) == best)
    return table


# ------------------------------------------------------------------ NVML own-PID sampler
class _ProcessInfo(ct.Structure):
    _fields_ = [('pid', ct.c_uint), ('usedGpuMemory', ct.c_ulonglong), ('gpuInstanceId', ct.c_uint),
                ('computeInstanceId', ct.c_uint)]


class _Memory(ct.Structure):
    _fields_ = [('total', ct.c_ulonglong), ('free', ct.c_ulonglong), ('used', ct.c_ulonglong)]


class OwnPidPeak:
    """NVML own-PID used memory (nvmlDeviceGetComputeRunningProcesses_v3, own PID only), the single peak instrument.
    Adapted from SP4G A7 ResidentPeak (Project-Tensor 2026); here foreign processes are recorded, not fatal.
    Mutant 6 (G3) swaps the reading for the device total (nvmlDeviceGetMemoryInfo.used)."""

    def __init__(self, mutant_device_total=False):
        self.nvml = ct.CDLL('libnvidia-ml.so.1'); self.dev = ct.c_void_p()
        sig = {'nvmlInit_v2': [], 'nvmlShutdown': [],
               'nvmlDeviceGetHandleByIndex_v2': [ct.c_uint, ct.POINTER(ct.c_void_p)],
               'nvmlDeviceGetComputeRunningProcesses_v3': [ct.c_void_p, ct.POINTER(ct.c_uint), ct.POINTER(_ProcessInfo)],
               'nvmlDeviceGetMemoryInfo': [ct.c_void_p, ct.POINTER(_Memory)]}
        for name, args in sig.items():
            fn = getattr(self.nvml, name); fn.argtypes = args; fn.restype = ct.c_int
        self._chk(self.nvml.nvmlInit_v2()); self._chk(self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.dev)))
        self.mutant = mutant_device_total
        self.samples = []; self.peak = 0; self.foreign_seen = {}

    @staticmethod
    def _chk(rc):
        if rc:
            raise RuntimeError('NVML error %d' % rc)

    def processes(self):
        n = ct.c_uint(64); rows = (_ProcessInfo * 64)()
        self._chk(self.nvml.nvmlDeviceGetComputeRunningProcesses_v3(self.dev, ct.byref(n), rows))
        return [(r.pid, r.usedGpuMemory) for r in rows[:n.value]]

    def device_used(self):
        m = _Memory(); self._chk(self.nvml.nvmlDeviceGetMemoryInfo(self.dev, ct.byref(m)))
        return m.used, m.total

    def own(self):
        rows = self.processes(); pid = os.getpid()
        mine = [u for p, u in rows if p == pid]
        foreign = [(p, u) for p, u in rows if p != pid]
        if self.mutant:
            return self.device_used()[0], foreign
        if len(mine) != 1 or mine[0] == (1 << 64) - 1:
            return None, foreign
        return mine[0], foreign

    def sample(self, label, sync=True):
        if sync:
            import torch; torch.cuda.synchronize()
        v, foreign = self.own()
        for p, u in foreign:
            self.foreign_seen[str(p)] = max(self.foreign_seen.get(str(p), 0), int(u))
        rec = dict(label=label, t=time.monotonic(), own_bytes=v, foreign=[[int(p), int(u)] for p, u in foreign])
        try:
            import torch
            rec['torch_allocated'] = int(torch.cuda.memory_allocated()); rec['torch_reserved'] = int(torch.cuda.memory_reserved())
        except Exception:
            pass
        self.samples.append(rec)
        if v is not None:
            self.peak = max(self.peak, int(v))
        return v

    def result(self):
        import torch
        last = self.samples[-1] if self.samples else {}
        derived = [s['own_bytes'] - s.get('torch_reserved', 0) for s in self.samples if s['own_bytes'] is not None]
        return dict(instrument='NVML own-PID used memory (nvmlDeviceGetComputeRunningProcesses_v3)' + (' [MUTANT 6: device total]' if self.mutant else ''),
                    peak_bytes=self.peak, peak_mib=self.peak / 2 ** 20, n_samples=len(self.samples),
                    last_bytes=last.get('own_bytes'),
                    foreign_compute_processes=self.foreign_seen, contaminated=bool(self.foreign_seen),
                    torch_max_allocated=int(torch.cuda.max_memory_allocated()),
                    torch_max_reserved=int(torch.cuda.max_memory_reserved()),
                    engine_plus_context_max_derived=(max(derived) if derived else None),
                    engine_highwater_note='engine allocator has no stats API in this build; derived = NVML own-PID minus torch reserved (includes CUDA context and engine pool)',
                    samples=[[x['label'], x['own_bytes'], x.get('torch_reserved')] for x in self.samples])

    def close(self):
        self._chk(self.nvml.nvmlShutdown())


def smi_own_mib():
    """Independent own-PID reading through nvidia-smi (G2 instrument check)."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=30).stdout
    pid = os.getpid()
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) == 2 and parts[0] == str(pid):
            return int(parts[1])
    return None


# ------------------------------------------------------------------ metrics
def token_metrics(z_arm, z_ref, targets, rows=64):
    """Per-position KL(ref||arm), NLL arm, NLL ref, top-1 agreement. z_* [P,V] (bf16/fp32 cuda), targets [P] long.
    Log-softmax in fp32; the KL row sum accumulates in fp64. Amendment 002: evaluated in blocks of `rows` positions
    (memory only; bitwise identical per row: artifacts/apa_ab1/amendment_002_metrics_equivalence.json)."""
    import torch
    parts = [_token_metrics(z_arm[a:a + rows], z_ref[a:a + rows], targets[a:a + rows]) for a in range(0, z_arm.shape[0], rows)]
    return tuple(torch.cat([q[i] for q in parts]) for i in range(6))


def _token_metrics(z_arm, z_ref, targets):
    import torch
    la = torch.log_softmax(z_arm.float(), -1); lr = torch.log_softmax(z_ref.float(), -1)
    kl = (lr.exp() * (lr - la)).double().sum(-1)
    nll_a = -la.gather(1, targets[:, None])[:, 0]; nll_r = -lr.gather(1, targets[:, None])[:, 0]
    am = z_arm.float().argmax(-1); ar = z_ref.float().argmax(-1)
    return kl.float(), nll_a, nll_r, (am == ar).to(torch.uint8), am.int(), ar.int()


def bootstrap_ci(per_window_fn, n_windows, draws=T.BOOT_DRAWS, seed=T.BOOT_SEED):
    """Percentile 95% CI of a pooled statistic over windows resampled with replacement (Efron 1979)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, n_windows, n_windows)
        vals.append(per_window_fn(idx))
    vals = np.asarray(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------ layout arithmetic (registered in gate_rules.json)
GEOM = {'Qwen3-1.7B': dict(NL=28, H=16, KVH=8, D=128), 'Qwen3-4B': dict(NL=36, H=32, KVH=8, D=128)}
PER_KEY_HEAD = {  # bytes per key per KV head on layers >= 1 (layer 0 of APA arms is FLASH format, 512 B)
    'FLASH': 512, 'STD': 512, 'F32': 512,
    '2P-TQ16': 256 + 256 + 256,          # bf16 K + bf16 kq + bf16 V
    '2P-INT4': 256 + 256 + 64 + 4,       # bf16 K + bf16 V + INT4 codes (D/2 B) + fp32 scale
    'SP': 64 + 4 + 256 + 256,            # TQ4 codes + fp32 norm + bf16 K + bf16 V
    'SP-tk8': 64 + 4 + 256 + 256 + 128 + 4,   # + int8 V + fp32 V scale
}


def bytes_per_token(model, arm):
    g = GEOM[model]
    l0 = 512 if arm in T.APA_ARMS else PER_KEY_HEAD[arm]
    return g['KVH'] * (l0 + (g['NL'] - 1) * PER_KEY_HEAD[arm])
