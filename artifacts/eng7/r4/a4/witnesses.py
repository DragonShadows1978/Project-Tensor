"""A4 placement, fixed-order reference and same-call-form accuracy witnesses."""
import ctypes as C
import hashlib
import math

import numpy as np

DIMS = (64, 96, 128)
COUNTS = (1, 7, 257, 65536, 131072, 262144)
N = COUNTS[-1]
SEED = 20261201
SCALE = C.c_float(0.08838834764831845).value
SHIFT = 12345
L = 700
Z = 0.8416212335729143
BUDGET = 128 * 1024 * 1024
VP = C.c_void_p


def digest(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def fixed_pairs():
    # ENG7REV (2026) witness operands and truncation to BF16 high words.
    rng = np.random.default_rng(SEED)
    for d in DIMS:
        def words():
            row = rng.standard_normal((N, d)).astype(np.float32) * 3.0
            return (row.view(np.uint32) >> 16).astype(np.uint16)
        yield d, words(), words()


def f32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def reference(lib, q, k, d):
    function = lib.eng7_host
    function.argtypes = [VP, VP, VP, C.c_int, C.c_int, C.c_float]
    function.restype = None
    out = np.empty(len(q), np.float32)
    function(q.ctypes.data, k.ctypes.data, out.ctypes.data, len(q), d, SCALE)
    return out


def exact64(q, k):
    out = np.empty(len(q), np.float64)
    for start in range(0, len(q), 16384):
        part = slice(start, start + 16384)
        out[part] = (f32(q[part]).astype(np.float64) * f32(k[part])).sum(1) * SCALE
    return out


def errors(score, exact):
    delta = np.abs(score.astype(np.float64) - exact)
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite dot")
    return {"max_abs": float(np.max(delta)), "mean_abs": float(np.mean(delta))}


def structure(d):
    valid = L * (L + 1)
    capacity = math.ceil(math.erfc(Z / math.sqrt(2)) * valid)
    bytes_per_pair = 4 * d + 4
    old_cap = min(262144, BUDGET // bytes_per_pair)
    if capacity * bytes_per_pair > BUDGET:
        raise ValueError("W1 must use sparse refine")
    return valid, capacity, old_cap


def engine_fixture(d):
    # ENG7REV (2026), near-Cantelli two-level row counts on the straddling fixture.
    q = np.zeros((1, 2, L, d), np.float32)
    q[..., 0] = 1
    k = np.zeros((1, 1, L, d), np.float32)
    counts = np.arange(L + 1) * 584 // 1000
    k[0, 0, :, 0] = np.diff(counts)
    k[0, 0, 0, 1] = 1
    counts = counts[1:].copy()
    counts[0] = 1
    v = np.random.default_rng(SEED).normal(size=(1, 1, L, 64)).astype(np.float32)
    valid, capacity, old_cap = structure(d)
    ends = np.cumsum(counts)
    first = ends[-1] + np.concatenate(([0], ends[:-1]))
    shift = int(counts[-1] - 1)
    candidates = np.flatnonzero((first - shift + counts <= old_cap) &
                                (first < old_cap) & (first + counts > old_cap))
    if len(candidates) != 1 or not 350 < candidates[0] < L - 1:
        raise ValueError(f"invalid straddle target D={d}: {candidates.tolist()}")
    target = int(candidates[0])
    cases = {"later_same_head": (1, L - 1), "other_head": (0, 350), "straddle": (0, L - 1)}
    return q, k, v, counts, target, cases, {"valid": valid, "capacity": capacity, "old_launch_cap": old_cap}


def alter(q, loc):
    changed = q.copy()
    h, i = loc
    changed[0, h, i, 0] = 0
    changed[0, h, i, 1] = 1
    return changed


def selection(w, q, k, scale, zthr, causal):
    selected = w.tc.apa_gemm_selective_debug(q, k, scale, zthr, causal)[-1]
    mask = np.empty(selected.shape, dtype=np.uint8)
    check(w.memcpy(mask.ctypes.data, selected.data_ptr(), mask.nbytes, 2), "selection mask D2H")
    return mask.astype(bool)


def pair_case(np_mask, target, info):
    counts = np_mask.sum(axis=-1, dtype=np.int64).reshape(-1)
    index = L + target
    first, count = int(counts[:index].sum()), int(counts[index])
    return dict(first_slot=first, target_pairs=count, total_selected=int(counts.sum()),
                old_launches=sorted({first // info["old_launch_cap"],
                                     (first + count - 1) // info["old_launch_cap"]}))


def w1_engine(w):
    report = {}
    for d in DIMS:
        q, k, v, counts, target, cases, info = engine_fixture(d)
        dk, dv = (w.tensor(a, "bfloat16") for a in (k, v))
        scale = d ** -0.5
        observed = {}
        base_row, base_mask = None, None
        for name, loc in (("base", None), *cases.items(), ("repeat", None)):
            dq = w.tensor(q if loc is None else alter(q, loc), "bfloat16")
            mask = selection(w, dq, dk, scale, Z, True)
            wanted = np.tile(counts, (2, 1))
            if loc is not None:
                wanted[loc] = 1
            if not np.array_equal(mask.sum(axis=-1)[0], wanted):
                raise ValueError(f"engine selection-count census disagrees at D={d} case={name}")
            w.tc.apa_gemm_selective_stats(True)
            out = w.raw(w.tc.apa_gemm_selective_attention(dq, dk, dv, scale, Z, True))[0, 1, target]
            row = pair_case(mask, target, info)
            stats = list(w.tc.apa_gemm_selective_stats(True))
            if stats != [row["total_selected"], info["valid"], 1, 0]:
                raise ValueError(f"engine statistics disagree at D={d} case={name}: {stats}")
            if not np.isfinite(f32(out)).all() or np.unique(out).size < 2:
                raise ValueError("degenerate target output")
            if base_row is None:
                base_row, base_mask = out, mask[0, 1, target]
            if not np.array_equal(base_mask, mask[0, 1, target]):
                raise ValueError("target pair set moved")
            row.update(target_digest=digest(out), differing_words=int(np.count_nonzero(base_row != out)),
                       changed_row=list(loc) if loc is not None else None, stats=stats)
            observed[name] = row
        if observed["base"]["old_launches"] != [0, 1] or observed["straddle"]["old_launches"] != [0]:
            raise ValueError(f"engine case did not cross old refine boundary at D={d}")
        if observed["base"]["total_selected"] == observed["later_same_head"]["total_selected"]:
            raise ValueError("same-head count did not move")
        if observed["base"]["first_slot"] == observed["other_head"]["first_slot"]:
            raise ValueError("other-head slot did not move")
        report[str(d)] = dict(info, target=[1, target], cases=observed)
    passed = all(not row["differing_words"] for dim in report.values() for row in dim["cases"].values())
    return dict(verdict="PLACEMENT_INVARIANT" if passed else "PLACEMENT_DEPENDENT", per_D=report)


def check(code, where):
    if code:
        raise RuntimeError(f"{where}: status {code}")


def extension(path):
    lib = C.CDLL(str(path))
    lib.eng7_refine_abi.restype = C.c_int
    if lib.eng7_refine_abi() != 1:
        raise ValueError("wrong CUDA extension ABI")
    lib.eng7_refine.argtypes = [VP, VP, VP, VP, VP, C.c_int, C.c_int, C.c_float]
    lib.eng7_refine.restype = C.c_int
    lib.eng7_cublas.argtypes = [VP, VP, VP, C.c_int, C.c_int, C.c_float, C.POINTER(C.c_int)]
    lib.eng7_cublas.restype = C.c_int
    return lib


class DevicePairs:
    def __init__(self, runtime, lib, q, k):
        self.runtime, self.lib = runtime, lib
        self.d = q.shape[1]
        sizes = (q.nbytes, k.nbytes, N * 4, N * 4, N * 4)
        self.pointers = []
        try:
            for count in sizes:
                p = VP()
                check(runtime.cudaMalloc(C.byref(p), C.c_size_t(count)), "cudaMalloc")
                self.pointers.append(p)
            self.upload(q, k)
            self.copy(self.pointers[3], np.arange(N, dtype=np.int32))
            self.copy(self.pointers[4], np.arange(1, N + 1, dtype=np.int32))
        except BaseException:
            self.close()
            raise

    def copy(self, dst, a):
        check(self.runtime.cudaMemcpy(dst, VP(a.ctypes.data), C.c_size_t(a.nbytes), 1), "cudaMemcpy H2D")

    def upload(self, q, k):
        for ptr, array in zip(self.pointers, (q, k)):
            self.copy(ptr, array)

    def launch(self, n, blas=False):
        version = C.c_int()
        if blas:
            check(self.lib.eng7_cublas(*self.pointers[:3], n, self.d, SCALE, C.byref(version)), "review cuBLAS call")
        else:
            check(self.lib.eng7_refine(*self.pointers, n, self.d, SCALE), "row refine")
        out = np.empty(n, np.float32)
        check(self.runtime.cudaMemcpy(VP(out.ctypes.data), self.pointers[2], C.c_size_t(out.nbytes), 2),
              "cudaMemcpy D2H")
        return out, version.value

    def close(self):
        for p in self.pointers:
            check(self.runtime.cudaFree(p), "cudaFree")


def word_diff(a, b):
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


def kernel(mode, cuda, probe, host=None):
    rows = {}
    for d, q, k in fixed_pairs():
        dev = DevicePairs(cuda, probe, q, k)
        try:
            out, _ = dev.launch(N)
            row = dict(q_sha256=digest(q), k_sha256=digest(k), output_sha256=digest(out))
            if mode == "w1_kernel":
                row["by_count"] = {n: word_diff(dev.launch(n)[0], out[:n]) for n in COUNTS}
                dev.upload(np.roll(q, -SHIFT, axis=0), np.roll(k, -SHIFT, axis=0))
                row["rotation_diff"] = word_diff(np.roll(dev.launch(N)[0], SHIFT), out)
                dev.upload(q, k)
                row["repeat_diff"] = word_diff(dev.launch(N)[0], out)
                row["pass"] = not (any(row["by_count"].values()) or row["rotation_diff"]) and not row["repeat_diff"]
            elif mode == "w2":
                expected = reference(host, q, k, d)
                row.update(host_sha256=digest(expected), bit_differences=word_diff(out, expected))
                row["pass"] = row["bit_differences"] == 0
            elif mode == "w3":
                blas, version = dev.launch(N, blas=True)
                exact = exact64(q, k)
                a, b = errors(out, exact), errors(blas, exact)
                row.update(engine=a, cublas=b, cublas_version=version, limit=2 * b["max_abs"])
                row["pass"] = a["max_abs"] <= row["limit"]
            else:
                raise ValueError(mode)
            rows[str(d)] = row
        finally:
            dev.close()
    success = all(row["pass"] for row in rows.values())
    if mode == "w1_kernel":
        if any(row["repeat_diff"] for row in rows.values()):
            verdict = "NONDETERMINISTIC"
        elif success:
            verdict = "PLACEMENT_INVARIANT"
        elif all(row["rotation_diff"] for row in rows.values()):
            verdict = "PLACEMENT_DEPENDENT"
        else:
            verdict = "FAIL"
    else:
        verdict = "PASS" if success else "FAIL"
    return dict(verdict=verdict, seed=SEED, pairs=N, scale=SCALE, rotation=SHIFT, per_D=rows)
