"""Leased A02 check timings and visibility controls."""
import statistics
import time


# ENG7/PX1 (2026) shapes and B/P/P/B timing. A2 isolates the checked host round trip on resident V.
def timing(w, arm, dtype):
    from tensor_cuda import functional as F
    np = w.np
    rng = np.random.default_rng(81031)
    results = {}
    for n in sorted({base + k for base in (63, 1015) for k in (0, *w.KS)}):
        weights = w.tensor(rng.uniform(0., 1., (1, 2, n, n)).astype(np.float32), dtype)
        v = w.tensor(rng.standard_normal((1, 2, n, 64), dtype=np.float32), dtype)
        product = F._causal_pv if arm == "P" else w.tc.matmul
        w.tc.synchronize()
        probe_ns, product_ns = [], []
        for i in range(8):
            if arm == "P":
                start = time.perf_counter_ns()
                keys = w.tc._C._masked_nonfinite_keys(weights, v)
                elapsed = time.perf_counter_ns() - start
                if keys:
                    raise ValueError("finite timing fixture marked exceptional")
                if i:
                    probe_ns.append(elapsed)
            start = time.perf_counter_ns()
            out = product(weights, v)
            w.tc.synchronize()
            elapsed = time.perf_counter_ns() - start
            if i:
                product_ns.append(elapsed)
        results[str(n)] = dict(shape=v.shape, scan_ns=probe_ns, finite_pv_ns=product_ns)
    return results


def timing_report(records):
    medians = {}
    for n in records[0]:
        def median(metric, i, j):
            return statistics.median(records[i][n][metric] + records[j][n][metric])
        b = median("finite_pv_ns", 0, 3)
        p = median("finite_pv_ns", 1, 2)
        medians[n] = dict(B_pv_ns=b, P_pv_ns=p, delta_ns=p-b, delta_percent=100*(p/b-1),
                          P_scan_ns=median("scan_ns", 1, 2))
    return dict(verdict="MEASURE", order=["B", "P", "P", "B"], records=records, medians=medians,
                metric="host wall nanoseconds, resident operands, synchronous scan and completed PV",
                warmups=1, samples_per_arm_visit=7)


# IEEE 754 (2008) invalid multiply, Dao (2023) bottom-right masking. A2 checks full output words per head/channel.
def visibility(w, dtype, folder):
    from tensor_cuda import functional as F, quant
    np = w.np
    L, S = 4, 6
    q = w.tensor(np.zeros((2, 2, L, 8), np.float32), dtype)
    k = w.tensor(np.zeros((2, 2, S, 8), np.float32), dtype)
    base = np.arange(2*2*S*5, dtype=np.float32).reshape(2, 2, S, 5)
    changed = base.copy()
    cases = [(0, 0, 1, 0, np.inf), (0, 1, 4, 1, -np.inf), (1, 0, 5, 2, np.nan),
             (1, 1, 3, 3, np.inf), (1, 1, 5, 3, -np.inf)]
    for b, h, j, c, special in cases:
        changed[b, h, j, c] = special
    a, v = (w.tensor(x, dtype) for x in (base, changed))
    checks = {}
    for route in ("sdpa", "causal-softmax", "quant"):
        F.USE_FUSED_SOFTMAX = route == "causal-softmax"
        call = quant.apa_quant_attention if route == "quant" else F.scaled_dot_product_attention
        ref, got = (w.raw(call(q, k, x, is_causal=True)) for x in (a, v))
        w.save(folder, route, {"base": ref, "changed": got})
        expected = w.floats(ref, dtype).copy()
        clean = np.ones(expected.shape, bool)
        with np.errstate(invalid="ignore"):
            for b, h, j, c, special in cases:
                visible = slice(max(0, j-(S-L)), L)
                clean[b, h, visible, c] = False
                expected[b, h, visible, c] += special
        actual = w.floats(got, dtype)
        checks[route] = dict(unchanged_words=int(clean.sum()), visible_words=int((~clean).sum()),
                             clean_equal=bool(np.array_equal(ref[clean], got[clean])),
                             visible_equal=bool(np.array_equal(expected[~clean], actual[~clean], equal_nan=True)))
    weights = w.tensor(np.array([[1., 0.], [1., 0.]], np.float32), dtype)
    value = w.tensor(np.array([[3.], [np.inf]], np.float32), dtype)
    plain = w.raw(w.tc.matmul(weights, value))
    causal = w.raw(F._causal_pv(weights, value))
    w.save(folder, "ieee", dict(plain=plain, causal=causal))
    x = w.floats(causal, dtype)
    ieee = bool(np.isnan(w.floats(plain, dtype)).all() and x[0, 0] == 3 and np.isnan(x[1, 0]))
    passed = ieee and all(row["clean_equal"] and row["visible_equal"] for row in checks.values())
    return dict(verdict="PASS" if passed else "FAIL", ieee_and_visible_zero_weight=ieee, checks=checks)
