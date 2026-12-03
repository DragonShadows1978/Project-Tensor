"""B/P paired SB2 finite and timing gates."""
import math
import statistics
import subprocess
import time
from unittest.mock import patch

import numpy as np

from a5 import ROOT, STEP, dump, px1, a3
from witnesses import BUDGET, f32, selection, digest


def geometry(heads, length, d, z):
    frac = min(1.0, math.erfc(float(np.float32(z)) * 0.70710678118654752440))
    chunk = max(1, min(length, int((288 * 2**20) / (heads * length * (14 + 8 * frac)))))
    result = []
    for first in range(0, length, chunk):
        rows = min(length - first, chunk)
        valid = heads * rows * (2 * first + rows + 1) // 2
        nominal = math.ceil(frac * valid)
        result.append(dict(row0=first, rows=rows, valid=valid, nominal=nominal,
                           sparse=nominal * (4 * d + 4) <= BUDGET))
    return result


def finite(w, kind, n, folder):
    tc = w.tc
    route = "gemm" if kind == "g2_sparse" else "gemm-dense"
    call = tc.apa_gemm_selective_attention
    operands = []

    def observe(q, k, v, scale, z, causal, **kwargs):
        operands.append((q, k, scale, z, causal))
        return call(q, k, v, scale, z, causal, **kwargs)

    tc.apa_gemm_selective_stats(True)
    with patch.object(tc, "apa_gemm_selective_attention", observe):
        out = w.workload(route, "bfloat16", n, n // 2)(n, False)["out"]
    if len(operands) != 1:
        raise ValueError("expected one real SB2 call")
    stats = list(tc.apa_gemm_selective_stats(True))
    q, k, scale, z, causal = operands[0]
    chunks = geometry(q.shape[1], n, q.shape[-1], z)
    if len(chunks) != 1 or chunks[0]["sparse"] != (kind == "g2_sparse"):
        raise ValueError(f"wrong G2 branch: {chunks}")
    arrays = {"out": out}
    if kind == "g2_sparse":
        selected = selection(w, q, k, scale, z, causal)
        if not (0 < stats[0] <= chunks[0]["nominal"] < stats[1] and stats[2:] == [0, 0]
                and np.count_nonzero(selected) == stats[0]):
            raise ValueError(f"below-cap selection census failed: {stats}, {chunks}")
        arrays["selected_rows"] = np.ascontiguousarray(selected[0].any(axis=-1).T)
    w.save(folder, str(n), arrays)
    return dict(stats=stats, chunks=chunks, arrays={key: digest(a) for key, a in arrays.items()})


def timing(w, kind, operand):
    if kind == "cost_px1":
        route, dtype = w.reg.LINES[operand]
        base = 515 if route == "gemm-dense" else 3 if route.startswith("queue") else 63
        run = w.workload(route, dtype, base, min(base - 2, 31 if base >= 63 else base // 2))
        fn = lambda: run(base, False)
        dim = 128 if route == "gemm-dense" else 64
        z = 0. if route == "gemm-dense" else .6 if route.startswith("queue") else 1.03643
        length_samples = [base]
    else:
        route = "gemm"
        z = float(operand)
        dim = 128
        base = {2.: 2390, 3.: 9815}[z]
        rng = np.random.default_rng(81031)
        host = [rng.standard_normal((1, 2, base, dim), dtype=np.float32) for _ in range(3)]

        def fn():
            q, k, v = (w.tensor(x, "bfloat16") for x in host)
            w.raw(w.tc.apa_gemm_selective_attention(q, k, v, dim**-.5, z, True))

        length_samples = [base]
    fn()
    samples = []
    w.tc.apa_gemm_selective_stats(True)
    for _ in range(3):
        start = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - start)
    return dict(ns=samples, route=route, lengths=length_samples, D=dim, zthr=z,
                chunks=geometry(2, base, dim, z), stats_three_runs=list(w.tc.apa_gemm_selective_stats(True)),
                metric="workload wall time including Q/K/V uploads and output copy")


def sample(arm, kind, operand, dest):
    w = px1(arm)
    folder = a3.recorded_path(dest)
    folder.mkdir(parents=True, exist_ok=False)
    with w.tc.no_grad():
        if kind.startswith("cost"):
            result = timing(w, kind, operand)
        else:
            sizes = (37, 74) if kind == "g2_sparse" else (523, 531)
            result = {n: finite(w, kind, n, folder) for n in sizes}
    dump(folder / "sample.json", result)


def below_cap(a, b, base_mask, post_mask):
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype != np.uint16 or a.shape[:-1] != base_mask.shape:
        raise ValueError("unaligned BF16 outputs or selected rows")
    if not np.array_equal(base_mask, post_mask):
        raise ValueError("selection masks for output rows disagree")
    x, y = (f32(obj).astype(np.float64) for obj in (a, b))
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
    exp = (a >> 7 & 0xff).astype(np.int16)
    ulp = np.exp2(np.maximum(exp, 1) - 127 - 7)
    bar = np.maximum(ulp, 2.**-16 * np.maximum(1., np.abs(x)))
    delta = np.abs(y - x)
    outside = int(np.count_nonzero((a != b) & ~base_mask[..., None]))
    over = int(np.count_nonzero(delta > bar))
    return dict(words=a.size, n_refined_rows=int(base_mask.sum()), changed=int(np.count_nonzero(a != b)),
                changed_in_unrefined_rows=outside, over_bar=over,
                max_abs=float(delta.max()) if finite else None,
                max_fraction_of_bar=float((delta / bar).max()) if finite else None,
                passed=finite and not (outside or over))


def paired(line, desc, folder, tools):
    kind, operand = desc["kind"], desc["operand"]
    arms = ("B", "P", "P", "B") if kind.startswith("cost") else ("B", "P")
    paths, records = [], []
    for i, arm in enumerate(arms):
        path = folder / f"{i}_{arm}"
        subprocess.run([tools["python"], "-B", "-P", str(ROOT / STEP), "sample", arm, kind, operand, str(path)], check=True)
        paths.append(path)
        records.append(a3.read(path / "sample.json"))
    if kind.startswith("cost"):
        b = statistics.median(records[0]["ns"] + records[3]["ns"])
        p = statistics.median(records[1]["ns"] + records[2]["ns"])
        return dict(verdict="MEASURE", B_median_ns=b, P_median_ns=p, change_percent=100 * (p / b - 1), records=records)
    details = {}
    for n in records[0]:
        def load(op):
            return [np.load(path / f"{n}_{op}.npy", allow_pickle=False) for path in paths]

        a, b = load("out")
        if kind == "g2_sparse":
            details[n] = below_cap(a, b, *load("selected_rows"))
        else:
            if a.shape != b.shape or a.dtype != b.dtype or not a.size:
                raise ValueError("unaligned dense SB2 outputs")
            changed = int(np.count_nonzero(a != b))
            details[n] = dict(words=a.size, changed=changed, passed=changed == 0)
    passed = all(row["passed"] for row in details.values())
    return dict(verdict=desc["expected"] if passed else "FAIL", comparisons=details, records=records)
