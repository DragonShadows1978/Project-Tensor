"""ENG9-M1 GPU-line child: scripts/eng9c_f1_gpu_child.py with arm P in place of D (artifacts/eng9m1/COPIED_SCRIPTS.json).

  python3 -B -P scripts/eng9m1_gpu_child.py gf1_P <tensor_cuda pkg parent>
  python3 -B -P scripts/eng9m1_gpu_child.py gf1_B <tensor_cuda pkg parent>
Prints one line "ENG9M1_CHILD <json>".
"""
# Prior art: finite perturbation of one input at a time as a dependence test (non-interference testing; unverified --
# lead to check: "noninterference testing perturb input"); per-element unsigned compare (this repo). No other prior art
# known to me.
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng9m1_gpu_step import UINT, l19_class, l19_pass  # noqa: E402

VARIANTS = ["a", "b", "d", "f", "f_pass_a", "g1", "g2"]
READS_OUT = ["d", "f", "g1", "g2"]
OWNER_COMPUTED = ["f", "f_pass_a", "g1", "g2"]
SHAPES = {"one_query_row": (1, 2, 1, 6, 16), "six_query_rows": (1, 2, 6, 6, 16)}
SCALE, ZTHR, WRITE = 0.4, 0.0, 2.0
TERM = {"q": "dQ", "k": "dK", "v": "dV"}


def arr(values):
    a = np.asarray(values, dtype=np.float32)
    assert a.size and np.count_nonzero(a) and np.unique(a).size > 1, "L19: operand nonzero and non-constant"
    return a


def grads(tc, variant, dtype, shape, active, write):
    B, H, L, S, D = SHAPES[shape]
    rng = np.random.default_rng(20261222)
    mk = lambda n: tc.tensor(arr(rng.standard_normal((B, H, n, D)) * 0.5), dtype=dtype)
    t = {"q": mk(L), "k": mk(S), "kq": mk(S), "v": mk(S)}
    up = mk(L)
    for n in "qkv":
        t[n].requires_grad = n in active
    tc._C.bp_kernel_2_set_variant(variant)
    t["out"] = tc.apa_selective_train(t["q"], t["k"], t["kq"], t["v"], SCALE, ZTHR, True)
    tc._C.bp_kernel_2_set_variant("a")
    loss = (t["out"] * up).sum()
    if write:
        r0 = int(t[write].revision)
        tc._C.scale_(t[write], WRITE)
        assert int(t[write].revision) != r0, "the write bumped no revision"
    loss.backward()
    return {n: None if t[n].grad is None else t[n].grad.numpy() for n in "qkv"}


def compare(base, other, active):
    rows = {}
    for n in active:
        a, b = base[n], other[n]
        if a is None or b is None or a.dtype != b.dtype or a.shape != b.shape:
            rows[TERM[n]] = {"comparable": False, "defined": [a is not None, b is not None]}
            continue
        u = UINT[a.dtype.itemsize]
        ua, ub = np.ascontiguousarray(a).view(u), np.ascontiguousarray(b).view(u)
        cls = [l19_class(x) for x in (a, b)]
        rows[TERM[n]] = {"comparable": True, "dtype": a.dtype.str, "elements": int(a.size),
                         "mismatches": int(np.count_nonzero(ua != ub)), "l19_class": cls,
                         "l19_ok": all(l19_pass(int(a.size), c) for c in cls),
                         "sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in (ua, ub)]}
    return rows


def cell(tc, variant, dtype, shape, active, write):
    rec = {"variant": variant, "dtype": dtype, "shape": shape, "active": active, "write": write}
    try:
        base = grads(tc, variant, dtype, shape, active, None)
        rec["frozen_grads_none"] = all(base[n] is None for n in "qkv" if n not in active)
        rec["no_write_again"] = compare(base, grads(tc, variant, dtype, shape, active, None), active)
        rec["write_against_no_write"] = compare(base, grads(tc, variant, dtype, shape, active, write), active)
        rec["outcome"] = "completed"
    except Exception as e:
        rec["outcome"] = "raised"
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def dtypes(variant):
    return ["bfloat16"] if variant in ("g1", "g2") else ["float32", "bfloat16"]


def gf1_p(tc):
    rows = []
    for shape in SHAPES:
        for v in VARIANTS:
            for dt in dtypes(v):
                todo = [("v", "v")] + ([] if v in READS_OUT else [("qkv", "out")])
                for active, write in todo:
                    r = cell(tc, v, dt, shape, active, write)
                    r["gated"] = shape == "one_query_row" or v in OWNER_COMPUTED
                    rows.append(r)
    return rows


def gf1_b(tc):
    return [cell(tc, v, dt, "one_query_row", "qkv", w) for v in VARIANTS for dt in dtypes(v)
            for w in ("q", "k", "kq", "v", "out")]


def main():
    mode, pkg = sys.argv[1], sys.argv[2]
    sys.path.insert(0, pkg)
    import tensor_cuda as tc
    with open(tc._C.__file__, "rb") as f:
        mod_sha = hashlib.sha256(f.read()).hexdigest()
    rec = {"mode": mode, "module": tc._C.__file__, "module_sha256": mod_sha, "shapes_B_H_L_S_D": SHAPES,
           "write": f"scale_ by {WRITE}", "rows": {"gf1_P": gf1_p, "gf1_B": gf1_b}[mode](tc)}
    print("ENG9M1_CHILD " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
