"""ENG9-C GPU-line child: GC7 value rows or one GC9 chain timing, on the TensorCUDA package given, in its own process.

  python3 -B -P scripts/eng9c_gpu_child.py gc7 <tensor_cuda pkg parent>
  python3 -B -P scripts/eng9c_gpu_child.py gc9 <tensor_cuda pkg parent> <n ops>
Prints one line "ENG9C_CHILD <json>".
"""
# Prior art: none known to me beyond ordinary wall-clock timing around a device synchronize.
import json
import sys
import time

import numpy as np


def arr(values):
    a = np.asarray(values, dtype=np.float32)
    assert a.size and np.count_nonzero(a) and np.unique(a).size > 1, "L19: operand nonzero and non-constant"
    return a


def gc7(tc):
    a0, b0 = arr([0.25, 0.5, 0.75, 1.25]), arr([1.5, -0.5, 2.5, -1.75])
    rec = {"a0": a0.tolist(), "b0": b0.tolist()}
    for scenario in ("fresh", "prior"):
        a, b = tc.tensor(a0, requires_grad=True), tc.tensor(b0, requires_grad=True)
        row = {}
        if scenario == "prior":
            (a * b).sum().backward()
            prior = a.grad.numpy().copy()
            row["prior_a_grad"] = prior.tolist()
            row["prior_a_grad_u32"] = prior.view(np.uint32).tolist()
        y = a * b
        b.fill_(7.0)
        row["b_after_fill"] = b.numpy().tolist()
        row["b_revision"] = int(b.revision)
        try:
            y.sum().backward()
            row["outcome"] = "completed"
        except RuntimeError as e:
            row["outcome"] = "raised"
            row["message"] = str(e)
        g = a.grad
        row["a_grad"] = None if g is None else g.numpy().tolist()
        row["a_grad_u32"] = None if g is None else g.numpy().view(np.uint32).tolist()
        rec[scenario] = row
    return rec


def gc9(tc, n_ops):
    rng = np.random.default_rng(20261221)
    x = tc.tensor(arr(rng.standard_normal(256) * 0.5), requires_grad=True)
    w = tc.tensor(arr(rng.uniform(0.5, 1.5, 256)), requires_grad=True)
    tc.synchronize()
    t0 = time.perf_counter()
    y = x
    for i in range(n_ops // 2):
        y = y * w
        y = y.sigmoid()
    loss = y.sum()
    tc.synchronize()
    t1 = time.perf_counter()
    loss.backward()
    tc.synchronize()
    t2 = time.perf_counter()
    rec = {"n_ops": n_ops, "forward_s": t1 - t0, "backward_s": t2 - t1, "total_s": t2 - t0,
           "x_grad_defined": x.grad is not None, "w_grad_defined": w.grad is not None}
    del loss, y
    return rec


def main():
    mode, pkg = sys.argv[1], sys.argv[2]
    sys.path.insert(0, pkg)
    import tensor_cuda as tc
    import hashlib
    with open(tc._C.__file__, "rb") as f:
        mod_sha = hashlib.sha256(f.read()).hexdigest()
    rec = {"mode": mode, "module": tc._C.__file__, "module_sha256": mod_sha}
    if mode == "gc7":
        rec.update(gc7(tc))
    elif mode == "gc9":
        rec.update(gc9(tc, int(sys.argv[3])))
    else:
        raise SystemExit("unknown mode " + mode)
    print("ENG9C_CHILD " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
