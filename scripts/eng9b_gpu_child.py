"""ENG9-B GB3/GB4 child: one build's rows in one interpreter, outputs saved per row (run by eng9b_gpu_step.py inside a
lease, and by eng9b_host_proof.py on the CPU under the runtime stand-in).

  python3 -B -P scripts/eng9b_gpu_child.py gb3 <package parent> <out dir> <B|E>
  python3 -B -P scripts/eng9b_gpu_child.py int4 <package parent> <out dir> <dir holding int4_reference.py>

gb3: per apa_gemm_selective_* entry, a causal refusal (E only: row0 = 2^63-1, bf16 [1,1,1,4]), in-range causal and
non-causal calls at bf16 [1,1,1,4], and the same pair at q [1,2,4,8], k/v [1,1,8,8] (Lq 8, row0 4). int4: the
int4_dequant output of test_int4_linear.py's first test (N 64, K 256, seed 0) against its contract reference D1 and
the base file's double-rounding reference (L19 statistics). Each output: .npy, dtype, shape, sha256, nonzero, distinct.

Prior art: none beyond the engine's own entry points and NumPy; no prior art known to me.
"""
import hashlib
import json
import os
import sys
import zlib

import numpy as np

BIG = 2 ** 63 - 1
ENTRIES = ("apa_gemm_selective_attention", "apa_gemm_selective_attention_cached", "apa_gemm_selective_debug")
SHAPES = {"small": ((1, 1, 1, 4), (1, 1, 1, 4), 1, 0), "wide": ((1, 2, 4, 8), (1, 1, 8, 8), 8, 4)}


def stats(a):
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size)}


def save(out, name, a):
    a = np.ascontiguousarray(np.asarray(a))
    np.save(os.path.join(out, name + ".npy"), a)
    return dict(stats(a), file=name + ".npy")


def gb3(tc, out, arm):
    rec = {"module": tc._C.__file__, "arm": arm, "rows": {}}
    for e in ENTRIES:
        if arm == "E":
            rng = np.random.default_rng(20261221)
            q, k, v = (tc._C.tensor(rng.standard_normal((1, 1, 1, 4)).astype(np.float32), "cuda", False)
                       .astype("bfloat16") for _ in range(3))
            r = {}
            try:
                call(tc, e, q, k, v, True, 1, BIG)
                r["outcome"] = "ok"
            except Exception as x:
                r["outcome"], r["message"] = "raised", str(x)
            rec["rows"][f"{e}:refusal"] = r
        for sname, (qs, ks, lq, row0) in SHAPES.items():
            for causal in (True, False):
                name = f"{e}:{sname}:{'causal' if causal else 'noncausal'}"
                rng = np.random.default_rng(zlib.crc32(name.encode()))
                qa, ka, va = (rng.standard_normal(s).astype(np.float32) for s in (qs, ks, ks))
                q, k, v = (tc._C.tensor(a, "cuda", False).astype("bfloat16") for a in (qa, ka, va))
                r = {"inputs": {n: stats(a) for n, a in (("q", qa), ("k", ka), ("v", va))}}
                try:
                    res = call(tc, e, q, k, v, causal, lq if causal else 0, row0 if causal else 0)
                    outs = res if isinstance(res, tuple) else (res,)
                    r["outcome"] = "ok"
                    r["outputs"] = [save(out, f"{name.replace(':', '__')}__{i}", np.asarray(o.numpy()))
                                    for i, o in enumerate(outs)]
                except Exception as x:
                    r["outcome"], r["message"] = "raised", str(x)
                rec["rows"][name] = r
    return rec


def call(tc, e, q, k, v, causal, lq, row0):
    if e == "apa_gemm_selective_debug":
        return tc.apa_gemm_selective_debug(q, k, 0.5, 0.0, causal, Lq=lq, row0=row0, window=0)
    if e.endswith("_cached"):
        kc, ks = tc.apa_gemm_selective_quantize_k(k)
        return tc.apa_gemm_selective_attention(q, k, v, 0.5, 0.0, causal, Lq=lq, row0=row0, window=0, k_codes=kc,
                                               k_scales=ks)
    return tc.apa_gemm_selective_attention(q, k, v, 0.5, 0.0, causal, Lq=lq, row0=row0, window=0)


def int4(tc, out, tests_dir):
    sys.path.insert(0, tests_dir)
    import int4_reference as R
    rng = np.random.default_rng(0)
    N, K, G = 64, 256, 128
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    packed, scales, zeros = R.quantize_ref(w, G)
    got = np.asarray(tc.int4_dequant(tc.tensor(packed, dtype="uint8"), tc.tensor(scales, dtype="float16"),
                                     tc.tensor(zeros, dtype="float16"), G, "float16").numpy())
    d1 = R.dequant_ref(packed, scales, zeros, G, "float16")
    even = (packed & 0x0F).astype(np.float16)
    odd = ((packed >> 4) & 0x0F).astype(np.float16)
    q = np.empty((N, K), np.float16)
    q[:, 0::2], q[:, 1::2] = even, odd
    base = (q.reshape(N, K // G, G) * scales[:, :, None] + zeros[:, :, None]).reshape(N, K).T
    return {"module": tc._C.__file__, "output": save(out, "int4_dequant_fp16", got), "d1": stats(d1),
            "base_reference": stats(base), "mismatches_vs_d1": int(R.mismatches(got, np.ascontiguousarray(d1))),
            "mismatches_vs_base_reference": int(R.mismatches(got, np.ascontiguousarray(base)))}


def main():
    mode, parent, out = sys.argv[1], sys.argv[2], sys.argv[3]
    sys.path.insert(0, parent)
    import tensor_cuda as tc
    os.makedirs(out, exist_ok=True)
    if mode == "gb3":
        rec = gb3(tc, out, sys.argv[4])
    else:
        rec = int4(tc, out, sys.argv[4])
    with open(os.path.join(out, "CHILD.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("ENG9B_CHILD_DONE", mode, flush=True)


if __name__ == "__main__":
    main()
