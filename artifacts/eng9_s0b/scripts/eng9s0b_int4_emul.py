"""Host emulation of int4_dequant_t_kernel's float16 output against test_int4_linear.py's NumPy reference (item 10)."""
import json, sys
import numpy as np

GROUP = 128


def quantize_ref(w, g=GROUP):
    o, i = w.shape
    wg = w.reshape(o, i // g, g)
    mins, maxs = wg.min(axis=2), wg.max(axis=2)
    sc = (maxs - mins) / 15.0
    sc = np.where(sc == 0, np.ones_like(sc), sc)
    q = np.clip(np.round((wg - mins[:, :, None]) / sc[:, :, None]), 0, 15).astype(np.uint8).reshape(o, i)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8), sc.astype(np.float16), mins.astype(np.float16)


def unpack(packed, o, i):
    q = np.empty((o, i), dtype=np.uint8)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = (packed >> 4) & 0x0F
    return q


def dequant_ref(packed, sc, z, o, i, g=GROUP):
    w = unpack(packed, o, i).astype(np.float16).reshape(o, i // g, g)
    return (w * sc[:, :, None] + z[:, :, None]).reshape(o, i)


def dequant_kernel_emul(packed, sc, z, o, i, g=GROUP):
    q = unpack(packed, o, i).astype(np.float32).reshape(o, i // g, g)
    s32 = sc.astype(np.float32)[:, :, None]
    z32 = z.astype(np.float32)[:, :, None]
    prod = (q.astype(np.float64) * s32.astype(np.float64))
    assert np.all(prod.astype(np.float32).astype(np.float64) == prod)
    w32 = (prod + z32.astype(np.float64)).astype(np.float32)
    return w32.astype(np.float16).reshape(o, i)


rng = np.random.default_rng(0)
N, K = 64, 256
w = rng.standard_normal((N, K)).astype(np.float32) * 0.1
p, s, z = quantize_ref(w)
ref = dequant_ref(p, s, z, N, K)
emu = dequant_kernel_emul(p, s, z, N, K)
assert ref.dtype == emu.dtype == np.float16 and ref.shape == emu.shape
assert np.count_nonzero(ref) > 0 and np.unique(ref).size > 1
ru, eu = ref.view(np.uint16), emu.view(np.uint16)
diff = ru != eu
d = np.abs(ref.astype(np.float32) - emu.astype(np.float32))
out = {"elements": int(ref.size), "bit_differences": int(diff.sum()), "max_abs_diff": float(d.max()),
       "sign_differences": int(((ru >> 15) != (eu >> 15)).sum()),
       "max_same_sign_code_diff": int(np.abs(ru.astype(np.int32) - eu.astype(np.int32))[diff & ((ru >> 15) == (eu >> 15))].max()),
       "note": "emulation only: fp32 a*b exact (4-bit q times fp16 scale), one fp32 rounding of the add, then fp16 rounding; not a device measurement"}
print(json.dumps(out, indent=1))
