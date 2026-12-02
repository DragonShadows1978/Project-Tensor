"""CPU probe 1 (ENG6-REV3): verify F2's fixed contracts and witness remaining narrowing/product defects on ef3_rel and ef3_ubsan.

Runs strictly with CUDA_VISIBLE_DEVICES="" (CPU only). Does not import or run any scripts/eng6_* file.
Prior art: boundary-value analysis (Myers, 1979); compiler UBSan signed-overflow trapping (GCC 4.9+, 2014).
"""
import json
import os
import shutil
import subprocess
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REL_PKG = os.path.join(ROOT, "tensor_cuda", "build-eng6rev3", "ef3_rel", "pkg")
UBSAN_PKG = os.path.join(ROOT, "tensor_cuda", "build-eng6rev3", "ef3_ubsan", "pkg")


def mem_avail_kb():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))


CASES = {
    # --- Part A: Verify F2 fixes pass cleanly on ef3_ubsan (0 UBSan traps, expected RuntimeError or empty result) ---
    "fix_gds_former_sigfpe": """
z = tc.empty((0,), dtype="float32", device="cpu")
tc.gated_delta_step(
    tc.empty((0, (1 << 32) - 1, 0), dtype="float32", device="cpu"), z,
    tc.empty((0, 1 << 31, 0), dtype="float32", device="cpu"), z, z, z, z,
    tc.empty((0, 1 << 31, 0, 0), dtype="float32", device="cpu"))
""",
    "fix_gds_boundary_int_max_ok": """
z = tc.empty((0,), dtype="float32", device="cpu")
IM = (1 << 31) - 1
out, ns = tc.gated_delta_step(
    tc.empty((0, IM, 32), dtype="float32", device="cpu"), z,
    tc.empty((0, IM, 4), dtype="float32", device="cpu"), z, z, z, z,
    tc.empty((0, IM, 32, 4), dtype="float32", device="cpu"))
print("OK", list(out.shape), list(ns.shape))
""",
    "fix_int4_dequant_K_overflow": """
tc.int4_dequant(
    tc.empty((0, 1 << 62), dtype="uint8", device="cpu"),
    tc.empty((0, 1), dtype="float16", device="cpu"),
    tc.empty((0,), dtype="float16", device="cpu"), 128, "float16")
""",
    "fix_mxfp4_K_overflow": """
tc.mxfp4_linear(
    tc.empty((0, 32), dtype="float32", device="cpu"),
    tc.empty((0, 1 << 58, 16), dtype="uint8", device="cpu"),
    tc.empty((0, 1 << 58), dtype="uint8", device="cpu"))
""",
    "fix_mxfp4_expert_offset_overflow_untested_in_g1": """
zu = tc.empty((0,), dtype="uint8", device="cpu")
tc.mxfp4_linear_expert(
    tc.empty((0, 0), dtype="float32", device="cpu"),
    zu.reshape([3, 1 << 62, 0, 16]),
    zu.reshape([3, 1 << 62, 0]), 2)
""",
    "fix_kv_int4_unpack_D_overflow": """
tc.kv_int4_unpack(
    tc.empty((1, 1, 0, 1 << 62), dtype="uint8", device="cpu"),
    tc.empty((1, 1, 0, 1), dtype="float32", device="cpu"), 32, 0, 0, "float32")
""",
    "fix_im2col_boundary_int_max_ok": """
IM = (1 << 31) - 1
r = tc._C.im2col(tc.empty((0, 1, IM, 4), dtype="float32", device="cpu"), 2, 2, 1, 1, 0, 0)
print("OK", list(r.shape))
""",
    "fix_emb_backward_empty_huge_view": """
import numpy as np
w = tc._C.tensor(np.zeros((0,), np.float32), "cpu", True)
idx = tc._C.tensor(np.array([0], dtype=np.int64), "cpu", False)
y = tc.embedding(w.reshape([1, 1 << 30, 1 << 30, 0]), idx)
y.backward()
print("OK", list(w.grad.shape))
""",

    # --- Part B: Witnesses for remaining / new defects ---
    "defect_F01_apa_selective_S_2147481601_splitk_overflow": """
S = 2147481601  # <= INT_MAX (2147483647), passes check_attention_int_extents; S + 2047 == 2^31 overflows int32
q = tc.empty((1, 1, 1, 0), dtype="float16", device="cpu")
k = tc.empty((1, 1, S, 0), dtype="float16", device="cpu")
v = tc.empty((1, 1, S, 0), dtype="float16", device="cpu")
tc._C.apa_selective_attention(q, k, k, v, 0.125, 1.0, False)
""",
    "defect_F01_apa_selective_sink_S_2147481601_splitk_overflow": """
S = 2147481601
q = tc.empty((1, 1, 1, 0), dtype="float16", device="cpu")
k = tc.empty((1, 1, S, 0), dtype="float16", device="cpu")
v = tc.empty((1, 1, S, 0), dtype="float16", device="cpu")
sinks = tc.empty((1,), dtype="float16", device="cpu")
tc._C.apa_selective_attention_sink(q, k, k, v, sinks, 0.125, 1.0, False)
""",
    "defect_F02_apa_selective_rows_int32_mul_overflow_L0": """
q = tc.empty((65536, 65536, 0, 1), dtype="float32", device="cpu")
k = tc.empty((65536, 1, 0, 1), dtype="float32", device="cpu")
v = tc.empty((65536, 1, 0, 1), dtype="float32", device="cpu")
r = tc._C.apa_selective_attention(q, k, k, v, 0.125, 1.0, False)
print("RETURNED", list(r.shape))
""",
    "defect_F02_apa_selective_fwd_train_rows_int32_mul_overflow_L0": """
q = tc.empty((65536, 65536, 0, 1), dtype="float32", device="cpu")
k = tc.empty((65536, 1, 0, 1), dtype="float32", device="cpu")
v = tc.empty((65536, 1, 0, 1), dtype="float32", device="cpu")
out, lse, thr = tc._C.apa_selective_fwd_train(q, k, k, v, 0.125, 1.0, False)
print("RETURNED", list(out.shape), list(lse.shape), list(thr.shape))
""",
    "defect_F03_intn_packed_bytes_K_times_3_overflow": """
K = 3074457345618258688  # K * 2 <= INT64_MAX (admitted by tc.empty for fp16); K * 3 overflows int64
x = tc.empty((0, K), dtype="float16", device="cpu")
p = tc.empty((0, 1), dtype="uint8", device="cpu")
s = tc.empty((0, K // 128), dtype="float16", device="cpu")
z = tc.empty((0,), dtype="float16", device="cpu")
tc.intn_linear(x, p, s, z, 3, K, 128)
""",
    "defect_F03_kv_int4_pack_B_KV_overflow_zero_view": """
z = tc.empty((0,), dtype="float32", device="cpu")
x = z.reshape([1 << 40, 1 << 30, 0, 32])
tc.kv_int4_pack(x, 32)
""",
    "defect_F03_apa_selective_int4_rows64_overflow_zero_view": """
z = tc.empty((0,), dtype="float16", device="cpu")
q = z.reshape([2, 1 << 62, 0, 2])
kv = tc.empty((2, 1, 1, 2), dtype="float16", device="cpu")
tc._C.apa_selective_attention_int4(q, kv, kv, 0.125, 1.0, False)
""",
    "defect_F03_argmax_axis_split_outer_overflow_zero_view": """
z = tc.empty((0,), dtype="float32", device="cpu")
a = z.reshape([1 << 40, 1 << 30, 0])
a.argmax(2)
""",
    "defect_F01_fused_sdpa_noncausal_Lq_int_max_qtile_overflow": """
IM = (1 << 31) - 1
q = tc.empty((1, 1, IM, 1), dtype="float16", device="cpu")
kv = tc.empty((1, 1, 1, 1), dtype="float16", device="cpu")
tc._C.fused_sdpa_noncausal(q, kv, kv, 1.0)
""",
}


def run_one(pkg, name, snippet):
    if name == "defect_F01_fused_sdpa_noncausal_Lq_int_max_qtile_overflow":
        avail = mem_avail_kb()
        if avail < 12 * 1024 * 1024:
            return {"skipped": f"MemAvailable {avail} kB < 12 GiB"}
    driver = (
        f"import sys; sys.path.insert(0, {pkg!r}); import tensor_cuda as tc\n"
        "try:\n" + "\n".join("    " + ln for ln in snippet.strip().splitlines()) + "\n"
        "except BaseException as e:\n"
        "    print(f'RAISED {type(e).__name__}: {e}')\n"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=os.environ.get("TMPDIR", "/tmp/eng6rev3_scratch"))
    p = subprocess.run([sys.executable, "-B", "-P", "-c", driver], env=env, capture_output=True, text=True, timeout=60)
    stderr_clean = p.stderr.replace(os.path.expanduser("~"), "$HOME").strip()
    return {
        "returncode": p.returncode,
        "stdout": p.stdout.strip(),
        "stderr": stderr_clean[-500:] if stderr_clean else "",
    }


def main():
    results = {}
    for name, snippet in CASES.items():
        results[name] = {
            "ef3_rel": run_one(REL_PKG, name, snippet),
            "ef3_ubsan": run_one(UBSAN_PKG, name, snippet),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
