"""ENG8-A GA0: re-locate every survey cite for items 2 to 7 at the branch base (git show <commit>:<path>).

Usage (worktree root): python3 -B -P scripts/eng8a_ga0.py <commit> <out.json>
Each row: (path, cited line or range, needle text the survey describes there). A row passes when the needle is on a
cited line; otherwise the nearest line holding it is recorded as moved, or the row is missing.

Prior art: no prior art known to me beyond grep-style source location.
"""
import json
import subprocess
import sys

CITES = [
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (149, 162), "NDArray apa_spq1_rotate("),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (159, 159), "NDArray out(q.shape,DType::Float32,q.device);"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (160, 160), "spq1::rotate<T><<<"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (165, 165), "apa_spq1_prepare(const NDArray& k"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (182, 182), "NDArray rot({B,H,N,D}"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (183, 183), "spq1::prepare<T><<<"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (222, 222), "void apa_spq1_pack(const NDArray& k"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (245, 245), "spq1::pack_tq<<<"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (249, 249), "spq1::pack_int4_rows<T><<<"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (203, 203), "CheckedDeviceGuard device(k.device.index,\"apa_spq1_prepare_pitched\")"),
    ("item2", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (311, 311), "CheckedDeviceGuard device(k.device.index,\"apa_spq1_pack_pitched\")"),
    ("item2", "tensor_cuda/src/kernels.cu", (421, 421), "class CheckedDeviceGuard {"),
    ("item2", "tensor_cuda/src/apa_spo/eb3.cuh", (992, 992), "eb3::TicketDeviceGuard operand_device(q.device.index"),
    ("item2", "tensor_cuda/src/apa_spo/eb4.cuh", (747, 747), "eb3::TicketDeviceGuard operand_device(q.device.index"),
    ("item3", "tensor_cuda/src/kernels.cu", (161, 170), "void check_cuda_status(int status"),
    ("item3", "tensor_cuda/include/tc/core.h", (722, 725), "void check_cuda_status(int status"),
    ("item3", "tensor_cuda/src/kernels.cu", (153, 153), "void cuda_check_last(const char* where)"),
    ("item3", "tensor_cuda/src/kernels.cu", (405, 408), "cudaGetLastError();  // consumed only now that the report exists"),
    ("item3", "tensor_cuda/src/kernels.cu", (258, 263), "throw std::runtime_error(std::string(pooled ? \"cudaMallocAsync failed: \""),
    ("item3", "tensor_cuda/src/gemm_apa.cu", (48, 52), "void check_cuda(cudaError_t status, const char* where)"),
    ("item3", "tensor_cuda/src/matmul.cu", (279, 281), "void pv_check(cudaError_t status)"),
    ("item3", "tensor_cuda/src/matmul.cu", (79, 82), "const cudaError_t status = cudaMemset(out.data_ptr(), 0, bytes);"),
    ("item3", "tensor_cuda/src/ops.cpp", (665, 669), "void check_backward_cuda(cudaError_t status, const char* call)"),
    ("item3", "tensor_cuda/src/paint_raster.cu", (51, 57), "void validate_cuda_memset(cudaError_t status, const char* where)"),
    ("item3", "tensor_cuda/src/kernels.cu", (4112, 4112), "auto event_check=[](cudaError_t e)"),
    ("item3", "tensor_cuda/src/kernels.cu", (4332, 4332), "auto check=[](cudaError_t e)"),
    ("item3", "tensor_cuda/src/kernels.cu", (6650, 6662), "throw std::runtime_error(\"APAMQ-DF1 cudaEventCreate failed\")"),
    ("item3", "tensor_cuda/src/kernels.cu", (8393, 8397), "throw std::runtime_error(\"apa_refine_stats: counter copy failed\")"),
    ("item3", "tensor_cuda/src/kernels.cu", (202, 206), "cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr);"),
    ("item3", "tensor_cuda/src/kernels.cu", (214, 217), "cudaMemPoolTrimTo(pool, 0);"),
    ("item3", "tensor_cuda/src/kernels.cu", (4893, 4893), "cudaFuncSetAttribute(int4_gemv_kernel<T>,"),
    ("item3", "tensor_cuda/src/kernels.cu", (5340, 5340), "cudaFuncSetAttribute(intn_gemv_kernel<T>,"),
    ("item3", "tensor_cuda/src/kernels.cu", (5591, 5591), "cudaFuncSetAttribute(mxfp4_gemv_kernel<T>,"),
    ("item3", "tensor_cuda/src/bindings.cpp", (1345, 1349), "catch"),
    ("item3", "tensor_cuda/src/apa_spo/packed_launcher.cuh", (317, 317), "check_cuda_status(cudaMemcpy2DAsync("),
    ("item4", "tensor_cuda/tensor_cuda/functional.py", (213, 214), "scores = scores + attn_mask"),
    ("item4", "tensor_cuda/tensor_cuda/functional.py", (229, 229), "return _causal_pv(weights, value) if is_causal and L > 1 else tc.matmul(weights, value)"),
    ("item4", "tensor_cuda/tensor_cuda/functional.py", (151, 151), "def _causal_pv(weights, value):"),
    ("item4", "tensor_cuda/src/matmul.cu", (344, 353), "int first_key = static_cast<int>(plan.k - plan.m + 1);"),
    ("item4", "tensor_cuda/src/matmul.cu", (284, 298), "std::vector<int> nonfinite_keys(const NDArray& value"),
    ("item4", "tensor_cuda/src/matmul.cu", (300, 341), "NDArray causal_pv_typed(const NDArray& weights"),
    ("item5", "tensor_cuda/src/matmul.cu", (355, 365), "NDArray causal_pv(const NDArray& weights, const NDArray& value, int chunk_rows,"),
    ("item5", "tensor_cuda/src/matmul.cu", (360, 360), "throw std::logic_error(\"causal PV row geometry\")"),
    ("item5", "tensor_cuda/include/tc/core.h", (237, 237), "NDArray causal_pv(const NDArray& weights"),
    ("item5", "tensor_cuda/src/gemm_apa.cu", (732, 732), "causal_pv(pg, v, cs.L, (int64_t)cs.S - cs.full_lq + chunk_row0, window)"),
    ("item5", "tensor_cuda/src/bindings.cpp", (2102, 2104), "m.def(\"_masked_nonfinite_keys\""),
    ("item6", "scripts/eng6_probe.py", (19, 19), "/tmp/eng6_shim"),
    ("item6", "scripts/eng6_probe.py", (34, 38), "gcc"),
    ("item6", "scripts/eng6_probe.py", (93, 93), "/tmp/eng6_tmp"),
    ("item6", "tensor_cuda/tests/test_eng6_operand_contracts.py", (51, 63), "eng6_probe"),
    ("item7", "tensor_cuda/include/tc/core.h", (574, 581), "gathered"),
    ("item7", "tensor_cuda/src/gemm_apa.cu", (35, 35), "constexpr size_t kSparseGatherBudget"),
    ("item7", "tensor_cuda/src/gemm_apa.cu", (674, 676), "const bool sparse_refine = gather_bytes <= kSparseGatherBudget;"),
    ("item7", "tensor_cuda/src/gemm_apa.cu", (688, 688), "compact_row_keys<<<cs.rows, kThreads>>>("),
    ("item7", "tensor_cuda/src/gemm_apa.cu", (30, 30), "constexpr int kThreads = 256;"),
    ("item7", "tensor_cuda/src/gemm_apa_refine.cuh", (16, 16), "threadIdx.x % 32"),
    ("item7", "tensor_cuda/src/gemm_apa_refine.cuh", (21, 22), "blockDim.x / 32"),
    ("item7", "tensor_cuda/src/gemm_apa_refine.cuh", (29, 29), "__shfl_down_sync(0xffffffff"),
    ("item7", "tensor_cuda/src/gemm_apa_refine.cuh", (10, 11), "He / Thinking Machines Lab (2025)"),
]


def main():
    commit, out = sys.argv[1], sys.argv[2]
    rows, cache = [], {}
    for item, path, (lo, hi), needle in CITES:
        if path not in cache:
            cache[path] = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True,
                                         check=True).stdout.split("\n")
        lines = cache[path]
        hits = [i + 1 for i, l in enumerate(lines) if needle in l]
        on = [h for h in hits if lo <= h <= hi]
        status = "found" if on else ("moved" if hits else "missing")
        rows.append({"item": item, "path": path, "cited": [lo, hi], "needle": needle, "status": status,
                     "lines_holding_needle": hits[:12], "text_at_first_hit": lines[(on or hits or [1])[0] - 1].strip()[:160]})
    res = {"commit": commit, "rows": rows, "counts": {s: sum(r["status"] == s for r in rows)
                                                      for s in ("found", "moved", "missing")}}
    json.dump(res, open(out, "w"), indent=1)
    print(res["counts"])
    for r in rows:
        if r["status"] != "found":
            print(r["status"], r["path"], r["cited"], r["needle"], r["lines_holding_needle"])


if __name__ == "__main__":
    main()
