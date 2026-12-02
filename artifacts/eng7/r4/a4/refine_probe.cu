#include "gemm_apa_refine.cuh"

#include <cublas_v2.h>

extern "C" int eng7_refine_abi() { return 1; }

__global__ void refine_probe(const __nv_bfloat16* q, const __nv_bfloat16* k,
                             float* scores, const int* indices, const int* ends,
                             int d, float scale) {
  tc::sb2::refine_pairs(q, k, scores, indices, ends, 1, 1, d, scale);
}

extern "C" int eng7_refine(const __nv_bfloat16* q, const __nv_bfloat16* k,
                           float* scores, const int* indices, const int* ends,
                           int n, int d, float scale) {
  refine_probe<<<n, 256>>>(q, k, scores, indices, ends, d, scale);
  return cudaGetLastError();
}

extern "C" int eng7_cublas(const __nv_bfloat16* q, const __nv_bfloat16* k,
                           float* scores, int n, int d, float scale, int* version) {
  cublasHandle_t h;
  auto status = cublasCreate(&h);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  status = cublasGetVersion(h, version);
  if (status == CUBLAS_STATUS_SUCCESS) {
    const float beta = 0.f;
    status = cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, d, &scale,
        q, CUDA_R_16BF, 1, d, k, CUDA_R_16BF, d, d,
        &beta, scores, CUDA_R_32F, 1, 1, n, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  }
  auto teardown = cublasDestroy(h);
  return status == CUBLAS_STATUS_SUCCESS ? teardown : status;
}
