#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tc::sb2 {

// He / Thinking Machines Lab (2025), batch-invariant kernels. SB2 uses a
// fixed warp reduction per pair from the row's compacted slice. The warp-shuffle
// tree reduction: Harris, "Optimizing Parallel Reduction in CUDA" (NVIDIA, 2007);
// Luitjens, "Faster Parallel Reductions on Kepler" (NVIDIA blog, 2014).
__device__ __forceinline__ void refine_pairs(
    const __nv_bfloat16* q, const __nv_bfloat16* k, float* scores,
    const int* indices, const int* row_ends, int S, int M, int D, float scale) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x % 32;
  const int begin = row ? row_ends[row - 1] : 0;
  const int end = row_ends[row];
  const auto* qrow = q + (int64_t)row * D;
  const auto* khead = k + (int64_t)(row / M) * S * D;
  for (int64_t pair = (int64_t)begin + threadIdx.x / 32; pair < end;
       pair += blockDim.x / 32) {
    const int index = indices[pair];
    const auto* krow = khead + (int64_t)(index % S) * D;
    float sum = 0.f;
    for (int64_t d = lane; d < D; d += 32)
      sum = __fmaf_rn(__bfloat162float(qrow[d]), __bfloat162float(krow[d]), sum);
    for (int offset = 16; offset != 0; offset /= 2)
      sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    if (lane == 0) scores[index] = __fmul_rn(sum, scale);
  }
}

}  // namespace tc::sb2
