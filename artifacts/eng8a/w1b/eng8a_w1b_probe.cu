// ENG8-A W1b (ENG7REV2-F05): tc::sb2::refine_pairs on rows with 9 to 64 pairs (a second warp and in-row slots above 0)
// against a host model of the same lane order. Prior art: ENG7's W1 probe (artifacts/eng7/r4/a4/refine_probe.cu, one
// pair per block); Harris (2007) and Luitjens (2014) for the shuffle-tree reduction the host model follows.
#include "gemm_apa_refine.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

__global__ void eng8a_w1b_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k, float* scores, const int* indices,
                                  const int* ends, int keys, int d, float scale) {
  tc::sb2::refine_pairs(q, k, scores, indices, ends, keys, 1, d, scale);
}

extern "C" int eng8a_w1b(const void* q, const void* k, void* scores, const void* indices, const void* ends, int rows,
                         int keys, int d, int npairs, float scale) {
  void* p[5] = {};
  const size_t sizes[5] = {(size_t)rows * d * 2, (size_t)rows * keys * d * 2, (size_t)rows * keys * 4,
                           (size_t)npairs * 4, (size_t)rows * 4};
  const void* src[5] = {q, k, scores, indices, ends};
  int rc = 0;
  for (int i = 0; i < 5 && !rc; ++i) {
    rc = cudaMalloc(&p[i], sizes[i]);
    if (!rc) rc = cudaMemcpy(p[i], src[i], sizes[i], cudaMemcpyHostToDevice);
  }
  if (!rc) {
    eng8a_w1b_kernel<<<rows, 256>>>((const __nv_bfloat16*)p[0], (const __nv_bfloat16*)p[1], (float*)p[2],
                                    (const int*)p[3], (const int*)p[4], keys, d, scale);
    rc = cudaGetLastError();
  }
  if (!rc) rc = cudaMemcpy(scores, p[2], sizes[2], cudaMemcpyDeviceToHost);
  for (int i = 0; i < 5; ++i)
    if (p[i]) cudaFree(p[i]);
  return rc;
}

static float bf16(uint16_t w) {
  uint32_t u = (uint32_t)w << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

extern "C" void eng8a_w1b_host(const void* qv, const void* kv, void* sv, const void* iv, const void* ev, int rows,
                               int keys, int d, int npairs, float scale) {
  const uint16_t* q = (const uint16_t*)qv;
  const uint16_t* k = (const uint16_t*)kv;
  float* scores = (float*)sv;
  const int* indices = (const int*)iv;
  const int* ends = (const int*)ev;
  (void)npairs;
  for (int row = 0; row < rows; ++row) {
    const int begin = row ? ends[row - 1] : 0;
    for (int pair = begin; pair < ends[row]; ++pair) {
      const int index = indices[pair];
      const uint16_t* qrow = q + (int64_t)row * d;
      const uint16_t* krow = k + (int64_t)row * keys * d + (int64_t)(index % keys) * d;
      float lane[32];
      for (int l = 0; l < 32; ++l) {
        float s = 0.f;
        for (int x = l; x < d; x += 32) s = std::fmaf(bf16(qrow[x]), bf16(krow[x]), s);
        lane[l] = s;
      }
      for (int off = 16; off; off /= 2) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = lane[l] + (l + off < 32 ? lane[l + off] : lane[l]);
        std::memcpy(lane, next, sizeof lane);
      }
      volatile float product = lane[0] * scale;
      scores[index] = product;
    }
  }
}
