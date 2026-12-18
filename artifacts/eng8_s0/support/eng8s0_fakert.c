/* ENG8 S0 probe instrument: a host-memory stand-in for the CUDA runtime calls the engine makes on its allocation,
 * copy, launch and error-slot paths, preloaded with the GPU hidden. Device memory is host memory, a launch is recorded
 * and not executed, and every failing call sets a per-thread last-error slot that cudaGetLastError returns and resets
 * and cudaPeekAtLastError returns. Two devices exist; cudaSetDevice/cudaGetDevice keep a per-thread current device.
 * Allocations above ENG8_FAKERT_OOM_BYTES (default 1 GiB) fail with cudaErrorMemoryAllocation.
 * Counters (eng8_*) record allocations and launches per current device and cudaSetDevice calls.
 *
 * Prior art: LD_PRELOAD interposition (ENG3's cudart_count.c, ENG5's eng5_cuda_shim.c, this repo); the slot semantics
 * are the CUDA Runtime API's documented error model ("returns the last error ... and resets it"). Ours: the stand-in
 * as a whole. Unverified -- lead to check: "CUDA runtime mock LD_PRELOAD fake device" for an existing tool. */
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static __thread cudaError_t g_slot = cudaSuccess;
static __thread int g_dev = 0;
static unsigned long g_alloc[2], g_launch[2], g_setdev, g_oom;

static cudaError_t fail(cudaError_t e) { g_slot = e; return e; }
static size_t oom_bytes(void) {
  const char* s = getenv("ENG8_FAKERT_OOM_BYTES");
  return s ? (size_t)strtoull(s, 0, 10) : (size_t)1 << 30;
}

void eng8_reset(void) { memset(g_alloc, 0, sizeof g_alloc); memset(g_launch, 0, sizeof g_launch); g_setdev = 0; g_oom = 0; }
unsigned long eng8_alloc(int d) { return (d == 0 || d == 1) ? g_alloc[d] : 0; }
unsigned long eng8_launch(int d) { return (d == 0 || d == 1) ? g_launch[d] : 0; }
unsigned long eng8_setdev(void) { return g_setdev; }
unsigned long eng8_oom(void) { return g_oom; }

cudaError_t cudaGetLastError(void) { cudaError_t e = g_slot; g_slot = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError(void) { return g_slot; }
cudaError_t cudaGetDeviceCount(int* n) { *n = 2; return cudaSuccess; }
cudaError_t cudaGetDevice(int* d) { *d = g_dev; return cudaSuccess; }
cudaError_t cudaSetDevice(int d) {
  g_setdev++;
  if (d < 0 || d > 1) return fail(cudaErrorInvalidDevice);
  g_dev = d;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* p, int d) { (void)d; *p = (cudaMemPool_t)(uintptr_t)0x1000; return cudaSuccess; }
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) { (void)p; (void)a; (void)v; return cudaSuccess; }
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t p, size_t n) { (void)p; (void)n; return cudaSuccess; }
static cudaError_t alloc(void** p, size_t n) {
  if (n > oom_bytes()) { g_oom++; *p = 0; return fail(cudaErrorMemoryAllocation); }
  *p = malloc(n ? n : 1);
  if (!*p) return fail(cudaErrorMemoryAllocation);
  g_alloc[g_dev]++;
  return cudaSuccess;
}
cudaError_t cudaMalloc(void** p, size_t n) { return alloc(p, n); }
cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { (void)s; return alloc(p, n); }
cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
cudaError_t cudaFreeAsync(void* p, cudaStream_t s) { (void)s; free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, enum cudaMemcpyKind k) { (void)k; memmove(d, s, n); return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, enum cudaMemcpyKind k, cudaStream_t st) {
  (void)k; (void)st; memmove(d, s, n); return cudaSuccess;
}
cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t s) { (void)s; memset(d, v, n); return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t s) { (void)s; return cudaSuccess; }
cudaError_t cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t cudaFuncSetAttribute(const void* f, enum cudaFuncAttribute a, int v) { (void)f; (void)a; (void)v; return cudaSuccess; }
cudaError_t cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** a, size_t sh, cudaStream_t s) {
  (void)f; (void)g; (void)b; (void)a; (void)sh; (void)s;
  g_launch[g_dev]++;
  return cudaSuccess;
}
