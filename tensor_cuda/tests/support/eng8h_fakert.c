/* ENG8-H copy of tests/support/eng8_fakert.c (ENG8-A), with cuBLAS stand-ins added (changes listed in
 * artifacts/eng8h/COPIED_SCRIPTS.json). ENG8-A text: CPU instrument (copied from artifacts/eng8_s0/support/eng8s0_fakert.c, ENG8 S0): a host-memory stand-in for
 * the CUDA runtime calls the engine makes on its allocation, copy, launch, event and error-slot paths, preloaded with
 * the GPU hidden. Device memory is host memory, a launch is recorded and not executed, and every failing call sets a
 * per-thread last-error slot that cudaGetLastError returns and resets and cudaPeekAtLastError returns. Two devices
 * exist; cudaSetDevice/cudaGetDevice keep a per-thread current device. Allocations above ENG8_FAKERT_OOM_BYTES (default
 * 1 GiB) fail with cudaErrorMemoryAllocation.
 * ENG8-A addition, slot-setting injection: eng8_arm(name, nth, code) makes the nth call of `name` after arming (nth 0:
 * every call) return `code` and set the slot, as the runtime does for a failing call. Counters: allocations and
 * launches per current device, cudaSetDevice calls, every intercepted call (eng8_calls), injected failures.
 *
 * Prior art: LD_PRELOAD interposition (ENG3's cudart_count.c, ENG5's eng5_cuda_shim.c, this repo); library-level fault
 * injection (LFI, Marinescu and Candea, 2009; unverified -- lead to check); the slot semantics are the CUDA Runtime
 * API's documented error model ("returns the last error ... and resets it"). Ours: the stand-in as a whole. */
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static __thread cudaError_t g_slot = cudaSuccess;
static __thread int g_dev = 0;
static unsigned long g_alloc[2], g_launch[2], g_setdev, g_oom, g_calls, g_injected;
static unsigned long g_memset, g_copy, g_attr;  /* ENG8H-F1 R-HF3 */

#define ARMS 8
static struct { char name[64]; int nth; int seen; int code; int live; } g_arm[ARMS];

static cudaError_t fail(cudaError_t e) { g_slot = e; return e; }
static size_t oom_bytes(void) {
  const char* s = getenv("ENG8_FAKERT_OOM_BYTES");
  return s ? (size_t)strtoull(s, 0, 10) : (size_t)1 << 30;
}
static cudaError_t inj(const char* name) {
  g_calls++;
  for (int i = 0; i < ARMS; ++i) {
    if (!g_arm[i].live || strcmp(g_arm[i].name, name)) continue;
    g_arm[i].seen++;
    if (g_arm[i].nth == 0 || g_arm[i].seen == g_arm[i].nth) {
      if (g_arm[i].nth) g_arm[i].live = 0;
      g_injected++;
      return fail((cudaError_t)g_arm[i].code);
    }
  }
  return cudaSuccess;
}

void eng8_reset(void) {
  memset(g_alloc, 0, sizeof g_alloc); memset(g_launch, 0, sizeof g_launch);
  g_setdev = 0; g_oom = 0; g_calls = 0; g_injected = 0;
}
int eng8_arm(const char* name, int nth, int code) {
  for (int i = 0; i < ARMS; ++i) {
    if (g_arm[i].live) continue;
    strncpy(g_arm[i].name, name, sizeof g_arm[i].name - 1);
    g_arm[i].name[sizeof g_arm[i].name - 1] = 0;
    g_arm[i].nth = nth; g_arm[i].seen = 0; g_arm[i].code = code; g_arm[i].live = 1;
    return i;
  }
  return -1;
}
void eng8_disarm(void) { memset(g_arm, 0, sizeof g_arm); }
unsigned long eng8_alloc(int d) { return (d == 0 || d == 1) ? g_alloc[d] : 0; }
unsigned long eng8_launch(int d) { return (d == 0 || d == 1) ? g_launch[d] : 0; }
unsigned long eng8_setdev(void) { return g_setdev; }
unsigned long eng8_oom(void) { return g_oom; }
unsigned long eng8_calls(void) { return g_calls; }
unsigned long eng8_injected(void) { return g_injected; }
unsigned long eng8h_memset_calls(void) { return g_memset; }
unsigned long eng8h_copy_calls(void) { return g_copy; }
unsigned long eng8h_attr_calls(void) { return g_attr; }

cudaError_t cudaGetLastError(void) { cudaError_t e = g_slot; g_slot = cudaSuccess; return e; }
cudaError_t cudaPeekAtLastError(void) { return g_slot; }
cudaError_t cudaGetDeviceCount(int* n) { cudaError_t e = inj("cudaGetDeviceCount"); if (e) return e; *n = 2; return cudaSuccess; }
cudaError_t cudaGetDevice(int* d) { cudaError_t e = inj("cudaGetDevice"); if (e) return e; *d = g_dev; return cudaSuccess; }
cudaError_t cudaSetDevice(int d) {
  g_setdev++;
  cudaError_t e = inj("cudaSetDevice"); if (e) return e;
  if (d < 0 || d > 1) return fail(cudaErrorInvalidDevice);
  g_dev = d;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* p, int d) {
  (void)d; cudaError_t e = inj("cudaDeviceGetDefaultMemPool"); if (e) return e;
  *p = (cudaMemPool_t)(uintptr_t)0x1000; return cudaSuccess;
}
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) {
  (void)p; (void)a; (void)v; return inj("cudaMemPoolSetAttribute");
}
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t p, size_t n) { (void)p; (void)n; return inj("cudaMemPoolTrimTo"); }
static cudaError_t alloc(const char* name, void** p, size_t n) {
  cudaError_t e = inj(name); if (e) { *p = 0; return e; }
  if (n > oom_bytes()) { g_oom++; *p = 0; return fail(cudaErrorMemoryAllocation); }
  *p = malloc(n ? n : 1);
  if (!*p) return fail(cudaErrorMemoryAllocation);
  g_alloc[g_dev]++;
  return cudaSuccess;
}
cudaError_t cudaMalloc(void** p, size_t n) { return alloc("cudaMalloc", p, n); }
cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) { (void)s; return alloc("cudaMallocAsync", p, n); }
cudaError_t cudaFree(void* p) { cudaError_t e = inj("cudaFree"); if (e) return e; free(p); return cudaSuccess; }
cudaError_t cudaFreeAsync(void* p, cudaStream_t s) { (void)s; cudaError_t e = inj("cudaFreeAsync"); if (e) return e; free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, enum cudaMemcpyKind k) {
  (void)k; g_copy++; cudaError_t e = inj("cudaMemcpy"); if (e) return e; memmove(d, s, n); return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, enum cudaMemcpyKind k, cudaStream_t st) {
  (void)k; (void)st; g_copy++; cudaError_t e = inj("cudaMemcpyAsync"); if (e) return e; memmove(d, s, n); return cudaSuccess;
}
cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, enum cudaMemcpyKind k,
                              cudaStream_t st) {
  (void)k; (void)st; g_copy++; cudaError_t e = inj("cudaMemcpy2DAsync"); if (e) return e;
  for (size_t r = 0; r < h; ++r) memmove((char*)d + r * dp, (const char*)s + r * sp, w);
  return cudaSuccess;
}
cudaError_t cudaMemset(void* d, int v, size_t n) { g_memset++; cudaError_t e = inj("cudaMemset"); if (e) return e; memset(d, v, n); return cudaSuccess; }
cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t s) {
  (void)s; g_memset++; cudaError_t e = inj("cudaMemsetAsync"); if (e) return e; memset(d, v, n); return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) { (void)s; return inj("cudaStreamSynchronize"); }
cudaError_t cudaDeviceSynchronize(void) { return inj("cudaDeviceSynchronize"); }
cudaError_t cudaFuncSetAttribute(const void* f, enum cudaFuncAttribute a, int v) {
  (void)f; (void)a; (void)v; g_attr++; return inj("cudaFuncSetAttribute");
}
cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* a, const void* f) {
  (void)f; cudaError_t e = inj("cudaFuncGetAttributes"); if (e) return e; memset(a, 0, sizeof *a); return cudaSuccess;
}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, const void* f, int b, size_t sh) {
  (void)f; (void)b; (void)sh; cudaError_t e = inj("cudaOccupancyMaxActiveBlocksPerMultiprocessor"); if (e) return e;
  *n = 1; return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* v, enum cudaDeviceAttr a, int d) {
  (void)a; (void)d; cudaError_t e = inj("cudaDeviceGetAttribute"); if (e) return e; *v = 1; return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* ev) {
  cudaError_t e = inj("cudaEventCreate"); if (e) return e; *ev = (cudaEvent_t)malloc(8); return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned f) {
  (void)f; cudaError_t e = inj("cudaEventCreateWithFlags"); if (e) return e; *ev = (cudaEvent_t)malloc(8); return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t s) { (void)ev; (void)s; return inj("cudaEventRecord"); }
cudaError_t cudaEventSynchronize(cudaEvent_t ev) { (void)ev; return inj("cudaEventSynchronize"); }
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  (void)a; (void)b; cudaError_t e = inj("cudaEventElapsedTime"); if (e) return e; *ms = 0.f; return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t ev) { cudaError_t e = inj("cudaEventDestroy"); if (e) return e; free(ev); return cudaSuccess; }
cudaError_t cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** a, size_t sh, cudaStream_t s) {
  (void)f; (void)g; (void)b; (void)a; (void)sh; (void)s;
  cudaError_t e = inj("cudaLaunchKernel"); if (e) return e;
  g_launch[g_dev]++;
  return cudaSuccess;
}

/* ENG8-H addition: cuBLAS handle, configuration and GEMM calls are recorded (eng8h_blas_calls) and not executed; the
 * getters report the configuration the engine's backward handle requires (legacy stream, host pointer mode). */
static unsigned long g_blas;
unsigned long eng8h_blas_calls(void) { return g_blas; }
cublasStatus_t cublasCreate_v2(cublasHandle_t* h) { g_blas++; *h = (cublasHandle_t)malloc(8); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDestroy_v2(cublasHandle_t h) { g_blas++; free(h); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t s) { (void)h; (void)s; g_blas++; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetStream_v2(cublasHandle_t h, cudaStream_t* s) { (void)h; g_blas++; *s = cudaStreamLegacy; return CUBLAS_STATUS_SUCCESS; }
static cublasAtomicsMode_t g_atomics = CUBLAS_ATOMICS_NOT_ALLOWED;
static cublasMath_t g_math = CUBLAS_DEFAULT_MATH;
cublasStatus_t cublasSetAtomicsMode(cublasHandle_t h, cublasAtomicsMode_t m) { (void)h; g_blas++; g_atomics = m; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetAtomicsMode(cublasHandle_t h, cublasAtomicsMode_t* m) { (void)h; g_blas++; *m = g_atomics; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetMathMode(cublasHandle_t h, cublasMath_t m) { (void)h; g_blas++; g_math = m; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t* m) { (void)h; g_blas++; *m = g_math; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t* m) { (void)h; g_blas++; *m = CUBLAS_POINTER_MODE_HOST; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t h, void* w, size_t n) { (void)h; (void)w; (void)n; g_blas++; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetVersion_v2(cublasHandle_t h, int* v) { (void)h; g_blas++; *v = 120000; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                         const float* al, const float* a, int lda, long long sa, const float* b, int ldb,
                                         long long sb, const float* be, float* c, int ldc, long long sc, int bc) {
  (void)h; (void)ta; (void)tb; (void)m; (void)n; (void)k; (void)al; (void)a; (void)lda; (void)sa; (void)b; (void)ldb;
  (void)sb; (void)be; (void)c; (void)ldc; (void)sc; (void)bc; g_blas++; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                          int k, const void* al, const void* a, cudaDataType at, int lda, long long sa,
                                          const void* b, cudaDataType bt, int ldb, long long sb, const void* be, void* c,
                                          cudaDataType ct, int ldc, long long sc, int bc, cublasComputeType_t cp,
                                          cublasGemmAlgo_t al2) {
  (void)h; (void)ta; (void)tb; (void)m; (void)n; (void)k; (void)al; (void)a; (void)at; (void)lda; (void)sa; (void)b;
  (void)bt; (void)ldb; (void)sb; (void)be; (void)c; (void)ct; (void)ldc; (void)sc; (void)bc; (void)cp; (void)al2;
  g_blas++; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                            const void* al, const void* a, cudaDataType at, int lda, const void* b, cudaDataType bt,
                            int ldb, const void* be, void* c, cudaDataType ct, int ldc, cublasComputeType_t cp,
                            cublasGemmAlgo_t al2) {
  (void)h; (void)ta; (void)tb; (void)m; (void)n; (void)k; (void)al; (void)a; (void)at; (void)lda; (void)b; (void)bt;
  (void)ldb; (void)be; (void)c; (void)ct; (void)ldc; (void)cp; (void)al2; g_blas++; return CUBLAS_STATUS_SUCCESS;
}
