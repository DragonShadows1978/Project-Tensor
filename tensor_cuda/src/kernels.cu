// kernels.cu: device memory, NDArray, and hand-written CUDA kernels.
//
// Kernels are dtype-generic: values are loaded and computed in fp32 and stored
// back in the array's dtype, so fp32 and fp16 share one implementation.

#include "tc/core.h"

#include <cuda_runtime.h>
#include <algorithm>  // BWD-F2: std::max over three ranks
#include <atomic>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>  // EXP-APA-3: WMMA HMMA for the Q-tiled attention skeleton

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace tc {

// ------------------------------------------------------------ dtype / device
size_t dtype_size(DType dt) {
  switch (dt) {
    case DType::Float32: return 4;
    case DType::Float16: return 2;
    case DType::Int64: return 8;
    case DType::Bool: return 1;
    case DType::Uint8: return 1;
    case DType::BFloat16: return 2;
  }
  return 4;
}
const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::Float32: return "float32";
    case DType::Float16: return "float16";
    case DType::Int64: return "int64";
    case DType::Bool: return "bool";
    case DType::Uint8: return "uint8";
    case DType::BFloat16: return "bfloat16";
  }
  return "float32";
}
DType dtype_from_string(const std::string& s) {
  if (s == "float32" || s == "float" || s == "f32") return DType::Float32;
  if (s == "float16" || s == "half" || s == "f16") return DType::Float16;
  if (s == "int64" || s == "long") return DType::Int64;
  if (s == "bool") return DType::Bool;
  if (s == "uint8" || s == "u8" || s == "byte") return DType::Uint8;
  if (s == "bfloat16" || s == "bf16" || s == "bfloat") return DType::BFloat16;
  throw std::runtime_error("unknown dtype: " + s);
}

std::string Device::str() const {
  return is_cuda() ? ("cuda:" + std::to_string(index)) : "cpu";
}
Device Device::from_string(const std::string& s) {
  Device d;
  if (s.rfind("cpu", 0) == 0) { d.type = DeviceType::CPU; d.index = 0; }
  else { d.type = DeviceType::CUDA; d.index = 0; }
  return d;
}

// P1T-FIX2, review finding N2: both helpers used plain signed products, which overflowed (undefined behaviour) for
// zero-extent shapes such as [2^62, 4, 0] (numel_of: the prefix product 2^64 is formed before the 0 is reached) and
// [0, 2^62, 4] (contiguous_strides: the stride of axis 0 is 2^64) even though the element count is 0 (round-2 probe
// core_cpu prefix/suffix, UBSan). The DLPack/empty entry points now refuse such shapes first (bindings.cpp
// checked_numel/checked_nbytes, the zero-extent rule); these helpers are the second line:
//  * numel_of returns 0 for any shape with a zero extent WITHOUT multiplying (that is the exact count), and otherwise
//    multiplies with overflow checks;
//  * contiguous_strides multiplies with overflow checks and no longer forms the unused product past axis 0.
// An overflow throws std::overflow_error (Python OverflowError) instead of wrapping. Values are unchanged whenever no
// overflow occurs. Prior art: GCC/Clang __builtin_mul_overflow (GCC 5, 2015), C23 ckd_mul, CERT INT32-C. Ours: where.
int64_t numel_of(const Shape& shape) {
  for (int64_t s : shape)
    if (s == 0) return 0;
  int64_t n = 1;
  for (int64_t s : shape)
    if (__builtin_mul_overflow(n, s, &n))
      throw std::overflow_error("numel_of: the element count of a shape overflows int64");
  return n;  // 1 for a 0-d shape
}
Shape contiguous_strides(const Shape& shape) {
  Shape st(shape.size());
  int64_t acc = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    st[i] = acc;
    if (i > 0 && __builtin_mul_overflow(acc, shape[i], &acc))
      throw std::overflow_error("contiguous_strides: a stride of a shape overflows int64");
  }
  return st;
}

// ENG6-F2 F01/F02. Prior art: CERT C INT31-C/INT32-C (range-check before narrowing; checked multiplication), C++ Core
// Guidelines ES.46, GCC __builtin_mul_overflow (GCC 5, 2015). Taken: all of it. Ours: the entry/operand wording.
static void check_int_value(const char* entry, const std::string& what, int64_t v) {
  if (v < 0 || v > std::numeric_limits<int>::max())
    throw std::runtime_error(std::string(entry) + ": " + what + " = " + std::to_string(v) +
                             " is outside [0, 2147483647], the range this entry computes in int; refused");
}
static void check_int_extent(const char* entry, const char* operand, const Shape& s, size_t d) {
  if (d < s.size()) check_int_value(entry, std::string(operand) + ".shape[" + std::to_string(d) + "]", s[d]);
}
static int64_t saturating_extent_product(std::initializer_list<int64_t> xs) {
  for (int64_t x : xs)
    if (x == 0) return 0;
  int64_t r = 1;
  for (int64_t x : xs)
    if (__builtin_mul_overflow(r, x, &r)) return std::numeric_limits<int64_t>::max();
  return r;
}
static void check_attention_int_extents(const char* entry, const NDArray& q, const NDArray& k, const NDArray& v) {
  for (size_t d = 0; d < 4; ++d) check_int_extent(entry, "q", q.shape, d);
  check_int_extent(entry, "k", k.shape, 1);
  check_int_extent(entry, "k", k.shape, 2);
  check_int_extent(entry, "v", v.shape, 3);
}
static int64_t checked_extent_mul(const char* entry, const char* what, int64_t a, int64_t b) {
  int64_t r = 0;
  if (__builtin_mul_overflow(a, b, &r))
    throw std::runtime_error(std::string(entry) + ": " + what + " = " + std::to_string(a) + " * " +
                             std::to_string(b) + " overflows int64; refused");
  return r;
}
// ENG6-F3 F03. Prior art: this file's numel_of (zero-first, then __builtin_mul_overflow).
static int64_t checked_extent_product(const char* entry, const char* what, std::initializer_list<int64_t> xs) {
  for (int64_t x : xs)
    if (x == 0) return 0;
  int64_t r = 1;
  for (int64_t x : xs)
    if (__builtin_mul_overflow(r, x, &r)) {
      std::string v;
      for (int64_t y : xs) v += (v.empty() ? "" : " * ") + std::to_string(y);
      throw std::runtime_error(std::string(entry) + ": " + what + " = " + v + " overflows int64; refused");
    }
  return r;
}
static int64_t check_kv_rows(const char* entry, int B, int KVH, int S) {
  const int64_t r = saturating_extent_product({B, KVH, S});
  check_int_value(entry, "launch grid B * KVH * S", r);
  return r;
}
// ENG6-F3 F01. Prior art: remainder-form ceiling division (Warren, Hacker's Delight, 2nd ed., 2012); fill_grid_blocks.
static int64_t ceil_div_nonneg(int64_t x, int64_t k) { return x / k + (x % k != 0); }

void cuda_check_last(const char* where) {
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at ") + where + ": " +
                             cudaGetErrorString(e));
  }
}
// ENG5-S (ENG5 S2, ENG5-F1 form): a CUDA call whose failure would let its entry return as if it succeeded checks its
// own returned status here. Prior art: the CUDA runtime's error model (each API call returns its cudaError_t;
// cudaGetLastError returns and clears the thread's last error, which can belong to an earlier call -- CUDA Runtime API
// docs, "Error Handling"); the check-the-return idiom of NVIDIA's samples (checkCudaErrors). Taken: test the returned
// status at the call. Ours: the message format. ENG8-A R-A2: the report is built from the returned status (ENG4-F3),
// then the slot is consumed, then thrown, as P1T-FIX8 (C10_CUDA_CHECK_WARN, PyTorch: consume after report).
void check_cuda_status(int status, const char* entry, const char* call) {
  if (status == 0) return;
  const cudaError_t e = static_cast<cudaError_t>(status);
  std::runtime_error report(std::string(entry) + ": " + call + " failed: " + cudaGetErrorName(e) + ": " +
                            cudaGetErrorString(e));
  cudaGetLastError();
  throw report;
}
// ENG8H-F2 R-HG3 R-HG4. Prior art: scope guards / RAII (Stroustrup; Alexandrescu and Marginean, 2000) for the
// thread-local arm and disarm. Ours: running a check at the scope's first guarded CUDA call.
static thread_local DeferredStorageCheck* t_deferred_storage_check = nullptr;
DeferredStorageCheck::DeferredStorageCheck(const char* primitive_,
                                           std::initializer_list<std::pair<const char*, const NDArray*>> operands_,
                                           bool armed, bool include_empty_)
    : primitive(primitive_), operands(operands_), include_empty(include_empty_) {
  if (armed) {
    previous = t_deferred_storage_check;
    t_deferred_storage_check = this;
  }
}
DeferredStorageCheck::~DeferredStorageCheck() {
  if (t_deferred_storage_check == this) t_deferred_storage_check = previous;
}
// ENG8-H R-H1. Prior art: PyTorch ATen device checks (TensorIterator, check_same_device; unverified -- lead to check),
// refuse before the device step and name the operand. Ours: the placement directly before each CUDA call that receives
// tensor storage, with empty operands unchecked.
void require_cuda_storage(const char* primitive, std::initializer_list<std::pair<const char*, const NDArray*>> operands) {
  while (DeferredStorageCheck* d = t_deferred_storage_check) {
    t_deferred_storage_check = d->previous;
    // ENG8H-F4 R-HI1. Prior art: PyTorch c10 device checks (TORCH_CHECK on a tensor's device; unverified -- lead to
    // check). Ours: an empty operand refused by this one deferred check.
    for (const auto& op : d->operands)
      if (op.second && (op.second->numel() > 0 || d->include_empty) && !op.second->device.is_cuda())
        throw HostStorageRefusal(std::string(d->primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");
  }
  for (const auto& op : operands)
    if (op.second && op.second->numel() > 0 && !op.second->device.is_cuda())
      throw HostStorageRefusal(std::string(primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");
}
void cuda_sync() {
  // ENG5-S site 1 (ENG5-F1 P4, ENG5-REV1 F10): the synchronize's own returned status is checked (a later
  // cudaGetLastError reads the thread's slot, which cannot stand in for it); Build B's slot check after it is kept.
  check_cuda_status(cudaDeviceSynchronize(), "cuda_sync", "cudaDeviceSynchronize");
  cuda_check_last("sync");
}

// --------------------------------------------------------------------- Storage
// Stream-ordered allocation: cudaMallocAsync/cudaFreeAsync on the legacy
// default stream (ALL engine kernels + cuBLAS run on it, so stream-ordering ==
// program-ordering here).
//
// WHY: nsys on a MiniCPM3 prefill measured cudaMalloc+cudaFree as the #1 cost
// of the whole engine — ~6,700 alloc/free pairs per forward, cudaFree's
// implicit device-sync serializing CPU and GPU (8.6s of blocking API time
// across 3 forwards vs 0.14s of kernel launches). The async pool removes the
// sync and recycles within the stream.
//
// NOTE: a HOMEMADE caching free-list (exact-size-keyed) was tried earlier and
// REVERTED — exact-size bucketing pinned ~2GB of differently-sized transients
// and cut the Mistral refine=0.05 ceiling 16384->8192 (measured). The driver's
// suballocating pool is NOT that design, and the release threshold below is
// deliberately small so idle memory returns to the driver at sync points. The
// context-ceiling spot-check is a MANDATORY gate on any change here.
namespace {
constexpr uint64_t kPoolReleaseThreshold = 256ull * 1024 * 1024;  // 256MB
void init_default_pool() {
  static bool done = false;
  if (done) return;
  done = true;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) cudaGetLastError();
  cudaMemPool_t pool;
  if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) {
    uint64_t thr = kPoolReleaseThreshold;
    if (cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr) != cudaSuccess) cudaGetLastError();
  } else {
    cudaGetLastError();
  }
}
}  // namespace

// NVIDIA CUDA 11.2 (2020), cudaMallocAsync and cudaMemPoolGetAttribute counters and resets.
// Local synchronized sampling. Unverified — lead to check.
static void memory_check(cudaError_t status, const char* fn, const char* call) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(fn) + ": " + call + ": " + cudaGetErrorString(status));
}

static cudaMemPool_t synchronized_pool(const char* fn) {
  memory_check(cudaDeviceSynchronize(), fn, "cudaDeviceSynchronize");
  int device;
  cudaMemPool_t pool;
  memory_check(cudaGetDevice(&device), fn, "cudaGetDevice");
  memory_check(cudaDeviceGetDefaultMemPool(&pool, device), fn, "cudaDeviceGetDefaultMemPool");
  return pool;
}

MemoryStats memory_stats() {
  auto pool = synchronized_pool(__func__);
  MemoryStats s;
  memory_check(cudaMemGetInfo(&s.device_free, &s.device_total), __func__, "cudaMemGetInfo");
  auto read = [pool](cudaMemPoolAttr attr, uint64_t& value) {
    memory_check(cudaMemPoolGetAttribute(pool, attr, &value), "memory_stats", "cudaMemPoolGetAttribute");
  };
  read(cudaMemPoolAttrUsedMemCurrent, s.pool_used_current);
  read(cudaMemPoolAttrUsedMemHigh, s.pool_used_high);
  read(cudaMemPoolAttrReservedMemCurrent, s.pool_reserved_current);
  read(cudaMemPoolAttrReservedMemHigh, s.pool_reserved_high);
  return s;
}

void reset_memory_high() {
  auto pool = synchronized_pool(__func__);
  uint64_t zero = 0;
  for (auto attr : {cudaMemPoolAttrUsedMemHigh, cudaMemPoolAttrReservedMemHigh})
    memory_check(cudaMemPoolSetAttribute(pool, attr, &zero), __func__, "cudaMemPoolSetAttribute");
}

void empty_cache() {
  // Return all pooled-but-unused memory to the driver.
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) cudaGetLastError();
  cudaMemPool_t pool;
  if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess) {
    if (cudaMemPoolTrimTo(pool, 0) != cudaSuccess) cudaGetLastError();
  } else {
    cudaGetLastError();
  }
}

// LOAD/RUNTIME SPLIT: pooling is gated on a global flag callers enable AFTER
// weight loading (tc.set_alloc_pooling(True)). Persistents (weights, scales,
// norm params — allocated while the flag is off) live in raw cudaMalloc
// memory; ONLY forward-pass transients enter the pool. The wall bisect forced
// this design: pooled LIVE blocks pin reserved chunks that TrimTo cannot
// release, and size-capped hybrids measured either wall loss (<=16MB cap:
// Mistral r0.05@16384 OOM) or no speedup (<=1MB cap: 2539ms vs 2611 raw — at
// S=1024 nearly every transient exceeds 1MB). With a transients-only pool the
// OOM retry's sync+trim empties the pool COMPLETELY, so the raw retry sees
// exactly the pure-raw engine's free memory at the wall.
namespace {
bool g_pool_transients = false;
}

void set_alloc_pooling(bool enabled) {
  init_default_pool();
  g_pool_transients = enabled;
  if (!enabled) empty_cache();
}

Storage::Storage(size_t nbytes_, Device device_) : nbytes(nbytes_), device(device_) {
  if (nbytes == 0) { ptr = nullptr; return; }
  if (device.is_cuda()) {
    init_default_pool();
    pooled = g_pool_transients;
    cudaError_t e = pooled ? cudaMallocAsync(&ptr, nbytes, 0)
                           : cudaMalloc(&ptr, nbytes);
    if (e == cudaErrorMemoryAllocation) {
      // Near the wall: sync materializes every pending cudaFreeAsync, trim
      // returns all idle pool reservations to the driver, then retry once.
      cudaGetLastError();  // clear sticky error
      // ENG5-S site 2 (ENG5-F1 P4, ENG5-REV1 F10): the drain is result-bearing (the retry relies on every pending free
      // having been materialized), so its own status is checked and a failed drain raises instead of retrying; the
      // trim below is cleanup and is not changed.
      check_cuda_status(cudaStreamSynchronize(0), pooled ? "Storage (cudaMallocAsync OOM retry)"
                                                         : "Storage (cudaMalloc OOM retry)",
                        "cudaStreamSynchronize (drain)");
      empty_cache();
      e = pooled ? cudaMallocAsync(&ptr, nbytes, 0) : cudaMalloc(&ptr, nbytes);
    }
    if (e != cudaSuccess) {
      std::runtime_error report(std::string(pooled ? "cudaMallocAsync failed: "
                                                   : "cudaMalloc failed: ") +
                                cudaGetErrorString(e));
      cudaGetLastError();
      throw report;
    }
  } else {
    ptr = std::malloc(nbytes);
    // ENG3-F1 R1. Prior art: ISO C++17 bad_alloc (2017), CWE-252 unchecked
    // return value (MITRE, year unverified -- lead to check). Ours: this site.
    if (ptr == nullptr) throw std::bad_alloc();  // pybind11 -> MemoryError
  }
}
// P1T-M1 (DLPack import): wrap a producer's memory. No allocation, no pool.
Storage::Storage(void* external_ptr, size_t nbytes_, Device device_,
                 ExternalRelease release, void* release_ctx)
    : ptr(external_ptr), nbytes(nbytes_), device(device_),
      external_release(release), external_ctx(release_ctx) {}

// P1T-FIX1, F05: device-correct drain for an external (imported) Storage.
//  1. If `dev` is not the current device, switch to it (the caller may have
//     switched devices since the import; draining the CURRENT device's legacy
//     stream would leave this allocation's last use pending).
//  2. Synchronize that device's legacy stream (stream 0 in this TU).
//  3. Report failure (any step) so the caller does NOT release, and clear the
//     runtime's last-error slot so an unrelated later launch check does not
//     report this destructor's error.
//  4. Restore the caller's device.
// No device-wide sync (cudaDeviceSynchronize): one stream sync, as before.
// Prior art: the CUDA runtime current-device model (cudaGetDevice/cudaSetDevice;
// the legacy default stream is per device) and the scoped device guard of
// PyTorch (c10::cuda::CUDAGuard) / CuPy (cupy.cuda.Device as a context manager).
// Taken: switch-then-restore. Ours: its placement before the DLPack deleter and
// the leak-on-failure rule.
namespace {
std::atomic<unsigned long long> g_external_drain_leaks{0};
// P1T-FIX4 (sweep, unchecked CUDA returns): a restore of the caller's device that failed on a path that cannot raise
// (the external Storage destructor below, or a CheckedDeviceGuard unwinding after another error). Counted, and the
// failed call's entry is consumed from the thread's last-error slot, so a later unrelated launch check does not report
// it. Read through tensor_cuda._C._dlpack_release_stats()["device_restore_failures"].
std::atomic<unsigned long long> g_dlpack_device_restore_failures{0};

// P1T-FIX5 (sweep (d), consumed-but-unrecorded errors; round 5 found V5-02 in this class in the add-on). The P1-T core
// sites that consume a failed call's slot entry WITHOUT raising (they run in the external Storage destructor or while
// fill_ unwinds: nothing may raise there) were counted (leaked_drain_failure, device_restore_failures) but the error
// itself was lost. Each now RECORDS it first: counted in unraisable_errors, and the first one (site, device, CUDA error)
// kept; tensor_cuda._C._dlpack_release_stats() reports them. Core's synchronize() (cuda_sync: cudaDeviceSynchronize +
// cuda_check_last) is pre-existing engine code outside the P1-T surface and is not changed to raise them.
// Thread-safe (a Storage may die on any thread): the count is atomic, the first record is taken under a mutex whose
// failure is caught (never thrown from these noexcept paths). Prior art: PyTorch's C10_CUDA_CHECK_WARN (consume and
// report in a destructor, never throw) and errno-style "first error" recording; no specific prior art known to me for
// keeping the first unraisable error next to a counter.
struct CoreUnraisableRecord {
  std::mutex mu;
  const char* what = nullptr;
  int device = -1;
  int error = 0;
  // P1T-FIX6 (FIX5 residual R7: recorded, but raised by nothing): the first failure not raised yet. Raised once by
  // tensor_cuda.synchronize() (bindings.cpp dlpack_raise_unraisable), logged by the exit hook, then consumed.
  const char* unreported_what = nullptr;
  int unreported_device = -1;
  int unreported_error = 0;
};
std::atomic<unsigned long long> g_core_unraisable_errors{0};
std::atomic<unsigned long long> g_core_unraisable_unreported{0};  // P1T-FIX6 (R7): recorded, not raised yet

CoreUnraisableRecord& core_unraisable_record() {
  static CoreUnraisableRecord* r = new CoreUnraisableRecord();  // never destroyed (a Storage may die at exit)
  return *r;
}

void note_core_unraisable(const char* what, int device, cudaError_t e) noexcept {
  g_core_unraisable_errors.fetch_add(1);
  bool counted = false;  // P1T-FIX6 (R7): the not-yet-raised count changes with its name, under the mutex
  try {
    CoreUnraisableRecord& r = core_unraisable_record();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.what == nullptr) {
      r.what = what;
      r.device = device;
      r.error = static_cast<int>(e);
    }
    if (g_core_unraisable_unreported.load() == 0) {
      r.unreported_what = what;
      r.unreported_device = device;
      r.unreported_error = static_cast<int>(e);
    }
    g_core_unraisable_unreported.fetch_add(1);
    counted = true;
  } catch (const std::exception&) {
    if (!counted) g_core_unraisable_unreported.fetch_add(1);  // counted, unnamed
    // bad_alloc on the first use or a mutex failure: the counter above still records it.
  }
}

// P1T-FIX4: the restore result is now checked (62c8d9f ignored it). The drain itself decides release vs leak; a failed
// restore does not make the drained memory unsafe, so it is counted (above) rather than turned into a leak. Every
// failed call of ours is consumed from the last-error slot (the error is accounted for by the leak or the counter).
// P1T-FIX5 (sweep d): each failure is recorded (note_core_unraisable) before its slot entry is consumed.
// Prior art: PyTorch c10 CUDAGuardImpl::uncheckedSetDevice -> C10_CUDA_CHECK_WARN (consume with cudaGetLastError, warn,
// never throw from the guard's destructor), read in the installed torch 2.11 headers. Taken: check, consume, do not
// throw. Ours: counting instead of a warning line.
// P1T-FIX7 (sweep (j), error attribution): the record names the ONE call that failed. FIX5/FIX6 recorded every drain
// failure as "(cudaGetDevice / cudaSetDevice / cudaStreamSynchronize)", so the message never said which call had failed
// and named two that had not. The device in the record is the imported Storage's device in all three cases.
bool drain_device_legacy_stream(int dev) {
  int prev = -1;
  const char* failed_step =
      "draining an imported Storage's device before its DLPack release: the current-device query cudaGetDevice "
      "failed, so nothing was drained; the release was deliberately leaked";
  cudaError_t e = cudaGetDevice(&prev);
  bool switched = false;
  if (e == cudaSuccess && prev != dev) {
    failed_step =
        "draining an imported Storage's device before its DLPack release: switching to that device (cudaSetDevice) "
        "failed, so nothing was drained; the release was deliberately leaked";
    e = cudaSetDevice(dev);
    switched = (e == cudaSuccess);
  }
  if (e == cudaSuccess) {
    failed_step =
        "draining an imported Storage's device before its DLPack release: cudaStreamSynchronize of that device's "
        "legacy stream failed; the release was deliberately leaked";
    e = cudaStreamSynchronize(0);
  }
  if (e != cudaSuccess) {
    note_core_unraisable(failed_step, dev, e);  // recorded before the slot entry is consumed
    cudaGetLastError();
  }
  const cudaError_t re = switched ? cudaSetDevice(prev) : cudaSuccess;
  if (re != cudaSuccess) {
    note_core_unraisable("restoring the caller's CUDA device after an imported Storage's drain (cudaSetDevice)", prev,
                         re);
    cudaGetLastError();
    g_dlpack_device_restore_failures.fetch_add(1);
  }
  return e == cudaSuccess;
}

// P1T-FIX4 (sweep): every failed CUDA call of the P1-T core surface is reported by exactly one raise, and that raise
// consumes the call's entry from the calling thread's last-error slot (CUDA 12.6 Programming Guide 3.2.12: the runtime
// keeps one error variable per host thread, "overwritten by the error code every time an error occurs"; cudaGetLastError
// "returns this variable and resets it"), so no later, unrelated launch check reports it a second time.
// P1T-FIX8 (sweep (k), consumed CUDA errors): the report (message and std::runtime_error) is built BEFORE the slot entry
// is consumed, so a std::bad_alloc while building it (MemoryError) leaves the entry in the slot for the next check to
// report, instead of consuming a failure nobody reports. Prior art: FIX5 V5-02's record-before-consume rule; CUDA 12.6
// cudaGetLastError ("returns ... and resets") / cudaPeekAtLastError ("does not reset").
[[noreturn]] void throw_after_consuming(const std::string& msg) {
  std::runtime_error report(msg);
  cudaGetLastError();  // consumed only now that the report exists
  throw report;
}
[[noreturn]] void raise_cuda_failure(const std::string& what, cudaError_t e) {
  throw_after_consuming(what + " (" + cudaGetErrorName(e) + ": " + cudaGetErrorString(e) + ")");
}

// P1T-FIX4 (sweep, implicit current device): a checked scoped device switch for fill_. The constructor raises
// RuntimeError if the current device cannot be read or the switch fails (nothing switched then); restore() is the
// success-path restore and raises if it fails; the destructor restores only when an exception is already unwinding
// (restore() not reached) and counts a failure instead of throwing (no throw from a destructor).
// Prior art: c10::cuda::CUDAGuard / OptionalCUDAGuard (PyTorch; switch, then restore in the destructor with
// C10_CUDA_CHECK_WARN) and cupy.cuda.Device as a context manager (CuPy; __exit__ restores and may raise). Taken: the
// scoped switch-and-restore. Ours: the explicit raising restore() on the success path plus the counting destructor.
class CheckedDeviceGuard {
 public:
  CheckedDeviceGuard(int device, const char* who) : who_(who) {
    cudaError_t e = cudaGetDevice(&prev_);
    if (e != cudaSuccess) raise_cuda_failure(std::string(who_) + ": cudaGetDevice failed", e);
    if (prev_ != device) {
      e = cudaSetDevice(device);
      if (e != cudaSuccess)
        raise_cuda_failure(std::string(who_) + ": cannot make the tensor's CUDA device " + std::to_string(device) +
                               " current (cudaSetDevice failed)",
                           e);
      switched_ = true;
    }
  }
  void restore() {
    if (!switched_) return;
    switched_ = false;
    const cudaError_t e = cudaSetDevice(prev_);
    if (e != cudaSuccess)
      raise_cuda_failure(std::string(who_) + ": restoring the caller's CUDA device " + std::to_string(prev_) +
                             " failed (cudaSetDevice); the work was queued, and the calling thread's current device "
                             "is still the tensor's",
                         e);
  }
  ~CheckedDeviceGuard() {
    if (!switched_) return;
    const cudaError_t e = cudaSetDevice(prev_);
    if (e != cudaSuccess) {
      // P1T-FIX5 (sweep d): recorded before its slot entry is consumed (counted only, before).
      note_core_unraisable("restoring the caller's CUDA device while fill_ unwound after another error (cudaSetDevice)",
                           prev_, e);
      cudaGetLastError();
      g_dlpack_device_restore_failures.fetch_add(1);
    }
  }
  CheckedDeviceGuard(const CheckedDeviceGuard&) = delete;
  CheckedDeviceGuard& operator=(const CheckedDeviceGuard&) = delete;

 private:
  const char* who_;
  int prev_ = -1;
  bool switched_ = false;
};
}  // namespace

unsigned long long storage_external_drain_leaks() { return g_external_drain_leaks.load(); }

// P1T-FIX4: declared locally in bindings.cpp (core.h is outside this order's scope).
unsigned long long dlpack_device_restore_failures() { return g_dlpack_device_restore_failures.load(); }

// P1T-FIX5 (sweep d): the recorded unraisable CUDA errors of the P1-T core paths (declared locally in bindings.cpp).
unsigned long long dlpack_unraisable_errors() { return g_core_unraisable_errors.load(); }
void dlpack_first_unraisable(std::string* what, int* device, int* error) {
  CoreUnraisableRecord& r = core_unraisable_record();
  std::lock_guard<std::mutex> lk(r.mu);
  *what = r.what ? r.what : "";
  *device = r.device;
  *error = r.error;
}

// P1T-FIX6 (FIX5 residual R7): the recorded failures not raised yet (count; the first of them, "" when it was recorded
// while an earlier report was being raised and is therefore not named), and their consumption by the raise. The count
// is atomic (a Storage may die on any thread); the named first one is kept under the record's mutex. Prior art: the
// add-on's N1 / V6-03 raise-once records (tc_signal dlpack_operand.cpp); no specific external prior art known to me.
void dlpack_unreported_unraisable(unsigned long long* count, std::string* what, int* device, int* error) {
  CoreUnraisableRecord& r = core_unraisable_record();
  std::lock_guard<std::mutex> lk(r.mu);
  *count = g_core_unraisable_unreported.load();
  *what = r.unreported_what ? r.unreported_what : "";
  *device = r.unreported_device;
  *error = r.unreported_error;
}

// P1T-FIX8 (sweep (k)): the external form of throw_after_consuming for bindings.cpp's P1-T raises (declared there).
[[noreturn]] void throw_cuda_report_after_consuming(const std::string& msg) { throw_after_consuming(msg); }

// P1T-FIX8, round-8 review finding V8-02 (MINOR), sweep (l): the same snapshot WITHOUT allocating, for the exit
// runner's last-chance report (the site text is a static string; FIX6's snapshot copied it into a std::string, which
// is what threw bad_alloc and left the exit log empty). A mutex failure (never observed) still yields the count, unnamed.
void dlpack_unreported_unraisable_raw(unsigned long long* count, const char** what, int* device, int* error) noexcept {
  *what = nullptr;
  *device = -1;
  *error = 0;
  try {
    CoreUnraisableRecord& r = core_unraisable_record();
    std::lock_guard<std::mutex> lk(r.mu);
    *count = g_core_unraisable_unreported.load();
    *what = r.unreported_what;
    *device = r.unreported_device;
    *error = r.unreported_error;
  } catch (const std::exception&) {
    *count = g_core_unraisable_unreported.load();
  }
}

void dlpack_ack_unraisable(unsigned long long count) noexcept {
  auto consume = [count] {
    unsigned long long cur = g_core_unraisable_unreported.load();
    while (!g_core_unraisable_unreported.compare_exchange_weak(cur, cur > count ? cur - count : 0ULL)) {
    }
  };
  try {
    CoreUnraisableRecord& r = core_unraisable_record();
    std::lock_guard<std::mutex> lk(r.mu);
    consume();
    // The named one was just raised; a failure recorded since the snapshot stays counted, unnamed.
    r.unreported_what = nullptr;
    r.unreported_device = -1;
    r.unreported_error = 0;
  } catch (const std::exception&) {
    consume();  // a mutex failure (never observed): consume the count; a stale name is only a label
  }
}

// P1T-FIX4 (sweep, implicit current device): TensorCUDA labels its OWN allocations cuda:0 (Device::from_string, which
// predates P1-T, maps every "cuda..." string to index 0) while the Storage constructor allocates on whatever device is
// current; an imported Storage is labeled with the producer's device. So the label is proven here against the
// allocation itself before a P1-T path acts on it (the DLPack export publishes it and fences its stream; fill_ launches
// on it): cudaPointerGetAttributes of element 0 must report a CUDA allocation on a.device.index. Returns "" when it
// does; otherwise a message naming both devices (the caller raises its own error type). A failed query raises
// RuntimeError (its slot entry consumed). Empty arrays have no memory to act on and pass. The query does not
// synchronize, and it succeeds in a context with a sticky error (receipt artifacts/p1t_fix4/cuda_semantics.txt).
// Prior art: the CUDA runtime's unified-addressing pointer query (cudaPointerGetAttributes, CUDA 4.0+); PyTorch 2.11
// Tensor.__dlpack__ refuses a CURRENT-device mismatch instead (BufferError "Can't export tensors on a different CUDA
// device index", read in the installed torch/_tensor.py). Taken: refuse rather than publish a wrong device. Ours:
// checking the label against the allocation (not the current device), at export and fill_.
std::string cuda_storage_device_mismatch(const NDArray& a, const char* who) {
  if (!a.defined() || !a.device.is_cuda() || a.numel() == 0 || a.storage->ptr == nullptr) return std::string();
  cudaPointerAttributes attr{};
  const cudaError_t e = cudaPointerGetAttributes(&attr, a.data_ptr());
  // P1T-FIX7 (sweep (j)): the failed query is about this pointer; which device holds it is what it could not tell.
  if (e != cudaSuccess)
    raise_cuda_failure(std::string(who) + ": cudaPointerGetAttributes failed for element 0 (the tensor is labeled cuda:" +
                           std::to_string(a.device.index) + "; the device of its allocation is unknown)",
                       e);
  if (attr.type == cudaMemoryTypeUnregistered)
    return std::string(who) + ": this tensor is labeled cuda:" + std::to_string(a.device.index) +
           " but its memory is not a CUDA allocation the driver knows; refused";
  if (attr.device != a.device.index)
    return std::string(who) + ": this tensor is labeled cuda:" + std::to_string(a.device.index) +
           " but its memory is on CUDA device " + std::to_string(attr.device) +
           " (TensorCUDA labels its own allocations cuda:0 and allocates on the current device, so it was created "
           "while that device was current); refused rather than act on the wrong device";
  return std::string();
}

// ENG6 S1/S2. Prior art: the CUDA runtime's error model (each call returns its status and records a failure in the
// thread's last-error slot; cudaGetLastError returns and resets it, except a sticky error, which persists) and
// PyTorch's C10_CUDA_CHECK_WARN (check, consume, never throw in a destructor), as in this file's P1T drain path.
// Taken: check the free's own status and consume it. Ours: the counter and the last error name.
// ENG6-F1 F05. Prior art: packing several fields into one atomic word updated by compare-and-swap (IBM System/370
// compare-and-swap, 1970s; tagged/versioned words) -- unverified, lead to check. Ours: count and error code in one word.
namespace {
std::atomic<unsigned long long> g_storage_free_state{0};
void note_storage_free_failure(cudaError_t e) noexcept {
  unsigned long long cur = g_storage_free_state.load();
  while (!g_storage_free_state.compare_exchange_weak(
      cur, (((cur >> 16) + 1ULL) << 16) | (static_cast<unsigned long long>(e) & 0xFFFFULL))) {
  }
  (void)cudaGetLastError();
}
}  // namespace

void storage_free_stats(unsigned long long* failures, const char** last_error) noexcept {
  const unsigned long long s = g_storage_free_state.load();
  *failures = s >> 16;
  *last_error = *failures ? cudaGetErrorName(static_cast<cudaError_t>(s & 0xFFFFULL)) : nullptr;
}

Storage::~Storage() {
  if (external_release) {
    // Imported (DLPack) memory belongs to its producer: never cudaFree it and
    // never hand it to the pool. ORDER MATTERS:
    //  1. Drain the engine stream. Every engine kernel, cuBLAS call and
    //     cudaMemcpy runs on stream 0 (the legacy default stream; this TU is
    //     built without --default-stream per-thread), so once it is idle no
    //     queued engine work can still read or write this memory. The engine
    //     keeps no per-Storage "last use" event, so "everything queued so far"
    //     is the only sound fence; an event recorded here and waited on would
    //     cover exactly the same work at three API calls instead of one. A
    //     deferred release (host callback) is not allowed to run the
    //     producer's deleter, which may call CUDA (torch's caching allocator).
    //  2. Then hand the memory back (the DLPack deleter, GIL held, in
    //     bindings.cpp). A producer may reuse it at once on its own stream.
    // Prior art: the DLPack deleter contract (dmlc/dlpack, 2017+) and the
    // array API's stream rules (2021+); the drain-then-delete order is the
    // standard CUDA "free only after last use" rule. Ours: its placement in
    // the Storage destructor.
    // P1T-FIX1 F05: drain THIS Storage's device (drain_device_legacy_stream
    // above); if the drain fails, deliberately leak instead of releasing.
    if (device.is_cuda() && !drain_device_legacy_stream(device.index)) {
      g_external_drain_leaks.fetch_add(1);
      return;
    }
    external_release(external_ctx);
    return;
  }
  if (!ptr) return;
  if (device.is_cuda()) {
    const cudaError_t e = pooled ? cudaFreeAsync(ptr, 0) : cudaFree(ptr);
    if (e != cudaSuccess) note_storage_free_failure(e);
  } else {
    std::free(ptr);
  }
}

// --------------------------------------------------------------------- NDArray
// BWD-F3 E4 (review BWDF1R2-F07): the constructor's byte bound, moved out of the constructor unchanged (same terms,
// same order, same texts) so the pair preflights can run it on an output shape before any pair's work. The
// constructor below calls it and allocates what it returns. Prior art: the ENG3-F1 R1 text kept below; the
// check-then-act split (no specific prior art known to me). Ours: sharing the constructor's own function.
size_t ndarray_checked_nbytes(const Shape& shape_, DType dtype_) {
  // ENG3-F1 R1: check the byte bound before forming a product or allocating.
  // Count zeros as 1 for the bound (the existing checked_nbytes rule); the
  // actual allocation is zero if any extent is zero. All bytes fit int64,
  // the engine's count/offset arithmetic, and size_t on this 64-bit engine.
  // Prior art: ISO C++17 [expr]/4 (2017), CWE-190 integer overflow (MITRE,
  // year unverified -- lead to check); division-before-multiplication.
  // Taken: overflow precondition. Ours: constructor placement and byte bound.
  size_t bytes = dtype_size(dtype_);
  const size_t limit = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  bool empty = false;
  for (int64_t s : shape_) {
    if (s < 0) throw std::invalid_argument("NDArray: negative extent");
    empty = empty || s == 0;
    const size_t extent = static_cast<size_t>(s == 0 ? 1 : s);
    if (extent > limit / bytes) {
      // ENG3-F2 F01. Prior art: P1T contextual shape/dtype diagnostics (2026).
      // Taken: operand context in errors; ours: this byte-bound refusal site.
      std::string shape_text = "[";
      for (size_t i = 0; i < shape_.size(); ++i) {
        if (i) shape_text += ", ";
        shape_text += std::to_string(shape_[i]);
      }
      shape_text += "]";
      throw std::overflow_error("NDArray: byte size overflows int64 for shape " + shape_text +
                                " and dtype " + dtype_name(dtype_) + " (nonzero extents count next to zero)");
    }
    bytes *= extent;
  }
  return empty ? 0 : bytes;
}

NDArray::NDArray(const Shape& shape_, DType dtype_, Device device_)
    : shape(shape_), dtype(dtype_), device(device_) {
  storage = std::make_shared<Storage>(ndarray_checked_nbytes(shape_, dtype_), device_);  // BWD-F3 E4: shared bound
}
NDArray NDArray::empty(const Shape& shape, DType dtype, Device device) {
  return NDArray(shape, dtype, device);
}
void* NDArray::data_ptr() const {
  return static_cast<char*>(storage->ptr) + offset * dtype_size(dtype);
}

namespace {
template <typename T> __device__ __forceinline__ float ld(const T* p, int64_t i);
template <> __device__ __forceinline__ float ld<float>(const float* p, int64_t i) { return p[i]; }
template <> __device__ __forceinline__ float ld<__half>(const __half* p, int64_t i) { return __half2float(p[i]); }
template <> __device__ __forceinline__ float ld<__nv_bfloat16>(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }
template <typename T> __device__ __forceinline__ void st(T* p, int64_t i, float v);
template <> __device__ __forceinline__ void st<float>(float* p, int64_t i, float v) { p[i] = v; }
template <> __device__ __forceinline__ void st<__half>(__half* p, int64_t i, float v) { p[i] = __float2half(v); }
template <> __device__ __forceinline__ void st<__nv_bfloat16>(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16(v); }

constexpr int kT = 256;
inline int nblk(int64_t n) { return static_cast<int>((n + kT - 1) / kT); }

template <typename T>
__global__ void fill_kernel(T* p, int64_t n, float v) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<T>(p, i, v);
}
template <typename SrcT, typename DstT>
__global__ void cast_kernel(const SrcT* s, DstT* d, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<DstT>(d, i, ld<SrcT>(s, i));
}
}  // namespace

#define DISPATCH_FLOAT(DT, T, ...)                                       \
  do {                                                                   \
    if ((DT) == DType::Float32) { using T = float; __VA_ARGS__; }        \
    else if ((DT) == DType::Float16) { using T = __half; __VA_ARGS__; }  \
    else if ((DT) == DType::BFloat16) { using T = __nv_bfloat16; __VA_ARGS__; } \
    else throw std::runtime_error("op supports float32/float16/bfloat16 only"); \
  } while (0)

// ------------------------------------------------------------ ENG3: host data path
// ENG3 E2/E3 (orders/ENG3_HOST_TENSOR_CORE.md + ENG3_R2_RESUME.md). A host (device="cpu") tensor's core members
// (zeros, full, from_host, to_host, clone, to host->host, astype) run on the CPU and call no CUDA API: std::memcpy,
// std::memset or a CPU loop. Before ENG3 they called cudaMemset / fill_kernel / cudaMemcpy(DeviceToDevice) /
// cast kernels on malloc'd memory (working only where the driver enables HMM) and cuda_check_last after a host memcpy
// (failing with no visible GPU). Device tensors keep their path unchanged.
//
// E3: the host casts reproduce the device kernels bit for bit. Each rule below is derived from the device code this TU
// compiles (sm_89, no fast-math, no -ftz), not from a library cast:
//  * ld<float> / st<float>: identity.
//  * ld<__half> = __half2float = PTX cvt.f32.f16 (cuda_fp16.hpp:709): exact widening; half subnormals become float
//    normals. NaN output: see kHostF16NaNToF32 below (measured on the device, ENG3 probe).
//  * st<__half> = __float2half = PTX cvt.rn.f16.f32 (cuda_fp16.hpp:550): IEEE 754 round-to-nearest-even, overflow to
//    +-Inf (|x| >= 65520), float subnormals (< 2^-126) round to a signed zero, half subnormals rounded RNE.
//  * ld<__nv_bfloat16> = __bfloat162float = `mov.b32 {0,h}` below sm_90 (cuda_bf16.hpp:588): the 16 bits shifted left
//    by 16, NaN payloads included.
//  * st<__nv_bfloat16> = __float2bfloat16 = PTX cvt.rn.bf16.f32 on sm_80+ (cuda_bf16.hpp:475): RNE on the top 16 bits
//    (subnormals kept, overflow to Inf). NaN output: see kHostF32NaNToBF16.
//  * cast_to_u8_kernel: v = fminf(255, fmaxf(0, rintf(ld(v)))); (uint8_t)v. rintf = cvt.rni (ties to even);
//    fmaxf(0, NaN) = 0.  cast_from_u8_kernel: st<T>((float)u), exact before st.
// Prior art: IEEE 754-2008 (binary16, binary32, conversion with roundTiesToEven); the bfloat16 format (Google Brain,
// 2018-2019; its RNE-by-adding-0x7FFF+lsb formulation is the common one, e.g. TensorFlow's and PyTorch's c10::BFloat16
// round_to_nearest_even -- unverified, lead to check: "c10 BFloat16 round_to_nearest_even"); the CUDA Math API
// __float2half_rn / __float2bfloat16_rn semantics and the PTX ISA cvt instruction. Taken: the formats and the rounding
// rule. Ours: the integer formulation of each rule here and the choice to mirror the engine's ld -> float -> st
// structure step for step, so a two-step cast (half -> float -> bfloat16) rounds exactly where the device does.
namespace {
inline uint32_t host_f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof u); return u; }
inline float host_bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, sizeof f); return f; }

// ENG3-F1 R3: NaN bits below were measured on sm_89 builds, over the ENG3
// probe census (artifacts/eng3/probe/device_probe.npz): all 2,046 half NaNs
// and 1,099 distinct float NaN words. Host/device NaN bits agree on that
// census and architecture. No claim is made for other architectures; default
// CMake also builds sm_90. These constants encode those measured conventions.
constexpr uint32_t kHostF16NaNToF32 = 0x7FFFFFFFu;  // measured half -> float
constexpr uint16_t kHostF32NaNToF16 = 0x7FFFu;      // measured float -> half
constexpr uint16_t kHostF32NaNToBF16 = 0x7FFFu;     // measured float -> bfloat16

// Right shift of an integer significand with round-to-nearest-even (shift >= 1). For shift >= 32 the significand
// (< 2^24 at every call site) is below half of the result's unit, so the result is 0.
inline uint32_t host_rne_shift(uint32_t m, int shift) {
  if (shift >= 32) return 0;
  const uint32_t q = m >> shift;
  const uint32_t rem = m & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1);
  return (rem > half || (rem == half && (q & 1u))) ? q + 1u : q;
}

// st<__half>: cvt.rn.f16.f32.
uint16_t host_f32_to_f16(float f) {
  const uint32_t u = host_f32_bits(f);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const uint32_t exp = (u >> 23) & 0xFFu, man = u & 0x7FFFFFu;
  if (exp == 0xFFu) return man ? kHostF32NaNToF16 : static_cast<uint16_t>(sign | 0x7C00u);
  if (exp == 0) return sign;  // float zero or subnormal (< 2^-126): below half of the smallest half subnormal
  const int e = static_cast<int>(exp) - 127;
  if (e > 15) return static_cast<uint16_t>(sign | 0x7C00u);  // >= 2^16: overflow to Inf
  if (e >= -14) {
    // Normal half: keep 10 of the 23 fraction bits, round the 13 dropped bits to nearest even. A carry out of the
    // fraction moves into the exponent (and from the largest finite half into 0x7C00, Inf), as in IEEE 754.
    uint32_t h = (static_cast<uint32_t>(e + 15) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
  }
  // Half subnormal: the value is m * 2^(e-23), i.e. m * 2^(e+1) units of 2^-24; a round up to 1024 is the smallest
  // normal (0x0400), which is the correct encoding.
  return static_cast<uint16_t>(sign | host_rne_shift(man | 0x800000u, -(e + 1)));
}

// ld<__half>: cvt.f32.f16 (exact).
float host_f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  if (exp == 0x1Fu) return host_bits_f32(man ? kHostF16NaNToF32 : (sign | 0x7F800000u));
  if (exp == 0) {
    if (man == 0) return host_bits_f32(sign);
    int e = -14;  // subnormal: normalize into a float normal
    while (!(man & 0x400u)) { man <<= 1; --e; }
    return host_bits_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | ((man & 0x3FFu) << 13));
  }
  return host_bits_f32(sign | ((exp - 15u + 127u) << 23) | (man << 13));
}

// st<__nv_bfloat16>: cvt.rn.bf16.f32 (sm_80+): RNE on the dropped 16 bits; no 32-bit overflow for any non-NaN input
// (the largest, 0xFF800000, plus 0x7FFF stays below 2^32).
uint16_t host_f32_to_bf16(float f) {
  const uint32_t u = host_f32_bits(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return kHostF32NaNToBF16;
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// ld<__nv_bfloat16> below sm_90: mov.b32 {0,h}.
inline float host_bf16_to_f32(uint16_t b) { return host_bits_f32(static_cast<uint32_t>(b) << 16); }

[[noreturn]] void host_float_only() { throw std::runtime_error("op supports float32/float16/bfloat16 only"); }
inline bool host_is_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

// The engine's ld<T>: element i of a float32/float16/bfloat16 buffer, as float.
float host_ld(DType dt, const void* p, int64_t i) {
  switch (dt) {
    case DType::Float32: { float v; std::memcpy(&v, static_cast<const char*>(p) + 4 * i, 4); return v; }
    case DType::Float16: return host_f16_to_f32(static_cast<const uint16_t*>(p)[i]);
    case DType::BFloat16: return host_bf16_to_f32(static_cast<const uint16_t*>(p)[i]);
    default: host_float_only();
  }
}
// The engine's st<T>.
void host_st(DType dt, void* p, int64_t i, float v) {
  switch (dt) {
    case DType::Float32: std::memcpy(static_cast<char*>(p) + 4 * i, &v, 4); return;
    case DType::Float16: static_cast<uint16_t*>(p)[i] = host_f32_to_f16(v); return;
    case DType::BFloat16: static_cast<uint16_t*>(p)[i] = host_f32_to_bf16(v); return;
    default: host_float_only();
  }
}

// rintf = cvt.rni.f32.f32: nearest integer, ties to even, sign of a zero result kept. Exact for every float: |v| >=
// 2^23 (and Inf/NaN) is returned as is; below that, floor(v) and v - floor(v) are exact, so the rounding mode of the
// host FPU never enters.
float host_rintf(float v) {
  if (!(std::fabs(v) < 8388608.0f)) return v;
  const float fl = std::floor(v);
  const float d = v - fl;
  float r = fl;
  if (d > 0.5f || (d == 0.5f && std::fmod(fl, 2.0f) != 0.0f)) r = fl + 1.0f;
  return std::copysign(r, v);
}
// cast_to_u8_kernel's element rule: fminf(255, fmaxf(0, rintf(v))), then (uint8_t). fmaxf returns the non-NaN operand,
// so NaN -> 0; +-0 -> 0; +Inf -> 255; -Inf -> 0.
uint8_t host_to_u8(float v) {
  v = host_rintf(v);
  v = (v > 0.0f) ? v : 0.0f;
  v = (v < 255.0f) ? v : 255.0f;
  return static_cast<uint8_t>(v);
}

// NDArray::astype's host branch: the same branch order and refusals as the device branch (to-u8, from-u8, float pair).
void host_astype_into(const NDArray& src, NDArray& out) {
  const int64_t n = src.numel();
  const void* s = src.data_ptr();
  void* d = out.data_ptr();
  if (out.dtype == DType::Uint8 && src.dtype != DType::Uint8) {
    if (!host_is_float(src.dtype)) host_float_only();
    uint8_t* o = static_cast<uint8_t*>(d);
    for (int64_t i = 0; i < n; ++i) o[i] = host_to_u8(host_ld(src.dtype, s, i));
    return;
  }
  if (src.dtype == DType::Uint8 && out.dtype != DType::Uint8) {
    if (!host_is_float(out.dtype)) host_float_only();
    const uint8_t* in = static_cast<const uint8_t*>(s);
    for (int64_t i = 0; i < n; ++i) host_st(out.dtype, d, i, static_cast<float>(in[i]));
    return;
  }
  if (!host_is_float(src.dtype) || !host_is_float(out.dtype)) host_float_only();
  for (int64_t i = 0; i < n; ++i) host_st(out.dtype, d, i, host_ld(src.dtype, s, i));
}
}  // namespace

NDArray NDArray::zeros(const Shape& shape, DType dtype, Device device) {
  NDArray a(shape, dtype, device);
  if (a.numel() > 0) {
    // ENG5-S site 3 (ENG5 S2): the fill's own returned status is checked (it was discarded: a failed fill returned
    // unwritten memory).
    if (device.is_cuda()) require_cuda_storage("NDArray::zeros", {{"a", &a}});
    if (device.is_cuda())
      check_cuda_status(cudaMemset(a.data_ptr(), 0, a.numel() * dtype_size(dtype)), "NDArray::zeros", "cudaMemset");
    else std::memset(a.data_ptr(), 0, a.numel() * dtype_size(dtype));  // ENG3 E2: host path, no CUDA call
  }
  return a;
}
NDArray NDArray::full(const Shape& shape, double value, DType dtype, Device device) {
  NDArray a(shape, dtype, device);
  int64_t n = a.numel();
  if (n == 0) return a;
  if (!device.is_cuda()) {
    // ENG3 E2/E3: fill_kernel's element rule st<T>(p, i, (float)value) on the CPU; the (float) narrowing is host code
    // on both paths. Non-float dtypes refuse with DISPATCH_FLOAT's message, as the device path does.
    if (!host_is_float(dtype)) host_float_only();
    const float v = static_cast<float>(value);
    for (int64_t i = 0; i < n; ++i) host_st(dtype, a.data_ptr(), i, v);
    return a;
  }
  DISPATCH_FLOAT(dtype, T, {
    require_cuda_storage("full", {{"a", &a}});
    fill_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), n, (float)value);
  });
  cuda_check_last("full");
  return a;
}
// P1T-M1: in-place fill through the EXISTING fill_kernel (no new kernel),
// queued on the engine stream like NDArray::full; an in-place engine write,
// so it bumps the Storage revision after enqueueing (core.h contract).
// Prior art: torch.Tensor.fill_ / numpy ndarray.fill (API shape only).
//
// P1T-FIX4 (sweep; review rounds found F05/V4-01 in this class): 62c8d9f launched on the CURRENT device, whatever the
// array's device. Now, for a non-empty array:
//  1. the array's device label is proven against its allocation (cuda_storage_device_mismatch; RuntimeError on a
//     mismatch, nothing launched);
//  2. a checked guard makes that device current (CheckedDeviceGuard: switch, launch, raising restore; the revision is
//     bumped once the launch is queued and checked, before the restore, so a failed restore cannot hide the write);
//  3. right before the launch, an error already pending in the calling thread's last-error slot is taken and raised as
//     such (nothing launched), so the post-launch check below can only report this launch's own error. CUDA 12.6
//     Programming Guide 3.2.12: "To ensure that any error returned by cudaPeekAtLastError() or cudaGetLastError() does
//     not originate from calls prior to the kernel launch, one has to make sure that the runtime error variable is set
//     to cudaSuccess just before the kernel launch, for example, by calling cudaGetLastError() just before the kernel
//     launch." (receipt artifacts/p1t_fix4/cuda_doc_quotes.txt). Taken: that rule. Ours: raising the pending error,
//     named as pre-existing, instead of discarding it.
//
// P1T-FIX5, round-5 review finding V5-04 (MINOR): fill_ launched the existing, NON-grid-stride fill_kernel (one thread
// per element, `if (i < n)`) with the baseline helper nblk(n), which narrows ceil(n / 256) to int. For an accepted
// extent of 2^40 + 1 fp32 elements (4 TiB + 4 bytes of metadata; shape and byte bounds fit int64) the block count
// 2^32 + 1 became 1: one block wrote 256 elements, the launch succeeded and the revision was bumped (review probes
// fill_grid_cpu.cpp, fill_grid_single_gpu.py). Now, before anything else (before the label proof, the device guard, any
// launch and the revision bump), fill_grid_blocks computes the block count in int64 and REFUSES (ValueError) an extent
// whose block count exceeds the grid's x-dimension limit; an accepted extent's launch covers every element
// (blocks * 256 >= n). Refusal, not a grid-stride fill: a grid-stride kernel would be a new core __global__, which the
// P1-T plan forbids. The shared nblk helper and the other engine kernels are unchanged (baseline, outside P1-T).
// The limit: CUDA C++ Programming Guide 12.6, "Compute Capabilities", Table "Technical Specifications per Compute
// Capability": "Maximum x-dimension of a grid of thread blocks" = 2^31-1 for every compute capability CUDA 12.6 supports
// (it is also cudaDeviceProp::maxGridSize[0] / cudaDevAttrMaxGridDimX; tests/test_dlpack.py test_fix5_v504_* reads it
// on this host: 2147483647). A hardware limit, not a tunable.
// Prior art: ISO C++17 integral conversions ([conv.integral]: an out-of-range signed conversion is implementation-
// defined, here a wrap) and the checked-narrowing rule of the C++ Core Guidelines (ES.46, gsl::narrow); CUDA's dim3 grid
// semantics. Taken: compute wide, check, then narrow. Ours: refusing at fill_'s boundary instead of capping the grid.
namespace {
constexpr int64_t kFillMaxGridX = 2147483647;  // 2^31-1: CUDA 12.6 grid x-dimension limit (see above)

int64_t fill_grid_blocks(int64_t n) {
  const int64_t blocks = n / kT + (n % kT != 0 ? 1 : 0);  // ceil(n / kT) for n >= 1, without forming n + kT - 1
  if (blocks > kFillMaxGridX)
    throw std::invalid_argument(
        "fill_: " + std::to_string(n) + " elements need " + std::to_string(blocks) + " blocks of " +
        std::to_string(kT) + " threads, more than the CUDA grid x-dimension limit of " +
        std::to_string(kFillMaxGridX) + " (2^31-1) blocks; fill_ launches one thread per element (the existing "
        "fill_kernel), so it covers at most " + std::to_string(kFillMaxGridX * kT) +
        " elements. Refused before any launch: nothing was written and the revision is unchanged");
  return blocks;
}
}  // namespace

void fill_(NDArray& a, double value) {
  if (!a.defined()) throw std::runtime_error("fill_: undefined array");
  if (!a.device.is_cuda()) throw std::runtime_error("fill_: CUDA arrays only");
  if (a.dtype != DType::Float32 && a.dtype != DType::Float16 && a.dtype != DType::BFloat16)
    throw std::runtime_error("op supports float32/float16/bfloat16 only");
  int64_t n = a.numel();
  if (n == 0) return;
  const int64_t blocks = fill_grid_blocks(n);  // P1T-FIX5 V5-04: int64 block count; refused here if over the limit
  const std::string mismatch = cuda_storage_device_mismatch(a, "fill_");
  if (!mismatch.empty()) throw std::runtime_error(mismatch);
  CheckedDeviceGuard guard(a.device.index, "fill_");
  const cudaError_t pending = cudaPeekAtLastError();  // P1T-FIX8 (sweep (k)): consumed once its report exists
  if (pending != cudaSuccess)
    throw_after_consuming(std::string("fill_: a CUDA error was already pending in this thread before the launch (") +
                             cudaGetErrorName(pending) + ": " + cudaGetErrorString(pending) +
                             "), from earlier work outside this call; taken from the error slot and reported here, nothing was launched "
                             "(P1T-FIX7: the call that set it and its device are unknown; the slot records neither)");
  DISPATCH_FLOAT(a.dtype, T, {
    // P1T-FIX5 V5-04: blocks <= 2^31-1 (checked above), so this conversion is exact and blocks * kT >= n.
    require_cuda_storage("fill_", {{"a", &a}});
    fill_kernel<T><<<static_cast<unsigned int>(blocks), kT>>>(static_cast<T*>(a.data_ptr()), n, (float)value);
  });
  // P1T-FIX7 (sweep (j), error attribution): the launch check names the kernel and the device, and does not claim the
  // launch failed: cudaGetLastError right after a launch reports the launch's own error OR an asynchronous error of
  // earlier work on that device (CUDA 12.6 Runtime API: it "may also return error codes from previous, asynchronous
  // launches"). FIX6 called the baseline cuda_check_last("fill_"), which named neither. The message still starts
  // "CUDA error at fill_" (that helper's text). Prior art: PyTorch's C10_CUDA_KERNEL_LAUNCH_CHECK note ("CUDA kernel
  // errors might be asynchronously reported at some other API call").
  {
    const cudaError_t le = cudaPeekAtLastError();  // P1T-FIX8 (sweep (k)): consumed once its report exists
    if (le != cudaSuccess)
      throw_after_consuming(std::string("CUDA error at fill_: ") + cudaGetErrorName(le) + ": " +
                               cudaGetErrorString(le) + " (cudaGetLastError right after launching fill_kernel on CUDA "
                               "device " + std::to_string(a.device.index) +
                               ": the launch's own error, or an asynchronous error of earlier work on that device)");
  }
  a.mark_modified();  // the write is queued: bump the revision BEFORE a restore failure can raise
  guard.restore();
}
NDArray NDArray::from_host(const void* src, const Shape& shape, DType dtype, Device device) {
  NDArray a(shape, dtype, device);
  size_t bytes = a.numel() * dtype_size(dtype);
  if (bytes == 0) return a;
  // ENG3 E2 (HOST-TENSOR-NEEDS-DEVICE): the error check belongs to the device copy only; a host copy calls no CUDA API.
  if (device.is_cuda()) {
    // ENG5-S site 4 (ENG5-F1 P4, ENG5-REV1 F10): the copy's own returned status is checked; Build B's slot check is
    // kept after it.
    require_cuda_storage("NDArray::from_host", {{"a", &a}});
    check_cuda_status(cudaMemcpy(a.data_ptr(), src, bytes, cudaMemcpyHostToDevice), "NDArray::from_host", "cudaMemcpy");
    cuda_check_last("from_host");
  } else {
    std::memcpy(a.data_ptr(), src, bytes);
  }
  return a;
}
void NDArray::to_host(void* dst) const {
  size_t bytes = numel() * dtype_size(dtype);
  if (bytes == 0) return;
  // ENG3 E2: as from_host.
  if (device.is_cuda()) {
    // ENG5-S site 5 (ENG5-F1 P4, ENG5-REV1 F10): the copy's own returned status is checked; Build B's slot check is
    // kept after it.
    require_cuda_storage("NDArray::to_host", {{"self", this}});
    check_cuda_status(cudaMemcpy(dst, data_ptr(), bytes, cudaMemcpyDeviceToHost), "NDArray::to_host", "cudaMemcpy");
    cuda_check_last("to_host");
  } else {
    std::memcpy(dst, data_ptr(), bytes);
  }
}
NDArray NDArray::clone() const {
  NDArray out(shape, dtype, device);
  size_t bytes = numel() * dtype_size(dtype);
  if (bytes) {
    // ENG5-S site 6 (ENG5 S2, CLONE-MEMCPY-UNCHECKED): the copy's own returned status is checked; a failed copy raised
    // nothing and returned an unwritten tensor before.
    if (device.is_cuda()) require_cuda_storage("NDArray::clone", {{"self", this}, {"out", &out}});
    if (device.is_cuda())
      check_cuda_status(cudaMemcpy(out.data_ptr(), data_ptr(), bytes, cudaMemcpyDeviceToDevice), "NDArray::clone",
                        "cudaMemcpy");
    else std::memcpy(out.data_ptr(), data_ptr(), bytes);  // ENG3 E2: host clone, no CUDA call
  }
  return out;
}
NDArray NDArray::to(Device dev) const {
  if (dev.is_cuda() == device.is_cuda()) return clone();
  NDArray out(shape, dtype, dev);
  size_t bytes = numel() * dtype_size(dtype);
  cudaMemcpyKind k = device.is_cuda() ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  // ENG5-S site 7 (ENG5 S2): the copy's own returned status is checked (both directions), as in clone.
  if (bytes) require_cuda_storage("NDArray::to", {{"self", device.is_cuda() ? this : nullptr}, {"out", dev.is_cuda() ? &out : nullptr}});
  if (bytes) check_cuda_status(cudaMemcpy(out.data_ptr(), data_ptr(), bytes, k), "NDArray::to", "cudaMemcpy");
  return out;
}
namespace {
// float/half -> uint8 (round, clamp [0,255]) and uint8 -> float/half.
template <typename T>
__global__ void cast_to_u8_kernel(const T* s, uint8_t* d, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = ld<T>(s, i);
    v = fminf(255.f, fmaxf(0.f, rintf(v)));
    d[i] = (uint8_t)v;
  }
}
template <typename T>
__global__ void cast_from_u8_kernel(const uint8_t* s, T* d, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<T>(d, i, (float)s[i]);
}
}  // namespace

NDArray NDArray::astype(DType dt) const {
  if (dt == dtype) return clone();
  NDArray out(shape, dt, device);
  int64_t n = numel();
  if (n == 0) return out;
  if (!device.is_cuda()) {  // ENG3 E2/E3 (HOST-ASTYPE-HMM): host cast on the CPU, bit-exact to the kernels below
    host_astype_into(*this, out);
    return out;
  }
  if (dt == DType::Uint8 && dtype != DType::Uint8) {
    DISPATCH_FLOAT(dtype, ST, {
      require_cuda_storage("astype_u8", {{"self", this}, {"out", &out}});
      cast_to_u8_kernel<ST><<<nblk(n), kT>>>(static_cast<ST*>(data_ptr()),
                                             static_cast<uint8_t*>(out.data_ptr()), n);
    });
    cuda_check_last("astype_u8");
    return out;
  }
  if (dtype == DType::Uint8 && dt != DType::Uint8) {
    DISPATCH_FLOAT(dt, DT, {
      require_cuda_storage("astype_from_u8", {{"self", this}, {"out", &out}});
      cast_from_u8_kernel<DT><<<nblk(n), kT>>>(static_cast<uint8_t*>(data_ptr()),
                                               static_cast<DT*>(out.data_ptr()), n);
    });
    cuda_check_last("astype_from_u8");
    return out;
  }
  DISPATCH_FLOAT(dtype, ST, {
    DISPATCH_FLOAT(dt, DT, {
      require_cuda_storage("astype", {{"self", this}, {"out", &out}});
      cast_kernel<ST, DT><<<nblk(n), kT>>>(static_cast<ST*>(data_ptr()),
                                           static_cast<DT*>(out.data_ptr()), n);
    });
  });
  cuda_check_last("astype");
  return out;
}
NDArray NDArray::reshape(const Shape& new_shape) const {
  // ENG1 E1 (RESHAPE-NEG1): at most one -1, inferred as numel / product(other extents). Refused, each with its own
  // message: two or more -1; any other negative extent; a -1 when the other extents' product is 0 (ambiguous); a
  // non-integer inferred extent. A shape without -1 keeps the old check and message; storage sharing is unchanged.
  // Prior art: PyTorch's reshape/view -1 inference (at::infer_size, ATen InferSize.h) and NumPy's reshape -1 rule
  // (unverified -- lead to check: "ATen InferSize.h infer_size_impl", "numpy reshape unknown dimension"). Taken: the
  // one -1 rule and the refusal set. Ours: the messages and their order (negative extents, then the -1 count).
  Shape resolved = new_shape;
  int infer_at = -1;
  for (size_t d = 0; d < new_shape.size(); ++d) {
    const int64_t e = new_shape[d];
    if (e == -1) {
      if (infer_at >= 0)
        throw std::runtime_error("reshape: only one dimension can be inferred (-1)");
      infer_at = static_cast<int>(d);
    } else if (e < 0) {
      throw std::runtime_error("reshape: invalid shape dimension " + std::to_string(e));
    }
  }
  if (infer_at >= 0) {
    Shape others = new_shape;
    others[infer_at] = 1;
    const int64_t known = numel_of(others);  // >= 0 here: no other extent is negative
    if (known == 0)
      throw std::runtime_error("reshape: cannot infer -1 when the other extents' product is 0");
    const int64_t n = numel();
    if (n % known != 0)
      throw std::runtime_error("reshape: cannot infer -1: " + std::to_string(n) +
                               " elements are not divisible by the other extents' product " +
                               std::to_string(known));
    resolved[infer_at] = n / known;
  }
  if (numel_of(resolved) != numel()) {
    throw std::runtime_error("reshape: element count mismatch");
  }
  NDArray out = *this;  // shares storage
  out.shape = resolved;
  return out;
}

// ------------------------------------------------------------- broadcasting
namespace {
struct DimSpec {
  int ndim;
  int64_t out_shape[TC_MAX_DIMS];
  int64_t out_str[TC_MAX_DIMS];   // contiguous strides of output
  int64_t a_str[TC_MAX_DIMS];     // broadcast strides into a (0 = broadcast)
  int64_t b_str[TC_MAX_DIMS];
};

// BWDF1-HOST-BEGIN: host-only helpers, standard library only. tensor_cuda/tests/test_bwdf1_zero_extent.py compiles
// this block's exact text with the host compiler (no CUDA, no GPU) to drive the dispatch guard and the shape rule
// directly; keep it self-contained.
std::string bcast_shape_text(const Shape& s) {
  std::string t = "[";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i) t += ", ";
    t += std::to_string(s[i]);
  }
  return t + "]";
}

// BWD-F1 Z2: NumPy's broadcasting rule. Shapes align at their last axis (a missing leading axis counts as 1); two
// extents are compatible when they are equal or one of them is 1, and the output extent is the other one. So 0
// against 1 gives 0 (an empty operand stays empty), and 0 against an extent above 1 is refused, naming both shapes.
// Before, the output extent was max(a, b): 0 against 1 gave 1, and ew_binary then launched over a non-empty output
// with the empty operand, whose storage is a null pointer (audit BWDA-F01/F03 witnesses: binary_kernel read from
// 0x0 under memcheck). For shapes with no zero extent the result is unchanged (equal -> that extent; one of them 1 ->
// the other, which is the max). The refusal runs on the host before any allocation or launch.
// Prior art: NumPy's documentation, "Broadcasting" (general broadcasting rules; an extent of 0 broadcasts only
// against 0 or 1), taken as is; the same rule is the Python array API standard's. Ours: the refusal text and its
// placement before any CUDA call.
Shape broadcast_shape(const Shape& a, const Shape& b) {
  int na = (int)a.size(), nb = (int)b.size(), n = na > nb ? na : nb;
  Shape out(n);
  for (int i = 0; i < n; ++i) {
    int64_t ad = (i < n - na) ? 1 : a[i - (n - na)];
    int64_t bd = (i < n - nb) ? 1 : b[i - (n - nb)];
    if (ad == bd) out[i] = ad;
    else if (ad == 1) out[i] = bd;
    else if (bd == 1) out[i] = ad;
    else
      throw std::runtime_error("shapes not broadcastable: " + bcast_shape_text(a) + " and " + bcast_shape_text(b) +
                               " (extents " + std::to_string(ad) + " and " + std::to_string(bd) + " at output axis " +
                               std::to_string(i) + ")");
  }
  return out;
}

// BWD-F1 Z2: where_nd's three-operand broadcast, the same rule folded left; a refusal names all three operand shapes
// (the inner call's message would name an intermediate shape). Prior art: NumPy's numpy.broadcast_shapes (n-ary form
// of the same rule). Ours: the message.
Shape broadcast_shape3(const Shape& c, const Shape& x, const Shape& y) {
  try {
    return broadcast_shape(broadcast_shape(c, x), y);
  } catch (const std::runtime_error&) {
    throw std::runtime_error("shapes not broadcastable: cond " + bcast_shape_text(c) + ", x " + bcast_shape_text(x) +
                             " and y " + bcast_shape_text(y));
  }
}

// BWD-F1 Z2 dispatch guard: refuse, before any allocation or launch, an operand with zero elements when the output
// has elements. Such an operand cannot be read (its storage is a null pointer), so a future shape bug fails here on
// the host instead of on the device. With the rule above no public path reaches it (an operand extent 0 makes the
// output extent 0); it is defence in depth. Extents are never negative, so "has zero elements" is "has an extent 0".
// Prior art: no prior art known to me for this exact check (a precondition assertion before a kernel launch is common
// practice; unverified -- lead to check: "empty operand non-empty output broadcast check").
void require_readable_operands(const char* op, const Shape& out, std::initializer_list<const char*> names,
                               std::initializer_list<const Shape*> shapes) {
  const auto empty = [](const Shape& s) {
    for (int64_t e : s)
      if (e == 0) return true;
    return false;
  };
  if (empty(out)) return;
  const char* const* name = names.begin();
  for (const Shape* s : shapes) {
    if (empty(*s))
      throw std::runtime_error(std::string(op) + ": operand " + *name + " " + bcast_shape_text(*s) +
                               " has no elements but the output " + bcast_shape_text(out) +
                               " has elements; refused before any launch");
    ++name;
  }
}
// BWDF1-HOST-END
}  // namespace

// BWD-F2 R2 (review BWDF1R1-F02): the rank ceiling of the fixed-size metadata arrays. Every launch spec in this file
// that is indexed by axis (DimSpec, ReduceSpec and reduce_kernel's coord, PermSpec, Dim3Spec, DimCopySpec, GatherSpec,
// FlipSpec) holds TC_MAX_DIMS slots, and NDArray::reshape / unsqueeze can build a larger rank as metadata only (an
// empty operand needs no storage at all). Each consumer calls this with the rank it will write into its spec, before
// any allocation, metadata write or CUDA call, so a rank-9 operand (empty or not) is refused on the host instead of
// writing slot 8 of an 8-slot array. Ranks within the ceiling are unchanged. Prior art: the engine's own TC_MAX_DIMS
// refusals at the DLPack and factory entries (bindings.cpp, P1T-FIX1 F03); a fixed-capacity launch descriptor checked
// against its capacity is common practice (no specific prior art known to me). Ours: the per-consumer placement.
void check_meta_rank(const char* op, int rank, const std::string& operands) {
  if (rank > TC_MAX_DIMS)
    throw std::runtime_error(std::string(op) + ": rank " + std::to_string(rank) + " exceeds TC_MAX_DIMS=" +
                             std::to_string(TC_MAX_DIMS) + ", the size of the op's metadata arrays (" + operands +
                             "); refused before any allocation");
}

namespace {
// broadcast strides of input `in` aligned to output of rank n.
void bcast_strides(const Shape& in, const Shape& out, int64_t* dst) {
  int n = (int)out.size(), nin = (int)in.size();
  Shape ist = contiguous_strides(in);
  for (int d = 0; d < n; ++d) {
    int id = d - (n - nin);
    if (id < 0) dst[d] = 0;
    else if (in[id] == 1 && out[d] != 1) dst[d] = 0;
    else dst[d] = ist[id];
  }
}

template <typename T>
__global__ void binary_kernel(const T* a, const T* b, T* out, DimSpec s,
                              int64_t n, int op) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, ao = 0, bo = 0;
  for (int d = 0; d < s.ndim; ++d) {
    int64_t c = rem / s.out_str[d];
    rem -= c * s.out_str[d];
    ao += c * s.a_str[d];
    bo += c * s.b_str[d];
  }
  float x = ld<T>(a, ao), y = ld<T>(b, bo), r;
  switch (op) { case 0: r = x + y; break; case 1: r = x - y; break;
                case 2: r = x * y; break; case 3: r = x / y; break;
                case 4: r = fmaxf(x, y); break; default: r = fminf(x, y); }
  st<T>(out, idx, r);
}

template <typename T>
__global__ void scalar_kernel(const T* a, T* out, int64_t n, float s, int op, int lhs) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = ld<T>(a, i), r;
  float l = lhs ? s : x, rr = lhs ? x : s;
  switch (op) { case 0: r = l + rr; break; case 1: r = l - rr; break;
                case 2: r = l * rr; break; default: r = l / rr; }
  st<T>(out, i, r);
}

template <typename T>
__global__ void unary_kernel(const T* a, T* out, int64_t n, int op) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = ld<T>(a, i), r;
  switch (op) {
    case U_NEG: r = -x; break;
    case U_EXP: r = expf(x); break;
    case U_LOG: r = logf(x); break;
    case U_SQRT: r = sqrtf(x); break;
    case U_RELU: r = x > 0 ? x : 0; break;
    case U_SIGMOID: r = 1.f / (1.f + expf(-x)); break;
    case U_TANH: r = tanhf(x); break;
    case U_GELU: r = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); break;
    case U_GELU_EXACT: r = 0.5f * x * (1.f + erff(0.7071067811865475f * x)); break;
    case U_ERF: r = erff(x); break;
    case U_SILU: r = x / (1.f + expf(-x)); break;
    case U_RECIP: r = 1.f / x; break;
    case U_ABS: r = fabsf(x); break;
    case U_SIGN: r = (x > 0) - (x < 0); break;
    case U_SIN: r = sinf(x); break;
    case U_COS: r = cosf(x); break;
    case U_TAN: r = tanf(x); break;
    case U_ASIN: r = asinf(x); break;
    case U_ACOS: r = acosf(x); break;
    case U_ATAN: r = atanf(x); break;
    case U_SINH: r = sinhf(x); break;
    case U_COSH: r = coshf(x); break;
    case U_LOG2: r = log2f(x); break;
    case U_LOG10: r = log10f(x); break;
    case U_FLOOR: r = floorf(x); break;
    case U_CEIL: r = ceilf(x); break;
    case U_ROUND: r = roundf(x); break;
    case U_ISNAN: r = isnan(x) ? 1.f : 0.f; break;
    case U_ISINF: r = isinf(x) ? 1.f : 0.f; break;
    case U_ISFINITE: r = isfinite(x) ? 1.f : 0.f; break;
    default: r = x;
  }
  st<T>(out, i, r);
}

template <typename T>
__global__ void nan_to_num_kernel(const T* a, T* out, int64_t n, float nan, float pinf, float ninf) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = ld<T>(a, i);
  if (isnan(x)) x = nan;
  else if (isinf(x)) x = x > 0 ? pinf : ninf;
  st<T>(out, i, x);
}

template <typename T>
__global__ void clamp_kernel(const T* a, T* out, int64_t n, float lo, float hi) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = ld<T>(a, i);
  st<T>(out, i, x < lo ? lo : (x > hi ? hi : x));
}

template <typename T>
__global__ void ge_kernel(const T* a, T* out, int64_t n, float s) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<T>(out, i, ld<T>(a, i) >= s ? 1.f : 0.f);
}
}  // namespace

// BWD-F1 Z2: NumPy's broadcast of two shapes (broadcast_shape above) for callers outside this file that must refuse
// before their own first CUDA call (ops::masked_fill allocates its fill first). Prior art: as broadcast_shape.
Shape broadcast_shapes(const Shape& a, const Shape& b) { return broadcast_shape(a, b); }

NDArray ew_binary(const NDArray& a, const NDArray& b, int op) {
  if (a.dtype != b.dtype) throw std::runtime_error("ew_binary dtype mismatch");
  check_meta_rank("ew_binary", std::max(a.ndim(), b.ndim()),  // BWD-F2 R2: DimSpec's slots
                  "operand a " + bcast_shape_text(a.shape) + ", operand b " + bcast_shape_text(b.shape));
  Shape out_shape = broadcast_shape(a.shape, b.shape);
  require_readable_operands("ew_binary", out_shape, {"a", "b"}, {&a.shape, &b.shape});  // BWD-F1 Z2 guard
  NDArray out(out_shape, a.dtype, a.device);
  int64_t n = out.numel();
  if (n == 0) return out;
  DimSpec s{};
  s.ndim = (int)out_shape.size();
  Shape ostr = contiguous_strides(out_shape);
  for (int d = 0; d < s.ndim; ++d) { s.out_shape[d] = out_shape[d]; s.out_str[d] = ostr[d]; }
  bcast_strides(a.shape, out_shape, s.a_str);
  bcast_strides(b.shape, out_shape, s.b_str);
  DISPATCH_FLOAT(a.dtype, T, {
    require_cuda_storage("ew_binary", {{"a", &a}, {"b", &b}, {"out", &out}});
    binary_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()),
        static_cast<T*>(b.data_ptr()), static_cast<T*>(out.data_ptr()), s, n, op);
  });
  cuda_check_last("ew_binary");
  return out;
}
NDArray ew_scalar(const NDArray& a, double scalar, int op, bool scalar_lhs) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n == 0) return out;
  DISPATCH_FLOAT(a.dtype, T, {
    require_cuda_storage("ew_scalar", {{"a", &a}, {"out", &out}});
    scalar_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()),
        static_cast<T*>(out.data_ptr()), n, (float)scalar, op, scalar_lhs ? 1 : 0);
  });
  cuda_check_last("ew_scalar");
  return out;
}
NDArray ew_unary(const NDArray& a, int op) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n == 0) return out;
  DISPATCH_FLOAT(a.dtype, T, {
    require_cuda_storage("ew_unary", {{"a", &a}, {"out", &out}});
    unary_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()),
        static_cast<T*>(out.data_ptr()), n, op);
  });
  cuda_check_last("ew_unary");
  return out;
}

// NOTE: a fused SwiGLU kernel (silu(gate)·up, one launch — kernel-opt plan
// Phase 5) was tried and REVERTED: kernel-level +38-40% but e2e +0.7% < the
// registered 2% loop gate; KERNEL_OPT_IMPLEMENTATION_LEDGER 2026-07-07.
NDArray ew_clamp(const NDArray& a, double lo, double hi) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("clamp", {{"a", &a}, {"out", &out}}); clamp_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), n, (float)lo, (float)hi); }); cuda_check_last("clamp"); }
  return out;
}
NDArray ew_nan_to_num(const NDArray& a, double nan, double pinf, double ninf) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("nan_to_num", {{"a", &a}, {"out", &out}}); nan_to_num_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), n, (float)nan, (float)pinf, (float)ninf); }); cuda_check_last("nan_to_num"); }
  return out;
}
NDArray ge_scalar(const NDArray& a, double sval) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n == 0) return out;
  DISPATCH_FLOAT(a.dtype, T, {
    require_cuda_storage("ge_scalar", {{"a", &a}, {"out", &out}});
    ge_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()),
        static_cast<T*>(out.data_ptr()), n, (float)sval);
  });
  cuda_check_last("ge_scalar");
  return out;
}

// ------------------------------------------------------------- reductions
// BWD-F3 E3 (review BWDF1R2-F06): the reduction-axis rule, shared by every reduction entry (reduce_impl, which writes
// ReduceSpec and serves reduce_sum / max / min / prod and every ops.cpp wrapper; reduce_arg; ops::mean, which reads
// the axes' extents itself before its sum). Before, each entry wrote `ax < 0 ? ax + nd : ax` straight into
// ReduceSpec::reduced[] and keep_shape[] and read a.shape[d]: sum([8]) on a rank-1 operand wrote reduced[8] (past the
// 8-slot array) and read a one-element shape vector at 8; sum([0, 0]) on [2] marked one axis but multiplied its
// extent twice (red_size 4), and the contiguous-tail kernel then read four elements of a two-element buffer. Now each
// axis is normalized and range-checked, and a repeated axis is refused, before anything is indexed or written.
// Valid, distinct axes are returned unchanged in order, so every accepted call computes exactly what it did before.
// Prior art: NumPy's normalize_axis_tuple / normalize_axis_index (numpy.core.numeric, numpy/core/src/multiarray;
// AxisError "axis 8 is out of bounds for array of dimension 1", ValueError "duplicate value in axis"); taken as the
// rule and the texts. Ours: one helper shared by the engine's entries, and the operand context after the text.
std::vector<int> normalize_reduce_axes(const char* op, const std::vector<int>& axes, const Shape& shape) {
  const int nd = (int)shape.size();
  auto ctx = [&]() {
    std::string t = " (axes [";
    for (size_t i = 0; i < axes.size(); ++i) t += (i ? ", " : "") + std::to_string(axes[i]);
    return t + "], operand " + bcast_shape_text(shape) + ")";
  };
  std::vector<int> out;
  out.reserve(axes.size());
  std::vector<char> seen((size_t)nd, 0);
  for (int ax : axes) {
    if (ax < -nd || ax >= nd)
      throw std::out_of_range(std::string(op) + ": axis " + std::to_string(ax) +
                              " is out of bounds for array of dimension " + std::to_string(nd) + ctx() +
                              "; refused before any allocation");
    const int d = ax < 0 ? ax + nd : ax;
    if (seen[(size_t)d])
      throw std::invalid_argument(std::string(op) + ": duplicate value in axis" + ctx() +
                                  "; refused before any allocation");
    seen[(size_t)d] = 1;
    out.push_back(d);
  }
  return out;
}

namespace {
struct ReduceSpec {
  int ndim;
  int64_t in_shape[TC_MAX_DIMS];
  int64_t in_str[TC_MAX_DIMS];    // contiguous strides of input
  int64_t out_str[TC_MAX_DIMS];   // contiguous strides of keepdim output
  int reduced[TC_MAX_DIMS];       // 1 if dim is reduced
  int64_t red_size;               // product of reduced dim sizes
};

// Trailing-axis fast path: one BLOCK per row (strided loads + shared-
// memory tree). The generic kernel below parallelizes over OUTPUTS
// only — for few-outputs/large-reduction shapes (softmax max/sum over
// the key axis: 16 outputs x 700 elements) that is 16 serial threads
// on the whole GPU, measured 533us for an 11K-element max.
template <typename T, int MODE>  // 0=sum 1=max 2=min 3=prod
__global__ void reduce_lastdim_kernel(const T* __restrict__ in,
                                      T* __restrict__ out,
                                      int64_t R, int64_t n_rows) {
  int64_t row = blockIdx.x;
  if (row >= n_rows) return;
  const T* p = in + row * R;
  // APA-MF2.1 item 2 (review F1): max/min start at their identities -inf/+inf (was
  // -3.4e38f/3.4e38f, which beat any row whose values all lie beyond it, e.g. a visible
  // score -3.402e38 next to -inf masked entries -> softmax 0/0). Only the start value
  // changed: the result is unchanged whenever the row max >= -3.4e38f (min <= 3.4e38f).
  // Prior art: PyTorch amax / FlashAttention-2 (Dao 2023) running max m = -inf.
  float acc = MODE == 0 ? 0.f
            : (MODE == 1 ? -INFINITY : (MODE == 2 ? INFINITY : 1.f));
  for (int64_t i = threadIdx.x; i < R; i += blockDim.x) {
    float v = ld<T>(p, i);
    if (MODE == 0) acc += v;
    else if (MODE == 1) acc = v > acc ? v : acc;
    else if (MODE == 2) acc = v < acc ? v : acc;
    else acc *= v;
  }
  __shared__ float sh[256];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int off = blockDim.x >> 1; off; off >>= 1) {
    if (threadIdx.x < off) {
      float o = sh[threadIdx.x + off];
      if (MODE == 0) sh[threadIdx.x] += o;
      else if (MODE == 1) sh[threadIdx.x] =
          o > sh[threadIdx.x] ? o : sh[threadIdx.x];
      else if (MODE == 2) sh[threadIdx.x] =
          o < sh[threadIdx.x] ? o : sh[threadIdx.x];
      else sh[threadIdx.x] *= o;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) st<T>(out, row, sh[0]);
}

template <typename T, int MODE>  // 0=sum 1=max 2=min 3=prod
__global__ void reduce_kernel(const T* in, T* out, ReduceSpec s, int64_t out_n) {
  int64_t oidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (oidx >= out_n) return;
  // decode out coords (reduced dims are size 1 here) -> base input offset
  int64_t rem = oidx, base = 0;
  int64_t coord[TC_MAX_DIMS];
  for (int d = 0; d < s.ndim; ++d) {
    int64_t c = rem / s.out_str[d];
    rem -= c * s.out_str[d];
    coord[d] = s.reduced[d] ? 0 : c;
    base += coord[d] * s.in_str[d];
  }
  // APA-MF2.1 item 2: -inf/+inf identities (was -3.4e38f/3.4e38f); see reduce_lastdim_kernel.
  float acc = MODE == 0 ? 0.f : (MODE == 1 ? -INFINITY : (MODE == 2 ? INFINITY : 1.f));
  for (int64_t r = 0; r < s.red_size; ++r) {
    int64_t rr = r, off = 0;
    for (int d = s.ndim - 1; d >= 0; --d) {
      if (!s.reduced[d]) continue;
      int64_t sz = s.in_shape[d];
      int64_t c = rr % sz; rr /= sz;
      off += c * s.in_str[d];
    }
    float v = ld<T>(in, base + off);
    if (MODE == 0) acc += v;
    else if (MODE == 1) acc = v > acc ? v : acc;
    else if (MODE == 2) acc = v < acc ? v : acc;
    else acc *= v;
  }
  st<T>(out, oidx, acc);
}

NDArray reduce_impl(const NDArray& a, std::vector<int> axes, bool keepdim, int mode) {
  int nd = a.ndim();
  check_meta_rank("reduce", nd, "operand " + bcast_shape_text(a.shape));  // BWD-F2 R2: ReduceSpec / coord slots
  // BWD-F3 E3 (BWDF1R2-F06): every axis normalized, range-checked and distinct before any shape read or spec write;
  // the loops below then read only valid, distinct, non-negative axes.
  axes = normalize_reduce_axes("reduce", axes, a.shape);
  if (axes.empty()) for (int d = 0; d < nd; ++d) axes.push_back(d);
  ReduceSpec s{};
  s.ndim = nd;
  Shape istr = contiguous_strides(a.shape);
  Shape keep_shape(nd);
  s.red_size = 1;
  for (int d = 0; d < nd; ++d) { s.in_shape[d] = a.shape[d]; s.in_str[d] = istr[d]; s.reduced[d] = 0; keep_shape[d] = a.shape[d]; }
  // BWD-F2 R7 (review BWDF1R1-F08): decide whether a reduced axis is empty before multiplying the reduced extents.
  // Before, red_size multiplied them in axis order, so an empty input reshaped to [2^32, 2^32, 0] overflowed int64 on
  // the first two extents before the 0 was reached. With an empty reduced axis the count is 0 (what the old product
  // gave whenever it did not overflow); otherwise every reduced extent is >= 1 and their product is at most the input's
  // element count, which the NDArray byte bound keeps inside int64 (checked anyway). Non-empty results are unchanged.
  // Prior art: P1T-FIX2's numel_of rule in this file (zero before multiplying); GCC's __builtin_mul_overflow (2015).
  bool reduced_empty = false;
  for (int ax : axes) { int d = ax < 0 ? ax + nd : ax; s.reduced[d] = 1; keep_shape[d] = 1; reduced_empty = reduced_empty || a.shape[d] == 0; }
  if (reduced_empty) {
    s.red_size = 0;
  } else {
    for (int ax : axes) {
      int d = ax < 0 ? ax + nd : ax;
      if (__builtin_mul_overflow(s.red_size, a.shape[d], &s.red_size))
        throw std::overflow_error("reduce: the reduced element count of " + bcast_shape_text(a.shape) +
                                  " overflows int64");
    }
  }
  Shape ostr = contiguous_strides(keep_shape);
  for (int d = 0; d < nd; ++d) s.out_str[d] = ostr[d];
  NDArray out(keep_shape, a.dtype, a.device);
  int64_t out_n = out.numel();
  // trailing-block fast path: reduced axes form the contiguous tail of
  // the shape -> rows are contiguous, one block per row
  bool trailing = true;
  {
    int first_red = nd;
    for (int d = 0; d < nd; ++d) if (s.reduced[d]) { first_red = d; break; }
    for (int d = first_red; d < nd; ++d) if (!s.reduced[d]) trailing = false;
    if (first_red == nd) trailing = false;       // nothing reduced
  }
  if (out_n > 0 && trailing && s.red_size > 1) {
    check_int_value("reduce", "output element count (launch grid)", out_n);
    DISPATCH_FLOAT(a.dtype, T, {
      require_cuda_storage("reduce_lastdim", {{"a", &a}, {"out", &out}});
      if (mode == 1) reduce_lastdim_kernel<T, 1><<<(unsigned)out_n, 256>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s.red_size, out_n);
      else if (mode == 2) reduce_lastdim_kernel<T, 2><<<(unsigned)out_n, 256>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s.red_size, out_n);
      else if (mode == 3) reduce_lastdim_kernel<T, 3><<<(unsigned)out_n, 256>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s.red_size, out_n);
      else reduce_lastdim_kernel<T, 0><<<(unsigned)out_n, 256>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s.red_size, out_n);
    });
    cuda_check_last("reduce_lastdim");
  } else if (out_n > 0) {
    DISPATCH_FLOAT(a.dtype, T, {
      require_cuda_storage("reduce", {{"a", &a}, {"out", &out}});
      if (mode == 1) reduce_kernel<T, 1><<<nblk(out_n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s, out_n);
      else if (mode == 2) reduce_kernel<T, 2><<<nblk(out_n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s, out_n);
      else if (mode == 3) reduce_kernel<T, 3><<<nblk(out_n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s, out_n);
      else reduce_kernel<T, 0><<<nblk(out_n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s, out_n);
    });
    cuda_check_last("reduce");
  }
  if (keepdim) return out;
  Shape squeezed;
  for (int d = 0; d < nd; ++d) if (!s.reduced[d]) squeezed.push_back(a.shape[d]);
  // All axes reduced -> rank-0 scalar (empty shape), not shape (1,).
  return out.reshape(squeezed);
}
}  // namespace

NDArray reduce_sum(const NDArray& a, const std::vector<int>& axes, bool keepdim) {
  return reduce_impl(a, axes, keepdim, 0);
}
NDArray reduce_max(const NDArray& a, const std::vector<int>& axes, bool keepdim) {
  return reduce_impl(a, axes, keepdim, 1);
}
NDArray reduce_min(const NDArray& a, const std::vector<int>& axes, bool keepdim) {
  return reduce_impl(a, axes, keepdim, 2);
}
NDArray reduce_prod(const NDArray& a, const std::vector<int>& axes, bool keepdim) {
  return reduce_impl(a, axes, keepdim, 3);
}
NDArray reduce_to(const NDArray& a, const Shape& target) {
  if (a.shape == target) return a.clone();
  // align target to a's rank by left-padding with 1s
  int nd = a.ndim(), nt = (int)target.size();
  std::vector<int> axes;
  for (int d = 0; d < nd; ++d) {
    int td = d - (nd - nt);
    int64_t tsz = (td < 0) ? 1 : target[td];
    // BWD-F1 Z3 (audit BWDA-F03): sum every axis where the target extent is 1 and the source extent is not 1,
    // including 0. Before, the test was `> 1`, so a zero-extent axis against a target 1 was never summed and the
    // reshape below raised "element count mismatch". A sum over an empty axis gives zeros (reduce_impl starts a sum
    // at 0 and reads no element). Axes with extents above 1 are summed exactly as before, so results for gradients
    // with no zero extent are bitwise unchanged. Prior art: PyTorch's Tensor.sum_to_size / at::sum_to (the gradient of
    // a broadcast operand is the sum over its broadcast axes), NumPy's empty sum (0); taken as is.
    if (tsz == 1 && a.shape[d] != 1) axes.push_back(d);
  }
  NDArray summed = axes.empty() ? a.clone() : reduce_sum(a, axes, /*keepdim=*/true);
  return summed.reshape(target);
}

// ------------------------------------------------------------- shape ops
namespace {
struct PermSpec { int ndim; int64_t out_shape[TC_MAX_DIMS]; int64_t out_str[TC_MAX_DIMS]; int64_t in_str_perm[TC_MAX_DIMS]; };
template <typename T>
__global__ void permute_kernel(const T* in, T* out, PermSpec s, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, ioff = 0;
  for (int d = 0; d < s.ndim; ++d) { int64_t c = rem / s.out_str[d]; rem -= c * s.out_str[d]; ioff += c * s.in_str_perm[d]; }
  st<T>(out, idx, ld<T>(in, ioff));
}
}  // namespace

NDArray permute(const NDArray& a, const std::vector<int>& dims) {
  int nd = a.ndim();
  check_meta_rank("permute", nd, "operand " + bcast_shape_text(a.shape));  // BWD-F2 R2: PermSpec's slots
  Shape in_str = contiguous_strides(a.shape);
  Shape out_shape(nd);
  PermSpec s{}; s.ndim = nd;
  for (int d = 0; d < nd; ++d) { int sd = dims[d] < 0 ? dims[d] + nd : dims[d]; out_shape[d] = a.shape[sd]; s.in_str_perm[d] = in_str[sd]; }
  Shape ostr = contiguous_strides(out_shape);
  for (int d = 0; d < nd; ++d) { s.out_shape[d] = out_shape[d]; s.out_str[d] = ostr[d]; }
  NDArray out(out_shape, a.dtype, a.device);
  int64_t n = out.numel();
  if (n > 0) {
    DISPATCH_FLOAT(a.dtype, T, {
      require_cuda_storage("permute", {{"a", &a}, {"out", &out}});
      permute_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s, n);
    });
    cuda_check_last("permute");
  }
  return out;
}
NDArray transpose2d_last(const NDArray& a) {
  int nd = a.ndim();
  std::vector<int> dims(nd);
  for (int d = 0; d < nd; ++d) dims[d] = d;
  std::swap(dims[nd - 1], dims[nd - 2]);
  return permute(a, dims);
}

// ------------------------------------------------------------- pow / compare / where
namespace {
template <typename T>
__global__ void pow_kernel(const T* a, T* out, int64_t n, float p) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<T>(out, i, powf(ld<T>(a, i), p));
}
__device__ __forceinline__ float cmp(float x, float y, int op) {
  switch (op) { case 0: return x > y; case 1: return x >= y; case 2: return x < y;
                case 3: return x <= y; case 4: return x == y; default: return x != y; }
}
template <typename T>
__global__ void compare_kernel(const T* a, const T* b, T* out, DimSpec s, int64_t n, int op) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, ao = 0, bo = 0;
  for (int d = 0; d < s.ndim; ++d) { int64_t c = rem / s.out_str[d]; rem -= c * s.out_str[d]; ao += c * s.a_str[d]; bo += c * s.b_str[d]; }
  st<T>(out, idx, cmp(ld<T>(a, ao), ld<T>(b, bo), op));
}
template <typename T>
__global__ void compare_scalar_kernel(const T* a, T* out, int64_t n, float s, int op) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<T>(out, i, cmp(ld<T>(a, i), s, op));
}
struct Dim3Spec { int ndim; int64_t out_str[TC_MAX_DIMS]; int64_t c_str[TC_MAX_DIMS]; int64_t x_str[TC_MAX_DIMS]; int64_t y_str[TC_MAX_DIMS]; };
// BWD-F2 R5 (review BWDF1R1-F07): the condition is loaded in its own dtype. Before, where_kernel took T (x's dtype) for
// the condition too, so a bool [4] condition under float32 data was read as four float32 values (16 bytes from a
// 4-byte buffer). A float condition of the data's dtype takes exactly the old predicate, ld<T>(c, i) != 0.f, so every
// result Build B gave for such a condition is bitwise unchanged; bool, uint8 and int64 conditions test the stored
// integer against zero. Prior art: NumPy's numpy.where / numpy.putmask (the condition is truth-tested in its own
// dtype, independent of the data's), taken as the rule. Ours: the per-dtype load.
template <typename C> __device__ __forceinline__ bool cond_at(const C* c, int64_t i) { return c[i] != C(0); }
template <> __device__ __forceinline__ bool cond_at<float>(const float* c, int64_t i) { return ld<float>(c, i) != 0.f; }
template <> __device__ __forceinline__ bool cond_at<__half>(const __half* c, int64_t i) { return ld<__half>(c, i) != 0.f; }
template <> __device__ __forceinline__ bool cond_at<__nv_bfloat16>(const __nv_bfloat16* c, int64_t i) { return ld<__nv_bfloat16>(c, i) != 0.f; }
template <typename T, typename C>
__global__ void where_kernel(const C* c, const T* x, const T* y, T* out, Dim3Spec s, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, co = 0, xo = 0, yo = 0;
  for (int d = 0; d < s.ndim; ++d) { int64_t cc = rem / s.out_str[d]; rem -= cc * s.out_str[d]; co += cc * s.c_str[d]; xo += cc * s.x_str[d]; yo += cc * s.y_str[d]; }
  st<T>(out, idx, cond_at<C>(c, co) ? ld<T>(x, xo) : ld<T>(y, yo));
}
}  // namespace

NDArray ew_pow(const NDArray& a, double p) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("pow", {{"a", &a}, {"out", &out}}); pow_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), n, (float)p); }); cuda_check_last("pow"); }
  return out;
}
NDArray compare(const NDArray& a, const NDArray& b, int op) {
  if (a.dtype != b.dtype) throw std::runtime_error("compare dtype mismatch");
  check_meta_rank("compare", std::max(a.ndim(), b.ndim()),  // BWD-F2 R2: DimSpec's slots
                  "operand a " + bcast_shape_text(a.shape) + ", operand b " + bcast_shape_text(b.shape));
  Shape os = broadcast_shape(a.shape, b.shape);
  require_readable_operands("compare", os, {"a", "b"}, {&a.shape, &b.shape});  // BWD-F1 Z2 guard
  NDArray out(os, a.dtype, a.device);
  int64_t n = out.numel();
  if (!n) return out;
  DimSpec s{}; s.ndim = (int)os.size();
  Shape ostr = contiguous_strides(os);
  for (int d = 0; d < s.ndim; ++d) { s.out_shape[d] = os[d]; s.out_str[d] = ostr[d]; }
  bcast_strides(a.shape, os, s.a_str); bcast_strides(b.shape, os, s.b_str);
  DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("compare", {{"a", &a}, {"b", &b}, {"out", &out}}); compare_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(b.data_ptr()), static_cast<T*>(out.data_ptr()), s, n, op); });
  cuda_check_last("compare");
  return out;
}
NDArray compare_scalar(const NDArray& a, double sv, int op) {
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("compare_scalar", {{"a", &a}, {"out", &out}}); compare_scalar_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), n, (float)sv, op); }); cuda_check_last("compare_scalar"); }
  return out;
}
NDArray where_nd(const NDArray& c, const NDArray& x, const NDArray& y) {
  const std::string ops_text = "cond " + bcast_shape_text(c.shape) + " " + dtype_name(c.dtype) + ", x " +
                               bcast_shape_text(x.shape) + " " + dtype_name(x.dtype) + ", y " +
                               bcast_shape_text(y.shape) + " " + dtype_name(y.dtype);
  check_meta_rank("where", std::max({c.ndim(), x.ndim(), y.ndim()}), ops_text);  // BWD-F2 R2: Dim3Spec's slots
  Shape os = broadcast_shape3(c.shape, x.shape, y.shape);  // BWD-F1 Z2: NumPy's rule, all three shapes named
  require_readable_operands("where", os, {"cond", "x", "y"}, {&c.shape, &x.shape, &y.shape});  // BWD-F1 Z2 guard
  // BWD-F2 R5 (BWDF1R1-F07): the data operands are both read as x's dtype, so they must match. Checked before the
  // allocation; the condition needs no check of its own, it is loaded in its own dtype below.
  // BWD-F3 D1 (closes BWDF1R2-F05 by ruling): where's contract requires x and y to match, so the mismatch is refused
  // for every call, before any work, including an empty output (BWD-F2 accepted that one as Build B's empty no-op,
  // and refused a non-empty one even when the condition never selects y). A domain refusal (BOUNDARY_F3.json).
  // Prior art: NumPy's where promotes x and y to one result dtype (no implicit promotion exists here, so a mismatch
  // is refused); no other prior art known to me.
  if (x.dtype != y.dtype)
    throw std::runtime_error("where: x has dtype " + std::string(dtype_name(x.dtype)) + " but y has " +
                             dtype_name(y.dtype) + "; the data operands must match (" + ops_text +
                             "); refused before any allocation");
  NDArray out(os, x.dtype, x.device);
  int64_t n = out.numel();
  if (!n) return out;
  Dim3Spec s{}; s.ndim = (int)os.size();
  Shape ostr = contiguous_strides(os);
  for (int d = 0; d < s.ndim; ++d) s.out_str[d] = ostr[d];
  bcast_strides(c.shape, os, s.c_str); bcast_strides(x.shape, os, s.x_str); bcast_strides(y.shape, os, s.y_str);
#define TC_WHERE_LAUNCH(CT)                                                                                     \
  require_cuda_storage("where", {{"c", &c}, {"x", &x}, {"y", &y}, {"out", &out}});                              \
  where_kernel<T, CT><<<nblk(n), kT>>>(static_cast<const CT*>(c.data_ptr()), static_cast<T*>(x.data_ptr()), \
                                       static_cast<T*>(y.data_ptr()), static_cast<T*>(out.data_ptr()), s, n)
  DISPATCH_FLOAT(x.dtype, T, {
    switch (c.dtype) {  // BWD-F2 R5: the condition's own dtype
      case DType::Float32: TC_WHERE_LAUNCH(float); break;
      case DType::Float16: TC_WHERE_LAUNCH(__half); break;
      case DType::BFloat16: TC_WHERE_LAUNCH(__nv_bfloat16); break;
      case DType::Bool: TC_WHERE_LAUNCH(uint8_t); break;
      case DType::Uint8: TC_WHERE_LAUNCH(uint8_t); break;
      case DType::Int64: TC_WHERE_LAUNCH(int64_t); break;
      default: throw std::runtime_error("where: unsupported condition dtype (" + ops_text + ")");
    }
  });
#undef TC_WHERE_LAUNCH
  cuda_check_last("where");
  return out;
}
NDArray broadcast_to(const NDArray& a, const Shape& shape) {
  // BWD-F1 Z2: check the shapes with NumPy's rule before NDArray::zeros allocates and fills the left operand, so a
  // refusal comes before any CUDA call. The output is broadcast_shape(shape, a.shape), as before (ew_binary computes
  // it again); results are unchanged. Prior art: NumPy's broadcasting rule (see broadcast_shape).
  check_meta_rank("broadcast_to", std::max((int)shape.size(), a.ndim()),  // BWD-F2 R2: before the zeros allocation
                  "target " + bcast_shape_text(shape) + ", operand " + bcast_shape_text(a.shape));
  (void)broadcast_shape(shape, a.shape);
  return ew_binary(NDArray::zeros(shape, a.dtype, a.device), a, 0);
}

// ------------------------------------------------------------- cat / slice
namespace {
struct DimCopySpec { int ndim; int64_t iter_shape[TC_MAX_DIMS]; int64_t iter_str[TC_MAX_DIMS]; int64_t big_str[TC_MAX_DIMS]; int dim; int64_t off; };
template <typename T, int FORWARD>  // FORWARD: big[bigoff]=small[i]; else small[i]=big[bigoff]
__global__ void dimcopy_kernel(const T* small_in, T* small_out, const T* big_in, T* big_out, DimCopySpec s, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, bigoff = 0;
  for (int d = 0; d < s.ndim; ++d) {
    int64_t c = rem / s.iter_str[d]; rem -= c * s.iter_str[d];
    if (d == s.dim) c += s.off;
    bigoff += c * s.big_str[d];
  }
  if (FORWARD) st<T>(big_out, bigoff, ld<T>(small_in, idx));
  else st<T>(small_out, idx, ld<T>(big_in, bigoff));
}
}  // namespace

// BWD-F1 Amendment 1 (Part C, C2): host checks for the multi-operand copy ops. Each refuses, before any allocation or
// CUDA call, an operand whose rank, non-copy extents, dtype or device differ from what the index arithmetic assumes, and
// any dim, offset or count out of range, with a runtime_error naming the op, the operand index and the shapes. Before,
// cat_nd took shape, dtype and device from arrs[0] and checked nothing else (a larger later operand wrote past the
// output; Voice KV-RV1 F1). Accepted inputs are unchanged. Prior art: NumPy's numpy.concatenate / numpy.stack rules
// (same rank; every extent equal except the concatenation axis, for stack every shape equal; an empty operand follows
// the same rule; axis in [-ndim, ndim), for stack [-(ndim+1), ndim]); taken as the reference. Ours: the messages, the
// device and dtype terms (NumPy promotes dtypes; this engine's copy kernel cannot, so a mismatch is refused).
namespace {
std::string copy_operand_text(const NDArray& a) {
  return bcast_shape_text(a.shape) + " " + dtype_name(a.dtype) + " on " + a.device.str();
}
bool same_device(const Device& a, const Device& b) { return a.type == b.type && a.index == b.index; }
// The dtype set of DISPATCH_FLOAT, checked before the allocation only when a launch would follow (some operand has
// elements): B threw the same text from inside the dispatch after allocating; an all-empty call launches nothing and
// keeps returning its (empty) result.
bool float_dtype(DType t) { return t == DType::Float32 || t == DType::Float16 || t == DType::BFloat16; }
}  // namespace

int check_copy_operands(const char* op, const std::vector<NDArray>& arrs, int dim, bool all_extents) {
  if (arrs.empty()) throw std::runtime_error(std::string(op) + ": empty input");
  const NDArray& a0 = arrs[0];
  const int nd = a0.ndim();
  const int lo = all_extents ? -(nd + 1) : -nd, hi = all_extents ? nd : nd - 1;  // stack inserts an axis
  if (nd == 0 && !all_extents)  // stack of rank-0 operands is valid (NumPy and Build B both give a rank-1 result)
    throw std::runtime_error(std::string(op) + ": operand 0 has shape [] (rank 0); operands need rank >= 1");
  if (dim < lo || dim > hi)
    throw std::runtime_error(std::string(op) + ": dim " + std::to_string(dim) + " out of range [" +
                             std::to_string(lo) + ", " + std::to_string(hi) + "] for operand 0 of shape " +
                             bcast_shape_text(a0.shape));
  const int d = all_extents ? -1 : (dim < 0 ? dim + nd : dim);
  // BWD-F2 R2 (BWDF1R1-F02): the rank the copy writes into DimCopySpec, before anything is allocated or written. For
  // stack that is the rank after its unsqueeze (rank-8 operands stack to rank 9); cat checks its operands' rank.
  check_meta_rank(op, nd + (all_extents ? 1 : 0), "operand 0 " + copy_operand_text(a0));
  bool any_elements = a0.numel() > 0;
  for (size_t i = 1; i < arrs.size(); ++i) {
    const NDArray& a = arrs[i];
    const std::string pair = " (operand " + std::to_string(i) + " " + copy_operand_text(a) + ", operand 0 " +
                             copy_operand_text(a0) + ")";
    if (a.ndim() != nd)
      throw std::runtime_error(std::string(op) + ": operand " + std::to_string(i) + " has rank " +
                               std::to_string(a.ndim()) + " but operand 0 has rank " + std::to_string(nd) + pair);
    for (int k = 0; k < nd; ++k)
      if (k != d && a.shape[k] != a0.shape[k])
        throw std::runtime_error(std::string(op) + ": operand " + std::to_string(i) + " has extent " +
                                 std::to_string(a.shape[k]) + " at dim " + std::to_string(k) + " but operand 0 has " +
                                 std::to_string(a0.shape[k]) +
                                 (all_extents ? "; every shape must be equal" : "; extents must match outside dim " +
                                                                                    std::to_string(d)) + pair);
    // BWD-F2 R1 (BWDF1R1-F03), check what is read: the output takes operand 0's dtype and device (Build B), and only
    // an operand whose bytes are copied (one with elements) must match them, because the copy kernel reads it as the
    // output's dtype on the output's device. An operand with no elements is never read, so its dtype and device are
    // not checked: cat([float32 [2, 3], float16 [0, 3]]) gives Build B's float32 [2, 3] again. Rank and extents stay
    // checked for every operand (they decide the output shape). Prior art: NumPy's numpy.concatenate (shapes checked
    // for every operand, empty ones included); ours: the bytes-read condition on the dtype and device terms (NumPy
    // promotes dtypes instead and has no device).
    if (a.numel() > 0 && a.dtype != a0.dtype)
      throw std::runtime_error(std::string(op) + ": operand " + std::to_string(i) + " has dtype " +
                               dtype_name(a.dtype) + " but operand 0 has " + dtype_name(a0.dtype) +
                               " (the output's dtype; operand " + std::to_string(i) + " has elements to copy)" + pair);
    if (a.numel() > 0 && !same_device(a.device, a0.device))
      throw std::runtime_error(std::string(op) + ": operand " + std::to_string(i) + " is on " + a.device.str() +
                               " but operand 0 is on " + a0.device.str() + " (the output's device; operand " +
                               std::to_string(i) + " has elements to copy)" + pair);
    any_elements = any_elements || a.numel() > 0;
  }
  if (any_elements && !float_dtype(a0.dtype))
    throw std::runtime_error(std::string(op) + ": op supports float32/float16/bfloat16 only (operand 0 " +
                             copy_operand_text(a0) + ")");
  return d;
}

NDArray cat_nd(const std::vector<NDArray>& arrs, int dim) {
  // BWD-F1 Amendment 1 C2: every term checked on the host before the output allocation (see check_copy_operands).
  dim = check_copy_operands("cat", arrs, dim, /*all_extents=*/false);
  int nd = arrs[0].ndim();
  Shape os = arrs[0].shape;
  // BWD-F2 R7 (BWDF1R1-F08): the concatenated extent as a checked sum (two individually representable [0, 2^62]
  // operands overflowed `total` before the constructor's byte bound could refuse), and every stride computed, before
  // the allocation. Values for accepted inputs are unchanged. Prior art: GCC's __builtin_add_overflow (2015);
  // CERT INT32-C (unverified -- lead to check). Ours: the placement.
  int64_t total = 0;
  for (size_t i = 0; i < arrs.size(); ++i)
    if (__builtin_add_overflow(total, arrs[i].shape[dim], &total))
      throw std::overflow_error("cat: the concatenated extent at dim " + std::to_string(dim) +
                                " overflows int64 at operand " + std::to_string(i) + " " +
                                copy_operand_text(arrs[i]));
  os[dim] = total;
  Shape big_str = contiguous_strides(os);
  std::vector<Shape> istrs;
  istrs.reserve(arrs.size());
  for (auto& a : arrs) istrs.push_back(contiguous_strides(a.shape));
  NDArray out(os, arrs[0].dtype, arrs[0].device);
  int64_t running = 0;
  for (size_t ai = 0; ai < arrs.size(); ++ai) {
    const NDArray& a = arrs[ai];
    DimCopySpec s{}; s.ndim = nd; s.dim = dim; s.off = running;
    const Shape& istr = istrs[ai];
    for (int d = 0; d < nd; ++d) { s.iter_shape[d] = a.shape[d]; s.iter_str[d] = istr[d]; s.big_str[d] = big_str[d]; }
    int64_t n = a.numel();
    if (n) { DISPATCH_FLOAT(out.dtype, T, { require_cuda_storage("cat", {{"a", &a}, {"out", &out}}); dimcopy_kernel<T, 1><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), nullptr, nullptr, static_cast<T*>(out.data_ptr()), s, n); }); }
    running += a.shape[dim];
  }
  cuda_check_last("cat");
  return out;
}
// ------------------------------------------------------------- embedding + optim
namespace {
// ENG6 E2/E3, ENG6-F1 F10. Prior art: PyTorch's embedding index check ("index out of range in self"; a host check for
// CPU tensors, CUDA_KERNEL_ASSERT at the read in its CUDA indexing kernels); the atomicCAS spin lock of "CUDA by
// Example" (Sanders and Kandrot, 2010). Taken: refuse every index outside [0, V), checked at the read; the lock. Ours:
// no device assert -- the first bad flat position (atomicMin) and its value go to a record the host reads after.
__device__ __forceinline__ void embed_note_bad(unsigned long long* rec, int64_t i, int64_t v) {
  const unsigned long long p = static_cast<unsigned long long>(i);
  if (atomicMin(&rec[0], p) <= p) return;
  while (atomicCAS(&rec[1], ~0ULL, 0ULL) != ~0ULL) {
  }
  volatile unsigned long long* r = rec;
  if (p < r[2]) {
    r[2] = p;
    r[3] = static_cast<unsigned long long>(v);
  }
  __threadfence();
  atomicExch(&rec[1], ~0ULL);
}
template <typename T>
__global__ void embed_fwd_kernel(const T* w, const int64_t* idx, T* out, int64_t row, int64_t n, int64_t V,
                                 unsigned long long* bad) {
  int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int64_t i = row ? k / row : k;
  const int64_t v = idx[i];
  if (v < 0 || v >= V) {
    if (bad) embed_note_bad(bad, i, v);
    return;
  }
  if (row) st<T>(out, k, ld<T>(w, v * row + k % row));
}
template <typename T>
__global__ void embed_bwd_kernel(const T* grad, const int64_t* idx, float* gWf, int64_t row, int64_t n, int64_t V,
                                 unsigned long long* bad) {
  int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int64_t i = row ? k / row : k;
  const int64_t v = idx[i];
  if (v < 0 || v >= V) {
    if (bad) embed_note_bad(bad, i, v);
    return;
  }
  if (row) atomicAdd(&gWf[v * row + k % row], ld<T>(grad, k));
}
template <typename T>
__global__ void sgd_kernel(T* p, const T* g, T* buf, int64_t n, float lr, float mom, float wd) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gi = ld<T>(g, i) + wd * ld<T>(p, i);
  float b = mom * ld<T>(buf, i) + gi;
  st<T>(buf, i, b);
  st<T>(p, i, ld<T>(p, i) - lr * b);
}
template <typename T>
__global__ void adam_kernel(T* p, const T* g, T* m, T* v, int64_t n, float lr,
                            float b1, float b2, float eps, float bc1, float bc2,
                            float wd, int decoupled) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float pi = ld<T>(p, i);
  float gi = ld<T>(g, i);
  if (!decoupled) gi += wd * pi;
  float mi = b1 * ld<T>(m, i) + (1.f - b1) * gi;
  float vi = b2 * ld<T>(v, i) + (1.f - b2) * gi * gi;
  st<T>(m, i, mi); st<T>(v, i, vi);
  float mhat = mi / bc1, vhat = vi / bc2;
  if (decoupled) pi -= lr * wd * pi;  // AdamW decoupled weight decay
  st<T>(p, i, pi - lr * mhat / (sqrtf(vhat) + eps));
}
template <typename T>
__global__ void lion_kernel(T* p, const T* g, T* m, int64_t n, float lr,
                            float b1, float b2, float wd) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gi = ld<T>(g, i), mi = ld<T>(m, i), pi = ld<T>(p, i);
  float upd = b1 * mi + (1.f - b1) * gi;
  float s = upd > 0 ? 1.f : (upd < 0 ? -1.f : 0.f);
  st<T>(p, i, pi - lr * (s + wd * pi));        // decoupled weight decay
  st<T>(m, i, b2 * mi + (1.f - b2) * gi);
}
template <typename T>
__global__ void radam_kernel(T* p, const T* g, T* m, T* v, int64_t n, float lr,
                             float b1, float b2, float eps, float bc1, float bc2,
                             float rect, int rectified, float wd, int decoupled) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float pi = ld<T>(p, i), gi = ld<T>(g, i);
  if (!decoupled) gi += wd * pi;
  float mi = b1 * ld<T>(m, i) + (1.f - b1) * gi;
  float vi = b2 * ld<T>(v, i) + (1.f - b2) * gi * gi;
  st<T>(m, i, mi); st<T>(v, i, vi);
  float mhat = mi / bc1;
  if (decoupled) pi -= lr * wd * pi;
  if (rectified) { float vhat = sqrtf(vi / bc2) + eps; pi -= lr * rect * mhat / vhat; }
  else pi -= lr * mhat;
  st<T>(p, i, pi);
}
template <typename T>
__global__ void rmsprop_kernel(T* p, const T* g, T* sq, int64_t n, float lr,
                               float alpha, float eps, float wd) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gi = ld<T>(g, i) + wd * ld<T>(p, i);
  float s = alpha * ld<T>(sq, i) + (1.f - alpha) * gi * gi;
  st<T>(sq, i, s);
  st<T>(p, i, ld<T>(p, i) - lr * gi / (sqrtf(s) + eps));
}
template <typename T>
__global__ void adagrad_kernel(T* p, const T* g, T* acc, int64_t n, float lr, float eps, float wd) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gi = ld<T>(g, i) + wd * ld<T>(p, i);
  float a = ld<T>(acc, i) + gi * gi;
  st<T>(acc, i, a);
  st<T>(p, i, ld<T>(p, i) - lr * gi / (sqrtf(a) + eps));
}
template <typename T>
__global__ void scale_kernel(T* p, int64_t n, float s) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) st<T>(p, i, ld<T>(p, i) * s);
}
}  // namespace

void lion_step(NDArray& param, const NDArray& grad, NDArray& m, double lr,
               double b1, double b2, double wd) {
  int64_t n = param.numel();
  if (!n) return;
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("lion_step", {{"param", &param}, {"grad", &grad}, {"m", &m}});
    lion_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()),
        static_cast<T*>(grad.data_ptr()), static_cast<T*>(m.data_ptr()), n,
        (float)lr, (float)b1, (float)b2, (float)wd);
  });
  cuda_check_last("lion_step");
  param.mark_modified();
  m.mark_modified();
}
void radam_step(NDArray& param, const NDArray& grad, NDArray& m, NDArray& v,
                double lr, double b1, double b2, double eps, double bc1, double bc2,
                double rect, bool rectified, double wd, bool decoupled) {
  int64_t n = param.numel();
  if (!n) return;
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("radam_step", {{"param", &param}, {"grad", &grad}, {"m", &m}, {"v", &v}});
    radam_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()),
        static_cast<T*>(grad.data_ptr()), static_cast<T*>(m.data_ptr()),
        static_cast<T*>(v.data_ptr()), n, (float)lr, (float)b1, (float)b2, (float)eps,
        (float)bc1, (float)bc2, (float)rect, rectified ? 1 : 0, (float)wd, decoupled ? 1 : 0);
  });
  cuda_check_last("radam_step");
  param.mark_modified();
  m.mark_modified();
  v.mark_modified();
}
void rmsprop_step(NDArray& param, const NDArray& grad, NDArray& sq, double lr,
                  double alpha, double eps, double wd) {
  int64_t n = param.numel();
  if (!n) return;
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("rmsprop_step", {{"param", &param}, {"grad", &grad}, {"sq", &sq}});
    rmsprop_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()),
        static_cast<T*>(grad.data_ptr()), static_cast<T*>(sq.data_ptr()), n,
        (float)lr, (float)alpha, (float)eps, (float)wd);
  });
  cuda_check_last("rmsprop_step");
  param.mark_modified();
  sq.mark_modified();
}
void adagrad_step(NDArray& param, const NDArray& grad, NDArray& acc, double lr,
                  double eps, double wd) {
  int64_t n = param.numel();
  if (!n) return;
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("adagrad_step", {{"param", &param}, {"grad", &grad}, {"acc", &acc}});
    adagrad_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()),
        static_cast<T*>(grad.data_ptr()), static_cast<T*>(acc.data_ptr()), n,
        (float)lr, (float)eps, (float)wd);
  });
  cuda_check_last("adagrad_step");
  param.mark_modified();
  acc.mark_modified();
}
void scale_(NDArray& param, double s) {
  int64_t n = param.numel();
  if (!n) return;
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("scale_", {{"param", &param}});
    scale_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()), n, (float)s);
  });
  cuda_check_last("scale_");
  param.mark_modified();
}

namespace {
template <typename T>
__global__ void apa_qg_kernel(const T* rotated, const T* boundaries, const T* codebook,
                              T* out, int nb, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = ld<T>(rotated, i);
  int lo = 0, hi = nb;
  // NARROW-F1 R-F2. Prior art: Bloch (2006), "Nearly All Binary Searches and Mergesorts are Broken"; CERT C INT32-C.
  // Taken: the midpoint form lo + (hi - lo) / 2.
  while (lo < hi) { int mid = lo + (hi - lo) / 2; if (ld<T>(boundaries, mid) < x) lo = mid + 1; else hi = mid; }
  st<T>(out, i, ld<T>(codebook, lo));
}
}  // namespace

// NARROW-I1 F1 (D1), F4 (R-6 b). Prior art: CERT C INT31-C (range check before a narrowing conversion); ENG6's
// check_int_value. Taken: both. Ours: the operand list of this entry.
NDArray apa_quantize_gather(const NDArray& rotated, const NDArray& boundaries,
                            const NDArray& codebook) {
  if (boundaries.dtype != rotated.dtype || codebook.dtype != rotated.dtype)
    throw std::runtime_error(std::string("apa_quantize_gather: boundaries and codebook must have rotated's dtype ") +
                             dtype_name(rotated.dtype) + " (got " + dtype_name(boundaries.dtype) + " and " +
                             dtype_name(codebook.dtype) + "); refused");
  if (boundaries.device.type != rotated.device.type || boundaries.device.index != rotated.device.index ||
      codebook.device.type != rotated.device.type || codebook.device.index != rotated.device.index)
    throw std::runtime_error("apa_quantize_gather: boundaries and codebook must be on rotated's device " +
                             rotated.device.str() + " (got " + boundaries.device.str() + " and " +
                             codebook.device.str() + "); refused");
  check_int_value("apa_quantize_gather", "boundaries.numel()", boundaries.numel());
  if (codebook.numel() <= boundaries.numel())
    throw std::runtime_error("apa_quantize_gather: codebook.numel() = " + std::to_string(codebook.numel()) +
                             " is below boundaries.numel() + 1 = " + std::to_string(boundaries.numel()) +
                             " + 1, the entries the kernel reads; refused");
  NDArray out(rotated.shape, rotated.dtype, rotated.device);
  int64_t n = rotated.numel();
  int nb = (int)boundaries.numel();
  if (n) {
    DISPATCH_FLOAT(rotated.dtype, T, {
      require_cuda_storage("apa_quantize_gather", {{"rotated", &rotated}, {"boundaries", &boundaries}, {"codebook", &codebook}, {"out", &out}});
      apa_qg_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(rotated.data_ptr()),
          static_cast<T*>(boundaries.data_ptr()), static_cast<T*>(codebook.data_ptr()),
          static_cast<T*>(out.data_ptr()), nb, n);
    });
    cuda_check_last("apa_quantize_gather");
  }
  return out;
}

// ------------------------------------------------------- selective APA attention
// Fused sparse APA-Quant attention. One block per (b,h,query-row); blockDim
// threads cooperate over the S keys. Mirrors the Rust selective reference:
//   1) bulk_j = q . k_quant_j   over ALL keys (cheap, quantized keys)
//   2) build a refine threshold from the BULK scores (z-score: mean+z*std of
//      |bulk|), so the top ~refine_percentile keys are "selected"
//   3) score_j = selected ? (q . k_exact_j)   [full precision, ONLY here]
//                         : bulk_j
//   4) online softmax over score_j, accumulate sum_j softmax_j * v_j
// The full-precision dot is computed ONLY for selected keys — that is the whole
// point: ~85% of keys never get an exact matmul. Never materializes L x S.
//
// q,k,k_quant,v: (B,H,L,D) / (B,H,S,D) row-major. out: (B,H,L,D). z is the
// precomputed z-score for refine_percentile (host-side _norm_ppf). is_causal
// masks keys j>i. D is capped at TC_APA_MAXD for the per-thread reduction buffers.
constexpr int TC_APA_MAXD = 512;   // bumped 256->512 for Gemma 4 global
                                   // (MQA head_dim 512); nvcc-verified to
                                   // compile clean at D=512 (42 regs, 0
                                   // spills — acc[] is already local, the
                                   // register-cliff fear was imaginary)
// DMAX is the compile-time size of the per-thread acc[] register array. Sizing it
// to the actual head_dim (64/128) instead of the 256 worst case keeps acc[] in
// registers/L1 instead of spilling to local (global-backed) memory — a large win
// on the selective kernel's hot inner loop. The launcher dispatches the smallest
// DMAX >= D. qsh/osh stay TC_APA_MAXD: they are __shared__, not per-thread, so
// they cost shared memory (cheap, plentiful) not registers.
// ----------------------------------------------------------------------------
// Warp-cooperative key processing (kernel-opt Addendum 2, workstream A5).
//
// Problem (ncu receipt, docs/KERNEL_OPT_PLAN_ADDENDUM_2.md): the prior loop
// (`for j = tid; j < s_max; j += nt`) gives each THREAD its own key row. At
// any fixed dimension offset d, the 32 lanes of a warp are then reading 32
// DIFFERENT key rows, D floats apart — one cache-line sector per lane instead
// of one sector serving the whole warp (25.3 sectors/request measured,
// ~4 optimal; 88.1% of warp stall cycles on L1TEX scoreboard waits).
//
// Fix: assign KEYS to WARPS, not threads. `for j = warp; j < s_max; j += nwarp`
// — each of the block's `nwarp` warps (nt=128 -> nwarp=4) owns a disjoint
// strided subset of keys, exactly mirroring the old per-thread strided
// assignment one level up. Within one warp's key j, the 32 lanes split the D
// dimension: lane `lane` reads elements `lane, lane+32, lane+64, ...` of the
// SAME key row. At a fixed unrolled step every lane's address differs by one
// element (4 bytes) — a single coalesced 128B-or-less transaction serves the
// whole warp instead of 32. A `__shfl_down_sync` butterfly reduces the 32
// partial products to the per-warp dot, then `__shfl_sync(mask, v, 0)`
// broadcasts it back to all 32 lanes (every lane needs the scalar score to
// keep its own online-softmax state in lockstep — cheap registers-only
// broadcast, no shared memory, no extra syncthreads).
//
// Per-DMAX lane-to-element mapping (all D in {64,128,256,512} divide evenly
// by warpSize=32, so no ragged last-lane case exists for the score dim):
//   D=64  -> 2 elements/lane   D=128 -> 4/lane   D=256 -> 8/lane   D=512 -> 16/lane
// Plain scalar `ld<T>` reads are kept (not float2/half2 vector loads): the
// coalescing win already comes from 32 lanes hitting one contiguous 128B (f32)
// or 64B (f16/bf16) span per step — vectorizing further would halve the
// instruction count but the access is already fully coalesced, and a vector
// path would need three more ld<T> specializations (half2/bfloat162 packed
// loads through a currently scalar-only ld<T> abstraction) for a gain ncu
// would show as "instruction count", not "sectors/request" (already ~1
// optimal post-fix). Left as a documented follow-up, not required here.
//
// Value accumulation shares the exact same per-thread-per-key stall pattern
// (`for d = 0..VD: acc[d] = ...; ld<T>(vj, d)` — same uncoalesced row-per-
// thread read). Folded into the SAME warp-cooperative loop: since every lane
// in the warp now holds an IDENTICAL (m, l, score) after the broadcast, lane
// ownership of `acc` is split across the warp instead of replicated — lane
// `lane` owns acc slots `d = lane, lane+32, ...` (register footprint per
// thread drops from VD to ceil(VD/32), e.g. 512 -> 16 — a register WIN, not
// just parity) and reads `v[d]` at exactly the offsets it owns (same
// coalesced-across-lanes pattern as the score dot). No cross-lane reduction
// needed for acc at all (each lane's slice is disjoint, not a partial sum),
// which is a genuine simplification over the old per-thread-full-acc + final
// warp-shfl-reduce path.
//
// APA invariant preserved exactly: same bulk dot per key (now warp-summed
// instead of thread-summed — different FLOATING-POINT REDUCTION ORDER,
// same mathematical sum), same sum/sumsq -> mean/var -> z-score thr, same
// |bulk*scale| >= thr refine decision, same online-softmax recurrence
// (m, l updates use the identical formulas, just computed redundantly on
// all 32 lanes of the owning warp instead of once per thread). Only WHICH
// lanes compute what changed; the algorithm is bit-for-bit the same modulo
// float reassociation, exactly the class of change the sharpened invariant
// (ledger 2026-07-07) explicitly allows.
//
// DISPATCH (A5 lead iteration, 2026-07-07): the warp-cooperative path is NOT
// unconditional. Indicative measurement showed it wins big everywhere the
// D-loop is long or the grid is full (all prefill; decode at D>=128:
// +58%..+478%) but LOSES at D=64 decode (GPT-OSS geometry, -14%..-29%): with
// only 2 elements/lane per key, the shuffle/broadcast overhead is not
// amortized and warp-granularity key streaming (4 independent streams/block)
// surrenders the ILP that per-thread streaming (128 streams/block) had —
// and that shape was never memory-pattern-bound in the first place (Phase
// 0.2 ncu: compute/launch-shape-bound at 3% SM throughput; A1 split-K was
// its fix). So BOTH paths are compiled, selected by the WCOOP template
// parameter, and the launchers choose per launch:
//   - DMAX == 64 && decode-shaped (apa_selective_decode_shaped: L==1 and
//     rows < 2*TC_APA_SM_COUNT, mirroring the split-K heuristic's notion of
//     decode)                         -> WCOOP=false (per-thread, pre-A5 code)
//   - DMAX == 64 otherwise (prefill)  -> WCOOP=true
//   - DMAX >= 128 (all shapes)        -> WCOOP=true
//   - split-K stats/split kernels at DMAX==64 -> WCOOP=false ALWAYS (that
//     path is decode-only by construction, dispatch-gated on L==1)
// The WCOOP=false branches below are the exact pre-A5 per-thread code,
// restored verbatim so the regressed shapes return to their pre-A5 timings
// and bit-identical outputs.
// ----------------------------------------------------------------------------

template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_kernel(
    const T* q, const T* k, const T* kq, const T* v, T* out,
    int B, int H, int L, int S, int D, int VD, float scale, float zthr,
    int is_causal, int KVH, int group) {
  // GQA-aware: q has H query heads; k/kq/v have KVH key/value heads (KVH <= H,
  // group = H/KVH). Query head h reads KV head h/group, so the KV tensors are
  // NEVER expanded to H heads — saves materializing the 4x-repeated k_rep/v_rep.
  int row = blockIdx.x;            // flat (b,h,i) over the Q heads
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;            // which of the KVH heads this query head uses
  int tid = threadIdx.x;
  int nt = blockDim.x;
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31;
  int warp = tid >> 5;
  int nwarp = nt >> 5;              // == 4 for nt=128

  const T* qrow = q + (int64_t)row * D;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const T* kqbase = kq + kvbh * S * D;
  const T* vbase = v + kvbh * S * VD;

  // Load this query vector into shared memory (D <= DMAX <= TC_APA_MAXD).
  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  // BOTTOM-RIGHT causal: query row i sits at ABSOLUTE key index
  // (S-L)+i (the prefill-continuation / cache regime where S>L), so it
  // sees keys 0..(S-L)+i. The old s_max=i+1 was top-left — correct only
  // at S==L (square, no cache), and SILENTLY blinds queries to the most
  // recent S-L keys otherwise (the 121->11M ppl bug class). Reduces to
  // i+1 exactly when S==L.
  int s_max = is_causal ? ((S - L) + i + 1) : S;
  __shared__ float red[256];

  // Pass 1: bulk scores -> sum/sumsq of |bulk| for the z-score threshold.
  // WCOOP=true: each warp owns a strided subset of keys; within a key, lanes
  // split D contiguously and shfl-reduce the dot (see block comment).
  // WCOOP=false: pre-A5 per-thread strided keys (each thread's sum/sumsq is a
  // genuine disjoint partial).
  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = lane; d < D; d += 32) dot += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(FULL, dot, off);
      dot = __shfl_sync(FULL, dot, 0);   // broadcast the warp's dot to all lanes
      float a = fabsf(dot * scale);
      sum += a; sumsq += a * a;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += qsh[d] * ld<T>(kqj, d);
      float a = fabsf(dot * scale);
      sum += a; sumsq += a * a;
    }
  }
  // WCOOP: sum/sumsq are per-WARP totals, identical across all 32 lanes of
  // the owning warp (redundant, not partial) — only lane 0 contributes, else
  // each warp's contribution is overcounted 32x. Per-thread: all contribute.
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float total = red[0]; __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float total_sq = red[0]; __syncthreads();

  float cnt = (float)s_max;
  float mean = total / cnt;
  float var = total_sq / cnt - mean * mean;
  float thr = mean + zthr * sqrtf(fmaxf(var, 0.f));

  // Pass 2: SINGLE pass with an online softmax (FlashAttention-style).
  // WCOOP=true: per-WARP state, all 32 lanes carrying identical (m, l)
  // (redundant scalar work, cheap) while VALUE accumulation is split across
  // lanes: lane `lane` owns acc slots d = lane, lane+32, ... (ceil(VD/32)
  // registers). WCOOP=false: pre-A5 per-thread state, full acc[VD] each.
  float m = -1e30f, l = 0.f;
  constexpr int ACCN = WCOOP ? ((DMAX + 31) / 32) : DMAX;
  float acc[ACCN];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;
  } else {
    for (int d = 0; d < VD; ++d) acc[d] = 0.f;
  }

  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = lane; d < D; d += 32) bulk += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) bulk += __shfl_down_sync(FULL, bulk, off);
      bulk = __shfl_sync(FULL, bulk, 0);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = lane; d < D; d += 32) ex += qsh[d] * ld<T>(kj, d);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ex += __shfl_down_sync(FULL, ex, off);
        ex = __shfl_sync(FULL, ex, 0);
        score = ex * scale;
      } else {
        score = bulk;
      }
      // online softmax update — identical formula on every lane (redundant,
      // not partitioned: m/l are scalars, not worth splitting across lanes).
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) {
        int d = lane + dl * 32;
        if (d < VD) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
      }
      m = m_new;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = 0; d < D; ++d) ex += qsh[d] * ld<T>(kj, d);
        score = ex * scale;
      } else {
        score = bulk;
      }
      // online softmax update
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      for (int d = 0; d < VD; ++d) acc[d] = acc[d] * corr + w * ld<T>(vj, d);
      m = m_new;
    }
  }

  // Merge the per-thread (WCOOP=false) or per-warp-replicated (WCOOP=true)
  // online-softmax states. m's max-reduction is duplicate-safe either way;
  // l is a SUM, so under WCOOP only lane 0 of each warp contributes (every
  // lane holds the identical warp-total — 32x overcount otherwise).
  red[tid] = m; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] = fmaxf(red[tid], red[tid+off]); __syncthreads(); }
  float gmax = red[0]; __syncthreads();

  float rescale = __expf(m - gmax);
  // denom
  red[tid] = (WCOOP && lane != 0) ? 0.f : (l * rescale); __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float denom = red[0]; __syncthreads();
  float inv = denom > 0.f ? 1.f / denom : 0.f;

  // Combine per-warp partials per dim. WCOOP=true: acc is lane-DISJOINT
  // (each lane owns distinct d's), so each lane just writes its owned slots
  // into wpart[warp][d] — no shfl-reduce needed. WCOOP=false (pre-A5): each
  // thread holds a full partial acc[d]; warp shfl-reduce then lane 0 writes.
  // The cross-warp combine below is common to both.
  __shared__ float osh[DMAX];
  __shared__ float wpart[4][DMAX];   // [warp][dim] partials; nt=128 -> 4 warps
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      int d = lane + dl * 32;
      if (d < VD) wpart[warp][d] = acc[dl] * rescale;
    }
  } else {
    for (int d = 0; d < VD; ++d) {
      float val = acc[d] * rescale;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(FULL, val, off);
      if (lane == 0) wpart[warp][d] = val;
    }
  }
  __syncthreads();
  for (int d = tid; d < VD; d += nt) {
    float s = 0.f;
    for (int w = 0; w < nwarp; ++w) s += wpart[w][d];
    osh[d] = s;
  }
  __syncthreads();

  T* orow = out + (int64_t)row * VD;
  for (int d = tid; d < VD; d += nt) st<T>(orow, d, osh[d] * inv);
}

// ============================================================================
// APA SELECTIVE — SPLIT-K DECODE PATH (kernel-opt Addendum 1, workstream A1).
//
// Problem (ncu receipt, Phase 0.2): apa_selective_kernel launches one block
// per (b,h,query-row) = B*H*L blocks. At decode L=1, that is only B*H blocks
// (16 on a real shape) against 56 SMs -> 8.33% achieved occupancy, "0.0 full
// waves" — most of the chip sits idle while a handful of blocks stride over
// a long S alone. Prefill (L large) already fills the grid; this path is
// decode-only by construction (see the dispatch heuristic below).
//
// Fix: flash-decoding-style split-K. The APA invariant (docs/
// KERNEL_OPT_PLAN_ADDENDUM_1.md) requires the SAME threshold as the existing
// kernel — derived from full-key-range bulk-score statistics — and the SAME
// per-key bulk-vs-refine decision and softmax math. Splitting the key range
// across blocks would make each block see only a slice of the keys, which
// cannot reproduce a global mean/var without a cross-block reduction. So the
// threshold is computed in an separate, dedicated stage over the FULL key
// range (mirroring apa_selective_kernel's pass 1 exactly, same recompute-not-
// cache structure as the fused kernel), and only pass 2 (already a pure
// per-key function of the precomputed threshold) is split across blocks:
//
//   [[stats kernel]]  1 block/row, all keys -> thr[row]   (== fused pass 1)
//   [[split kernel]]  P blocks/row, keys strided within a partition -> one
//                     online-softmax partial (m, l, acc[VD]) per (row, part)
//                     (== fused pass 2, restricted to the partition's keys)
//   [[merge kernel]]  1 block/row, reduce the P partials with the standard
//                     online-softmax rescale (exp(m_i - m_max)) -> same
//                     result as the fused kernel's own end-of-pass-2 merge,
//                     just one extra reduction level (partitions instead of
//                     threads-within-a-block).
//
// This is semantically identical to today's kernel: same bulk dots, same
// z-score threshold, same |bulk|>=thr selection, same online-softmax math,
// just computed by three smaller launches whose combined grid (rows *
// (1 + P + 1) blocks, dominated by rows*P) fills the SM count instead of
// leaving it at rows blocks total.
//
// Sink handling: apa_selective_sink_kernel folds the learned sink logit into
// (m, l) via tid==0 AFTER pass 2's per-thread loop but BEFORE the block's own
// merge reduction (kernels.cu, "GPT-OSS learned sink" comment above). Folding
// it once per partition in the split kernel would double-count it P times;
// per the addendum's constraint #4, it must fold exactly once, at the merge
// stage — so the split-K sink variant folds the sink in apa_selective_
// merge_sink_kernel, once, after all partitions are combined into (gmax, l).
//
// Only the decode grid-underfill case is addressed. Prefill and the training
// fwd/bwd kernels above/below are untouched (out of scope, addendum #5/#6).
// ============================================================================

// Number of SMs on the target part (RTX 4070 SUPER / Ada, SM 8.9) this
// codebase already documents as its baseline (see the TC_APA_MAXD comment
// above and the ledger's 56-SM ncu receipts). Not read from device props:
// the dispatch heuristic only needs a conservative order-of-magnitude
// estimate of "is the grid small relative to the chip", and a compile-time
// constant keeps the launcher branch-free and avoids a cudaGetDeviceProperties
// round trip on every call. If this code is ported to a part with a very
// different SM count, this constant (and the heuristic below) should move to
// a runtime cudaGetDeviceProperties query — left as a follow-up, not required
// for the Ada target this plan is scoped to.
constexpr int TC_APA_SM_COUNT = 56;

// Partition width: each split-K block strides over this many keys at most
// per partition before the partition boundary — chosen as a multiple of the
// warp-strided loop width (nt=128, so 128 keys/thread-iteration) so the
// per-partition key count divides evenly into full strided passes with no
// short final iteration doing wasted work across most threads.
constexpr int TC_APA_SPLITK_PART_KEYS = 128 * 16;  // 2048 keys/partition
constexpr int64_t kMaxGridY = 65535;  // CUDA grid y-dimension limit (cudaDevAttrMaxGridDimY), a hardware limit
static int checked_split_parts(const char* entry, const char* what, int64_t parts) {
  if (parts > kMaxGridY)
    throw std::runtime_error(std::string(entry) + ": " + what + " = " + std::to_string(parts) +
                             " exceeds the CUDA grid y-dimension limit 65535; refused");
  return parts < 1 ? 1 : (int)parts;
}

// apa_selective_stats_kernel: identical arithmetic to apa_selective_kernel's
// pass 1 (bulk dot over ALL keys in [0, s_max) -> mean/var of |bulk| -> z-
// score threshold). One block per (b,h,query-row); writes thr[row] to a
// small workspace instead of continuing on to pass 2 in the same block. This
// is the "global stats over the full key range" stage the addendum requires.
template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_stats_kernel(
    const T* q, const T* kq, float* thr_out,
    int B, int H, int L, int S, int D, float scale, float zthr,
    int is_causal, int KVH, int group) {
  int row = blockIdx.x;
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;
  int tid = threadIdx.x;
  int nt = blockDim.x;
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31;
  int warp = tid >> 5;
  int nwarp = nt >> 5;

  const T* qrow = q + (int64_t)row * D;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kqbase = kq + kvbh * S * D;

  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  int s_max = is_causal ? ((S - L) + i + 1) : S;
  __shared__ float red[256];

  // A5 dual-path (see apa_selective_kernel's DISPATCH comment): WCOOP=true
  // is warp-cooperative key loads; WCOOP=false is the pre-A5 per-thread
  // loop. Identical arithmetic either way, only the lane<->element
  // assignment and float reduction order differ.
  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = lane; d < D; d += 32) dot += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(FULL, dot, off);
      dot = __shfl_sync(FULL, dot, 0);
      float a = fabsf(dot * scale);
      sum += a; sumsq += a * a;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += qsh[d] * ld<T>(kqj, d);
      float a = fabsf(dot * scale);
      sum += a; sumsq += a * a;
    }
  }
  // WCOOP: per-warp totals duplicated across the warp's 32 lanes — only
  // lane 0 contributes (else 32x overcount). Per-thread: all contribute.
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float total = red[0]; __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float total_sq = red[0]; __syncthreads();

  if (tid == 0) {
    float cnt = (float)s_max;
    float mean = total / cnt;
    float var = total_sq / cnt - mean * mean;
    thr_out[row] = mean + zthr * sqrtf(fmaxf(var, 0.f));
  }
}

// apa_selective_split_kernel: pass 2 restricted to one partition of keys.
// Identical per-key logic to apa_selective_kernel's pass 2 (bulk dot; if
// |bulk*scale| >= thr, replace with the exact dot; online-softmax update),
// using the PRECOMPUTED thr[row] from the stats kernel above (same value the
// fused kernel would have derived itself). Grid is (rows, num_parts): block
// (row, p) covers keys [p*part_keys, min(s_max, (p+1)*part_keys)) with the
// same nt-strided inner loop as the fused kernel, just bounded to the
// partition's slice. Writes one online-softmax partial (m, l, acc[VD]) to
// workspace row (row*num_parts + p) — merged by apa_selective_merge_kernel.
template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_split_kernel(
    const T* q, const T* k, const T* kq, const T* v, const float* thr_in,
    float* part_m, float* part_l, float* part_acc,
    int B, int H, int L, int S, int D, int VD, float scale,
    int is_causal, int KVH, int group, int num_parts, int part_keys) {
  int row = blockIdx.x;
  int part = blockIdx.y;
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;
  int tid = threadIdx.x;
  int nt = blockDim.x;
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31;
  int warp = tid >> 5;
  int nwarp = nt >> 5;

  int s_max = is_causal ? ((S - L) + i + 1) : S;
  int j0 = part * part_keys;
  int j1 = j0 + part_keys;
  if (j1 > s_max) j1 = s_max;

  int64_t part_row = (int64_t)row * num_parts + part;
  float* pacc = part_acc + part_row * VD;
  if (j0 >= j1) {
    // Empty partition (s_max shorter than the full split-K grid at small
    // causal prefixes): contribute the online-softmax identity element so
    // the merge kernel's reduction is a no-op for this partition, exactly
    // as if this partition's stride of the fused kernel's loop had done
    // zero iterations.
    if (tid == 0) { part_m[part_row] = -1e30f; part_l[part_row] = 0.f; }
    for (int d = tid; d < VD; d += nt) pacc[d] = 0.f;
    return;
  }

  const T* qrow = q + (int64_t)row * D;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const T* kqbase = kq + kvbh * S * D;
  const T* vbase = v + kvbh * S * VD;
  float thr = thr_in[row];

  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  // A5 dual-path (see apa_selective_kernel's DISPATCH comment). WCOOP=true:
  // keys assigned to warps within [j0, j1), value accumulation lane-split.
  // WCOOP=false: pre-A5 per-thread strided keys, full acc[VD] per thread.
  float m = -1e30f, l = 0.f;
  constexpr int ACCN = WCOOP ? ((DMAX + 31) / 32) : DMAX;
  float acc[ACCN];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;
  } else {
    for (int d = 0; d < VD; ++d) acc[d] = 0.f;
  }

  if constexpr (WCOOP) {
    for (int j = j0 + warp; j < j1; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = lane; d < D; d += 32) bulk += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) bulk += __shfl_down_sync(FULL, bulk, off);
      bulk = __shfl_sync(FULL, bulk, 0);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = lane; d < D; d += 32) ex += qsh[d] * ld<T>(kj, d);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ex += __shfl_down_sync(FULL, ex, off);
        ex = __shfl_sync(FULL, ex, 0);
        score = ex * scale;
      } else {
        score = bulk;
      }
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) {
        int d = lane + dl * 32;
        if (d < VD) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
      }
      m = m_new;
    }
  } else {
    for (int j = j0 + tid; j < j1; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = 0; d < D; ++d) ex += qsh[d] * ld<T>(kj, d);
        score = ex * scale;
      } else {
        score = bulk;
      }
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      for (int d = 0; d < VD; ++d) acc[d] = acc[d] * corr + w * ld<T>(vj, d);
      m = m_new;
    }
  }

  // Merge this block's threads/warps into one (m, l, acc) partial for the
  // partition — same reduction tree as apa_selective_kernel's pass 2 merge,
  // just scoped to this partition's keys instead of the whole row. Under
  // WCOOP, l is a SUM duplicated across a warp's lanes, so only lane 0
  // contributes (else 32x overcount); m's max is duplicate-safe either way.
  __shared__ float red[256];
  red[tid] = m; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] = fmaxf(red[tid], red[tid+off]); __syncthreads(); }
  float pmax = red[0]; __syncthreads();

  float rescale = __expf(m - pmax);
  red[tid] = (WCOOP && lane != 0) ? 0.f : (l * rescale); __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float pl = red[0]; __syncthreads();

  __shared__ float wpart[4][DMAX];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      int d = lane + dl * 32;
      if (d < VD) wpart[warp][d] = acc[dl] * rescale;
    }
  } else {
    for (int d = 0; d < VD; ++d) {
      float val = acc[d] * rescale;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(FULL, val, off);
      if (lane == 0) wpart[warp][d] = val;
    }
  }
  __syncthreads();
  for (int d = tid; d < VD; d += nt) {
    float s = 0.f;
    for (int w = 0; w < nwarp; ++w) s += wpart[w][d];
    pacc[d] = s;
  }
  if (tid == 0) { part_m[part_row] = pmax; part_l[part_row] = pl; }
}

// apa_selective_merge_kernel: one block per row, reduces num_parts partials
// with the standard online-softmax merge (rescale by exp(m_i - m_max), sum).
// Optional sink fold-in happens HERE, exactly once, after the partitions are
// combined — per the addendum's constraint that in split-K the sink logit
// must fold exactly once at the merge stage (mirrors apa_selective_sink_
// kernel's tid==0 sink fold, which happens once per row there too).
template <typename T, int VDMAX>
__global__ void apa_selective_merge_kernel(
    const float* part_m, const float* part_l, const float* part_acc,
    const T* sinks, T* out, int H, int VD, int num_parts, int use_sink) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int nt = blockDim.x;
  int h = row % H;   // row is flat (b,h,i); h = (row / L) % H in general, but
                      // since L==1 on the split-K decode path (dispatch-gated
                      // below), row % H == h exactly (b*H + h, i always 0).

  const float* pm = part_m + (int64_t)row * num_parts;
  const float* pl = part_l + (int64_t)row * num_parts;
  const float* pacc = part_acc + (int64_t)row * num_parts * VD;

  __shared__ float red[256];
  float m = -1e30f;
  for (int p = tid; p < num_parts; p += nt) m = fmaxf(m, pm[p]);
  red[tid] = m; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] = fmaxf(red[tid], red[tid+off]); __syncthreads(); }
  float gmax = red[0]; __syncthreads();

  float lsum = 0.f;
  for (int p = tid; p < num_parts; p += nt) lsum += pl[p] * __expf(pm[p] - gmax);
  red[tid] = lsum; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) { if (tid < off) red[tid] += red[tid+off]; __syncthreads(); }
  float l = red[0]; __syncthreads();

  __shared__ float osh[VDMAX];
  for (int d = tid; d < VD; d += nt) {
    float s = 0.f;
    for (int p = 0; p < num_parts; ++p) s += pacc[(int64_t)p * VD + d] * __expf(pm[p] - gmax);
    osh[d] = s;
  }
  __syncthreads();

  if (use_sink) {
    // Exactly the fused apa_selective_sink_kernel's fold: sink logit joins
    // (m, l) via the same online-softmax update, contributing zero value
    // mass. Done once here (post-merge), not per-partition, so a sink never
    // gets counted num_parts times.
    if (tid == 0) {
      float sink = ld<T>(sinks, h);
      float m_new = fmaxf(gmax, sink);
      float corr = __expf(gmax - m_new);
      l = l * corr + __expf(sink - m_new);
      red[0] = corr;   // stash the rescale for the value-accumulator below
      red[1] = l;
      red[2] = m_new;
    }
    __syncthreads();
    float corr = red[0];
    l = red[1];
    for (int d = tid; d < VD; d += nt) osh[d] *= corr;
    __syncthreads();
  }

  float inv = l > 0.f ? 1.f / l : 0.f;
  T* orow = out + (int64_t)row * VD;
  for (int d = tid; d < VD; d += nt) st<T>(orow, d, osh[d] * inv);
}

// Dispatch heuristic (addendum #5): split-K only helps when the fused
// kernel's one-block-per-row grid underfills the SM count AND there is
// enough key-range work per row to make three launches + a cross-block
// reduction worth it. Conditions measured directly, not guessed:
//   - L == 1: decode-only, by construction (addendum #5: "prefill and
//     training paths untouched"). This also keeps the merge kernel's sink
//     fold-in simple — it recovers the query head from `row % H`, which is
//     only valid when L==1 (row == b*H + h exactly, no i term to fold in);
//     generalizing to L>1 would need row's i/h decomposition threaded
//     through the workspace layout too, which prefill does not need.
//   - rows < 2*TC_APA_SM_COUNT: the underfill regime the ncu receipt found
//     (16 blocks on 56 SMs, "0.0 full waves" — even 2x undersubscribed is
//     comfortably inside the reported problem). At L=1, rows==B*H; real B*H
//     (16..1024+) rarely exceeds 112 in single-request decode, so this is
//     effectively redundant with L==1 but kept explicit for batched decode.
//   - S >= TC_APA_SPLITK_PART_KEYS * 2: below this, a single partition would
//     already cover most/all of s_max, so splitting into >=2 real partitions
//     buys nothing over the fused kernel's own strided loop (128 threads
//     already stride the same keys inside one block) while paying 2 extra
//     kernel launches and a workspace round-trip. Only bother once there are
//     at least 2 full partitions of headroom.
// Prefill (L>1, rows large) and training fwd/bwd (separate kernels
// entirely, untouched) fall outside this heuristic by construction.
inline bool apa_selective_use_splitk(int rows, int S, int L) {
  return L == 1 && rows < 2 * TC_APA_SM_COUNT && S >= 2 * TC_APA_SPLITK_PART_KEYS;
}

// ============================================================================
// A5 WCOOP DISPATCH RULE (lead iteration on Addendum 2, 2026-07-07).
//
// The warp-cooperative key-load path (WCOOP=true) wins wherever the per-key
// D-loop is long or the grid is full — all prefill shapes and all D>=128
// decode (indicative: +58%..+478%) — but LOSES at D=64 decode (GPT-OSS
// geometry, indicative −14%..−29%): at 2 elements/lane the shuffle overhead
// is unamortized and warp-granularity key streaming surrenders the ILP of
// per-thread streaming, on a shape that was launch-shape-bound, never
// memory-pattern-bound (Phase 0.2 ncu). Both paths stay compiled; launchers
// select per launch:
//   - DMAX == 64 && decode-shaped        -> WCOOP=false (pre-A5 per-thread)
//   - DMAX == 64 && not decode-shaped    -> WCOOP=true  (prefill: coalescing wins)
//   - DMAX >= 128 (any shape)            -> WCOOP=true
//   - split-K stats/split at DMAX == 64  -> WCOOP=false ALWAYS (that path is
//     decode-only by construction, dispatch-gated on L==1)
// "Decode-shaped" mirrors the split-K heuristic's notion of decode: a single
// query row per (b,h) with a grid too small to fill the SMs.
// ============================================================================
inline bool apa_selective_decode_shaped(int rows, int L) {
  return L == 1 && rows < 2 * TC_APA_SM_COUNT;
}

// Env override for testing both paths regardless of shape (validation only —
// production dispatch uses apa_selective_use_splitk above). 0=auto (default),
// 1=force fused, 2=force split-K.
inline int apa_selective_path_override() {
  const char* v = std::getenv("TC_APA_SELECTIVE_PATH");
  if (!v) return 0;
  if (v[0] == '1') return 1;
  if (v[0] == '2') return 2;
  return 0;
}

inline bool apa_df_env_enabled(const char* name) {
  const char* value = std::getenv(name);
  return value && value[0] != '\0' && value[0] != '0';
}

inline void apa_int4_fixed_partition_layout(int S, int& num_parts,
                                            int& part_keys) {
  part_keys = TC_APA_SPLITK_PART_KEYS;
  num_parts = (int)ceil_div_nonneg(S, part_keys);
  if (num_parts < 1) num_parts = 1;
}

inline void apa_int4_wave_partition_layout(const char* entry, int rows, int S, int& num_parts,
                                           int& part_keys) {
  // Enough partitions for one full target-SM wave. At rows=16 this is P=4
  // on the registered 56-SM target.
  const int wanted = rows > 0 ? (int)ceil_div_nonneg(TC_APA_SM_COUNT, rows) : 1;
  num_parts = wanted > 0 ? wanted : 1;
  if (num_parts > S) num_parts = S;
  // Align partition boundaries to a full 128-key thread sweep.
  const int raw = (int)ceil_div_nonneg(S, num_parts);
  const int64_t keys64 = ceil_div_nonneg(raw, 128) * 128;
  check_int_value(entry, "split-K partition width ceil(ceil(S / parts) / 128) * 128", keys64);
  part_keys = (int)keys64;
  num_parts = (int)ceil_div_nonneg(S, part_keys);
  if (num_parts < 1) num_parts = 1;
}

inline void apa_int4_at_least_wave_partition_layout(
    const char* entry, int rows, int S, int& num_parts, int& part_keys) {
  int fixed_parts = 0, fixed_keys = 0;
  int wave_parts = 0, wave_keys = 0;
  apa_int4_fixed_partition_layout(S, fixed_parts, fixed_keys);
  apa_int4_wave_partition_layout(entry, rows, S, wave_parts, wave_keys);
  if (fixed_parts >= wave_parts) {
    num_parts = fixed_parts;
    part_keys = fixed_keys;
  } else {
    num_parts = wave_parts;
    part_keys = wave_keys;
  }
}

inline int apa_int4_stats_partition_keys_override(int S) {
  const char* value = std::getenv("TC_APA_STATS_PART_KEYS");
  if (!value || !value[0]) return 0;
  char* end = nullptr;
  const long long parsed = std::strtoll(value, &end, 10);
  if (end == value || end[0] != '\0' || parsed <= 0) return 0;
  if (parsed < 128) return S < 128 ? S : 128;
  if (parsed > S) return S;
  return (int)parsed;
}

struct ApaInt4StageLayout {
  int stats_parts = 1;
  int stats_part_keys = 0;
  int split_parts = 1;
  int split_part_keys = 0;
};

inline ApaInt4StageLayout apa_int4_stage_layout(const char* entry, int rows, int S,
                                                bool grid_fill,
                                                bool cache_bulk,
                                                bool split_stats) {
  ApaInt4StageLayout layout;
  if (split_stats) {
    // V4 uses at least the fixed 2K-key oversubscription, while retaining a
    // full SM wave for short sequences. The env override is a sweep lever.
    apa_int4_at_least_wave_partition_layout(
        entry, rows, S, layout.stats_parts, layout.stats_part_keys);
    const int override_keys = apa_int4_stats_partition_keys_override(S);
    if (override_keys > 0) {
      layout.stats_part_keys = override_keys;
      layout.stats_parts = 1 + (S - 1) / override_keys;
    }
  } else {
    layout.stats_part_keys = S;
  }

  // V3's one-wave layout remains useful while split rereads/dequantizes K.
  // With V2, the cached-bulk split is much lighter per key; the measured
  // 64K result needs the established 2K width (P=32), not V3's P=4.
  if (grid_fill) {
    if (cache_bulk)
      apa_int4_at_least_wave_partition_layout(
          entry, rows, S, layout.split_parts, layout.split_part_keys);
    else
      apa_int4_wave_partition_layout(
          entry, rows, S, layout.split_parts, layout.split_part_keys);
  } else {
    apa_int4_fixed_partition_layout(
        S, layout.split_parts, layout.split_part_keys);
  }
  return layout;
}

// Shared split-K launcher used by both the plain and sink entry points.
// use_sink selects whether the merge kernel folds a learned sink logit.
template <typename T>
static NDArray apa_selective_splitk_dispatch(
    const NDArray& q, const NDArray& k, const NDArray& kq, const NDArray& v,
    const NDArray* sinks, float scale, float zthr, bool is_causal, const char* entry, int rows,
    int B, int H, int L, int S, int D, int VD, int KVH, int group, int cap) {
  int part_keys = TC_APA_SPLITK_PART_KEYS;
  int num_parts = checked_split_parts(entry, "split-K part count ceil(S / 2048)", ceil_div_nonneg(S, part_keys));
  NDArray out({(int64_t)B, (int64_t)H, (int64_t)L, (int64_t)VD}, q.dtype, q.device);
  if (rows == 0) return out;

  // Workspace: per-(row,part) online-softmax partials. m/l are one float
  // each; acc is VD floats. Always fp32 regardless of q/k/v dtype — the
  // fused kernel's own accumulators are fp32 too (ld<T> upconverts on read).
  NDArray thr_ws({(int64_t)rows}, DType::Float32, q.device);
  NDArray part_m({(int64_t)rows * num_parts}, DType::Float32, q.device);
  NDArray part_l({(int64_t)rows * num_parts}, DType::Float32, q.device);
  NDArray part_acc({(int64_t)rows * num_parts * VD}, DType::Float32, q.device);

  int threads = 128;
  auto launch = [&](auto dmax_tag, auto wcoop_tag) {
    constexpr int DMAX = decltype(dmax_tag)::value;
    constexpr bool WCOOP = decltype(wcoop_tag)::value;
    require_cuda_storage("apa_selective_splitk_stats", {{"q", &q}, {"kq", &kq}, {"thr_ws", &thr_ws}});  // ENG8H-F1 R-HF3
    require_cuda_storage("apa_selective_splitk_split", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"thr_ws", &thr_ws}, {"part_m", &part_m}, {"part_l", &part_l}, {"part_acc", &part_acc}});  // ENG8H-F1 R-HF3
    require_cuda_storage("apa_selective_splitk_merge", {{"sinks", sinks}, {"part_m", &part_m}, {"part_l", &part_l}, {"part_acc", &part_acc}, {"out", &out}});  // ENG8H-F1 R-HF3
    require_cuda_storage("apa_selective_splitk_stats", {{"q", &q}, {"kq", &kq}, {"thr_ws", &thr_ws}});
    apa_selective_stats_kernel<T, DMAX, WCOOP><<<rows, threads>>>(
        static_cast<T*>(q.data_ptr()), static_cast<T*>(kq.data_ptr()),
        static_cast<float*>(thr_ws.data_ptr()), B, H, L, S, D, scale, zthr,
        is_causal ? 1 : 0, KVH, group);
    cuda_check_last("apa_selective_splitk_stats");

    dim3 grid2((unsigned)rows, (unsigned)num_parts);
    require_cuda_storage("apa_selective_splitk_split", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"thr_ws", &thr_ws}, {"part_m", &part_m}, {"part_l", &part_l}, {"part_acc", &part_acc}});
    apa_selective_split_kernel<T, DMAX, WCOOP><<<grid2, threads>>>(
        static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
        static_cast<T*>(kq.data_ptr()), static_cast<T*>(v.data_ptr()),
        static_cast<float*>(thr_ws.data_ptr()),
        static_cast<float*>(part_m.data_ptr()), static_cast<float*>(part_l.data_ptr()),
        static_cast<float*>(part_acc.data_ptr()), B, H, L, S, D, VD, scale,
        is_causal ? 1 : 0, KVH, group, num_parts, part_keys);
    cuda_check_last("apa_selective_splitk_split");

    require_cuda_storage("apa_selective_splitk_merge", {{"sinks", sinks}, {"part_m", &part_m}, {"part_l", &part_l}, {"part_acc", &part_acc}, {"out", &out}});
    apa_selective_merge_kernel<T, DMAX><<<rows, threads>>>(
        static_cast<float*>(part_m.data_ptr()), static_cast<float*>(part_l.data_ptr()),
        static_cast<float*>(part_acc.data_ptr()),
        sinks ? static_cast<T*>(sinks->data_ptr()) : nullptr,
        static_cast<T*>(out.data_ptr()), H, VD, num_parts, sinks ? 1 : 0);
    cuda_check_last("apa_selective_splitk_merge");
  };
  // A5 WCOOP dispatch (see apa_selective_decode_shaped's comment block):
  // split-K is decode-only by construction (dispatch-gated on L==1), so at
  // DMAX==64 the per-thread path applies unconditionally here.
  if (cap <= 64)        launch(std::integral_constant<int, 64>{},  std::false_type{});
  else if (cap <= 128)  launch(std::integral_constant<int, 128>{}, std::true_type{});
  else if (cap <= 256)  launch(std::integral_constant<int, 256>{}, std::true_type{});
  else                  launch(std::integral_constant<int, 512>{}, std::true_type{});
  return out;
}

NDArray apa_selective_attention(const NDArray& q, const NDArray& k,
                                const NDArray& kq, const NDArray& v,
                                float scale, float zthr, bool is_causal) {
  check_attention_int_extents("apa_selective_attention", q, k, v);
  int B = q.shape[0], H = q.shape[1], L = q.shape[2], D = q.shape[3];
  int S = k.shape[2];
  int VD = v.shape[3];
  // GQA: k/kq/v carry KVH heads (<= H). group = H/KVH query heads per KV head.
  int KVH = (int)k.shape[1];
  int group = (KVH > 0) ? (H / KVH) : 1;
  if (k.shape[3] != D || kq.shape[3] != D) throw std::runtime_error("apa_selective: q/k/kq dim mismatch");
  if (v.shape[0] != B || v.shape[1] != KVH || v.shape[2] != S) throw std::runtime_error("apa_selective: v shape mismatch");
  const int64_t rows64 = saturating_extent_product({B, H, L});
  if (rows64 > std::numeric_limits<int>::max()) {
    if (VD == 0) return NDArray({(int64_t)B, (int64_t)H, (int64_t)L, 0}, q.dtype, q.device);
    check_int_value("apa_selective_attention", "rows B * H * L", rows64);
  }
  int rows = (int)rows64;
  int threads = 128;
  int cap = D > VD ? D : VD;
  if (rows > 0 && cap > TC_APA_MAXD) {
    throw std::runtime_error("apa_selective: head_dim exceeds TC_APA_MAXD "
                             "(512); raise the cap + add a dispatch arm");
  }
  // Dispatch: the split-K path (A1, addendum 1) only helps the decode grid-
  // underfill case (small rows, long S) that the fused one-block-per-row
  // kernel leaves idle on most SMs; the fused kernel stays default for
  // well-filled grids (prefill, training — unaffected) per addendum #5.
  // TC_APA_SELECTIVE_PATH env override (0=auto,1=fused,2=split-K) exists so
  // tests can force either path independent of shape.
  int override_path = apa_selective_path_override();
  if (override_path == 2 && L != 1) {
    throw std::runtime_error("apa_selective: TC_APA_SELECTIVE_PATH=2 (force "
                             "split-K) requires L==1 (decode-shape only)");
  }
  bool use_splitk = (override_path == 2 && L == 1) ||
      (override_path == 0 && rows > 0 && apa_selective_use_splitk(rows, S, L));
  if (use_splitk && rows > 0) {
    NDArray out;
    DISPATCH_FLOAT(q.dtype, T, {
      out = apa_selective_splitk_dispatch<T>(
          q, k, kq, v, nullptr, scale, zthr, is_causal, "apa_selective_attention", rows,
          B, H, L, S, D, VD, KVH, group, cap);
    });
    cuda_check_last("apa_selective_splitk");
    return out;
  }
  NDArray out({(int64_t)B, (int64_t)H, (int64_t)L, (int64_t)VD}, q.dtype, q.device);
  if (rows > 0) {
    // Dispatch the smallest compile-time DMAX >= D so acc[] stays register/L1
    // resident. Real head_dims are 64 (TinyLlama) and 128 (Mistral/Qwen/OLMoE);
    // 256 is the safety fallback (== the old behaviour) for anything larger.
    // WCOOP per the A5 dispatch rule (apa_selective_decode_shaped comment
    // block): per-thread at DMAX==64 decode shapes, warp-cooperative else.
    DISPATCH_FLOAT(q.dtype, T, {
      auto launch = [&](auto dmax_tag, auto wcoop_tag) {
        constexpr int DMAX = decltype(dmax_tag)::value;
        constexpr bool WCOOP = decltype(wcoop_tag)::value;
        require_cuda_storage("apa_selective_attention", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"out", &out}});
        apa_selective_kernel<T, DMAX, WCOOP><<<rows, threads>>>(
            static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
            static_cast<T*>(kq.data_ptr()), static_cast<T*>(v.data_ptr()),
            static_cast<T*>(out.data_ptr()), B, H, L, S, D, VD, scale, zthr,
            is_causal ? 1 : 0, KVH, group);
      };
      if (cap <= 64) {
        if (apa_selective_decode_shaped(rows, L))
          launch(std::integral_constant<int, 64>{}, std::false_type{});
        else
          launch(std::integral_constant<int, 64>{}, std::true_type{});
      }
      else if (cap <= 128)  launch(std::integral_constant<int, 128>{}, std::true_type{});
      else if (cap <= 256)  launch(std::integral_constant<int, 256>{}, std::true_type{});
      else                  launch(std::integral_constant<int, 512>{}, std::true_type{});
    });
    cuda_check_last("apa_selective");
  }
  return out;
}

template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_sink_kernel(
    const T* q, const T* k, const T* kq, const T* v, const T* sinks, T* out,
    int B, int H, int L, int S, int D, int VD, float scale, float zthr,
    int is_causal, int KVH, int group) {
  int row = blockIdx.x;
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;
  int tid = threadIdx.x;
  int nt = blockDim.x;
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31;
  int warp = tid >> 5;
  int nwarp = nt >> 5;

  const T* qrow = q + (int64_t)row * D;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const T* kqbase = kq + kvbh * S * D;
  const T* vbase = v + kvbh * S * VD;

  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  int s_max = is_causal ? ((S - L) + i + 1) : S;
  __shared__ float red[256];

  // A5 dual-path (see apa_selective_kernel's DISPATCH comment): WCOOP=true
  // is warp-cooperative key loads, WCOOP=false the pre-A5 per-thread loop;
  // identical here modulo the sink fold below.
  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = lane; d < D; d += 32) dot += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(FULL, dot, off);
      dot = __shfl_sync(FULL, dot, 0);
      float a = fabsf(dot * scale);
      sum += a;
      sumsq += a * a;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += qsh[d] * ld<T>(kqj, d);
      float a = fabsf(dot * scale);
      sum += a;
      sumsq += a * a;
    }
  }
  // WCOOP: per-warp totals duplicated across the warp's 32 lanes — only
  // lane 0 contributes (else 32x overcount). Per-thread: all contribute.
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  float total = red[0]; __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  float total_sq = red[0]; __syncthreads();

  float cnt = (float)s_max;
  float mean = total / cnt;
  float var = total_sq / cnt - mean * mean;
  float thr = mean + zthr * sqrtf(fmaxf(var, 0.f));

  float m = -1e30f, l = 0.f;
  constexpr int ACCN = WCOOP ? ((DMAX + 31) / 32) : DMAX;
  float acc[ACCN];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;
  } else {
    for (int d = 0; d < VD; ++d) acc[d] = 0.f;
  }

  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = lane; d < D; d += 32) bulk += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) bulk += __shfl_down_sync(FULL, bulk, off);
      bulk = __shfl_sync(FULL, bulk, 0);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = lane; d < D; d += 32) ex += qsh[d] * ld<T>(kj, d);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ex += __shfl_down_sync(FULL, ex, off);
        ex = __shfl_sync(FULL, ex, 0);
        score = ex * scale;
      } else {
        score = bulk;
      }
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) {
        int d = lane + dl * 32;
        if (d < VD) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
      }
      m = m_new;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = 0; d < D; ++d) ex += qsh[d] * ld<T>(kj, d);
        score = ex * scale;
      } else {
        score = bulk;
      }
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      for (int d = 0; d < VD; ++d) acc[d] = acc[d] * corr + w * ld<T>(vj, d);
      m = m_new;
    }
  }

  // GPT-OSS learned sink: denominator only, zero value contribution. Folded
  // EXACTLY ONCE PER BLOCK (the sink logit must enter the row's softmax
  // total a single time).
  // WCOOP=true: folded into WARP 0's (m, l, acc) — warp 0's lane 0 computes
  // the fold (sink depends only on h, same for every lane); the corrected
  // (m, l, corr) are then broadcast to warp 0's other 31 lanes so the WHOLE
  // warp's acc slice (not just lane 0's own d's) gets rescaled consistently
  // — warp 0 collectively owns all VD dims across its lanes, same as tid==0
  // owning the full acc[VD] in the pre-A5 kernel. Warps 1..nwarp-1 are
  // untouched (their m/l/acc stay pre-fold).
  // WCOOP=false: the exact pre-A5 fold — thread 0 owns a full acc[VD]
  // partial, so it alone folds and rescales its own accumulator.
  if constexpr (WCOOP) {
    if (warp == 0) {
      float m_for_fold = m, l_for_fold = l, corr = 1.f;
      if (lane == 0) {
        float sink = ld<T>(sinks, h);
        float m_new = fmaxf(m, sink);
        corr = __expf(m - m_new);
        l_for_fold = l * corr + __expf(sink - m_new);
        m_for_fold = m_new;
      }
      m = __shfl_sync(FULL, m_for_fold, 0);
      l = __shfl_sync(FULL, l_for_fold, 0);
      corr = __shfl_sync(FULL, corr, 0);
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) acc[dl] *= corr;
    }
  } else {
    if (tid == 0) {
      float sink = ld<T>(sinks, h);
      float m_new = fmaxf(m, sink);
      float corr = __expf(m - m_new);
      l = l * corr + __expf(sink - m_new);
      for (int d = 0; d < VD; ++d) acc[d] *= corr;
      m = m_new;
    }
  }

  red[tid] = m; __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  float gmax = red[0]; __syncthreads();

  // WCOOP: l is a SUM, identical across a warp's 32 lanes (either pre-fold
  // warp total, or warp 0's post-fold total) — only lane 0 of each warp
  // contributes, else 32x overcount. Per-thread: all contribute.
  float rescale = __expf(m - gmax);
  red[tid] = (WCOOP && lane != 0) ? 0.f : (l * rescale); __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  float denom = red[0]; __syncthreads();
  float inv = denom > 0.f ? 1.f / denom : 0.f;

  __shared__ float osh[DMAX];
  __shared__ float wpart[4][DMAX];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      int d = lane + dl * 32;
      if (d < VD) wpart[warp][d] = acc[dl] * rescale;
    }
  } else {
    for (int d = 0; d < VD; ++d) {
      float val = acc[d] * rescale;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(FULL, val, off);
      if (lane == 0) wpart[warp][d] = val;
    }
  }
  __syncthreads();
  for (int d = tid; d < VD; d += nt) {
    float s = 0.f;
    for (int w = 0; w < nwarp; ++w) s += wpart[w][d];
    osh[d] = s;
  }
  __syncthreads();

  T* orow = out + (int64_t)row * VD;
  for (int d = tid; d < VD; d += nt) st<T>(orow, d, osh[d] * inv);
}

NDArray apa_selective_attention_sink(const NDArray& q, const NDArray& k,
                                     const NDArray& kq, const NDArray& v,
                                     const NDArray& sinks, float scale,
                                     float zthr, bool is_causal) {
  check_attention_int_extents("apa_selective_attention_sink", q, k, v);
  int B = q.shape[0], H = q.shape[1], L = q.shape[2], D = q.shape[3];
  int S = k.shape[2];
  int VD = v.shape[3];
  int KVH = (int)k.shape[1];
  int group = (KVH > 0) ? (H / KVH) : 1;
  if (k.shape[3] != D || kq.shape[3] != D)
    throw std::runtime_error("apa_selective_sink: q/k/kq dim mismatch");
  if (v.shape[0] != B || v.shape[1] != KVH || v.shape[2] != S)
    throw std::runtime_error("apa_selective_sink: v shape mismatch");
  if (sinks.ndim() != 1 || sinks.shape[0] != H)
    throw std::runtime_error("apa_selective_sink: sinks shape mismatch");
  if (sinks.dtype != q.dtype)
    throw std::runtime_error("apa_selective_sink: sinks dtype mismatch");
  const int64_t rows64 = saturating_extent_product({B, H, L});
  if (rows64 > std::numeric_limits<int>::max()) {
    if (VD == 0) return NDArray({(int64_t)B, (int64_t)H, (int64_t)L, 0}, q.dtype, q.device);
    check_int_value("apa_selective_attention_sink", "rows B * H * L", rows64);
  }
  int rows = (int)rows64;
  int threads = 128;
  int cap = D > VD ? D : VD;
  if (rows > 0 && cap > TC_APA_MAXD) {
    throw std::runtime_error("apa_selective_sink: head_dim exceeds TC_APA_MAXD");
  }
  // Dispatch: same split-K heuristic as apa_selective_attention (see its
  // comment) — decode-only, small rows, long S. The merge kernel folds the
  // sink logit exactly once, post-merge (addendum #4), via use_sink=1.
  int override_path = apa_selective_path_override();
  if (override_path == 2 && L != 1) {
    throw std::runtime_error("apa_selective_sink: TC_APA_SELECTIVE_PATH=2 "
                             "(force split-K) requires L==1 (decode-shape only)");
  }
  bool use_splitk = (override_path == 2 && L == 1) ||
      (override_path == 0 && rows > 0 && apa_selective_use_splitk(rows, S, L));
  if (use_splitk && rows > 0) {
    NDArray out;
    DISPATCH_FLOAT(q.dtype, T, {
      out = apa_selective_splitk_dispatch<T>(
          q, k, kq, v, &sinks, scale, zthr, is_causal, "apa_selective_attention_sink", rows,
          B, H, L, S, D, VD, KVH, group, cap);
    });
    cuda_check_last("apa_selective_sink_splitk");
    return out;
  }
  NDArray out({(int64_t)B, (int64_t)H, (int64_t)L, (int64_t)VD},
              q.dtype, q.device);
  if (rows > 0) {
    // WCOOP per the A5 dispatch rule (apa_selective_decode_shaped comment
    // block): per-thread at DMAX==64 decode shapes, warp-cooperative else.
    DISPATCH_FLOAT(q.dtype, T, {
      auto launch = [&](auto dmax_tag, auto wcoop_tag) {
        constexpr int DMAX = decltype(dmax_tag)::value;
        constexpr bool WCOOP = decltype(wcoop_tag)::value;
        require_cuda_storage("apa_selective_attention_sink", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"sinks", &sinks}, {"out", &out}});
        apa_selective_sink_kernel<T, DMAX, WCOOP><<<rows, threads>>>(
            static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
            static_cast<T*>(kq.data_ptr()), static_cast<T*>(v.data_ptr()),
            static_cast<T*>(sinks.data_ptr()), static_cast<T*>(out.data_ptr()),
            B, H, L, S, D, VD, scale, zthr, is_causal ? 1 : 0, KVH, group);
      };
      if (cap <= 64) {
        if (apa_selective_decode_shaped(rows, L))
          launch(std::integral_constant<int, 64>{}, std::false_type{});
        else
          launch(std::integral_constant<int, 64>{}, std::true_type{});
      }
      else if (cap <= 128)  launch(std::integral_constant<int, 128>{}, std::true_type{});
      else if (cap <= 256)  launch(std::integral_constant<int, 256>{}, std::true_type{});
      else                  launch(std::integral_constant<int, 512>{}, std::true_type{});
    });
    cuda_check_last("apa_selective_sink");
  }
  return out;
}


// ============================================================================
// APA SELECTIVE — TRAINING forward + backward (O(L) memory, the graft-native
// training path). The inference kernel above never materializes the L x L
// score matrix; these mirror it so training does not either. The selection is
// a STOP-GRADIENT (POC 2.1): the threshold and the bulk/refined CHOICE are
// constants; gradients flow only through the score dots and the softmax. That
// makes this backward far simpler than a general FlashAttention backward — no
// gradient through the threshold, and unselected keys feed gradient through q
// only (kq is detached).
//
// Forward (training) additionally saves, per query row, the logsumexp
// L_se = gmax + log(denom) and the threshold thr, so the backward recomputes
// every key's softmax weight exactly without storing the L x L matrix.
// ============================================================================

template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_fwd_train_kernel(
    const T* q, const T* k, const T* kq, const T* v, T* out,
    float* lse_out, float* thr_out,
    int B, int H, int L, int S, int D, int VD, float scale, float zthr,
    int is_causal, int KVH, int group) {
  int row = blockIdx.x;
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;
  int tid = threadIdx.x;
  int nt = blockDim.x;
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31, warp = tid >> 5, nwarp = nt >> 5;

  const T* qrow = q + (int64_t)row * D;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const T* kqbase = kq + kvbh * S * D;
  const T* vbase = v + kvbh * S * VD;

  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  int s_max = is_causal ? ((S - L) + i + 1) : S;
  __shared__ float red[256];

  // Pass 1: |bulk| stats -> z-score threshold (identical to inference).
  // A5 dual-path (surgical port from apa_selective_kernel — same design,
  // see that kernel's DISPATCH comment; backward is untouched, out of scope
  // per the addendum).
  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = lane; d < D; d += 32) dot += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(FULL, dot, off);
      dot = __shfl_sync(FULL, dot, 0);
      float a = fabsf(dot * scale);
      sum += a; sumsq += a * a;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += qsh[d] * ld<T>(kqj, d);
      float a = fabsf(dot * scale);
      sum += a; sumsq += a * a;
    }
  }
  // WCOOP: per-warp totals duplicated across the warp's 32 lanes — only
  // lane 0 contributes (else 32x overcount). Per-thread: all contribute.
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum; __syncthreads();
  for (int off = nt/2; off>0; off>>=1){ if(tid<off) red[tid]+=red[tid+off]; __syncthreads(); }
  float total = red[0]; __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq; __syncthreads();
  for (int off = nt/2; off>0; off>>=1){ if(tid<off) red[tid]+=red[tid+off]; __syncthreads(); }
  float total_sq = red[0]; __syncthreads();
  float cnt = (float)s_max;
  float mean = total / cnt;
  float var = total_sq / cnt - mean * mean;
  float thr = mean + zthr * sqrtf(fmaxf(var, 0.f));

  // Pass 2: online softmax -> output, accumulating m and l (same as inference).
  float m = -1e30f, l = 0.f;
  constexpr int ACCN = WCOOP ? ((DMAX + 31) / 32) : DMAX;
  float acc[ACCN];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;
  } else {
    for (int d = 0; d < VD; ++d) acc[d] = 0.f;
  }
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = lane; d < D; d += 32) bulk += qsh[d] * ld<T>(kqj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) bulk += __shfl_down_sync(FULL, bulk, off);
      bulk = __shfl_sync(FULL, bulk, 0);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = lane; d < D; d += 32) ex += qsh[d] * ld<T>(kj, d);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ex += __shfl_down_sync(FULL, ex, off);
        ex = __shfl_sync(FULL, ex, 0);
        score = ex * scale;
      } else score = bulk;
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) {
        int d = lane + dl * 32;
        if (d < VD) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
      }
      m = m_new;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const T* kqj = kqbase + (int64_t)j * D;
      float bulk = 0.f;
      for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
      bulk *= scale;
      float score;
      if (fabsf(bulk) >= thr) {
        const T* kj = kbase + (int64_t)j * D;
        float ex = 0.f;
        for (int d = 0; d < D; ++d) ex += qsh[d] * ld<T>(kj, d);
        score = ex * scale;
      } else score = bulk;
      float m_new = fmaxf(m, score);
      float corr = __expf(m - m_new);
      float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      for (int d = 0; d < VD; ++d) acc[d] = acc[d] * corr + w * ld<T>(vj, d);
      m = m_new;
    }
  }
  // merge (m,l,acc); under WCOOP l is a SUM duplicated identically across a
  // warp's 32 lanes, so only lane 0 contributes (else 32x overcount) — m's
  // max is duplicate-safe either way.
  red[tid] = m; __syncthreads();
  for (int off = nt/2; off>0; off>>=1){ if(tid<off) red[tid]=fmaxf(red[tid],red[tid+off]); __syncthreads(); }
  float gmax = red[0]; __syncthreads();
  float rescale = __expf(m - gmax);
  red[tid] = (WCOOP && lane != 0) ? 0.f : (l * rescale); __syncthreads();
  for (int off = nt/2; off>0; off>>=1){ if(tid<off) red[tid]+=red[tid+off]; __syncthreads(); }
  float denom = red[0]; __syncthreads();
  float inv = denom > 0.f ? 1.f / denom : 0.f;

  __shared__ float osh[DMAX];
  __shared__ float wpart[4][DMAX];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      int d = lane + dl * 32;
      if (d < VD) wpart[warp][d] = acc[dl] * rescale;
    }
  } else {
    for (int d = 0; d < VD; ++d) {
      float val = acc[d] * rescale;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(FULL, val, off);
      if (lane == 0) wpart[warp][d] = val;
    }
  }
  __syncthreads();
  for (int d = tid; d < VD; d += nt) {
    float s = 0.f; for (int w = 0; w < nwarp; ++w) s += wpart[w][d];
    osh[d] = s;
  }
  __syncthreads();
  T* orow = out + (int64_t)row * VD;
  for (int d = tid; d < VD; d += nt) st<T>(orow, d, osh[d] * inv);
  // SAVE backward state: per-row logsumexp and threshold.
  if (tid == 0) {
    lse_out[row] = gmax + logf(fmaxf(denom, 1e-30f));
    thr_out[row] = thr;
  }
}

// Backward. One block per query row. Recomputes each key's score and softmax
// weight from saved (lse, thr), then accumulates dV, dK (selected only), and a
// thread-local dQ that is block-reduced and written once. dK/dV use atomicAdd
// (multiple query rows touch the same KV row). Two passes over keys: pass A
// computes the softmax-jacobian row term rowdot = sum_j p_j (dO . v_j); pass B
// uses it to form dScore_j and scatters the gradients.
template <typename T, int DMAX>
__global__ void apa_selective_bwd_kernel(
    const T* q, const T* k, const T* kq, const T* v, const T* dO,
    const float* lse, const float* thr_in,
    T* dq, T* dk, T* dv,
    int B, int H, int L, int S, int D, int VD, float scale,
    int is_causal, int KVH, int group) {
  int row = blockIdx.x;
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;
  int tid = threadIdx.x, nt = blockDim.x;

  const T* qrow = q + (int64_t)row * D;
  const T* dOrow = dO + (int64_t)row * VD;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const T* kqbase = kq + kvbh * S * D;
  const T* vbase = v + kvbh * S * VD;
  T* dkbase = dk + kvbh * S * D;
  T* dvbase = dv + kvbh * S * VD;

  __shared__ float qsh[DMAX];
  __shared__ float dOsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  for (int d = tid; d < VD; d += nt) dOsh[d] = ld<T>(dOrow, d);
  __syncthreads();

  int s_max = is_causal ? ((S - L) + i + 1) : S;
  float L_se = lse[row];
  float thr = thr_in[row];
  __shared__ float red[256];

  // Pass A: rowdot = sum_j p_j * (dO . v_j)
  float partial = 0.f;
  for (int j = tid; j < s_max; j += nt) {
    const T* kqj = kqbase + (int64_t)j * D;
    float bulk = 0.f;
    for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
    bulk *= scale;
    float score;
    if (fabsf(bulk) >= thr) {
      const T* kj = kbase + (int64_t)j * D;
      float ex = 0.f; for (int d = 0; d < D; ++d) ex += qsh[d] * ld<T>(kj, d);
      score = ex * scale;
    } else score = bulk;
    float p = __expf(score - L_se);
    const T* vj = vbase + (int64_t)j * VD;
    float dov = 0.f; for (int d = 0; d < VD; ++d) dov += dOsh[d] * ld<T>(vj, d);
    partial += p * dov;
  }
  red[tid] = partial; __syncthreads();
  for (int off = nt/2; off>0; off>>=1){ if(tid<off) red[tid]+=red[tid+off]; __syncthreads(); }
  float rowdot = red[0]; __syncthreads();

  // Pass B: per-key gradients. dScore_j = p_j * (dO.v_j - rowdot).
  // dV_j += p_j * dO ; dQ += dScore_j*scale * (k_j or kq_j) ; dK_j += dScore_j*scale*q (selected).
  float dq_acc[DMAX];
  for (int d = 0; d < D; ++d) dq_acc[d] = 0.f;
  for (int j = tid; j < s_max; j += nt) {
    const T* kqj = kqbase + (int64_t)j * D;
    float bulk = 0.f;
    for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
    bulk *= scale;
    bool sel = fabsf(bulk) >= thr;
    float score;
    const T* kj = kbase + (int64_t)j * D;
    if (sel) { float ex=0.f; for(int d=0;d<D;++d) ex+=qsh[d]*ld<T>(kj,d); score=ex*scale; }
    else score = bulk;
    float p = __expf(score - L_se);
    const T* vj = vbase + (int64_t)j * VD;
    float dov = 0.f; for (int d = 0; d < VD; ++d) dov += dOsh[d] * ld<T>(vj, d);
    float dscore = p * (dov - rowdot);
    T* dvj = dvbase + (int64_t)j * VD;
    T* dkj = dkbase + (int64_t)j * D;
    for (int d = 0; d < VD; ++d) {
      // dV_j += p * dO
      atomicAdd(&dvj[d], (T)(p * dOsh[d]));
    }
    for (int d = 0; d < D; ++d) {
      // dQ accumulates dscore*scale * key (selected: k_j; else: kq_j detached -> still feeds q)
      float kv = sel ? ld<T>(kj, d) : ld<T>(kqj, d);
      dq_acc[d] += dscore * scale * kv;
      // dK only for selected keys (kq is detached, so unselected dk = 0)
      if (sel) atomicAdd(&dkj[d], (T)(dscore * scale * qsh[d]));
    }
  }
  // reduce dq_acc across threads -> write dq[row]
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31, warp = tid >> 5, nwarp = (nt + 31) >> 5;
  __shared__ float wpart[4][DMAX];
  for (int d = 0; d < D; ++d) {
    float val = dq_acc[d];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(FULL, val, off);
    if (lane == 0) wpart[warp][d] = val;
  }
  __syncthreads();
  T* dqrow = dq + (int64_t)row * D;
  for (int d = tid; d < D; d += nt) {
    float s = 0.f; for (int w = 0; w < nwarp; ++w) s += wpart[w][d];
    st<T>(dqrow, d, s);
  }
}

// Training forward: returns out and fills the saved (lse, thr) NDArrays.
std::tuple<NDArray, NDArray, NDArray> apa_selective_fwd_train(
    const NDArray& q, const NDArray& k, const NDArray& kq, const NDArray& v,
    float scale, float zthr, bool is_causal) {
  check_attention_int_extents("apa_selective_fwd_train", q, k, v);
  int B=q.shape[0], H=q.shape[1], L=q.shape[2], D=q.shape[3];
  int S=k.shape[2];
  int VD=v.shape[3];
  int KVH=(int)k.shape[1]; int group=(KVH>0)?(H/KVH):1;
  if (k.shape[3] != D || kq.shape[3] != D) throw std::runtime_error("apa_selective_train: q/k/kq dim mismatch");
  if (v.shape[0] != B || v.shape[1] != KVH || v.shape[2] != S) throw std::runtime_error("apa_selective_train: v shape mismatch");
  const int64_t rows64 = saturating_extent_product({B, H, L});
  check_int_value("apa_selective_fwd_train", "rows B * H * L", rows64);
  NDArray out({(int64_t)B,(int64_t)H,(int64_t)L,(int64_t)VD}, q.dtype, q.device);
  NDArray lse({(int64_t)B,(int64_t)H,(int64_t)L}, DType::Float32, q.device);
  NDArray thr({(int64_t)B,(int64_t)H,(int64_t)L}, DType::Float32, q.device);
  int rows=(int)rows64, threads=128;
  if (rows>0) {
    int cap = D > VD ? D : VD;
    if (cap>TC_APA_MAXD) throw std::runtime_error("apa_selective_train: head_dim exceeds cap");
    // WCOOP per the A5 dispatch rule (apa_selective_decode_shaped comment
    // block). Training is virtually always L>1 (whole sequences), so this
    // resolves to warp-cooperative in practice; the decode-shaped guard is
    // kept for rule consistency with the inference launchers.
    DISPATCH_FLOAT(q.dtype, T, {
      auto launch=[&](auto tag, auto wtag){ constexpr int DMAX=decltype(tag)::value;
        constexpr bool WCOOP=decltype(wtag)::value;
        require_cuda_storage("apa_selective_fwd_train", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"out", &out}, {"lse", &lse}, {"thr", &thr}});
        apa_selective_fwd_train_kernel<T,DMAX,WCOOP><<<rows,threads>>>(
          static_cast<T*>(q.data_ptr()),static_cast<T*>(k.data_ptr()),
          static_cast<T*>(kq.data_ptr()),static_cast<T*>(v.data_ptr()),
          static_cast<T*>(out.data_ptr()),
          static_cast<float*>(lse.data_ptr()),static_cast<float*>(thr.data_ptr()),
          B,H,L,S,D,VD,scale,zthr,is_causal?1:0,KVH,group); };
      if (cap<=64) {
        if (apa_selective_decode_shaped(rows, L))
          launch(std::integral_constant<int,64>{}, std::false_type{});
        else
          launch(std::integral_constant<int,64>{}, std::true_type{});
      }
      else if (cap<=128) launch(std::integral_constant<int,128>{}, std::true_type{});
      else if (cap<=256) launch(std::integral_constant<int,256>{}, std::true_type{});
      else launch(std::integral_constant<int,512>{}, std::true_type{});
    });
    cuda_check_last("apa_selective_fwd_train");
  }
  return {out, lse, thr};
}

// Training backward: returns dq, dk, dv.
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd(
    const NDArray& q, const NDArray& k, const NDArray& kq, const NDArray& v,
    const NDArray& dO, const NDArray& lse, const NDArray& thr,
    float scale, bool is_causal) {
  check_attention_int_extents("apa_selective_bwd", q, k, v);
  int B=q.shape[0], H=q.shape[1], L=q.shape[2], D=q.shape[3];
  int S=k.shape[2];
  int VD=v.shape[3];
  int KVH=(int)k.shape[1]; int group=(KVH>0)?(H/KVH):1;
  if (k.shape[3] != D || kq.shape[3] != D) throw std::runtime_error("apa_selective_bwd: q/k/kq dim mismatch");
  if (v.shape[0] != B || v.shape[1] != KVH || v.shape[2] != S) throw std::runtime_error("apa_selective_bwd: v shape mismatch");
  if (dO.shape[0] != B || dO.shape[1] != H || dO.shape[2] != L || dO.shape[3] != VD) throw std::runtime_error("apa_selective_bwd: dO shape mismatch");
  NDArray dq({(int64_t)B,(int64_t)H,(int64_t)L,(int64_t)D}, q.dtype, q.device);
  DeferredStorageCheck pending("apa_selective_bwd", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}},  // ENG8H-F2 R-HG2 R-HG3
                               saturating_extent_product({B, H, L}) > 0);
  NDArray dk = NDArray::zeros({(int64_t)B,(int64_t)KVH,(int64_t)S,(int64_t)D}, q.dtype, q.device);
  NDArray dv = NDArray::zeros({(int64_t)B,(int64_t)KVH,(int64_t)S,(int64_t)VD}, q.dtype, q.device);
  const int64_t rows64 = saturating_extent_product({B, H, L});
  if (rows64 > std::numeric_limits<int>::max()) {
    if (dq.numel() == 0 && dk.numel() == 0 && dv.numel() == 0) return {dq, dk, dv};
    check_int_value("apa_selective_bwd", "rows B * H * L", rows64);
  }
  int rows=(int)rows64, threads=128;
  if (rows>0) {
    int cap = D > VD ? D : VD;
    if (cap>TC_APA_MAXD) throw std::runtime_error("apa_selective_bwd: head_dim exceeds cap");
    DISPATCH_FLOAT(q.dtype, T, {
      auto launch=[&](auto tag){ constexpr int DMAX=decltype(tag)::value;
        require_cuda_storage("apa_selective_bwd", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}, {"dq", &dq}, {"dk", &dk}, {"dv", &dv}});
        apa_selective_bwd_kernel<T,DMAX><<<rows,threads>>>(
          static_cast<T*>(q.data_ptr()),static_cast<T*>(k.data_ptr()),
          static_cast<T*>(kq.data_ptr()),static_cast<T*>(v.data_ptr()),
          static_cast<T*>(dO.data_ptr()),
          static_cast<float*>(lse.data_ptr()),static_cast<float*>(thr.data_ptr()),
          static_cast<T*>(dq.data_ptr()),static_cast<T*>(dk.data_ptr()),
          static_cast<T*>(dv.data_ptr()),
          B,H,L,S,D,VD,scale,is_causal?1:0,KVH,group); };
      if (cap<=64) launch(std::integral_constant<int,64>{});
      else if (cap<=128) launch(std::integral_constant<int,128>{});
      else if (cap<=256) launch(std::integral_constant<int,256>{});
      else launch(std::integral_constant<int,512>{});
    });
    cuda_check_last("apa_selective_bwd");
  }
  return {dq, dk, dv};
}

// BP-KERNEL-1 opt-in variants; original kernel and launcher above are untouched.
// Prior art: NVIDIA CUDA atomicAdd / mixed-precision FP32 accumulation (system,
// publication year unverified — lead to check: CUDA BF16 FP32 atomic accumulation).
// Taken: wider scratch reduction then one cast; ours: native APA b/c/d isolation.
// c is a deletion ablation only: it is NOT an atomics-free gradient algorithm.
// Related valid atomics-free dK/dV: key-parallel attention backward passes,
// Dao et al., FlashAttention (2022), unverified — lead to check that paper's
// backward work partitioning. Not implemented in this order.
template <typename T, int DMAX, bool WRITE_KV, bool OUTPUT_DOT>
__global__ void apa_selective_bwd_bk1_kernel(
    const T* q, const T* k, const T* kq, const T* v, const T* dO,
    const float* lse, const float* thr_in,
    T* dq, float* dk, float* dv, const T* out,
    int B, int H, int L, int S, int D, int VD, float scale,
    int is_causal, int KVH, int group, float* saved_rowdot = nullptr) {
  int row = blockIdx.x;
  int i = row % L;
  int bh = row / L;
  int b = bh / H;
  int h = bh % H;
  int kv_h = h / group;
  int tid = threadIdx.x, nt = blockDim.x;

  const T* qrow = q + (int64_t)row * D;
  const T* dOrow = dO + (int64_t)row * VD;
  int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const T* kqbase = kq + kvbh * S * D;
  const T* vbase = v + kvbh * S * VD;
  float* dkbase = WRITE_KV ? dk + kvbh * S * D : nullptr;
  float* dvbase = WRITE_KV ? dv + kvbh * S * VD : nullptr;

  __shared__ float qsh[DMAX];
  __shared__ float dOsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  for (int d = tid; d < VD; d += nt) dOsh[d] = ld<T>(dOrow, d);
  __syncthreads();

  int s_max = is_causal ? ((S - L) + i + 1) : S;
  float L_se = lse[row];
  float thr = thr_in[row];
  __shared__ float red[256];

  // Pass A: rowdot = sum_j p_j * (dO . v_j)
  float partial = 0.f;
  if constexpr (OUTPUT_DOT) {
    // Prior art: Dao et al., FlashAttention (2022), D_i = dO_i dot O_i.
    // Taken: identity; ours: saved BF16 native mixed-score output adaptation.
    // Unverified — lead to check: FlashAttention backward Di sum dO O 2022.
    for (int d = tid; d < VD; d += nt)
      partial += dOsh[d] * ld<T>(out + (int64_t)row * VD, d);
  } else {
  for (int j = tid; j < s_max; j += nt) {
    const T* kqj = kqbase + (int64_t)j * D;
    float bulk = 0.f;
    for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
    bulk *= scale;
    float score;
    if (fabsf(bulk) >= thr) {
      const T* kj = kbase + (int64_t)j * D;
      float ex = 0.f; for (int d = 0; d < D; ++d) ex += qsh[d] * ld<T>(kj, d);
      score = ex * scale;
    } else score = bulk;
    float p = __expf(score - L_se);
    const T* vj = vbase + (int64_t)j * VD;
    float dov = 0.f; for (int d = 0; d < VD; ++d) dov += dOsh[d] * ld<T>(vj, d);
    partial += p * dov;
  }
  }
  red[tid] = partial; __syncthreads();
  for (int off = nt/2; off>0; off>>=1){ if(tid<off) red[tid]+=red[tid+off]; __syncthreads(); }
  float rowdot = red[0]; __syncthreads();
  // BP-KERNEL-2: expose the existing c/d row reduction to the key pass.
  if (saved_rowdot && tid == 0) saved_rowdot[row] = rowdot;

  // Pass B: per-key gradients. dScore_j = p_j * (dO.v_j - rowdot).
  // dV_j += p_j * dO ; dQ += dScore_j*scale * (k_j or kq_j) ; dK_j += dScore_j*scale*q (selected).
  float dq_acc[DMAX];
  for (int d = 0; d < D; ++d) dq_acc[d] = 0.f;
  for (int j = tid; j < s_max; j += nt) {
    const T* kqj = kqbase + (int64_t)j * D;
    float bulk = 0.f;
    for (int d = 0; d < D; ++d) bulk += qsh[d] * ld<T>(kqj, d);
    bulk *= scale;
    bool sel = fabsf(bulk) >= thr;
    float score;
    const T* kj = kbase + (int64_t)j * D;
    if (sel) { float ex=0.f; for(int d=0;d<D;++d) ex+=qsh[d]*ld<T>(kj,d); score=ex*scale; }
    else score = bulk;
    float p = __expf(score - L_se);
    const T* vj = vbase + (int64_t)j * VD;
    float dov = 0.f; for (int d = 0; d < VD; ++d) dov += dOsh[d] * ld<T>(vj, d);
    float dscore = p * (dov - rowdot);
    float* dvj = WRITE_KV ? dvbase + (int64_t)j * VD : nullptr;
    float* dkj = WRITE_KV ? dkbase + (int64_t)j * D : nullptr;
    for (int d = 0; d < VD; ++d) {
      // dV_j += p * dO
      if constexpr (WRITE_KV) atomicAdd(&dvj[d], p * dOsh[d]);
    }
    for (int d = 0; d < D; ++d) {
      // dQ accumulates dscore*scale * key (selected: k_j; else: kq_j detached -> still feeds q)
      float kv = sel ? ld<T>(kj, d) : ld<T>(kqj, d);
      dq_acc[d] += dscore * scale * kv;
      // dK only for selected keys (kq is detached, so unselected dk = 0)
      if constexpr (WRITE_KV) {
        if (sel) atomicAdd(&dkj[d], dscore * scale * qsh[d]);
      }
    }
  }
  // reduce dq_acc across threads -> write dq[row]
  const unsigned FULL = 0xffffffffu;
  int lane = tid & 31, warp = tid >> 5, nwarp = (nt + 31) >> 5;
  __shared__ float wpart[4][DMAX];
  for (int d = 0; d < D; ++d) {
    float val = dq_acc[d];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(FULL, val, off);
    if (lane == 0) wpart[warp][d] = val;
  }
  __syncthreads();
  T* dqrow = dq + (int64_t)row * D;
  for (int d = tid; d < D; d += nt) {
    float s = 0.f; for (int w = 0; w < nwarp; ++w) s += wpart[w][d];
    st<T>(dqrow, d, s);
  }
}


std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_bk1_cuda(
    const NDArray& q, const NDArray& k, const NDArray& kq, const NDArray& v,
    const NDArray& dO, const NDArray& lse, const NDArray& thr, const NDArray& out,
    float scale, bool is_causal, const std::string& variant) {
  const int B=q.shape[0], H=q.shape[1], L=q.shape[2], D=q.shape[3];
  const int S=k.shape[2], VD=v.shape[3], KVH=k.shape[1], group=H/KVH;
  NDArray dq(q.shape, q.dtype, q.device);
  // c retains a's output allocation/zeroing overhead; no kernel writes dK/dV.
  const bool write_kv = variant != "c";
  NDArray dk = NDArray::zeros(k.shape, write_kv ? DType::Float32 : q.dtype, q.device);
  NDArray dv = NDArray::zeros(v.shape, write_kv ? DType::Float32 : q.dtype, q.device);
  const int rows=B*H*L, threads=128, cap=D>VD?D:VD;
  DISPATCH_FLOAT(q.dtype, T, {
    auto launch=[&](auto tag, auto write_tag, auto dot_tag) {
      constexpr int DMAX=decltype(tag)::value;
      constexpr bool WRITE_KV=decltype(write_tag)::value;
      constexpr bool OUTPUT_DOT=decltype(dot_tag)::value;
      require_cuda_storage("apa_selective_bwd_bk1_cuda", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}, {"out", &out}, {"dq", &dq}, {"dk", WRITE_KV ? &dk : nullptr}, {"dv", WRITE_KV ? &dv : nullptr}});
      apa_selective_bwd_bk1_kernel<T,DMAX,WRITE_KV,OUTPUT_DOT><<<rows,threads>>>(
        static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
        static_cast<T*>(kq.data_ptr()), static_cast<T*>(v.data_ptr()),
        static_cast<T*>(dO.data_ptr()), static_cast<float*>(lse.data_ptr()),
        static_cast<float*>(thr.data_ptr()), static_cast<T*>(dq.data_ptr()),
        WRITE_KV ? static_cast<float*>(dk.data_ptr()) : nullptr,
        WRITE_KV ? static_cast<float*>(dv.data_ptr()) : nullptr,
        static_cast<T*>(out.data_ptr()), B,H,L,S,D,VD,scale,is_causal?1:0,KVH,group);
    };
    auto pick=[&](auto tag) {
      if (variant=="b") launch(tag, std::true_type{}, std::false_type{});
      else if (variant=="c") launch(tag, std::false_type{}, std::false_type{});
      else launch(tag, std::true_type{}, std::true_type{});
    };
    if (cap<=64) pick(std::integral_constant<int,64>{});
    else if (cap<=128) pick(std::integral_constant<int,128>{});
    else if (cap<=256) pick(std::integral_constant<int,256>{});
    else pick(std::integral_constant<int,512>{});
  });
  cuda_check_last("apa_selective_bwd_bk1");
  if (write_kv) return {dq, dk.astype(q.dtype), dv.astype(q.dtype)};
  return {dq, dk, dv};
}


// BP-KERNEL-3 opt-in diagnostics; prior art: NVIDIA CUDA events (2007+), taken.
namespace bk3 { extern thread_local bool profile; extern thread_local std::vector<float> halves; }
// BP-KERNEL-2 f: one owner block per (batch, kv-head, key); no atomics.
// Prior art: FlashAttention-2 backward, Tri Dao (2023): key ownership and
// query recomputation (taken). Warp/shared reductions: NVIDIA CUDA (2007+).
// Output-dot identity: Dao et al., FlashAttention (2022), taken in reused
// query pass above. APA mixed-score selection is the project's contribution;
// ours here is its integration with key ownership and the registered fallback.
// Unverified — lead to check: "FlashAttention-2 backward Dao 2023 dK dV"
// and "FlashAttention 2022 Di dO O". No tensor-core/tiling claim.
template <typename T, int DMAX>
__global__ void apa_selective_bwd_bk2_kv_kernel(
    const T* q, const T* k, const T* kq, const T* v, const T* dO,
    const float* lse, const float* thr, const float* rowdot, T* dk, T* dv,
    int H, int L, int S, int D, int VD, float scale, int causal,
    int KVH, int group) {
  int j = blockIdx.x % S, kvbh = blockIdx.x / S;
  int b = kvbh / KVH, kh = kvbh % KVH;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float ks[DMAX], kqs[DMAX], vs[DMAX];
  for (int d=tid; d<D; d+=128) {
    ks[d]=ld<T>(k, (int64_t)kvbh*S*D+(int64_t)j*D+d);
    kqs[d]=ld<T>(kq, (int64_t)kvbh*S*D+(int64_t)j*D+d);
  }
  for (int d=tid; d<VD; d+=128)
    vs[d]=ld<T>(v, (int64_t)kvbh*S*VD+(int64_t)j*VD+d);
  __syncthreads();
  float ak[DMAX], av[DMAX];
  for (int d=0; d<D; ++d) ak[d]=0.f;
  for (int d=0; d<VD; ++d) av[d]=0.f;
  const int first = causal ? max(0, j-(S-L)) : 0;
  const int count = L-first;
  // Flatten grouped query heads so one block owns all contributions to K/V.
  for (int t=tid; t<group*count; t+=128) {
    int h=kh*group+t/count, i=first+t%count;
    int64_t row=((int64_t)b*H+h)*L+i;
    const T* qi=q+row*D; const T* doi=dO+row*VD;
    float bulk=0.f;
    for (int d=0; d<D; ++d) bulk+=ld<T>(qi,d)*kqs[d];
    bulk*=scale;
    bool selected=fabsf(bulk)>=thr[row];
    float score=bulk;
    if (selected) {
      float exact=0.f;
      for (int d=0; d<D; ++d) exact+=ld<T>(qi,d)*ks[d];
      score=exact*scale;
    }
    float prob=__expf(score-lse[row]), dov=0.f;
    for (int d=0; d<VD; ++d) dov+=ld<T>(doi,d)*vs[d];
    float ds=prob*(dov-rowdot[row])*scale;
    for (int d=0; d<VD; ++d) av[d]+=prob*ld<T>(doi,d);
    if (selected) for (int d=0; d<D; ++d) ak[d]+=ds*ld<T>(qi,d);
  }
  __shared__ float wk[4][DMAX], wv[4][DMAX];
  for (int d=0; d<D; ++d) {
    float x=ak[d];
    for (int off=16; off>0; off>>=1) x+=__shfl_down_sync(0xffffffffu,x,off);
    if (lane==0) wk[warp][d]=x;
  }
  for (int d=0; d<VD; ++d) {
    float x=av[d];
    for (int off=16; off>0; off>>=1) x+=__shfl_down_sync(0xffffffffu,x,off);
    if (lane==0) wv[warp][d]=x;
  }
  __syncthreads();
  for (int d=tid; d<D; d+=128) {
    float x=0.f; for (int w=0; w<4; ++w) x+=wk[w][d];
    st<T>(dk, (int64_t)kvbh*S*D+(int64_t)j*D+d, x);
  }
  for (int d=tid; d<VD; d+=128) {
    float x=0.f; for (int w=0; w<4; ++w) x+=wv[w][d];
    st<T>(dv, (int64_t)kvbh*S*VD+(int64_t)j*VD+d, x);
  }
}

std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_bk2_cuda(
    const NDArray& q, const NDArray& k, const NDArray& kq, const NDArray& v,
    const NDArray& dO, const NDArray& lse, const NDArray& thr, const NDArray& out,
    float scale, bool is_causal, const std::string& variant) {
  const int B=q.shape[0], H=q.shape[1], L=q.shape[2], D=q.shape[3];
  const int S=k.shape[2], VD=v.shape[3], KVH=k.shape[1], group=H/KVH;
  const int kv_rows=(int)check_kv_rows("apa_selective_bwd_bk2", B, KVH, S);
  NDArray dq(q.shape,q.dtype,q.device), dk(k.shape,k.dtype,k.device), dv(v.shape,v.dtype,v.device);
  NDArray rowdot(lse.shape,DType::Float32,q.device);
  const int cap=D>VD?D:VD;
  cudaEvent_t events[3]{};
  auto event_check=[](cudaError_t e) {if(e!=cudaSuccess) {std::runtime_error report(cudaGetErrorString(e));cudaGetLastError();throw report;}};
  try {
  if(bk3::profile) {
    for(auto& e:events) event_check(cudaEventCreate(&e));
    event_check(cudaEventRecord(events[0]));
  }
  DISPATCH_FLOAT(q.dtype, T, {
    auto launch=[&](auto tag, auto dot_tag) {
      constexpr int DMAX=decltype(tag)::value;
      constexpr bool DOT=decltype(dot_tag)::value;
      // Reuse c's dQ implementation, f's pre-pass fused into that query launch.
      // false WRITE_KV eliminates both atomicAdd sites at compile time.
      require_cuda_storage("apa_selective_bwd_bk2_cuda", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}, {"out", &out}, {"dq", &dq}, {"rowdot", &rowdot}});
      apa_selective_bwd_bk1_kernel<T,DMAX,false,DOT><<<B*H*L,128>>>(
        static_cast<T*>(q.data_ptr()),static_cast<T*>(k.data_ptr()),
        static_cast<T*>(kq.data_ptr()),static_cast<T*>(v.data_ptr()),
        static_cast<T*>(dO.data_ptr()),static_cast<float*>(lse.data_ptr()),
        static_cast<float*>(thr.data_ptr()),static_cast<T*>(dq.data_ptr()),nullptr,nullptr,
        static_cast<T*>(out.data_ptr()),B,H,L,S,D,VD,scale,is_causal?1:0,KVH,group,
        static_cast<float*>(rowdot.data_ptr()));
      if(bk3::profile) event_check(cudaEventRecord(events[1]));
      require_cuda_storage("apa_selective_bwd_bk2_cuda", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}, {"rowdot", &rowdot}, {"dk", &dk}, {"dv", &dv}});
      apa_selective_bwd_bk2_kv_kernel<T,DMAX><<<kv_rows,128>>>(
        static_cast<T*>(q.data_ptr()),static_cast<T*>(k.data_ptr()),
        static_cast<T*>(kq.data_ptr()),static_cast<T*>(v.data_ptr()),
        static_cast<T*>(dO.data_ptr()),static_cast<float*>(lse.data_ptr()),
        static_cast<float*>(thr.data_ptr()),static_cast<float*>(rowdot.data_ptr()),
        static_cast<T*>(dk.data_ptr()),static_cast<T*>(dv.data_ptr()),
        H,L,S,D,VD,scale,is_causal?1:0,KVH,group);
    };
    auto pick=[&](auto tag) {
      if (variant=="f") launch(tag,std::true_type{});
      else launch(tag,std::false_type{});
    };
    if (cap<=64) pick(std::integral_constant<int,64>{});
    else if (cap<=128) pick(std::integral_constant<int,128>{});
    else if (cap<=256) pick(std::integral_constant<int,256>{});
    else pick(std::integral_constant<int,512>{});
  });
  cuda_check_last("apa_selective_bwd_bk2");
  if(bk3::profile) {
    event_check(cudaEventRecord(events[2]));event_check(cudaEventSynchronize(events[2]));
    bk3::halves.resize(2);
    for(int i=0;i<2;++i) event_check(cudaEventElapsedTime(&bk3::halves[i],events[i],events[i+1]));
  }
  } catch(...) {for(auto e:events) if(e && cudaEventDestroy(e)!=cudaSuccess) cudaGetLastError();throw;}
  for(auto e:events) if(e && cudaEventDestroy(e)!=cudaSuccess) cudaGetLastError();
  return {dq,dk,dv};
}

// BP-KERNEL-3 g1/g2. Prior art: FlashAttention-2 (Tri Dao, 2023), taken:
// owner tiles, shared-memory reuse, recomputation, FP32 running accumulators.
// NVIDIA CUDA WMMA (2017; BF16 support 2020), taken: 16x16x16 fragments.
// Ours: APA selected/unselected coefficient tiles; g1 masked shared scalar
// exact scores versus g2 dense exact MMA. Unverified — lead to check:
// "Dao 2023 FlashAttention-2 backward", "CUDA WMMA BF16 16 16 16".
// Precision: p and dS are rounded to BF16 for outer-product MMA; FP32
// accumulators persist across ALL reduction tiles and grouped query heads.
namespace bk3 {
using namespace nvcuda;
using BF = __nv_bfloat16;
using AF = wmma::fragment<wmma::matrix_a,16,16,16,BF,wmma::row_major>;
using BR = wmma::fragment<wmma::matrix_b,16,16,16,BF,wmma::row_major>;
using BC = wmma::fragment<wmma::matrix_b,16,16,16,BF,wmma::col_major>;
using CF = wmma::fragment<wmma::accumulator,16,16,16,float>;
constexpr int P=128, T=16;

// All 32 lanes participate; row-major B is viewed as column-major B^T.
__device__ void scores(const BF* a, const BF* b, float* dst, int width) {
  AF af; BC bf; CF cf; wmma::fill_fragment(cf,0.f);
  for (int d=0; d<width; d+=16) {
    wmma::load_matrix_sync(af,a+d,P); wmma::load_matrix_sync(bf,b+d,P);
    wmma::mma_sync(cf,af,bf,cf);
  }
  wmma::store_matrix_sync(dst,cf,T,wmma::mem_row_major);
}
__device__ void outer(const BF* a, const BF* b, int col, CF& c) {
  AF af; BR bf;
  wmma::load_matrix_sync(af,a,T); wmma::load_matrix_sync(bf,b+col,P);
  wmma::mma_sync(c,af,bf,c);
}

template<bool KEY, bool DENSE>
__global__ void backward(const BF* q, const BF* k, const BF* kq, const BF* v,
    const BF* dout, const BF* out, const float* lse, const float* thr,
    BF* dq, BF* dk, BF* dv, int H,int KVH,int L,int S,int D,int VD,
    float scale,bool causal) {
  // Four warps own disjoint gradient columns. Warp 0 forms dense scores;
  // all threads stage inputs and evaluate selected scores / softmax VJP.
  int tid=threadIdx.x, warp=tid/32, lane=tid%32, group=H/KVH;
  int owner=blockIdx.x*T, bh=blockIdx.y;
  int b=bh/(KEY?KVH:H), kh=KEY?bh%KVH:(bh%H)/group;
  __shared__ __align__(32) BF qs[T*P], dos[T*P], ks[T*P], kqs[T*P], vs[T*P];
  __shared__ __align__(32) BF sel[T*T], bulkds[T*T], prob[T*T];
  __shared__ __align__(32) float bulk[T*T], dov[T*T], exact[T*T], scratch[T*P];
  __shared__ float rd[T];
  CF accum[2], accumv[2];
  for(int n=0;n<2;++n) {wmma::fill_fragment(accum[n],0.f);wmma::fill_fragment(accumv[n],0.f);}
  // Owner input is loaded once per block, never once per pair.
  for(int z=tid;z<T*P;z+=128) {
    int r=z/P,d=z%P, pos=owner+r;
    if constexpr(KEY) {
      int64_t row=((int64_t)b*KVH+kh)*S+pos;
      ks[z]=(pos<S && d<D)?k[row*D+d]:__float2bfloat16(0.f);
      kqs[z]=(pos<S && d<D)?kq[row*D+d]:__float2bfloat16(0.f);
      vs[z]=(pos<S && d<VD)?v[row*VD+d]:__float2bfloat16(0.f);
    } else {
      int64_t row=(int64_t)bh*L+pos;
      qs[z]=(pos<L && d<D)?q[row*D+d]:__float2bfloat16(0.f);
      dos[z]=(pos<L && d<VD)?dout[row*VD+d]:__float2bfloat16(0.f);
    }
  }
  __syncthreads();
  int heads=KEY?group:1;
  for(int gh=0;gh<heads;++gh) {
    int h=KEY?kh*group+gh:bh%H;
    int limit=KEY?L:S;
    // Skip wholly invisible tiles only; partial tiles use per-pair visibility.
    int first=(KEY && causal)?max(0,owner-(S-L))/T*T:0;
    if(!KEY && causal) limit=min(S,S-L+owner+T);
    for(int start=first;start<limit;start+=T) {
      int qi=KEY?start:owner, kj=KEY?owner:start;
      for(int z=tid;z<T*P;z+=128) {
        int r=z/P,d=z%P;
        if constexpr(KEY) {
          int64_t row=((int64_t)b*H+h)*L+qi+r;
          qs[z]=(qi+r<L && d<D)?q[row*D+d]:__float2bfloat16(0.f);
          dos[z]=(qi+r<L && d<VD)?dout[row*VD+d]:__float2bfloat16(0.f);
        } else {
          int64_t row=((int64_t)b*KVH+kh)*S+kj+r;
          ks[z]=(kj+r<S && d<D)?k[row*D+d]:__float2bfloat16(0.f);
          kqs[z]=(kj+r<S && d<D)?kq[row*D+d]:__float2bfloat16(0.f);
          vs[z]=(kj+r<S && d<VD)?v[row*VD+d]:__float2bfloat16(0.f);
        }
      }
      __syncthreads();
      if(tid<T) {
        float dot=0.f;
        if(qi+tid<L) {
          int64_t row=((int64_t)b*H+h)*L+qi+tid;
          for(int d=0;d<VD;++d) dot+=__bfloat162float(dos[tid*P+d])*__bfloat162float(out[row*VD+d]);
        }
        rd[tid]=dot;
      }
      if(warp==0) {
        scores(qs,kqs,bulk,D); scores(dos,vs,dov,VD);
        if constexpr(DENSE) scores(qs,ks,exact,D);
      }
      __syncthreads();
      for(int z=tid;z<T*T;z+=128) {
        int i=z/T,j=z%T; int64_t row=((int64_t)b*H+h)*L+qi+i;
        bool visible=qi+i<L && kj+j<S && (!causal || kj+j<=S-L+qi+i);
        float sc=bulk[z]*scale, p=0.f, ds=0.f;
        bool selected=visible && fabsf(sc)>=thr[row];
        if(selected) {
          if constexpr(DENSE) sc=exact[z]*scale;
          else {
            float dot=0.f;
            for(int d=0;d<D;++d) dot+=__bfloat162float(qs[i*P+d])*__bfloat162float(ks[j*P+d]);
            sc=dot*scale;
          }
        }
        if(visible) {p=__expf(sc-lse[row]); ds=p*(dov[z]-rd[i])*scale;}
        int dst=KEY?j*T+i:z;
        sel[dst]=__float2bfloat16(selected?ds:0.f);
        bulkds[dst]=__float2bfloat16(selected?0.f:ds);
        prob[dst]=__float2bfloat16(p);
      }
      __syncthreads();
      for(int n=0;n<2;++n) {
        int col=(warp+4*n)*16;
        if(col<D) {
          outer(sel,KEY?qs:ks,col,accum[n]);
          if constexpr(!KEY) outer(bulkds,kqs,col,accum[n]);
        }
        if constexpr(KEY) if(col<VD) outer(prob,dos,col,accumv[n]);
      }
      __syncthreads();
    }
  }
  for(int n=0;n<2;++n) {
    int col=(warp+4*n)*16;
    if(col<D) wmma::store_matrix_sync(scratch+col,accum[n],P,wmma::mem_row_major);
  }
  __syncthreads();
  for(int z=tid;z<T*D;z+=128) {
    int r=z/D,d=z%D;
    if(owner+r<(KEY?S:L)) {
      int64_t row=KEY?((int64_t)b*KVH+kh)*S+owner+r:(int64_t)bh*L+owner+r;
      (KEY?dk:dq)[row*D+d]=__float2bfloat16(scratch[r*P+d]);
    }
  }
  if constexpr(KEY) {
    __syncthreads();
    for(int n=0;n<2;++n) {
      int col=(warp+4*n)*16;
      if(col<VD) wmma::store_matrix_sync(scratch+col,accumv[n],P,wmma::mem_row_major);
    }
    __syncthreads();
    for(int z=tid;z<T*VD;z+=128) {
      int r=z/VD,d=z%VD;
      if(owner+r<S) dv[(((int64_t)b*KVH+kh)*S+owner+r)*VD+d]=__float2bfloat16(scratch[r*P+d]);
    }
  }
}
// Prior art: NVIDIA CUDA events (2007+), taken. Ours: opt-in half timings;
// disabled for all ordinary ops and interleaved whole-op measurements.
thread_local bool profile=false;
thread_local std::vector<float> halves;
}
void bp_kernel_3_profile(bool enabled) {bk3::profile=enabled;bk3::halves.clear();}
std::vector<float> bp_kernel_3_halves() {return bk3::halves;}
std::tuple<NDArray,NDArray,NDArray> apa_selective_bwd_bk3_cuda(
    const NDArray& q,const NDArray& k,const NDArray& kq,const NDArray& v,
    const NDArray& dO,const NDArray& lse,const NDArray& thr,const NDArray& out,
    float scale,bool causal,const std::string& variant) {
  if(q.dtype!=DType::BFloat16 || q.shape[3]>128 || v.shape[3]>128)
    throw std::runtime_error("BP-KERNEL-3 requires BF16 and D/VD <= 128");
  int B=q.shape[0],H=q.shape[1],L=q.shape[2],D=q.shape[3];
  int KVH=k.shape[1],S=k.shape[2],VD=v.shape[3];
  NDArray dq(q.shape,q.dtype,q.device),dk(k.shape,k.dtype,k.device),dv(v.shape,v.dtype,v.device);
  cudaEvent_t events[3]{};
  auto check=[](cudaError_t e) {if(e!=cudaSuccess) {std::runtime_error report(cudaGetErrorString(e));cudaGetLastError();throw report;}};
  try {
    if(bk3::profile) {
      for(auto& e:events) check(cudaEventCreate(&e));
      check(cudaEventRecord(events[0]));
    }
    auto launch=[&](auto dense) {
      constexpr bool DT=decltype(dense)::value;
      auto half=[&](auto key) {
        constexpr bool KY=decltype(key)::value;
        require_cuda_storage("apa_selective_bwd_bk3", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"out", &out}, {"lse", &lse}, {"thr", &thr}, {"dq", &dq}, {"dk", &dk}, {"dv", &dv}});
        bk3::backward<KY,DT><<<dim3((unsigned)ceil_div_nonneg(KY?S:L,16),B*(KY?KVH:H)),128>>>(
          (bk3::BF*)q.data_ptr(),(bk3::BF*)k.data_ptr(),(bk3::BF*)kq.data_ptr(),(bk3::BF*)v.data_ptr(),
          (bk3::BF*)dO.data_ptr(),(bk3::BF*)out.data_ptr(),(float*)lse.data_ptr(),(float*)thr.data_ptr(),
          (bk3::BF*)dq.data_ptr(),(bk3::BF*)dk.data_ptr(),(bk3::BF*)dv.data_ptr(),H,KVH,L,S,D,VD,scale,causal);
        cuda_check_last("apa_selective_bwd_bk3");
      };
      half(std::false_type{});
      if(bk3::profile) check(cudaEventRecord(events[1]));
      half(std::true_type{});
    };
    if(variant=="g1") launch(std::false_type{}); else launch(std::true_type{});
    if(bk3::profile) {
      check(cudaEventRecord(events[2]));check(cudaEventSynchronize(events[2]));
      bk3::halves.resize(2);
      for(int i=0;i<2;++i) check(cudaEventElapsedTime(&bk3::halves[i],events[i],events[i+1]));
    }
  } catch(...) {for(auto e:events) if(e && cudaEventDestroy(e)!=cudaSuccess) cudaGetLastError();throw;}
  for(auto e:events) if(e && cudaEventDestroy(e)!=cudaSuccess) cudaGetLastError();
  return {dq,dk,dv};
}

// Dao et al. (2022), predicate masking. Milakov and Gimelshein (2018), online normalizer. ENG7 uses the prebias sentinel.
// NARROW-F1 R-F3. Prior art: CERT C INT32-C. Taken: a 64-bit column counter.
template <typename T, bool BOUNDED>
__global__ void apa_blend_softmax_kernel2(const T* bulk, const T* rank, T* out,
                                          int S, float zthr,
                                          int Lchunk, int Lq, int64_t row0,
                                          int window) {
  int r = blockIdx.x;
  int tid = threadIdx.x, nt = blockDim.x;
  const T* brow = bulk + (int64_t)r * S;
  const T* rrow = rank + (int64_t)r * S;
  T* orow = out + (int64_t)r * S;

  const float MASK_LIM = -5e3f;
  int lo = 0, hi = S;
  if constexpr (BOUNDED) {
    int i_local = r % Lchunk;
    int64_t abs_i = row0 + i_local;
    int64_t valid_hi = (int64_t)S - Lq + abs_i + 1;
    hi = (int)(valid_hi < 0 ? 0 : (valid_hi > S ? S : valid_hi));
    lo = (window > 0) ? (int)((hi - window) < 0 ? 0 : (hi - window)) : 0;
  }
  __shared__ float red[256];
  float sum = 0.f, sumsq = 0.f, vcount = 0.f;
  if constexpr (BOUNDED) {
    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {
      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a; vcount += 1.f;
    }
  } else {
    for (int64_t j = tid; j < S; j += nt) {
      float bk = ld<T>(brow, j);
      if (bk <= MASK_LIM) continue;
      float a = fabsf(bk); sum += a; sumsq += a*a; vcount += 1.f;
    }
  }
  red[tid] = sum; __syncthreads();
  for (int o = nt/2; o > 0; o >>= 1) { if (tid < o) red[tid]+=red[tid+o]; __syncthreads(); }
  float total = red[0]; __syncthreads();
  red[tid] = sumsq; __syncthreads();
  for (int o = nt/2; o > 0; o >>= 1) { if (tid < o) red[tid]+=red[tid+o]; __syncthreads(); }
  float total_sq = red[0]; __syncthreads();
  red[tid] = vcount; __syncthreads();
  for (int o = nt/2; o > 0; o >>= 1) { if (tid < o) red[tid]+=red[tid+o]; __syncthreads(); }
  float cnt = fmaxf(red[0], 1.f); __syncthreads();
  float mean = total/cnt;
  float thr = mean + zthr * sqrtf(fmaxf(total_sq/cnt - mean*mean, 0.f));

  float m = -1e30f, l = 0.f;
  if constexpr (BOUNDED) {
    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {
      float bk = ld<T>(brow, j);
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      float m_new = fmaxf(m, sc);
      l = l * __expf(m - m_new) + __expf(sc - m_new);
      m = m_new;
    }
  } else {
    for (int64_t j = tid; j < S; j += nt) {
      float bk = ld<T>(brow, j);
      if (bk <= MASK_LIM) continue;
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      float m_new = fmaxf(m, sc);
      l = l * __expf(m - m_new) + __expf(sc - m_new);
      m = m_new;
    }
  }
  red[tid] = m; __syncthreads();
  for (int o = nt/2; o > 0; o >>= 1) { if (tid < o) red[tid]=fmaxf(red[tid],red[tid+o]); __syncthreads(); }
  float gmax = red[0]; __syncthreads();
  red[tid] = l * __expf(m - gmax); __syncthreads();
  for (int o = nt/2; o > 0; o >>= 1) { if (tid < o) red[tid]+=red[tid+o]; __syncthreads(); }
  float denom = red[0]; __syncthreads();
  float inv = denom > 0.f ? 1.f/denom : 0.f;
  if constexpr (BOUNDED) {
    for (int64_t j = tid; j < S; j += nt) {
      if (j < lo || j >= hi) { st<T>(orow, j, 0.0f); continue; }
      float bk = ld<T>(brow, j);
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      st<T>(orow, j, __expf(fmaxf(sc - gmax, -88.f)) * inv);
    }
  } else {
    for (int64_t j = tid; j < S; j += nt) {
      float bk = ld<T>(brow, j);
      if (bk <= MASK_LIM) { st<T>(orow, j, 0.f); continue; }
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      st<T>(orow, j, __expf(fmaxf(sc - gmax, -88.f)) * inv);
    }
  }
}

// NARROW-F2 R-G1. Prior art: CERT C INT32-C; saturating arithmetic (C23 ckd_add, GCC/Clang __builtin_add_overflow).
// Taken: saturate the operand before the endpoint arithmetic. Ours: the bound 2^33.
constexpr int64_t kBlendRow0Bound = int64_t(1) << 33;

NDArray apa_blend_softmax(const NDArray& bulk, const NDArray& rank,
                          float zthr, const NDArray* /*unused*/,
                          int Lq, int64_t row0, int window) {
  if (rank.shape != bulk.shape)  // NARROW-I1 F4 (R-6 a)
    throw std::runtime_error("apa_blend_softmax: rank shape mismatch");
  if (rank.dtype != bulk.dtype)  // NARROW-F1 R-F5
    throw std::runtime_error("apa_blend_softmax: dtype mismatch");
  if (bulk.ndim() == 0)  // NARROW-F1 R-F1
    throw std::runtime_error("apa_blend_softmax: bulk must have rank >= 1 (got a rank-0 tensor); refused");
  int nd = bulk.ndim();
  int64_t S = bulk.shape[nd-1];
  // Lchunk = this call's query-row count (bulk's second-to-last dim, e.g.
  // the tiled callers' `blk`) — NOT Lq (the model's full query length),
  // which only enters the S-Lq cache-prefix offset. Falls back to `rows`
  // itself for the (rare, non-4D) case nd<2 so BOUNDED still degrades
  // safely rather than dividing by zero.
  int64_t Lchunk = (nd >= 2) ? bulk.shape[nd-2] : (bulk.numel() / (S > 0 ? S : 1));
  // NARROW-I1 F1 (D2). Prior art: CERT C INT31-C; ENG6's check_int_value. Taken: both. Ours: the site.
  check_int_value("apa_blend_softmax", "S = bulk.shape[-1]", S);
  NDArray out(bulk.shape, bulk.dtype, bulk.device);
  // ENG1 E4 (DIV0-LAST1): a zero last extent or zero rows returns the empty result before the division below and
  // with no launch (it was a host division by zero, undefined behaviour). Prior art: PyTorch softmax on an empty
  // dimension returns an empty tensor of the input's shape (unverified -- lead to check: "torch.softmax empty").
  if (S == 0 || bulk.numel() == 0) return out;
  int64_t rows = bulk.numel() / S;
  check_int_value("apa_blend_softmax", "rows (launch grid)", rows);
  row0 = std::clamp<int64_t>(row0, -kBlendRow0Bound, kBlendRow0Bound);  // NARROW-F2 R-G1
  if (rows > 0) {
    // Compile-time dispatch (A5 WCOOP pattern): the legacy Lq<=0 sentinel
    // path runs the BOUNDED=false instantiation, codegen-identical to the
    // pre-3.1 kernel (no bounds branch, no register growth).
    DISPATCH_FLOAT(bulk.dtype, T, {
      if (Lq > 0) {
        require_cuda_storage("apa_blend_softmax", {{"bulk", &bulk}, {"rank", &rank}, {"out", &out}});
        apa_blend_softmax_kernel2<T, true><<<(int)rows, 256>>>(
            static_cast<T*>(bulk.data_ptr()), static_cast<T*>(rank.data_ptr()),
            static_cast<T*>(out.data_ptr()), (int)S, zthr, (int)Lchunk, Lq,
            row0, window);
      } else {
        require_cuda_storage("apa_blend_softmax", {{"bulk", &bulk}, {"rank", &rank}, {"out", &out}});
        apa_blend_softmax_kernel2<T, false><<<(int)rows, 256>>>(
            static_cast<T*>(bulk.data_ptr()), static_cast<T*>(rank.data_ptr()),
            static_cast<T*>(out.data_ptr()), (int)S, zthr, (int)Lchunk, Lq,
            row0, window);
      }
    });
    cuda_check_last("apa_blend_softmax");
  }
  return out;
}

// Dao et al. (2022), predicate masking. Milakov and Gimelshein (2018), online normalizer. ENG7 uses the prebias sentinel.
// NARROW-F1 R-F3. Prior art: CERT C INT32-C. Taken: a 64-bit column counter.
template <typename T, bool BOUNDED>
__global__ void apa_blend_softmax_sink_kernel(const T* bulk, const T* rank,
                                              const T* sinks, T* out,
                                              int H, int L, int S,
                                              float zthr,
                                              int Lq, int64_t row0, int window) {
  int r = blockIdx.x;
  int tid = threadIdx.x, nt = blockDim.x;
  int h = (r / L) % H;
  const T* brow = bulk + (int64_t)r * S;
  const T* rrow = rank + (int64_t)r * S;
  T* orow = out + (int64_t)r * S;

  const float MASK_LIM = -5e3f;
  int lo = 0, hi = S;
  if constexpr (BOUNDED) {
    int i_local = r % L;
    int64_t abs_i = row0 + i_local;
    int64_t valid_hi = (int64_t)S - Lq + abs_i + 1;
    hi = (int)(valid_hi < 0 ? 0 : (valid_hi > S ? S : valid_hi));
    lo = (window > 0) ? (int)((hi - window) < 0 ? 0 : (hi - window)) : 0;
  }
  __shared__ float red[256];
  float sum = 0.f, sumsq = 0.f, vcount = 0.f;
  if constexpr (BOUNDED) {
    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {
      float a = fabsf(ld<T>(brow, j));
      sum += a; sumsq += a * a; vcount += 1.f;
    }
  } else {
    for (int64_t j = tid; j < S; j += nt) {
      float bk = ld<T>(brow, j);
      if (bk <= MASK_LIM) continue;
      float a = fabsf(bk);
      sum += a;
      sumsq += a * a;
      vcount += 1.f;
    }
  }
  red[tid] = sum; __syncthreads();
  for (int o = nt / 2; o > 0; o >>= 1) {
    if (tid < o) red[tid] += red[tid + o];
    __syncthreads();
  }
  float total = red[0]; __syncthreads();
  red[tid] = sumsq; __syncthreads();
  for (int o = nt / 2; o > 0; o >>= 1) {
    if (tid < o) red[tid] += red[tid + o];
    __syncthreads();
  }
  float total_sq = red[0]; __syncthreads();
  red[tid] = vcount; __syncthreads();
  for (int o = nt / 2; o > 0; o >>= 1) {
    if (tid < o) red[tid] += red[tid + o];
    __syncthreads();
  }
  float cnt = fmaxf(red[0], 1.f); __syncthreads();
  float mean = total / cnt;
  float thr = mean + zthr * sqrtf(fmaxf(total_sq / cnt - mean * mean, 0.f));

  float sink = ld<T>(sinks, h);
  float m = -1e30f, l = 0.f;
  if constexpr (BOUNDED) {
    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {
      float bk = ld<T>(brow, j);
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      float m_new = fmaxf(m, sc);
      l = l * __expf(m - m_new) + __expf(sc - m_new);
      m = m_new;
    }
  } else {
    for (int64_t j = tid; j < S; j += nt) {
      float bk = ld<T>(brow, j);
      if (bk <= MASK_LIM) continue;
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      float m_new = fmaxf(m, sc);
      l = l * __expf(m - m_new) + __expf(sc - m_new);
      m = m_new;
    }
  }
  if (tid == 0) {
    float m_new = fmaxf(m, sink);
    l = l * __expf(m - m_new) + __expf(sink - m_new);
    m = m_new;
  }

  red[tid] = m; __syncthreads();
  for (int o = nt / 2; o > 0; o >>= 1) {
    if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]);
    __syncthreads();
  }
  float gmax = red[0]; __syncthreads();
  red[tid] = l * __expf(m - gmax); __syncthreads();
  for (int o = nt / 2; o > 0; o >>= 1) {
    if (tid < o) red[tid] += red[tid + o];
    __syncthreads();
  }
  float denom = red[0]; __syncthreads();
  float inv = denom > 0.f ? 1.f / denom : 0.f;

  if constexpr (BOUNDED) {
    for (int64_t j = tid; j < S; j += nt) {
      if (j < lo || j >= hi) { st<T>(orow, j, 0.0f); continue; }
      float bk = ld<T>(brow, j);
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      st<T>(orow, j, __expf(fmaxf(sc - gmax, -88.f)) * inv);
    }
  } else {
    for (int64_t j = tid; j < S; j += nt) {
      float bk = ld<T>(brow, j);
      if (bk <= MASK_LIM) { st<T>(orow, j, 0.f); continue; }
      float sc = (fabsf(bk) >= thr) ? ld<T>(rrow, j) : bk;
      st<T>(orow, j, __expf(fmaxf(sc - gmax, -88.f)) * inv);
    }
  }
}

NDArray apa_blend_softmax_sink(const NDArray& bulk, const NDArray& rank,
                               const NDArray& sinks, float zthr,
                               int Lq, int64_t row0, int window) {
  if (bulk.ndim() != 4 || rank.ndim() != 4)
    throw std::runtime_error("apa_blend_softmax_sink: bulk/rank must be rank-4");
  if (bulk.dtype != rank.dtype || bulk.dtype != sinks.dtype)
    throw std::runtime_error("apa_blend_softmax_sink: dtype mismatch");
  if (rank.shape != bulk.shape)
    throw std::runtime_error("apa_blend_softmax_sink: rank shape mismatch");
  int64_t B = bulk.shape[0], H = bulk.shape[1], L = bulk.shape[2], S = bulk.shape[3];
  if (sinks.ndim() != 1 || sinks.shape[0] != H)
    throw std::runtime_error("apa_blend_softmax_sink: sinks shape mismatch");
  // NARROW-I1 F1 (D3). Prior art: CERT C INT31-C; ENG6's check_int_value. Taken: both. Ours: the site.
  check_int_value("apa_blend_softmax_sink", "S = bulk.shape[3]", S);
  NDArray out(bulk.shape, bulk.dtype, bulk.device);
  int64_t rows = B * H * L;
  if (rows > std::numeric_limits<int>::max() && bulk.numel() == 0) return out;
  check_int_value("apa_blend_softmax_sink", "rows B * H * L (launch grid)", rows);
  row0 = std::clamp<int64_t>(row0, -kBlendRow0Bound, kBlendRow0Bound);  // NARROW-F2 R-G1
  if (rows > 0) {
    // Compile-time dispatch (A5 WCOOP pattern): legacy Lq<=0 runs the
    // BOUNDED=false instantiation, codegen-identical to the pre-3.1 kernel.
    DISPATCH_FLOAT(bulk.dtype, T, {
      if (Lq > 0) {
        require_cuda_storage("apa_blend_softmax_sink", {{"bulk", &bulk}, {"rank", &rank}, {"sinks", &sinks}, {"out", &out}});
        apa_blend_softmax_sink_kernel<T, true><<<(int)rows, 256>>>(
            static_cast<T*>(bulk.data_ptr()), static_cast<T*>(rank.data_ptr()),
            static_cast<T*>(sinks.data_ptr()), static_cast<T*>(out.data_ptr()),
            (int)H, (int)L, (int)S, zthr, Lq, row0, window);
      } else {
        require_cuda_storage("apa_blend_softmax_sink", {{"bulk", &bulk}, {"rank", &rank}, {"sinks", &sinks}, {"out", &out}});
        apa_blend_softmax_sink_kernel<T, false><<<(int)rows, 256>>>(
            static_cast<T*>(bulk.data_ptr()), static_cast<T*>(rank.data_ptr()),
            static_cast<T*>(sinks.data_ptr()), static_cast<T*>(out.data_ptr()),
            (int)H, (int)L, (int)S, zthr, Lq, row0, window);
      }
    });
    cuda_check_last("apa_blend_softmax_sink");
  }
  return out;
}

// ------------------------------------------------------------- int4 quant linear
// Dequantize a per-group 4-bit weight into a (K, N) fp16/fp32 matrix laid out
// TRANSPOSED relative to the (N, K) logical weight, so the result feeds straight
// into matmul(x, W_kn) to compute y = x @ dequant(W)^T. One thread per output
// element of the (K, N) transposed matrix.
//   packed : (N, K/2) uint8, even col = low nibble, odd col = high nibble
//   scales : (N, G) fp16,  zeros : (N, G) fp16,  G = K/group_size
template <typename T>
__global__ void int4_dequant_t_kernel(const uint8_t* packed, const __half* scales,
                                      const __half* zeros, T* out_kn,
                                      int64_t N, int64_t K, int group_size,
                                      int64_t G, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;            // idx walks the (K, N) transposed output
  int64_t k = idx / N;             // input-feature index  [0, K)
  int64_t col = idx - k * N;       // output-feature index [0, N)  (== row of W)
  int64_t byte_idx = col * (K / 2) + (k >> 1);
  uint8_t byte = packed[byte_idx];
  int q = (k & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
  int64_t g = k / group_size;
  float scale = __half2float(scales[col * G + g]);
  // zeros == nullptr selects the SYMMETRIC-8 convention (z = -8*s): the
  // exact q4_0 grid (w = s*(q-8)) without materializing a zeros tensor
  // that is pure redundancy (QAT import path).
  float zero = zeros ? __half2float(zeros[col * G + g]) : -8.f * scale;
  float w = (float)q * scale + zero;
  st<T>(out_kn, idx, w);
}

// ENG6-F1 F09. Prior art: this file's numel_of (zero-first, then __builtin_mul_overflow; GCC 5, 2015). Taken: all of it.
static int64_t extent_product(const Shape& s, size_t begin, size_t end) {
  return numel_of(Shape(s.begin() + begin, s.begin() + end));
}

static std::string int4_shape_text(const Shape& s) {
  std::string t = "[";
  for (size_t d = 0; d < s.size(); ++d) t += (d ? ", " : "") + std::to_string(s[d]);
  return t + "]";
}

// ENG6 Q1. Prior art: GPTQ (Frantar et al., 2022) / AWQ (Lin et al., 2023) group-quantized int4 layouts, whose scales
// are [N, K / group_size]; this engine's validate_intn_weight. Taken: the layout and the intn clause wording.
static int64_t validate_int4_weight(const NDArray& packed, const NDArray& scales, const NDArray& zeros, int group_size,
                                    const char* where) {
  const std::string w(where);
  if (packed.ndim() != 2)
    throw std::runtime_error(w + ": packed must be rank 2 [N, K / 2] (got shape " + int4_shape_text(packed.shape) + ")");
  if (packed.dtype != DType::Uint8)
    throw std::runtime_error(w + ": packed must be uint8 (got " + dtype_name(packed.dtype) + ")");
  if (scales.ndim() != 2)
    throw std::runtime_error(w + ": scales must be rank 2 [N, K / group_size] (got shape " +
                             int4_shape_text(scales.shape) + ")");
  if (scales.dtype != DType::Float16)
    throw std::runtime_error(w + ": scales must be float16 (got " + dtype_name(scales.dtype) + ")");
  if (group_size <= 0)
    throw std::runtime_error(w + ": group_size must be > 0 (got " + std::to_string(group_size) + ")");
  const int64_t K = checked_extent_mul(where, "K (2 * packed.shape[1])", packed.shape[1], 2);
  if (K % group_size != 0)
    throw std::runtime_error(w + ": in_features K = " + std::to_string(K) + " (2 * packed.shape[1]) must be divisible "
                             "by group_size " + std::to_string(group_size));
  const Shape want{packed.shape[0], K / group_size};
  if (scales.shape != want)
    throw std::runtime_error(w + ": scales must be [N, K / group_size] = " + int4_shape_text(want) + " (got " +
                             int4_shape_text(scales.shape) + ")");
  if (zeros.numel() > 0) {
    if (zeros.dtype != DType::Float16)
      throw std::runtime_error(w + ": zeros must be float16 when non-empty (got " + dtype_name(zeros.dtype) + ")");
    if (zeros.shape != want)
      throw std::runtime_error(w + ": zeros must be empty or [N, K / group_size] = " + int4_shape_text(want) +
                               " (got " + int4_shape_text(zeros.shape) + ")");
  }
  return K;
}

static void validate_int4_x(const NDArray& x, int64_t K, const char* where) {
  if (x.ndim() == 0) throw std::runtime_error(std::string(where) + ": x must have rank >= 1 (got a rank-0 tensor)");
  if (x.shape[x.ndim() - 1] != K)
    throw std::runtime_error(std::string(where) + ": x.shape[-1] = " + std::to_string(x.shape[x.ndim() - 1]) +
                             " must equal K = " + std::to_string(K) + " (2 * packed.shape[1])");
}

NDArray int4_dequant(const NDArray& packed, const NDArray& scales,
                     const NDArray& zeros, int group_size, DType out_dtype) {
  const int64_t K = validate_int4_weight(packed, scales, zeros, group_size, "int4_dequant");
  int64_t N = packed.shape[0];
  int64_t G = K / group_size;
  // Output is the TRANSPOSED dequantized weight: (K, N).
  NDArray out({K, N}, out_dtype, packed.device);
  int64_t n = K * N;
  if (n) {
    DISPATCH_FLOAT(out_dtype, T, {
      require_cuda_storage("int4_dequant", {{"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});
      int4_dequant_t_kernel<T><<<nblk(n), kT>>>(
          static_cast<uint8_t*>(packed.data_ptr()),
          static_cast<__half*>(scales.data_ptr()),
          zeros.numel() ? static_cast<__half*>(zeros.data_ptr()) : nullptr,
          static_cast<T*>(out.data_ptr()), N, K, group_size, G, n);
    });
    cuda_check_last("int4_dequant");
  }
  return out;
}

NDArray int4_linear(const NDArray& x, const NDArray& packed,
                    const NDArray& scales, const NDArray& zeros, int group_size) {
  // Dequant W into (K, N) and matmul: (..., K) @ (K, N) -> (..., N).
  validate_int4_x(x, validate_int4_weight(packed, scales, zeros, group_size, "int4_linear"), "int4_linear");
  NDArray w_kn = int4_dequant(packed, scales, zeros, group_size, x.dtype);
  return matmul(x, w_kn);
}

// ----------------------------------------------- fused int4 dequant-GEMM (#12)
// y[M,N] = x[M,K] @ dequant(W)[N,K]^T, with the int4 weight dequantized into
// shared-memory tiles INSIDE the GEMM — never materializing the full (K,N) fp16
// weight buffer that int4_linear's two-stage path allocates (~112 MB for a
// 14336x4096 down_proj; ~416 MB/layer of transient). This removes that peak-VRAM
// transient (the real prize) and the extra round-trip of writing+rereading the
// dequantized weight. A classic 16x16 shared-memory tiled GEMM; the B (weight)
// tile is unpacked + scaled on load. Correctness-identical to int4_linear; this
// is an OPT-IN path (the cuBLAS two-stage stays the default until benchmarked to
// win — a hand GEMM can lose to cuBLAS at large N).
//   packed (N,K/2) uint8, scales/zeros (N,G) fp16, G=K/group_size.
#define TC_I4_TILE 16
// NARROW-F1 R-F4. Prior art: CERT C INT32-C. Taken: a 64-bit tile counter.
template <typename T>
__global__ void int4_gemm_fused_kernel(
    const T* x, const uint8_t* packed, const __half* scales, const __half* zeros,
    T* y, int M, int N, int K, int group_size, int G) {
  __shared__ float xs[TC_I4_TILE][TC_I4_TILE];   // x tile  [row][k]
  __shared__ float ws[TC_I4_TILE][TC_I4_TILE];   // Wdq tile [k][col]
  int row = blockIdx.y * TC_I4_TILE + threadIdx.y;   // m in [0,M)
  int col = blockIdx.x * TC_I4_TILE + threadIdx.x;   // n in [0,N)
  float acc = 0.f;
  for (int64_t k0 = 0; k0 < K; k0 += TC_I4_TILE) {
    // load x[row, k0+tx]
    int kx = (int)k0 + threadIdx.x;
    xs[threadIdx.y][threadIdx.x] =
        (row < M && kx < K) ? ld<T>(x, (int64_t)row * K + kx) : 0.f;
    // load + dequant W[col, k0+ty]  (weight row = output col)
    int kw = (int)k0 + threadIdx.y;
    float wv = 0.f;
    if (col < N && kw < K) {
      int64_t byte_idx = (int64_t)col * (K / 2) + (kw >> 1);
      uint8_t byte = packed[byte_idx];
      int q = (kw & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
      int g = kw / group_size;
      float sc = __half2float(scales[(int64_t)col * G + g]);
      float ze = zeros ? __half2float(zeros[(int64_t)col * G + g])
                       : -8.f * sc;          // symmetric-8 (q4_0 grid)
      wv = (float)q * sc + ze;
    }
    ws[threadIdx.y][threadIdx.x] = wv;
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < TC_I4_TILE; ++t) acc += xs[threadIdx.y][t] * ws[t][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) st<T>(y, (int64_t)row * N + col, acc);
}

// ---------------------------------------------- int4 GEMV (M==1 decode path)
// y[N] = x[K] . dequant(W)[N,K]. The 16x16 tiled GEMM above wastes 15/16 of
// each tile at M=1 and refetches scales per element; decode is GEMV-shaped,
// so stream each weight row ONCE at packed-int4 width instead. One warp per
// output n: lanes read the row as uchar4 (8 weights, one quant group when
// group_size % 8 == 0 — guaranteed by the host guard), x staged in dynamic
// shared memory as fp32, fp32 accumulate (same as the GEMM), warp-shuffle
// reduce. Memory-bound at packed size: ~30x less traffic than the tile path.
// NOTE: an 8-way->4-way shared-mem bank-conflict pad for the x staging was
// tried and REVERTED (A3, KERNEL_OPT_IMPLEMENTATION_LEDGER 2026-07-07): the
// pad's extra index arithmetic cost more than the conflicts, which are
// latency-hidden behind the DRAM-bound packed-weight reads (-3.4% median on
// clean A/B). Don't re-add padding here without new evidence.
template <typename T>
__global__ void int4_gemv_kernel(
    const T* __restrict__ x, const uint8_t* __restrict__ packed,
    const __half* __restrict__ scales, const __half* __restrict__ zeros,
    T* __restrict__ y, int N, int K, int group_size, int G) {
  // x staged in NATIVE dtype: fp32 staging of a bf16/fp16 input added
  // no information and doubled shared memory (K=15360 was 60KB —
  // 1 block/SM; native bf16 is 30KB). Accumulation stays fp32.
  extern __shared__ unsigned char xs_raw[];
  T* xs = reinterpret_cast<T*>(xs_raw);
  for (int k = threadIdx.x; k < K; k += blockDim.x)
    xs[k] = x[k];
  __syncthreads();
  const int warps = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps + wid;
  if (n >= N) return;
  const int Kb = K >> 1;                              // packed bytes per row
  const uchar4* row4 = reinterpret_cast<const uchar4*>(packed + (int64_t)n * Kb);
  const __half* srow = scales + (int64_t)n * G;
  const __half* zrow = zeros ? zeros + (int64_t)n * G : nullptr;
  float acc = 0.f;
  const int nb4 = Kb >> 2;
  for (int b4 = lane; b4 < nb4; b4 += 32) {
    uchar4 v = row4[b4];
    int k0 = b4 << 3;                                 // first of 8 weights
    int g = k0 / group_size;
    float sc = __half2float(srow[g]);
    float ze = zrow ? __half2float(zrow[g]) : -8.f * sc;  // symmetric-8
    const T* xk = xs + k0;
    acc += ((float)(v.x & 0x0F) * sc + ze) * ld<T>(xk, 0)
         + ((float)((v.x >> 4) & 0x0F) * sc + ze) * ld<T>(xk, 1)
         + ((float)(v.y & 0x0F) * sc + ze) * ld<T>(xk, 2)
         + ((float)((v.y >> 4) & 0x0F) * sc + ze) * ld<T>(xk, 3)
         + ((float)(v.z & 0x0F) * sc + ze) * ld<T>(xk, 4)
         + ((float)((v.z >> 4) & 0x0F) * sc + ze) * ld<T>(xk, 5)
         + ((float)(v.w & 0x0F) * sc + ze) * ld<T>(xk, 6)
         + ((float)((v.w >> 4) & 0x0F) * sc + ze) * ld<T>(xk, 7);
  }
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) st<T>(y, n, acc);
}

NDArray int4_linear_fused(const NDArray& x, const NDArray& packed,
                          const NDArray& scales, const NDArray& zeros,
                          int group_size) {
  validate_int4_x(x, validate_int4_weight(packed, scales, zeros, group_size, "int4_linear_fused"),
                  "int4_linear_fused");
  int nd = x.ndim();
  int64_t K = x.shape[nd - 1];
  int64_t N = packed.shape[0];
  Shape os;
  for (int d = 0; d < nd - 1; ++d) os.push_back(x.shape[d]);
  os.push_back(N);
  int64_t M = extent_product(x.shape, 0, nd - 1);
  // NARROW-I1 F1 (D4-D6). Prior art: CERT C INT31-C; ENG6's check_int_value. Taken: both. Ours: the operand order.
  check_int_value("int4_linear_fused", "M (rows of x)", M);
  check_int_value("int4_linear_fused", "N = packed.shape[0]", N);
  if (K == 0) return zeros_checked(os, x.dtype, x.device, "int4_linear_fused zero fill");  // NARROW-F1 R-F6
  check_int_value("int4_linear_fused", "G = K / group_size", K / group_size);
  check_int_value("int4_linear_fused", "K = x.shape[-1]", K);
  int G = (int)(K / group_size);
  NDArray out(os, x.dtype, x.device);
  if (M == 0 || N == 0) return out;
  // GEMV fast path: decode-shaped calls. Guards: 8-weight vector loads must
  // stay inside one quant group and one row, and x must fit in shared memory.
  // Above the 48KB default the kernel opts in to large dynamic shmem
  // (sm_86 allows ~99KB) — without this, K=15360 rows (Gemma 4 ffn_down,
  // ~21% of all decode weight reads) fall to the tile path and decode
  // crawls (measured 4.6 tok/s at the ready gate).
  if (M == 1 && (group_size % 8) == 0 && (K % 8) == 0) {
    const int threads = 256, warps = threads / 32;
    check_int_value("int4_linear_fused", "launch grid (N + 7) / 8", (N + warps - 1) / warps);
    dim3 ggrid((int)((N + warps - 1) / warps));
    bool launched = false;
    DISPATCH_FLOAT(x.dtype, T, {
      // native-dtype staging: bf16/fp16 x needs K*2 bytes (fp32 K*4).
      size_t shmem = (size_t)K * sizeof(T);
      if (shmem <= 96 * 1024) {
        require_cuda_storage("int4_gemv", {{"x", &x}, {"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});  // ENG8H-F1 R-HF3
        if (shmem > 48 * 1024) {
          check_cuda_status(cudaFuncSetAttribute(int4_gemv_kernel<T>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 96 * 1024),
                            "int4_linear_fused", "cudaFuncSetAttribute");
        }
        require_cuda_storage("int4_gemv", {{"x", &x}, {"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});
        int4_gemv_kernel<T><<<ggrid, threads, shmem>>>(
            static_cast<T*>(x.data_ptr()),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<__half*>(scales.data_ptr()),
            zeros.numel() ? static_cast<__half*>(zeros.data_ptr()) : nullptr,
            static_cast<T*>(out.data_ptr()), (int)N, (int)K, group_size,
            (int)G);
        launched = true;
      }
    });
    if (launched) {
      cuda_check_last("int4_gemv");
      return out;
    }
  }
  dim3 block(TC_I4_TILE, TC_I4_TILE);
  check_int_value("int4_linear_fused", "launch grid (N + 15) / 16", (N + TC_I4_TILE - 1) / TC_I4_TILE);
  check_int_value("int4_linear_fused", "launch grid (M + 15) / 16", (M + TC_I4_TILE - 1) / TC_I4_TILE);
  dim3 grid((int)((N + TC_I4_TILE - 1) / TC_I4_TILE),
            (int)((M + TC_I4_TILE - 1) / TC_I4_TILE));
  DISPATCH_FLOAT(x.dtype, T, {
    require_cuda_storage("int4_linear_fused", {{"x", &x}, {"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});
    int4_gemm_fused_kernel<T><<<grid, block>>>(
        static_cast<T*>(x.data_ptr()), static_cast<uint8_t*>(packed.data_ptr()),
        static_cast<__half*>(scales.data_ptr()),
        zeros.numel() ? static_cast<__half*>(zeros.data_ptr()) : nullptr,
        static_cast<T*>(out.data_ptr()), (int)M, (int)N, (int)K, group_size, G);
  });
  cuda_check_last("int4_linear_fused");
  return out;
}

// -------------------------------------- fused group-32 W8A16 tile GEMM (Q2-K0b)
// y[M,N] = x[M,K] @ dequant(codes)[N,K]^T. Trinity stores one uint8 code per
// weight with signed q represented by code=q+128, plus one fp16 scale per
// [output, 32-K] group. Weight values are dequantized and ROUNDED to fp16 in
// shared memory before HMMA consumes them, matching the explicit full-dequant-
// to-fp16 reference. Accumulators remain fp32 until the final fp16 output store.
// No global (N,K) dequant buffer exists.
//
// K0b replaces K0's four-warp 64x16 / 16x64, K=32 skeleton with the same
// reuse discipline that closed EXP-APA-3/K1:
//   * one eight-warp CTA owns a 64x64 output tile;
//   * a 64-wide K slice is staged once and reused by every resident output
//     fragment (64-way reuse of both activation and weight values);
//   * activations load as aligned 16-byte vectors; codes load four-wide, with
//     one scale load warp-broadcast to the eight code vectors in each group;
//   * weights stay in their native [N,K] orientation in shared memory and feed
//     WMMA B as col-major, avoiding K0's scalar shared-memory transpose;
//   * +8 half bank skew mirrors K1's K/V staging layout;
//   * the operand stage and fp32 output spill alias in a union because their
//     lifetimes do not overlap (18,432 bytes total static shared memory).
//
// The two K0 launch-config names remain API/DET compatibility selectors and
// intentionally dispatch this one production tile. K is still only required
// to be divisible by 32: the final half-full K=64 stage is zero padded.
constexpr int kW8Group = 32;
constexpr int kW8TileM = 64;
constexpr int kW8TileN = 64;
constexpr int kW8TileK = 64;
constexpr int kW8LdK = kW8TileK + 8;
constexpr int kW8Warps = 8;
constexpr int kW8WarpN = 32;
constexpr int kW8CLd = kW8WarpN + 4;

struct __align__(16) W8A16Operands {
  __half x[kW8TileM][kW8LdK];
  // Native code orientation [output_n][k] == col-major GEMM B[K,N].
  __half w[kW8TileN][kW8LdK];
};

union __align__(16) W8A16Shared {
  W8A16Operands op;
  float c[kW8Warps][16][kW8CLd];
};

__global__ __launch_bounds__(256) void w8a16_gemm_kernel(
    const __half* __restrict__ x, const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales, __half* __restrict__ y,
    int M, int N, int K, int G) {
  __shared__ W8A16Shared sh;

  using namespace nvcuda;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;  // four 16-row warp bands
  const int warp_n = warp & 1;   // each warp owns one 32-column band
  const int block_m0 = (int)blockIdx.y * kW8TileM;
  const int block_n0 = (int)blockIdx.x * kW8TileN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc1;
  wmma::fill_fragment(acc0, 0.f);
  wmma::fill_fragment(acc1, 0.f);

  for (int k0 = 0; k0 < K; k0 += kW8TileK) {
    // Two aligned 16-byte activation vectors per thread cover 64x64 halves.
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vi = tid + it * 256;
      const int lm = vi >> 3;
      const int lk = (vi & 7) << 3;
      const int m = block_m0 + lm;
      uint4 value = make_uint4(0u, 0u, 0u, 0u);
      if (m < M && k0 + lk < K) {
        value = *reinterpret_cast<const uint4*>(x + (int64_t)m * K + k0 + lk);
      }
      *reinterpret_cast<uint4*>(&sh.op.x[lm][lk]) = value;
    }

    // Four code vectors per thread cover 64x64 bytes. A half-warp owns one
    // output row, so every uchar4 load is coalesced along the native K axis.
    // Lanes 0/8 in each half-warp load the two group scales and broadcast.
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int vi = tid + it * 256;
      const int ln = vi >> 4;
      const int kvec = vi & 15;
      const int lk = kvec << 2;
      const int n = block_n0 + ln;
      const bool valid = n < N && k0 + lk < K;
      float scale = 0.f;
      if ((lane & 7) == 0 && valid) {
        scale = __half2float(scales[(int64_t)n * G + ((k0 + lk) >> 5)]);
      }
      const int scale_lane = (lane & 16) + ((kvec >> 3) << 3);
      scale = __shfl_sync(0xffffffffu, scale, scale_lane);

      uchar4 cv = make_uchar4(128, 128, 128, 128);
      if (valid) {
        cv = *reinterpret_cast<const uchar4*>(codes + (int64_t)n * K + k0 + lk);
      }
      __half* dst = &sh.op.w[ln][lk];
      dst[0] = __float2half_rn(((int)cv.x - 128) * scale);
      dst[1] = __float2half_rn(((int)cv.y - 128) * scale);
      dst[2] = __float2half_rn(((int)cv.z - 128) * scale);
      dst[3] = __float2half_rn(((int)cv.w - 128) * scale);
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < kW8TileK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b1;
      wmma::load_matrix_sync(a, &sh.op.x[warp_m * 16][kk], kW8LdK);
      wmma::load_matrix_sync(b0, &sh.op.w[warp_n * kW8WarpN][kk], kW8LdK);
      wmma::load_matrix_sync(b1, &sh.op.w[warp_n * kW8WarpN + 16][kk], kW8LdK);
      wmma::mma_sync(acc0, a, b0, acc0);
      wmma::mma_sync(acc1, a, b1, acc1);
    }
    // All warps must finish consuming the operand half of the union before
    // any thread overwrites it with the next K stage (or final fp32 spill).
    __syncthreads();
  }

  wmma::store_matrix_sync(&sh.c[warp][0][0], acc0, kW8CLd,
                          wmma::mem_row_major);
  wmma::store_matrix_sync(&sh.c[warp][0][16], acc1, kW8CLd,
                          wmma::mem_row_major);
  __syncwarp();
  for (int i = lane; i < 16 * kW8WarpN; i += 32) {
    const int lm = i >> 5;
    const int ln = i & 31;
    const int m = block_m0 + warp_m * 16 + lm;
    const int n = block_n0 + warp_n * kW8WarpN + ln;
    if (m < M && n < N)
      y[(int64_t)m * N + n] = __float2half_rn(sh.c[warp][lm][ln]);
  }
}

NDArray w8a16_matmul(const NDArray& x, const NDArray& codes,
                     const NDArray& scales, int launch_config) {
  const char* where = "w8a16_matmul";
  if (x.dtype != DType::Float16)
    throw std::runtime_error(std::string(where) + ": activations must be float16");
  if (codes.dtype != DType::Uint8)
    throw std::runtime_error(std::string(where) + ": codes must be uint8");
  if (scales.dtype != DType::Float16)
    throw std::runtime_error(std::string(where) + ": scales must be float16");
  if (!x.device.is_cuda() || !codes.device.is_cuda() || !scales.device.is_cuda() ||
      x.device.index != codes.device.index || x.device.index != scales.device.index)
    throw std::runtime_error(std::string(where) + ": all inputs must share one CUDA device");
  if (x.ndim() < 2)
    throw std::runtime_error(std::string(where) + ": activations must have rank >= 2");
  if (codes.ndim() != 2 || scales.ndim() != 2)
    throw std::runtime_error(std::string(where) + ": codes and scales must be rank-2");
  const int64_t K = x.shape.back();
  if (K <= 0 || (K % kW8Group) != 0)
    throw std::runtime_error(std::string(where) +
                             ": activation K must be positive and divisible by 32");
  const int64_t N = codes.shape[0];
  if (codes.shape[1] != K)
    throw std::runtime_error(std::string(where) + ": codes K mismatch");
  if (scales.shape[0] != N || scales.shape[1] != K / kW8Group)
    throw std::runtime_error(std::string(where) +
                             ": scales shape must be (out_features, K/32)");
  if (launch_config != 0 && launch_config != 1)
    throw std::runtime_error(std::string(where) + ": launch_config must be 0 or 1");
  const int64_t M = x.numel() / K;
  if (M > std::numeric_limits<int>::max() || N > std::numeric_limits<int>::max() ||
      K > std::numeric_limits<int>::max())
    throw std::runtime_error(std::string(where) + ": dimensions exceed CUDA int limits");

  Shape out_shape = x.shape;
  out_shape.back() = N;
  NDArray out(out_shape, DType::Float16, x.device);
  if (M == 0 || N == 0) return out;

  constexpr int threads = kW8Warps * 32;
  dim3 grid((unsigned)((N + kW8TileN - 1) / kW8TileN),
            (unsigned)((M + kW8TileM - 1) / kW8TileM));
  require_cuda_storage("w8a16_matmul", {{"x", &x}, {"codes", &codes}, {"scales", &scales}, {"out", &out}});
  w8a16_gemm_kernel<<<grid, threads>>>(
      static_cast<__half*>(x.data_ptr()),
      static_cast<uint8_t*>(codes.data_ptr()),
      static_cast<__half*>(scales.data_ptr()),
      static_cast<__half*>(out.data_ptr()), (int)M, (int)N, (int)K,
      (int)(K / kW8Group));
  cuda_check_last(where);
  return out;
}

// ------------------------------------------------ packed INT2/INT3 quant linear
// General low-bit weight path. Rows are bit-packed little-endian:
// q[k]'s bit b is stored at bit offset k*bits+b within packed[row].
// K is explicit because 3-bit rows carry byte padding.
static inline void check_intn_bits(int bits, const char* where) {
  if (bits != 2 && bits != 3) {
    throw std::runtime_error(std::string(where) +
                             ": bits must be 2 or 3 for this native path");
  }
}

static inline int64_t intn_packed_bytes(const char* where, int64_t K, int bits) {
  const int64_t kb = checked_extent_mul(where, "packed bits K * bits", K, bits);
  int64_t r = 0;
  if (__builtin_add_overflow(kb, (int64_t)7, &r))
    throw std::runtime_error(std::string(where) + ": packed bits K * bits + 7 = " + std::to_string(kb) +
                             " + 7 overflows int64; refused");
  return r / 8;
}

static inline void validate_intn_weight(const NDArray& packed,
                                        const NDArray& scales,
                                        const NDArray& zeros, int bits,
                                        int64_t K, int group_size,
                                        const char* where) {
  check_intn_bits(bits, where);
  if (group_size <= 0)
    throw std::runtime_error(std::string(where) + ": group_size must be > 0");
  if (K <= 0)
    throw std::runtime_error(std::string(where) + ": in_features must be > 0");
  if ((K % group_size) != 0)
    throw std::runtime_error(std::string(where) +
                             ": in_features must be divisible by group_size");
  if (packed.dtype != DType::Uint8)
    throw std::runtime_error(std::string(where) + ": packed must be uint8");
  if (scales.dtype != DType::Float16 ||
      (zeros.numel() > 0 && zeros.dtype != DType::Float16))
    throw std::runtime_error(std::string(where) +
                             ": scales/zeros must be float16");
  if (packed.ndim() != 2 || scales.ndim() != 2)
    throw std::runtime_error(std::string(where) +
                             ": packed and scales must be rank-2");
  int64_t N = packed.shape[0];
  int64_t G = K / group_size;
  int64_t bytes = intn_packed_bytes(where, K, bits);
  if (packed.shape[1] != bytes)
    throw std::runtime_error(std::string(where) + ": packed byte width mismatch");
  if (scales.shape[0] != N || scales.shape[1] != G)
    throw std::runtime_error(std::string(where) + ": scales shape mismatch");
  if (zeros.numel() > 0 &&
      (zeros.ndim() != 2 || zeros.shape[0] != N || zeros.shape[1] != G))
    throw std::runtime_error(std::string(where) + ": zeros shape mismatch");
}

__device__ __forceinline__ int intn_read_q(const uint8_t* row, int64_t k,
                                           int bits) {
  int64_t bit0 = k * (int64_t)bits;
  int q = 0;
  #pragma unroll
  for (int b = 0; b < 3; ++b) {
    if (b < bits) {
      int64_t bit = bit0 + b;
      q |= (int)((row[bit >> 3] >> (bit & 7)) & 1u) << b;
    }
  }
  return q;
}

template <typename T>
__global__ void intn_dequant_t_kernel(const uint8_t* packed,
                                      const __half* scales,
                                      const __half* zeros, T* out_kn,
                                      int64_t N, int64_t K,
                                      int64_t bytes_per_row, int bits,
                                      int group_size, int64_t G, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t k = idx / N;
  int64_t col = idx - k * N;
  const uint8_t* row = packed + col * bytes_per_row;
  int q = intn_read_q(row, k, bits);
  int64_t g = k / group_size;
  float scale = __half2float(scales[col * G + g]);
  float zero = zeros ? __half2float(zeros[col * G + g])
                     : -(float)(1 << (bits - 1)) * scale;
  st<T>(out_kn, idx, (float)q * scale + zero);
}

NDArray intn_dequant(const NDArray& packed, const NDArray& scales,
                     const NDArray& zeros, int bits, int64_t in_features,
                     int group_size, DType out_dtype) {
  int64_t K = in_features;
  validate_intn_weight(packed, scales, zeros, bits, K, group_size,
                       "intn_dequant");
  int64_t N = packed.shape[0];
  int64_t G = K / group_size;
  int64_t bytes = intn_packed_bytes("intn_dequant", K, bits);
  NDArray out({K, N}, out_dtype, packed.device);
  int64_t n = K * N;
  if (n) {
    DISPATCH_FLOAT(out_dtype, T, {
      require_cuda_storage("intn_dequant", {{"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});
      intn_dequant_t_kernel<T><<<nblk(n), kT>>>(
          static_cast<uint8_t*>(packed.data_ptr()),
          static_cast<__half*>(scales.data_ptr()),
          zeros.numel() ? static_cast<__half*>(zeros.data_ptr()) : nullptr,
          static_cast<T*>(out.data_ptr()), N, K, bytes, bits, group_size, G, n);
    });
    cuda_check_last("intn_dequant");
  }
  return out;
}

NDArray intn_linear(const NDArray& x, const NDArray& packed,
                    const NDArray& scales, const NDArray& zeros, int bits,
                    int64_t in_features, int group_size) {
  if (x.ndim() < 1)
    throw std::runtime_error("intn_linear: x must have at least one dimension");
  if (x.shape[x.ndim() - 1] != in_features)
    throw std::runtime_error("intn_linear: x last dimension mismatches K");
  NDArray w_kn = intn_dequant(packed, scales, zeros, bits, in_features,
                              group_size, x.dtype);
  return matmul(x, w_kn);
}

// NARROW-F1 R-F4. Prior art: CERT C INT32-C. Taken: a 64-bit tile counter.
template <typename T>
__global__ void intn_gemm_fused_kernel(
    const T* x, const uint8_t* packed, const __half* scales, const __half* zeros,
    T* y, int M, int N, int K, int bytes_per_row, int bits, int group_size,
    int G) {
  __shared__ float xs[TC_I4_TILE][TC_I4_TILE];
  __shared__ float ws[TC_I4_TILE][TC_I4_TILE];
  int row = blockIdx.y * TC_I4_TILE + threadIdx.y;
  int col = blockIdx.x * TC_I4_TILE + threadIdx.x;
  float acc = 0.f;
  for (int64_t k0 = 0; k0 < K; k0 += TC_I4_TILE) {
    int kx = (int)k0 + threadIdx.x;
    xs[threadIdx.y][threadIdx.x] =
        (row < M && kx < K) ? ld<T>(x, (int64_t)row * K + kx) : 0.f;
    int kw = (int)k0 + threadIdx.y;
    float wv = 0.f;
    if (col < N && kw < K) {
      const uint8_t* prow = packed + (int64_t)col * bytes_per_row;
      int q = intn_read_q(prow, kw, bits);
      int g = kw / group_size;
      float sc = __half2float(scales[(int64_t)col * G + g]);
      float ze = zeros ? __half2float(zeros[(int64_t)col * G + g])
                       : -(float)(1 << (bits - 1)) * sc;
      wv = (float)q * sc + ze;
    }
    ws[threadIdx.y][threadIdx.x] = wv;
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < TC_I4_TILE; ++t) {
      acc += xs[threadIdx.y][t] * ws[t][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < M && col < N) st<T>(y, (int64_t)row * N + col, acc);
}

template <typename T>
__global__ void intn_gemv_kernel(
    const T* __restrict__ x, const uint8_t* __restrict__ packed,
    const __half* __restrict__ scales, const __half* __restrict__ zeros,
    T* __restrict__ y, int N, int K, int bytes_per_row, int bits,
    int group_size, int G) {
  extern __shared__ unsigned char xs_raw[];
  T* xs = reinterpret_cast<T*>(xs_raw);
  for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = x[k];
  __syncthreads();
  const int warps = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps + wid;
  if (n >= N) return;
  const uint8_t* row = packed + (int64_t)n * bytes_per_row;
  const __half* srow = scales + (int64_t)n * G;
  const __half* zrow = zeros ? zeros + (int64_t)n * G : nullptr;
  float acc = 0.f;
  for (int k = lane; k < K; k += 32) {
    int q = intn_read_q(row, k, bits);
    int g = k / group_size;
    float sc = __half2float(srow[g]);
    float ze = zrow ? __half2float(zrow[g])
                    : -(float)(1 << (bits - 1)) * sc;
    acc += ((float)q * sc + ze) * ld<T>(xs, k);
  }
  for (int off = 16; off; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) st<T>(y, n, acc);
}

NDArray intn_linear_fused(const NDArray& x, const NDArray& packed,
                          const NDArray& scales, const NDArray& zeros,
                          int bits, int64_t in_features, int group_size) {
  if (x.ndim() < 1)
    throw std::runtime_error(
        "intn_linear_fused: x must have at least one dimension");
  int64_t K = in_features;
  if (x.shape[x.ndim() - 1] != K)
    throw std::runtime_error("intn_linear_fused: x last dimension mismatches K");
  validate_intn_weight(packed, scales, zeros, bits, K, group_size,
                       "intn_linear_fused");
  int64_t M = x.numel() / K;
  int64_t N = packed.shape[0];
  int64_t G = K / group_size;
  int64_t bytes = intn_packed_bytes("intn_linear_fused", K, bits);
  // NARROW-I1 F1 (D7, D8). Prior art: CERT C INT31-C; ENG6's check_int_value. Taken: both. Ours: the operand order.
  check_int_value("intn_linear_fused", "M (rows of x)", M);
  check_int_value("intn_linear_fused", "N = packed.shape[0]", N);
  check_int_value("intn_linear_fused", "G = in_features / group_size", G);
  check_int_value("intn_linear_fused", "bytes = ceil(in_features * bits / 8)", bytes);
  check_int_value("intn_linear_fused", "K = in_features", K);
  Shape os;
  for (int d = 0; d < x.ndim() - 1; ++d) os.push_back(x.shape[d]);
  os.push_back(N);
  NDArray out(os, x.dtype, x.device);
  if (M == 0 || N == 0) return out;
  if (M == 1) {
    const int threads = 256, warps = threads / 32;
    check_int_value("intn_linear_fused", "launch grid (N + 7) / 8", (N + warps - 1) / warps);
    dim3 ggrid((int)((N + warps - 1) / warps));
    bool launched = false;
    DISPATCH_FLOAT(x.dtype, T, {
      size_t shmem = (size_t)K * sizeof(T);
      if (shmem <= 96 * 1024) {
        require_cuda_storage("intn_gemv", {{"x", &x}, {"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});  // ENG8H-F1 R-HF3
        if (shmem > 48 * 1024) {
          check_cuda_status(cudaFuncSetAttribute(intn_gemv_kernel<T>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 96 * 1024),
                            "intn_linear_fused", "cudaFuncSetAttribute");
        }
        require_cuda_storage("intn_gemv", {{"x", &x}, {"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});
        intn_gemv_kernel<T><<<ggrid, threads, shmem>>>(
            static_cast<T*>(x.data_ptr()),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<__half*>(scales.data_ptr()),
            zeros.numel() ? static_cast<__half*>(zeros.data_ptr()) : nullptr,
            static_cast<T*>(out.data_ptr()), (int)N, (int)K, (int)bytes, bits,
            group_size, (int)G);
        launched = true;
      }
    });
    if (launched) {
      cuda_check_last("intn_gemv");
      return out;
    }
  }
  dim3 block(TC_I4_TILE, TC_I4_TILE);
  check_int_value("intn_linear_fused", "launch grid (N + 15) / 16", (N + TC_I4_TILE - 1) / TC_I4_TILE);
  check_int_value("intn_linear_fused", "launch grid (M + 15) / 16", (M + TC_I4_TILE - 1) / TC_I4_TILE);
  dim3 grid((int)((N + TC_I4_TILE - 1) / TC_I4_TILE),
            (int)((M + TC_I4_TILE - 1) / TC_I4_TILE));
  DISPATCH_FLOAT(x.dtype, T, {
    require_cuda_storage("intn_linear_fused", {{"x", &x}, {"packed", &packed}, {"scales", &scales}, {"zeros", zeros.numel() ? &zeros : nullptr}, {"out", &out}});
    intn_gemm_fused_kernel<T><<<grid, block>>>(
        static_cast<T*>(x.data_ptr()), static_cast<uint8_t*>(packed.data_ptr()),
        static_cast<__half*>(scales.data_ptr()),
        zeros.numel() ? static_cast<__half*>(zeros.data_ptr()) : nullptr,
        static_cast<T*>(out.data_ptr()), (int)M, (int)N, (int)K, (int)bytes,
        bits, group_size, (int)G);
  });
  cuda_check_last("intn_linear_fused");
  return out;
}

// ------------------------------------------------ GPT-OSS MXFP4 expert linear
// GPT-OSS stores each expert projection as:
//   blocks [N, G, 16] uint8  -> 16 bytes = 32 FP4 values per K-group
//   scales [N, G] uint8      -> E8M0 exponent, scale = 2^(scale - 127)
// Dequant layout is conceptually W_kn [K, N], but this op never materializes it.
// Branchless E2M1 decode. nibble = sign(1) | exp(2) | mant(1). ncu measured
// 60.94% branch efficiency (~16k divergent branches/launch) on the 16-way
// switch this replaces (Project-Tensor kernel-opt A2, addendum 1). Per-lane
// nibbles differ across a warp, so a switch/table-index compiles to a
// divergent branch chain; this builds the IEEE-754 fp32 bit pattern directly
// with integer arithmetic + predicated (branchless) selects instead:
//   - e2 = (q>>1)&3 is the E2M1 exponent field, m = q&1 the mantissa bit.
//   - For e2!=0 (normal): value = (1+0.5*m) * 2^(e2-1)
//     -> fp32 biased exponent = 126+e2, mantissa top bit = m.
//   - For e2==0, m==1 (subnormal 0.5): equals normal encoding with e2=0
//     -> fp32 exponent 126+e2 == 126, but mantissa bit must be forced 0
//     (0.5 = 1.0 x 2^-1, not 1.5 x 2^-1), so mantissa is gated on e2!=0.
//   - For q&0x7==0 (true zero): exponent field must be 0, gated by nz.
// `nz`/`enz` are 0/1 ints from boolean predicates (SASS `setp` + select, not
// a branch) — no per-lane divergent control flow. Verified bit-identical to
// the old switch for all 16 nibble values (see test_mxfp4_branchless_decode
// unit test / TC_MXFP4_REFERENCE_DECODE below).
__device__ __forceinline__ float mxfp4_value(int q) {
  q &= 0x0F;
  int sign_bit = (q >> 3) & 1;
  int e2 = (q >> 1) & 0x3;
  int m = q & 1;
  int nz = (q & 0x7) != 0;             // whole magnitude nibble nonzero
  int enz = e2 != 0;                   // exponent field nonzero
  unsigned exp_field = (unsigned)((126 + e2) * nz);
  unsigned mant_field = (unsigned)((m << 22) * enz);
  unsigned bits = ((unsigned)sign_bit << 31) | (exp_field << 23) | mant_field;
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

#ifdef TC_MXFP4_REFERENCE_DECODE
// Reference implementation kept for the exhaustive parity unit test only
// (the original 16-way switch, pre-A2). Not compiled into the shipped
// kernels; enabled only when building the standalone parity-test TU.
__device__ __forceinline__ float mxfp4_value_reference(int q) {
  switch (q & 0x0F) {
    case 0x0: return 0.0f;
    case 0x1: return 0.5f;
    case 0x2: return 1.0f;
    case 0x3: return 1.5f;
    case 0x4: return 2.0f;
    case 0x5: return 3.0f;
    case 0x6: return 4.0f;
    case 0x7: return 6.0f;
    case 0x8: return -0.0f;
    case 0x9: return -0.5f;
    case 0xA: return -1.0f;
    case 0xB: return -1.5f;
    case 0xC: return -2.0f;
    case 0xD: return -3.0f;
    case 0xE: return -4.0f;
    default: return -6.0f;
  }
}
#endif  // TC_MXFP4_REFERENCE_DECODE

__device__ __forceinline__ float mxfp4_read_weight(
    const uint8_t* __restrict__ blocks, const uint8_t* __restrict__ scales,
    int n, int k, int G) {
  int g = k >> 5;                       // 32 dequantized weights per group
  int j = k & 31;
  uint8_t byte = blocks[((int64_t)n * G + g) * 16 + (j >> 1)];
  int q = (j & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
  int exp = (int)scales[(int64_t)n * G + g] - 127;
  return ldexpf(mxfp4_value(q), exp);
}

// Unscaled nibble decode for mxfp4_gemv_kernel: n and g are warp-uniform
// there (32 lanes stride k by 32, so g=k>>5 is identical across the warp for
// each loop iteration) — the plain mxfp4_read_weight above would issue the
// same scales[n*G+g] global read redundantly from all 32 lanes every
// iteration. Splitting the block-byte fetch (per-lane, genuinely divergent
// addresses) from the scale fetch (warp-uniform) lets the gemv loop hoist
// one scale read per group instead of one per element (A2, addendum 1).
__device__ __forceinline__ float mxfp4_value_at(
    const uint8_t* __restrict__ blocks, int n, int k, int G) {
  int g = k >> 5;
  int j = k & 31;
  uint8_t byte = blocks[((int64_t)n * G + g) * 16 + (j >> 1)];
  int q = (j & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
  return mxfp4_value(q);
}

template <typename T>
__global__ void mxfp4_gemm_kernel(
    const T* __restrict__ x, const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales, T* __restrict__ y,
    int M, int N, int K, int G) {
  __shared__ float xs[TC_I4_TILE][TC_I4_TILE];
  __shared__ float ws[TC_I4_TILE][TC_I4_TILE];
  int row = blockIdx.y * TC_I4_TILE + threadIdx.y;
  int col = blockIdx.x * TC_I4_TILE + threadIdx.x;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += TC_I4_TILE) {
    int kx = k0 + threadIdx.x;
    xs[threadIdx.y][threadIdx.x] =
        (row < M && kx < K) ? ld<T>(x, (int64_t)row * K + kx) : 0.f;
    int kw = k0 + threadIdx.y;
    ws[threadIdx.y][threadIdx.x] =
        (col < N && kw < K) ? mxfp4_read_weight(blocks, scales, col, kw, G)
                            : 0.f;
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < TC_I4_TILE; ++t) {
      acc += xs[threadIdx.y][t] * ws[t][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < M && col < N) st<T>(y, (int64_t)row * N + col, acc);
}

template <typename T>
__global__ void mxfp4_gemv_kernel(
    const T* __restrict__ x, const uint8_t* __restrict__ blocks,
    const uint8_t* __restrict__ scales, T* __restrict__ y,
    int N, int K, int G) {
  extern __shared__ unsigned char xs_raw[];
  T* xs = reinterpret_cast<T*>(xs_raw);
  for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = x[k];
  __syncthreads();
  const int warps = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps + wid;
  if (n >= N) return;
  float acc = 0.f;
  for (int k = lane; k < K; k += 32) {
    // g = k>>5 is identical across all 32 lanes this iteration (k spans
    // exactly one group of 32 per iteration) -> one scale read per group,
    // not one per lane/element.
    int g = k >> 5;
    int exp = (int)scales[(int64_t)n * G + g] - 127;
    acc += ldexpf(mxfp4_value_at(blocks, n, k, G), exp) * ld<T>(xs, k);
  }
  for (int off = 16; off; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) st<T>(y, n, acc);
}

static inline void validate_mxfp4_weight(const NDArray& blocks,
                                         const NDArray& scales,
                                         const char* where) {
  if (blocks.dtype != DType::Uint8 || scales.dtype != DType::Uint8)
    throw std::runtime_error(std::string(where) +
                             ": blocks and scales must be uint8");
  if (blocks.ndim() != 3 || scales.ndim() != 2)
    throw std::runtime_error(std::string(where) +
                             ": blocks must be rank-3 and scales rank-2");
  if (blocks.shape[2] != 16)
    throw std::runtime_error(std::string(where) +
                             ": blocks last dimension must be 16 bytes");
  if (blocks.shape[0] != scales.shape[0] ||
      blocks.shape[1] != scales.shape[1])
    throw std::runtime_error(std::string(where) + ": scales shape mismatch");
}

static inline void validate_mxfp4_expert_weight(const NDArray& blocks,
                                                const NDArray& scales,
                                                int64_t expert_idx,
                                                const char* where) {
  if (blocks.dtype != DType::Uint8 || scales.dtype != DType::Uint8)
    throw std::runtime_error(std::string(where) +
                             ": blocks and scales must be uint8");
  if (blocks.ndim() != 4 || scales.ndim() != 3)
    throw std::runtime_error(std::string(where) +
                             ": blocks must be rank-4 and scales rank-3");
  if (blocks.shape[3] != 16)
    throw std::runtime_error(std::string(where) +
                             ": blocks last dimension must be 16 bytes");
  if (blocks.shape[0] != scales.shape[0] ||
      blocks.shape[1] != scales.shape[1] ||
      blocks.shape[2] != scales.shape[2])
    throw std::runtime_error(std::string(where) + ": scales shape mismatch");
  if (expert_idx < 0 || expert_idx >= blocks.shape[0])
    throw std::runtime_error(std::string(where) + ": expert_idx out of range");
}

static NDArray mxfp4_linear_launch(const NDArray& x,
                                   const uint8_t* blocks_ptr,
                                   const uint8_t* scales_ptr,
                                   int64_t N, int64_t G,
                                   const char* where, const NDArray& blocks, const NDArray& scales) {
  if (x.ndim() < 1)
    throw std::runtime_error(std::string(where) +
                             ": x must have at least one dimension");
  const int64_t K = checked_extent_mul(where, "K (32 * blocks' group count G)", G, 32);
  int64_t M = extent_product(x.shape, 0, x.ndim() - 1);
  // NARROW-I1 F1 (D9, D10). Prior art: CERT C INT31-C; ENG6's check_int_value. Taken: both. Ours: the operand order.
  check_int_value(where, "M (rows of x)", M);
  check_int_value(where, "N (blocks' output rows)", N);
  check_int_value(where, "G (blocks' group count)", G);
  check_int_value(where, "K = 32 * G", K);
  if (x.shape[x.ndim() - 1] != K)
    throw std::runtime_error(std::string(where) +
                             ": x last dimension mismatches K");
  if (K == 0 && M > 0 && N > 0)
    throw std::runtime_error(std::string(where) + ": blocks has 0 groups (blocks.shape[-2] = 0, so K = 0) for a "
                             "non-empty output; refused");
  Shape os;
  for (int d = 0; d < x.ndim() - 1; ++d) os.push_back(x.shape[d]);
  os.push_back(N);
  NDArray out(os, x.dtype, x.device);
  if (M == 0 || N == 0) return out;

  if (M == 1) {
    const int threads = 256, warps = threads / 32;
    check_int_value(where, "launch grid (N + 7) / 8", (N + warps - 1) / warps);
    dim3 ggrid((int)((N + warps - 1) / warps));
    bool launched = false;
    DISPATCH_FLOAT(x.dtype, T, {
      size_t shmem = (size_t)K * sizeof(T);
      if (shmem <= 96 * 1024) {
        require_cuda_storage(where, {{"x", &x}, {"blocks", &blocks}, {"scales", &scales}, {"out", &out}});  // ENG8H-F1 R-HF3
        if (shmem > 48 * 1024) {
          check_cuda_status(cudaFuncSetAttribute(mxfp4_gemv_kernel<T>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 96 * 1024),
                            where, "cudaFuncSetAttribute");
        }
        require_cuda_storage(where, {{"x", &x}, {"blocks", &blocks}, {"scales", &scales}, {"out", &out}});
        mxfp4_gemv_kernel<T><<<ggrid, threads, shmem>>>(
            static_cast<T*>(x.data_ptr()),
            blocks_ptr,
            scales_ptr,
            static_cast<T*>(out.data_ptr()), (int)N, (int)K, (int)G);
        launched = true;
      }
    });
    if (launched) {
      cuda_check_last(where);
      return out;
    }
  }

  dim3 block(TC_I4_TILE, TC_I4_TILE);
  check_int_value(where, "launch grid (N + 15) / 16", (N + TC_I4_TILE - 1) / TC_I4_TILE);
  check_int_value(where, "launch grid (M + 15) / 16", (M + TC_I4_TILE - 1) / TC_I4_TILE);
  dim3 grid((int)((N + TC_I4_TILE - 1) / TC_I4_TILE),
            (int)((M + TC_I4_TILE - 1) / TC_I4_TILE));
  DISPATCH_FLOAT(x.dtype, T, {
    require_cuda_storage(where, {{"x", &x}, {"blocks", &blocks}, {"scales", &scales}, {"out", &out}});
    mxfp4_gemm_kernel<T><<<grid, block>>>(
        static_cast<T*>(x.data_ptr()),
        blocks_ptr,
        scales_ptr,
        static_cast<T*>(out.data_ptr()), (int)M, (int)N, (int)K, (int)G);
  });
  cuda_check_last(where);
  return out;
}

NDArray mxfp4_linear(const NDArray& x, const NDArray& blocks,
                     const NDArray& scales) {
  validate_mxfp4_weight(blocks, scales, "mxfp4_linear");
  return mxfp4_linear_launch(
      x,
      static_cast<uint8_t*>(blocks.data_ptr()),
      static_cast<uint8_t*>(scales.data_ptr()),
      blocks.shape[0],
      blocks.shape[1],
      "mxfp4_linear", blocks, scales);
}

NDArray mxfp4_linear_expert(const NDArray& x, const NDArray& blocks,
                            const NDArray& scales, int64_t expert_idx) {
  validate_mxfp4_expert_weight(blocks, scales, expert_idx,
                               "mxfp4_linear_expert");
  int64_t N = blocks.shape[1];
  int64_t G = blocks.shape[2];
  const char* e = "mxfp4_linear_expert";
  const int64_t expert_rows = checked_extent_mul(e, "expert offset expert_idx * N", expert_idx, N);
  const int64_t scale_offset = checked_extent_mul(e, "expert offset expert_idx * N * G", expert_rows, G);
  const int64_t block_offset = checked_extent_mul(e, "expert offset expert_idx * N * G * 16", scale_offset, 16);
  return mxfp4_linear_launch(
      x,
      static_cast<uint8_t*>(blocks.data_ptr()) + block_offset,
      static_cast<uint8_t*>(scales.data_ptr()) + scale_offset,
      N,
      G,
      "mxfp4_linear_expert", blocks, scales);
}

// =====================================================================
// KV-cache INT4 storage (D-grouped, symmetric-8) — the tail-law primitive.
//
// int4_dequant above is WEIGHT-shaped: it packs along K (in-features) and
// emits a transposed (K,N) matrix for a GEMM. The KV cache is a different
// animal: (B, KV, S, D), packed along the contiguous innermost dim D, and
// reads come out as a (B, KV, n, D) SLICE [lo:lo+n) — never the whole cap.
// So it needs its own pair of kernels. Convention matches rt_int4 / the
// QAT q4_0 grid already used for weights: group-32, symmetric-8
//   scale = max|x_group| / 8   (8 == half the 4-bit code span)
//   q     = round(x/scale) + 8   clamped to [0,15]
//   x_hat = (q - 8) * scale
// Packed layout: (B, KV, S, D/2) uint8 — element 2t -> low nibble of byte t,
// element 2t+1 -> high nibble. Scales: (B, KV, S, D/32) in COMPUTE dtype
// (bf16 here; a fp16-hardcode would dtype-mismatch the attention matmul,
// the same trap _kv_quant documents). The segfault that killed the naive
// uint8 strided-copy was st<uint8> instantiated through DISPATCH_FLOAT —
// these kernels touch uint8 only as a raw uint8_t* (pack writes bytes by
// hand; unpack READS bytes and st<T>'s a FLOAT out), so that template
// arm is never instantiated.
//
// GROUP must divide D. NIB packing assumes D even (always true: D=512/256).

// pack: float (B,KV,S,D) + precomputed scales (B,KV,S,G) -> uint8 (B,KV,S,D/2)
// one thread per OUTPUT BYTE (== two source elements, same group since
// GROUP is even and >= 2).
template <typename T>
__global__ void kv_int4_pack_kernel(const T* __restrict__ x,
                                    const T* __restrict__ scales,
                                    uint8_t* __restrict__ packed,
                                    int64_t D, int group, int64_t G,
                                    int64_t nbytes) {
  int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // output byte
  if (b >= nbytes) return;
  int64_t row = b / (D / 2);            // flattened (B*KV*S) row index
  int64_t bin = b - row * (D / 2);      // byte within the row [0, D/2)
  int64_t d0 = bin * 2;                 // first source element in this byte
  int64_t g = d0 / group;               // group index (both elems share it)
  float s = ld<T>(scales, row * G + g);
  float invs = s > 0.f ? s : 1.f;       // guard div-by-zero (all-zero group)
  int64_t base = row * D + d0;
  float x0 = ld<T>(x, base);
  float x1 = ld<T>(x, base + 1);
  // DIVIDE (not reciprocal-multiply) so the quant grid is bit-identical to
  // the rt_int4 reference that measured +5.55% ppl — recip-mul flips ~2 in
  // 35k codes at half-step boundaries, harmless but avoidable for free.
  int q0 = (int)lrintf(x0 / invs) + 8; q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
  int q1 = (int)lrintf(x1 / invs) + 8; q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
  packed[b] = (uint8_t)((q1 << 4) | q0);   // even -> low nibble, odd -> high
}

// unpack a slice: uint8 (B,KV,S,D/2) + scales (B,KV,S,G) -> float (B,KV,n,D),
// reading source rows [lo, lo+n) on the S axis. One thread per OUTPUT elem.
// The packed/scales rows are addressed at (s_out + lo); the output is dense.
template <typename T>
__global__ void kv_int4_unpack_kernel(const uint8_t* __restrict__ packed,
                                      const T* __restrict__ scales,
                                      T* __restrict__ out,
                                      int64_t BKV, int64_t S, int64_t D,
                                      int group, int64_t G, int64_t lo,
                                      int64_t n_out, int64_t total) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // output elem
  if (idx >= total) return;
  int64_t d = idx % D;
  int64_t so = (idx / D) % n_out;        // output row on S [0, n_out)
  int64_t bkv = idx / (D * n_out);       // flattened (B*KV) index
  int64_t src_row = bkv * S + (so + lo); // source row in packed/scales
  int64_t byte_idx = src_row * (D / 2) + (d >> 1);
  uint8_t byte = packed[byte_idx];
  int q = (d & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
  int64_t g = d / group;
  float s = ld<T>(scales, src_row * G + g);
  st<T>(out, idx, (float)(q - 8) * s);
}

// Quantize+pack a KV tensor. x: (B,KV,S,D) compute dtype. Returns the packed
// uint8 buffer; scales are computed here and written into `scales_out`
// (caller-allocated (B,KV,S,G) compute dtype) so the ring can store them
// alongside. Symmetric-8, group-32 along D.
NDArray kv_int4_pack(const NDArray& x, NDArray& scales_out, int group) {
  if (x.ndim() != 4)
    throw std::runtime_error("kv_int4_pack: expects (B,KV,S,D)");
  int64_t B = x.shape[0], KV = x.shape[1], S = x.shape[2], D = x.shape[3];
  if (group == 0) throw std::runtime_error("kv_int4_pack: group must be nonzero (got 0)");
  if (D % group != 0 || D % 2 != 0)
    throw std::runtime_error("kv_int4_pack: D must be even and divisible by group");
  int64_t G = D / group;
  int64_t rows = checked_extent_product("kv_int4_pack", "rows B * KV * S", {B, KV, S});
  // scales = max|x| over each group of `group` elems on D. Reshape to
  // (rows, G, group), abs, max over last -> (rows, G), * (1/8). Done with
  // engine ops so no bespoke reduction kernel (and it stays autograd-free
  // via the no_grad caller).
  NDArray xg = x.reshape({rows, G, (int64_t)group});
  NDArray amax = reduce_max(ew_unary(xg, U_ABS), {2}, /*keepdim=*/false); // (rows,G)
  NDArray scales = ew_scalar(amax, 1.0 / 8.0, /*op=*/2, false);  // * 1/8
  scales = ew_scalar(scales, 1e-8, /*op=*/0, false);            // + eps
  scales = scales.astype(x.dtype);
  // hand the scales back in the (B,KV,S,G) view the ring stores
  scales_out = scales.reshape({B, KV, S, G});
  NDArray packed({B, KV, S, D / 2}, DType::Uint8, x.device);
  int64_t nbytes = rows * (D / 2);
  if (nbytes) {
    DISPATCH_FLOAT(x.dtype, T, {
      require_cuda_storage("kv_int4_pack", {{"x", &x}, {"scales_out", &scales_out}, {"packed", &packed}});
      kv_int4_pack_kernel<T><<<nblk(nbytes), kT>>>(
          static_cast<T*>(x.data_ptr()),
          static_cast<T*>(scales_out.data_ptr()),
          static_cast<uint8_t*>(packed.data_ptr()),
          D, group, G, nbytes);
    });
    cuda_check_last("kv_int4_pack");
  }
  return packed;
}

// Dequantize a slice [lo:lo+n) of a packed KV buffer -> (B,KV,n,D) compute
// dtype. packed: (B,KV,S,D/2) uint8; scales: (B,KV,S,G) compute dtype.
NDArray kv_int4_unpack(const NDArray& packed, const NDArray& scales,
                       int group, int64_t lo, int64_t n, DType out_dtype) {
  if (packed.dtype != DType::Uint8)
    throw std::runtime_error("kv_int4_unpack: packed must be uint8");
  int64_t B = packed.shape[0], KV = packed.shape[1], S = packed.shape[2];
  const int64_t D = checked_extent_mul("kv_int4_unpack", "D (2 * packed.shape[3])", packed.shape[3], 2);
  if (lo < 0 || n < 0 || lo + n > S)
    throw std::runtime_error("kv_int4_unpack: slice out of range");
  if (group == 0) throw std::runtime_error("kv_int4_unpack: group must be nonzero (got 0)");
  int64_t G = D / group;
  NDArray out({B, KV, n, D}, out_dtype, packed.device);
  int64_t total = B * KV * n * D;
  if (total) {
    DISPATCH_FLOAT(out_dtype, T, {
      require_cuda_storage("kv_int4_unpack", {{"packed", &packed}, {"scales", &scales}, {"out", &out}});
      kv_int4_unpack_kernel<T><<<nblk(total), kT>>>(
          static_cast<uint8_t*>(packed.data_ptr()),
          static_cast<T*>(scales.data_ptr()),
          static_cast<T*>(out.data_ptr()),
          B * KV, S, D, group, G, lo, n, total);
    });
    cuda_check_last("kv_int4_unpack");
  }
  return out;
}

static int64_t embedding_row(const Shape& weight_shape) { return extent_product(weight_shape, 1, weight_shape.size()); }

[[noreturn]] static void embedding_index_refusal(const char* entry, int64_t pos, int64_t value, int64_t V) {
  throw std::runtime_error(std::string(entry) + ": index out of range at position " + std::to_string(pos) +
                           " (flat): value " + std::to_string(value) + "; weight has " + std::to_string(V) +
                           " rows, so indices must be in [0, " + std::to_string(V) + ")");
}

static void embedding_check_host_indices(const NDArray& idx, int64_t V, const char* entry) {
  const int64_t n = idx.numel();
  const int64_t* p = static_cast<const int64_t*>(idx.data_ptr());
  for (int64_t k = 0; k < n; ++k) {
    const int64_t v = p[k];
    if (v < 0 || v >= V) embedding_index_refusal(entry, k, v, V);
  }
}

// ENG6-F2 Q6. Prior art: thread-local caches over a shared free list (Hoard, Berger et al., 2000; tcmalloc); the
// Treiber stack push (Treiber, 1986); this engine's never-destroyed holders (core_unraisable_record, release_lifecycle)
// and its cuBLAS handle (created on first use, never destroyed). Taken: those patterns. Ours: the record reset only
// after a refusal.
namespace {
struct EmbedIndexRecord {
  unsigned long long* dev = nullptr;
  unsigned long long host[4] = {0, 0, 0, 0};
  int device = -1;
  bool dirty = true;
  EmbedIndexRecord* next = nullptr;
};
std::atomic<EmbedIndexRecord*> g_embed_idle_records{nullptr};
std::mutex& embed_idle_take_mutex() {
  static std::mutex* m = new std::mutex();  // never destroyed, as core_unraisable_record
  return *m;
}
struct EmbedThreadRecords {
  std::vector<EmbedIndexRecord*> mine;
  ~EmbedThreadRecords() {
    for (EmbedIndexRecord* r : mine) {
      r->next = g_embed_idle_records.load();
      while (!g_embed_idle_records.compare_exchange_weak(r->next, r)) {
      }
    }
  }
};
thread_local EmbedThreadRecords t_embed_records;
}  // namespace

static EmbedIndexRecord* embed_take_idle_record(int device) {
  std::lock_guard<std::mutex> lk(embed_idle_take_mutex());
  EmbedIndexRecord* taken = nullptr;
  EmbedIndexRecord* rest = g_embed_idle_records.exchange(nullptr);
  while (rest) {
    EmbedIndexRecord* r = rest;
    rest = r->next;
    if (!taken && r->device == device) {
      taken = r;
      continue;
    }
    r->next = g_embed_idle_records.load();
    while (!g_embed_idle_records.compare_exchange_weak(r->next, r)) {
    }
  }
  return taken;
}

static EmbedIndexRecord& embedding_index_record(const char* entry) {
  int device = 0;
  check_cuda_status(cudaGetDevice(&device), entry, "cudaGetDevice (index record)");
  EmbedIndexRecord* rec = nullptr;
  for (EmbedIndexRecord* r : t_embed_records.mine)
    if (r->device == device) rec = r;
  if (!rec) {
    rec = embed_take_idle_record(device);
    if (!rec) {
      void* d = nullptr;
      check_cuda_status(cudaMalloc(&d, 4 * sizeof(unsigned long long)), entry, "cudaMalloc (index record)");
      rec = new EmbedIndexRecord();
      rec->dev = static_cast<unsigned long long*>(d);
      rec->device = device;
    }
    t_embed_records.mine.push_back(rec);
  }
  if (rec->dirty) {
    check_cuda_status(cudaMemsetAsync(rec->dev, 0xFF, 4 * sizeof(unsigned long long), 0), entry,
                      "cudaMemsetAsync (index record)");
    rec->dirty = false;
  }
  return *rec;
}

static void embedding_refuse_recorded(EmbedIndexRecord& rec, int64_t V, const char* entry) {
  check_cuda_status(cudaMemcpy(rec.host, rec.dev, sizeof(unsigned long long), cudaMemcpyDeviceToHost), entry,
                    "cudaMemcpy (index check readback)");
  if (rec.host[0] == ~0ULL) {
    rec.dirty = false;
    return;
  }
  check_cuda_status(cudaMemcpy(rec.host + 2, rec.dev + 2, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost),
                    entry, "cudaMemcpy (offending index record)");
  const int64_t pos = static_cast<int64_t>(rec.host[2]), value = static_cast<int64_t>(rec.host[3]);
  check_cuda_status(cudaMemsetAsync(rec.dev, 0xFF, 4 * sizeof(unsigned long long), 0), entry,
                    "cudaMemsetAsync (index record reset)");
  rec.dirty = false;
  embedding_index_refusal(entry, pos, value, V);
}

NDArray embedding_forward(const NDArray& weight, const NDArray& idx) {
  if (weight.ndim() == 0) throw std::runtime_error("embedding: weight must have rank >= 1 (got a rank-0 tensor)");
  if (idx.dtype != DType::Int64)
    throw std::runtime_error(std::string("embedding: idx must be int64 (got ") + dtype_name(idx.dtype) + ")");
  int64_t V = weight.shape[0];
  int64_t nidx = idx.numel();
  if (V == 0 && nidx > 0)
    throw std::runtime_error("embedding: weight has 0 rows (V = 0), so each of idx's " + std::to_string(nidx) +
                             " indices is out of range");
  Shape os(idx.shape);
  for (size_t d = 1; d < weight.shape.size(); ++d) os.push_back(weight.shape[d]);
  if (nidx == 0) return NDArray(os, weight.dtype, weight.device);
  const int64_t row = embedding_row(weight.shape);
  const bool dev_idx = idx.device.is_cuda();
  if (!dev_idx) embedding_check_host_indices(idx, V, "embedding");
  NDArray out(os, weight.dtype, weight.device);
  const int64_t n = out.numel();
  if (!dev_idx && n == 0) return out;
  if (dev_idx && row == 0) require_cuda_storage("embedding_fwd", {{"idx", &idx}});  // ENG8H-F1 R-HF2 R-HF3
  if (dev_idx && row != 0)  // ENG8H-F1 R-HF2 R-HF3
    DISPATCH_FLOAT(weight.dtype, T, { require_cuda_storage("embedding_fwd", {{"weight", &weight}, {"idx", &idx}, {"out", &out}}); });
  EmbedIndexRecord* rec = dev_idx ? &embedding_index_record("embedding") : nullptr;
  unsigned long long* bad = rec ? rec->dev : nullptr;
  if (rec) rec->dirty = true;
  const int64_t* ip = static_cast<int64_t*>(idx.data_ptr());
  if (row == 0) {
    require_cuda_storage("embedding_fwd", {{"idx", &idx}});
    embed_fwd_kernel<float><<<nblk(nidx), kT>>>(nullptr, ip, nullptr, 0, nidx, V, bad);
  } else {
    DISPATCH_FLOAT(weight.dtype, T, {
      require_cuda_storage("embedding_fwd", {{"weight", &weight}, {"idx", &idx}, {"out", &out}});
      embed_fwd_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(weight.data_ptr()), ip,
                                            static_cast<T*>(out.data_ptr()), row, n, V, bad);
    });
  }
  cuda_check_last("embedding_fwd");
  if (rec) embedding_refuse_recorded(*rec, V, "embedding");
  return out;
}
NDArray embedding_backward(const NDArray& grad, const NDArray& idx,
                           const Shape& weight_shape, DType weight_dtype) {
  int64_t V = weight_shape[0];
  int64_t nidx = idx.numel();
  const bool dev_idx = idx.device.is_cuda();
  if (!dev_idx) embedding_check_host_indices(idx, V, "embedding backward");
  NDArray gWf = NDArray::zeros(weight_shape, DType::Float32, grad.device);
  if (nidx > 0) {
    const int64_t row = embedding_row(weight_shape);
    int64_t n = 0;
    if (__builtin_mul_overflow(nidx, row, &n))
      throw std::overflow_error("embedding backward: idx.numel() * row overflows int64");
    if (dev_idx || n) {
      EmbedIndexRecord* rec = dev_idx ? &embedding_index_record("embedding backward") : nullptr;
      unsigned long long* bad = rec ? rec->dev : nullptr;
      if (rec) rec->dirty = true;
      const int64_t* ip = static_cast<int64_t*>(idx.data_ptr());
      if (row == 0) {
        require_cuda_storage("embedding_bwd", {{"idx", &idx}});
        embed_bwd_kernel<float><<<nblk(nidx), kT>>>(nullptr, ip, nullptr, 0, nidx, V, bad);
      } else {
        DISPATCH_FLOAT(grad.dtype, T, {
          require_cuda_storage("embedding_bwd", {{"grad", &grad}, {"idx", &idx}, {"gWf", &gWf}});
          embed_bwd_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(grad.data_ptr()), ip,
                                                static_cast<float*>(gWf.data_ptr()), row, n, V, bad);
        });
      }
      cuda_check_last("embedding_bwd");
      if (rec) embedding_refuse_recorded(*rec, V, "embedding backward");
    }
  }
  return gWf.astype(weight_dtype);
}
void axpy_(NDArray& param, const NDArray& other, double alpha) {
  // param += alpha*other  (shapes equal)
  // BWD-F1 Z2: the update broadcasts `other` into `param` through ew_binary, then copies param's byte count out of
  // the result. Check the shapes on the host before ew_scalar's launch: NumPy's rule (0 against an extent above 1 is
  // refused, naming both shapes), and a result with fewer elements than param, which only a zero extent in `other`
  // can give (param [4, 1], other [4, 0] -> [4, 0]) and whose copy would read past an empty buffer. With no zero
  // extent the result always has at least param's elements, so nothing that ran before is refused.
  // Prior art: NumPy's broadcasting rule (see broadcast_shape); the element-count check is mine.
  check_meta_rank("axpy_", std::max(param.ndim(), other.ndim()),  // BWD-F2 R2: before ew_scalar's launch
                  "param " + bcast_shape_text(param.shape) + ", other " + bcast_shape_text(other.shape));
  const Shape upd_shape = broadcast_shape(param.shape, other.shape);
  if (numel_of(upd_shape) < param.numel())
    throw std::runtime_error("axpy_: the update of param " + bcast_shape_text(param.shape) + " by other " +
                             bcast_shape_text(other.shape) + " has shape " + bcast_shape_text(upd_shape) +
                             ", fewer elements than param; refused before any launch");
  // BWD-F2 R6 (review BWDF1R1-F12): the update must map element for element onto param. The copy below takes param's
  // byte count from the start of the broadcast result, which is right only when that result is param's shape up to
  // leading size-one axes. param [[1], [2]] with other [[10, 20], [30, 40]] broadcast to [2, 2]; the copy installed
  // its first two values, [[11], [21]], so param's second row took the first row's update. Refused here, before any
  // launch. Accepted: equal shapes, and shapes that differ only by leading size-one axes on either side (param [3]
  // with other [1, 3]; param [1, 3] with other [3]), whose broadcast has param's elements in param's order.
  // Prior art: PyTorch's in-place broadcast rule (an in-place op may not change the destination's shape: "output with
  // shape [2, 1] doesn't match the broadcast shape [2, 2]"; unverified wording -- lead to check) and NumPy's
  // out= rule for ufuncs; taken as the rule. Ours: the leading size-one allowance and the message.
  {
    auto strip = [](const Shape& s) {
      size_t k = 0;
      while (k < s.size() && s[k] == 1) ++k;
      return Shape(s.begin() + k, s.end());
    };
    if (strip(upd_shape) != strip(param.shape))
      throw std::runtime_error("axpy_: the update of param " + bcast_shape_text(param.shape) + " by other " +
                               bcast_shape_text(other.shape) + " broadcasts to " + bcast_shape_text(upd_shape) +
                               ", which does not map element for element onto param; refused before any launch");
  }
  if (other.numel() > 0)  // ENG8H-F1 R-HF2
    DISPATCH_FLOAT(other.dtype, T, { require_cuda_storage("axpy_", {{"param", &param}, {"other", &other}}); });
  NDArray upd = ew_binary(param, ew_scalar(other, alpha, 2, false), 0);
  size_t bytes = param.numel() * dtype_size(param.dtype);
  // ENG5-S site 8 (ENG5 S2): the in-place copy's own returned status is checked (a failed copy left `param` unchanged
  // silently).
  require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});
  check_cuda_status(cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice), "axpy_",
                    "cudaMemcpy");
  if (bytes) param.mark_modified();
}
void sgd_step(NDArray& param, const NDArray& grad, NDArray& buf, double lr,
              double momentum, double wd) {
  int64_t n = param.numel();
  if (!n) return;
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("sgd_step", {{"param", &param}, {"grad", &grad}, {"buf", &buf}});
    sgd_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()),
        static_cast<T*>(grad.data_ptr()), static_cast<T*>(buf.data_ptr()), n,
        (float)lr, (float)momentum, (float)wd);
  });
  cuda_check_last("sgd_step");
  param.mark_modified();
  buf.mark_modified();
}
void adam_step(NDArray& param, const NDArray& grad, NDArray& m, NDArray& v,
               double lr, double b1, double b2, double eps, int64_t t,
               double wd, bool decoupled) {
  int64_t n = param.numel();
  if (!n) return;
  float bc1 = 1.f - powf((float)b1, (float)t);
  float bc2 = 1.f - powf((float)b2, (float)t);
  DISPATCH_FLOAT(param.dtype, T, {
    require_cuda_storage("adam_step", {{"param", &param}, {"grad", &grad}, {"m", &m}, {"v", &v}});
    adam_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(param.data_ptr()),
        static_cast<T*>(grad.data_ptr()), static_cast<T*>(m.data_ptr()),
        static_cast<T*>(v.data_ptr()), n, (float)lr, (float)b1, (float)b2,
        (float)eps, bc1, bc2, (float)wd, decoupled ? 1 : 0);
  });
  cuda_check_last("adam_step");
  param.mark_modified();
  m.mark_modified();
  v.mark_modified();
}

NDArray slice_nd(const NDArray& a, int dim, int64_t start, int64_t len) {
  int nd = a.ndim();
  // BWD-F1 Amendment 1 C2: slice copies a region of one operand with the same dimcopy kernel as cat; before, neither
  // dim nor the span was checked (a span past the extent read past the operand). Refused on the host before the
  // allocation; accepted spans are unchanged. Prior art: NumPy/Python slicing bounds (here refused, not clamped:
  // the public __getitem__ already clamps through Python's slice.indices before calling this).
  if (dim < -nd || dim >= nd)
    throw std::runtime_error("slice: dim " + std::to_string(dim) + " out of range for operand 0 of shape " +
                             bcast_shape_text(a.shape));
  if (dim < 0) dim += nd;
  if (start < 0 || len < 0 || start > a.shape[dim] || len > a.shape[dim] - start)
    throw std::runtime_error("slice: start " + std::to_string(start) + " and length " + std::to_string(len) +
                             " out of range for extent " + std::to_string(a.shape[dim]) + " at dim " +
                             std::to_string(dim) + " of operand 0 of shape " + bcast_shape_text(a.shape));
  Shape os = a.shape; os[dim] = len;
  // BWD-F2 R2 (BWDF1R1-F02) and R8 (BWDF1R1-F09), before the allocation: the rank DimCopySpec holds, and the launch
  // dtype when a copy will run (Build B threw DISPATCH_FLOAT's text after allocating; an empty slice launches nothing
  // and keeps returning its empty result). Strides are computed before the allocation too (pure host arithmetic).
  check_meta_rank("slice", nd, "operand 0 " + copy_operand_text(a));
  if (numel_of(os) > 0 && !float_dtype(a.dtype))
    throw std::runtime_error("slice: op supports float32/float16/bfloat16 only (operand 0 " + copy_operand_text(a) +
                             "); refused before any allocation");
  Shape big_str = contiguous_strides(a.shape);
  Shape ostr = contiguous_strides(os);
  NDArray out(os, a.dtype, a.device);
  DimCopySpec s{}; s.ndim = nd; s.dim = dim; s.off = start;
  for (int d = 0; d < nd; ++d) { s.iter_shape[d] = os[d]; s.iter_str[d] = ostr[d]; s.big_str[d] = big_str[d]; }
  int64_t n = out.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("slice", {{"a", &a}, {"out", &out}}); dimcopy_kernel<T, 0><<<nblk(n), kT>>>(nullptr, static_cast<T*>(out.data_ptr()), static_cast<T*>(a.data_ptr()), nullptr, s, n); }); }
  cuda_check_last("slice");
  return out;
}
// ------------------------------------------------------------- arg/cumsum/gather/flip
namespace {
template <typename T>
__global__ void arg_kernel(const T* a, int64_t* out, int64_t outer, int64_t A, int64_t inner, int is_max) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t n = outer * inner;
  if (idx >= n) return;
  int64_t o = idx / inner, i = idx % inner;
  float best = is_max ? -3.4e38f : 3.4e38f; int64_t bj = 0;
  for (int64_t j = 0; j < A; ++j) {
    float v = ld<T>(a, o * A * inner + j * inner + i);
    if ((is_max && v > best) || (!is_max && v < best)) { best = v; bj = j; }
  }
  out[idx] = bj;
}
template <typename T>
__global__ void cumsum_kernel(const T* a, T* out, int64_t outer, int64_t A, int64_t inner) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t n = outer * inner;
  if (idx >= n) return;
  int64_t o = idx / inner, i = idx % inner;
  float acc = 0.f;
  for (int64_t j = 0; j < A; ++j) {
    int64_t off = o * A * inner + j * inner + i;
    acc += ld<T>(a, off);
    st<T>(out, off, acc);
  }
}
struct GatherSpec { int ndim; int64_t idx_str[TC_MAX_DIMS]; int64_t a_str[TC_MAX_DIMS]; int64_t idx_shape[TC_MAX_DIMS]; int dim; };
template <typename T>
__global__ void gather_kernel(const T* a, const int64_t* index, T* out, GatherSpec s, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, aoff = 0;
  for (int d = 0; d < s.ndim; ++d) {
    int64_t c = rem / s.idx_str[d]; rem -= c * s.idx_str[d];
    if (d == s.dim) c = index[idx];
    aoff += c * s.a_str[d];
  }
  st<T>(out, idx, ld<T>(a, aoff));
}
template <typename T>
__global__ void scatter_add_kernel(const T* src, const int64_t* index, float* out, GatherSpec s, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, aoff = 0;
  for (int d = 0; d < s.ndim; ++d) {
    int64_t c = rem / s.idx_str[d]; rem -= c * s.idx_str[d];
    if (d == s.dim) c = index[idx];
    aoff += c * s.a_str[d];
  }
  atomicAdd(&out[aoff], ld<T>(src, idx));
}
struct FlipSpec { int ndim; int64_t shape[TC_MAX_DIMS]; int64_t str[TC_MAX_DIMS]; int flip[TC_MAX_DIMS]; };
template <typename T>
__global__ void flip_kernel(const T* a, T* out, FlipSpec s, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t rem = idx, aoff = 0;
  for (int d = 0; d < s.ndim; ++d) {
    int64_t c = rem / s.str[d]; rem -= c * s.str[d];
    if (s.flip[d]) c = s.shape[d] - 1 - c;
    aoff += c * s.str[d];
  }
  st<T>(out, idx, ld<T>(a, aoff));
}
void axis_split(const Shape& shape, int axis, int64_t& outer, int64_t& A, int64_t& inner) {
  int nd = (int)shape.size();
  if (axis < 0) axis += nd;
  A = shape[axis];
  outer = numel_of(Shape(shape.begin(), shape.begin() + axis));
  inner = numel_of(Shape(shape.begin() + axis + 1, shape.end()));
}
}  // namespace

NDArray reduce_arg(const NDArray& a, int axis, bool is_max) {
  int nd = a.ndim();
  // BWD-F3 E3: the single axis range-checked before axis_split reads a.shape[axis] (before, an axis outside
  // [-nd, nd) read past the shape vector). In-range axes are unchanged. Prior art: NumPy's normalize_axis_index.
  axis = normalize_reduce_axes(is_max ? "argmax" : "argmin", {axis}, a.shape)[0];
  int64_t outer, A, inner; axis_split(a.shape, axis, outer, A, inner);
  Shape os; for (int d = 0; d < nd; ++d) if (d != axis) os.push_back(a.shape[d]);
  if (os.empty()) os.push_back(1);
  NDArray out(os, DType::Int64, a.device);
  int64_t n = outer * inner;
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("arg", {{"a", &a}, {"out", &out}}); arg_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<int64_t*>(out.data_ptr()), outer, A, inner, is_max ? 1 : 0); }); cuda_check_last("arg"); }
  return out;
}
NDArray cumsum_nd(const NDArray& a, int axis) {
  int64_t outer, A, inner; axis_split(a.shape, axis, outer, A, inner);
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = outer * inner;
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("cumsum", {{"a", &a}, {"out", &out}}); cumsum_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), outer, A, inner); }); cuda_check_last("cumsum"); }
  return out;
}
NDArray gather_nd(const NDArray& a, int dim, const NDArray& index) {
  int nd = a.ndim();
  // BWD-F2 R2: GatherSpec's slots (the rank ceiling only; index validation stays a listed residual).
  check_meta_rank("gather", nd, "operand " + bcast_shape_text(a.shape) + ", index " + bcast_shape_text(index.shape));
  if (dim < 0) dim += nd;
  NDArray out(index.shape, a.dtype, a.device);
  GatherSpec s{}; s.ndim = nd; s.dim = dim;
  Shape istr = contiguous_strides(index.shape), astr = contiguous_strides(a.shape);
  for (int d = 0; d < nd; ++d) { s.idx_str[d] = istr[d]; s.a_str[d] = astr[d]; s.idx_shape[d] = index.shape[d]; }
  int64_t n = out.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("gather", {{"a", &a}, {"index", &index}, {"out", &out}}); gather_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<int64_t*>(index.data_ptr()), static_cast<T*>(out.data_ptr()), s, n); }); cuda_check_last("gather"); }
  return out;
}
NDArray scatter_add_nd(const Shape& shape, DType dtype, int dim, const NDArray& index, const NDArray& src) {
  int nd = (int)shape.size();
  // BWD-F2 R2: GatherSpec's slots, before the zeros allocation (index validation stays a listed residual).
  check_meta_rank("scatter_add", nd, "target " + bcast_shape_text(shape) + ", index " + bcast_shape_text(index.shape));
  if (dim < 0) dim += nd;
  NDArray outf = NDArray::zeros(shape, DType::Float32, src.device);
  GatherSpec s{}; s.ndim = nd; s.dim = dim;
  Shape istr = contiguous_strides(index.shape), astr = contiguous_strides(shape);
  for (int d = 0; d < nd; ++d) { s.idx_str[d] = istr[d]; s.a_str[d] = astr[d]; s.idx_shape[d] = index.shape[d]; }
  int64_t n = src.numel();
  if (n) { DISPATCH_FLOAT(src.dtype, T, { require_cuda_storage("scatter_add", {{"src", &src}, {"index", &index}, {"outf", &outf}}); scatter_add_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(src.data_ptr()), static_cast<int64_t*>(index.data_ptr()), static_cast<float*>(outf.data_ptr()), s, n); }); cuda_check_last("scatter_add"); }
  return outf.astype(dtype);
}
namespace {
template <typename T>
__global__ void topk_kernel(const T* a, T* vals, int64_t* idxs,
                            int64_t outer, int64_t S, int k, int largest) {
  int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= outer) return;
  const T* arow = a + row * S;
  float prev_val = largest ? 3.4e38f : -3.4e38f;
  int64_t prev_idx = -1;
  for (int p = 0; p < k; ++p) {
    float best_val = largest ? -3.4e38f : 3.4e38f;
    int64_t best_idx = -1;
    for (int64_t j = 0; j < S; ++j) {
      float v = ld<T>(arow, j);
      bool after = largest ? (v < prev_val || (v == prev_val && j > prev_idx))
                           : (v > prev_val || (v == prev_val && j > prev_idx));
      if (!after) continue;
      bool better;
      if (best_idx < 0) better = true;
      else better = largest ? (v > best_val || (v == best_val && j < best_idx))
                            : (v < best_val || (v == best_val && j < best_idx));
      if (better) { best_val = v; best_idx = j; }
    }
    st<T>(vals, row * k + p, best_val);
    idxs[row * k + p] = best_idx;
    prev_val = best_val; prev_idx = best_idx;
  }
}
}  // namespace

std::tuple<NDArray, NDArray> topk_nd(const NDArray& a, int k, bool largest) {
  int nd = a.ndim();
  int64_t S = a.shape[nd - 1];
  // ENG1 E4 (DIV0-LAST1): k outside [0, S] is refused (this branch had no refusal: k > S returned sentinel values and
  // index -1); a zero last extent, zero rows or k = 0 returns empty values and indices of shape (..., k) before the
  // division below and with no launch. Prior art: PyTorch topk's "selected index k out of range" check
  // (k >= 0 && k <= size) and its empty results for k = 0 (unverified -- lead to check: "torch.topk k out of range").
  if (k < 0 || (int64_t)k > S)
    throw std::runtime_error("topk: selected index k=" + std::to_string(k) +
                             " out of range for last extent " + std::to_string(S));
  Shape os = a.shape; os[nd - 1] = k;
  NDArray vals(os, a.dtype, a.device);
  NDArray idxs(os, DType::Int64, a.device);
  if (S == 0 || k == 0 || a.numel() == 0) return {vals, idxs};
  int64_t outer = a.numel() / S;
  if (outer > 0) {
    DISPATCH_FLOAT(a.dtype, T, {
      require_cuda_storage("topk", {{"a", &a}, {"vals", &vals}, {"idxs", &idxs}});
      topk_kernel<T><<<nblk(outer), kT>>>(static_cast<T*>(a.data_ptr()),
          static_cast<T*>(vals.data_ptr()), static_cast<int64_t*>(idxs.data_ptr()),
          outer, S, k, largest ? 1 : 0);
    });
    cuda_check_last("topk");
  }
  return {vals, idxs};
}

// --------------------------------------------------------- last-axis argmax
// Phase 1.1 (KERNEL_OPT_IMPLEMENTATION_PLAN.md): decode-loop hygiene. The
// generic `arg_kernel` above is one-thread-per-output-row with a serial scan
// over the reduced axis — correct for the general axis-reduce case, but for
// the decode hot shape (outer=1 row, N~152k vocab) that puts the ENTIRE
// reduction on a single thread. This kernel is block-per-row instead: each
// row is grid-stride-loaded across blockDim.x threads, reduced with
// warp-shuffle (intra-warp) then a small shared-mem stage (inter-warp), so a
// single-row call still lights up all of kT's warps. Two-stage reduction:
//   1. each thread scans its strided slice of the row into a running
//      (best_val, best_idx) with tie-break "lowest index wins" (matches
//      numpy.argmax, which returns the FIRST occurrence of the max);
//   2. warp-shuffle butterfly reduces the 32 per-thread pairs to one per
//      warp, then warp 0 reduces the (kT/32) per-warp pairs from shared mem.
// Ties are broken consistently at every stage by preferring the lower index
// on equality, so the reduction tree order never changes the result.
namespace {
__device__ __forceinline__ void argmax_pair_reduce(float& val, int64_t& idx,
                                                    float ov, int64_t oi) {
  // keep `val,idx` if it already wins; otherwise take `ov,oi`. Lower index
  // wins ties so the combine is associative/commutative under that rule.
  if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
}
template <typename T>
__global__ void argmax_last_axis_kernel(const T* a, int64_t* out, int64_t N) {
  int64_t row = blockIdx.x;
  const T* arow = a + row * N;

  float best_val = -3.4e38f;
  int64_t best_idx = 0;
  for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
    float v = ld<T>(arow, j);
    argmax_pair_reduce(best_val, best_idx, v, j);
  }

  // intra-warp butterfly (32 lanes -> 1)
  const unsigned FULL = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(FULL, best_val, off);
    int64_t oi = __shfl_down_sync(FULL, best_idx, off);
    argmax_pair_reduce(best_val, best_idx, ov, oi);
  }

  // inter-warp: lane 0 of each warp stages to shared mem, warp 0 finishes.
  __shared__ float sval[32];
  __shared__ int64_t sidx[32];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int nwarp = (blockDim.x + 31) >> 5;
  if (lane == 0) { sval[warp] = best_val; sidx[warp] = best_idx; }
  __syncthreads();
  if (warp == 0) {
    best_val = (lane < nwarp) ? sval[lane] : -3.4e38f;
    best_idx = (lane < nwarp) ? sidx[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(FULL, best_val, off);
      int64_t oi = __shfl_down_sync(FULL, best_idx, off);
      if (lane + off < nwarp) argmax_pair_reduce(best_val, best_idx, ov, oi);
    }
    if (lane == 0) out[row] = best_idx;
  }
}
}  // namespace

NDArray argmax_last_axis(const NDArray& a) {
  int nd = a.ndim();
  if (nd < 1) throw std::runtime_error("argmax_last_axis needs >=1D input");
  int64_t N = a.shape[nd - 1];
  if (N <= 0) throw std::runtime_error("argmax_last_axis: empty last axis");
  int64_t outer = a.numel() / N;
  Shape os; for (int d = 0; d < nd - 1; ++d) os.push_back(a.shape[d]);
  if (os.empty()) os.push_back(1);
  check_int_value("argmax_last_axis", "rows (launch grid)", outer);
  NDArray out(os, DType::Int64, a.device);
  if (outer > 0) {
    // block-per-row; kT (256) threads/row grid-stride the vocab-sized axis.
    DISPATCH_FLOAT(a.dtype, T, {
      require_cuda_storage("argmax_last_axis", {{"a", &a}, {"out", &out}});
      argmax_last_axis_kernel<T><<<(unsigned)outer, kT>>>(
          static_cast<T*>(a.data_ptr()), static_cast<int64_t*>(out.data_ptr()), N);
    });
    cuda_check_last("argmax_last_axis");
  }
  return out;
}

NDArray flip_nd(const NDArray& a, const std::vector<int>& dims) {
  int nd = a.ndim();
  check_meta_rank("flip", nd, "operand " + bcast_shape_text(a.shape));  // BWD-F2 R2: FlipSpec's slots
  FlipSpec s{}; s.ndim = nd;
  Shape str = contiguous_strides(a.shape);
  for (int d = 0; d < nd; ++d) { s.shape[d] = a.shape[d]; s.str[d] = str[d]; s.flip[d] = 0; }
  for (int d : dims) { int dd = d < 0 ? d + nd : d; s.flip[dd] = 1; }
  NDArray out(a.shape, a.dtype, a.device);
  int64_t n = a.numel();
  if (n) { DISPATCH_FLOAT(a.dtype, T, { require_cuda_storage("flip", {{"a", &a}, {"out", &out}}); flip_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()), static_cast<T*>(out.data_ptr()), s, n); }); cuda_check_last("flip"); }
  return out;
}

NDArray pad_into(const NDArray& small, const Shape& big_shape, int dim, int64_t start) {
  int nd = (int)big_shape.size();
  // BWD-F1 Amendment 1 C2: slice's backward copies the gradient into a region of zeros of the input's shape; check the
  // region on the host before the zeros are allocated (the slice forward's checks make it hold for engine callers).
  if (dim < -nd || dim >= nd || small.ndim() != nd)
    throw std::runtime_error("pad_into: dim " + std::to_string(dim) + " or rank of operand 0 " +
                             bcast_shape_text(small.shape) + " does not fit the target " +
                             bcast_shape_text(big_shape));
  if (dim < 0) dim += nd;
  for (int k = 0; k < nd; ++k)
    if (k != dim && small.shape[k] != big_shape[k])
      throw std::runtime_error("pad_into: operand 0 " + bcast_shape_text(small.shape) + " differs from the target " +
                               bcast_shape_text(big_shape) + " outside dim " + std::to_string(dim));
  if (start < 0 || start > big_shape[dim] || small.shape[dim] > big_shape[dim] - start)
    throw std::runtime_error("pad_into: start " + std::to_string(start) + " with operand 0 " +
                             bcast_shape_text(small.shape) + " runs past the target " + bcast_shape_text(big_shape) +
                             " at dim " + std::to_string(dim));
  // BWD-F2 R2 (BWDF1R1-F02) and R8 (BWDF1R1-F09), before the zeros are allocated and filled: the rank DimCopySpec
  // holds, and the launch dtype when a copy will run (Build B allocated and filled first, then DISPATCH_FLOAT threw).
  // An empty operand copies nothing and keeps returning the zeros. Strides are computed before the allocation too.
  check_meta_rank("pad_into", nd, "operand 0 " + copy_operand_text(small) + ", target " + bcast_shape_text(big_shape));
  if (small.numel() > 0 && !float_dtype(small.dtype))
    throw std::runtime_error("pad_into: op supports float32/float16/bfloat16 only (operand 0 " +
                             copy_operand_text(small) + "); refused before any allocation");
  Shape big_str = contiguous_strides(big_shape);
  Shape istr = contiguous_strides(small.shape);
  NDArray big = NDArray::zeros(big_shape, small.dtype, small.device);
  DimCopySpec s{}; s.ndim = nd; s.dim = dim; s.off = start;
  for (int d = 0; d < nd; ++d) { s.iter_shape[d] = small.shape[d]; s.iter_str[d] = istr[d]; s.big_str[d] = big_str[d]; }
  int64_t n = small.numel();
  if (n) { DISPATCH_FLOAT(small.dtype, T, { require_cuda_storage("pad_into", {{"small", &small}, {"big", &big}}); dimcopy_kernel<T, 1><<<nblk(n), kT>>>(static_cast<T*>(small.data_ptr()), nullptr, nullptr, static_cast<T*>(big.data_ptr()), s, n); }); }
  cuda_check_last("pad_into");
  return big;
}

// ------------------------------------------------ fused non-causal SDPA
// One CUDA block owns one (batch, head, query) row. Four warps stream
// disjoint key subsequences and keep independent online-softmax states; the
// block then merges those states with the usual exp(m_i - m_global) rule.
// Lanes cooperate on the D-wide dot product and each lane owns a disjoint
// slice of the value accumulator, so the only shared state is q plus four
// partial output vectors. No Lq x Lk score or weight tensor is allocated.
namespace {
template <typename T, int DMAX>
__global__ void fused_sdpa_noncausal_kernel(
    const T* q, const T* k, const T* v, T* out,
    int Lq, int Lk, int D, float scale) {
  const int row = blockIdx.x;  // flattened (B,H,Lq) query row
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = blockDim.x >> 5;  // fixed at four for the launcher
  constexpr unsigned FULL = 0xffffffffu;

  const T* qrow = q + (int64_t)row * D;
  const int64_t bh = row / Lq;
  const T* kbase = k + bh * (int64_t)Lk * D;
  const T* vbase = v + bh * (int64_t)Lk * D;

  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += blockDim.x) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  // Each warp walks every nwarp-th key and maintains its own online-softmax
  // numerator/denominator. m and l are intentionally replicated across a
  // warp; each lane owns only values d=lane, lane+32, ... .
  // APA-MF2.1 item 2: running max starts at -inf (was -3.0e38f; a fp32 score below it
  // gave weight 0 to every key). APA-MF2.2 (re-review N1): Lk >= 1 does NOT make every
  // score finite -- finite operands can overflow to a -inf score (fp32 1e20 * -1e20; a
  // huge scale). The per-key step below is therefore guarded (FlashAttention-2 Check_inf):
  // while the running max is still -inf, the exponent reference is 0, so corr and w are
  // exp(-inf) = 0, never exp(-inf - -inf) = NaN. Whenever the row has a finite score,
  // gmax is finite and a -inf-only or empty warp merges with rescale exp(-inf - gmax) = 0.
  // A fully blocked row (every score -inf) is handled in the merge below (Amendment 1).
  float m = -INFINITY;
  float l = 0.f;
  constexpr int ACCN = (DMAX + 31) / 32;
  float acc[ACCN];
  #pragma unroll
  for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;

  for (int j = warp; j < Lk; j += nwarp) {
    const T* kj = kbase + (int64_t)j * D;
    float dot = 0.f;
    for (int d = lane; d < D; d += 32) dot += qsh[d] * ld<T>(kj, d);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(FULL, dot, off);
    const float score = __shfl_sync(FULL, dot, 0) * scale;

    const float m_new = fmaxf(m, score);
    // APA-MF2.2 (N1) guard: m_new == -inf only while every score seen so far is -inf
    // (then m == -inf too); reference 0 gives corr = w = 0 with l, acc still 0. Any
    // finite m_new is used unchanged, so finite rows keep the exact MF2/fd32b6d bytes.
    // Prior art: FlashAttention-2 (Dao 2023) softmax rescale "max == -inf ? 0 : max"
    // (Check_inf); Milakov & Gimelshein (2018) online normalizer. Unverified -- lead to
    // check. Taken: the guard; mine: its placement in this warp-streaming recurrence.
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float corr = expf(m - m_ref);
    const float w = expf(score - m_ref);
    l = l * corr + w;
    const T* vj = vbase + (int64_t)j * D;
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      const int d = lane + dl * 32;
      if (d < D) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
    }
    m = m_new;
  }

  // Merge the four warp-local online-softmax partials. Only lane zero owns
  // each warp's m/l state; output accumulators are already lane-disjoint.
  __shared__ float red[128];
  red[tid] = lane == 0 ? m : -INFINITY;  // APA-MF2.1: max identity (was -3.0e38f)
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  const float gmax = red[0];
  // red[] is immediately reused for the denominator reduction.  Every warp
  // must finish loading the max before thread 0 can overwrite red[0]; without
  // this barrier, later warps can use warp 0's scaled denominator as gmax.
  __syncthreads();
  // APA-MF2.2 Amendment 1 (item 3): a fully blocked row (every score -inf) has gmax == -inf
  // and every warp m == -inf, l == 0, acc == 0; expf(-inf - -inf) would be NaN. Reference 0
  // gives rescale = 0, the guarded normalizer below gives inv_denom = 0 and the output is 0
  // -- fd32b6d's value for that row (its -3.0e38f start gave gmax = -3e38, l = 0 -> 0).
  // Any finite gmax is used unchanged (MF2.2 bytes). Prior art: FlashAttention-2 (Dao 2023)
  // combine/Check_inf guard (max == -inf -> 0); unverified -- lead to check. Mine: placement.
  const float g_ref = gmax == -INFINITY ? 0.f : gmax;
  const float rescale = expf(m - g_ref);

  red[tid] = lane == 0 ? l * rescale : 0.f;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float inv_denom = red[0] > 0.f ? 1.f / red[0] : 0.f;

  __shared__ float partial[4][DMAX];
  #pragma unroll
  for (int dl = 0; dl < ACCN; ++dl) {
    const int d = lane + dl * 32;
    if (d < D) partial[warp][d] = acc[dl] * rescale;
  }
  __syncthreads();

  T* outrow = out + (int64_t)row * D;
  for (int d = tid; d < D; d += blockDim.x) {
    float total = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) total += partial[w][d];
    st<T>(outrow, d, total * inv_denom);
  }
}

// EXP-APA-3 Q-tile dispatch hook; defined after the qtile kernels below
// (same anonymous namespace). Returns true when the Q-tiled path handled
// the call (fp16, D <= 64, TC_ATTN_QTILE != 0).
bool qtile_launch_sdpa(const NDArray& q, const NDArray& k, const NDArray& v,
                       NDArray& out, int Lq, int Lk, int D, float scale);
}  // namespace

NDArray fused_sdpa_noncausal(const NDArray& q, const NDArray& k,
                             const NDArray& v, float scale) {
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4)
    throw std::runtime_error("fused_sdpa_noncausal expects q/k/v rank 4");
  if (q.dtype != k.dtype || q.dtype != v.dtype)
    throw std::runtime_error("fused_sdpa_noncausal dtype mismatch");
  if (q.device.type != k.device.type || q.device.index != k.device.index ||
      q.device.type != v.device.type || q.device.index != v.device.index)
    throw std::runtime_error("fused_sdpa_noncausal device mismatch");
  if (q.dtype != DType::Float16 && q.dtype != DType::Float32)
    throw std::runtime_error("fused_sdpa_noncausal supports float16/float32 only");

  const int64_t B = q.shape[0], H = q.shape[1];
  const int64_t Lq64 = q.shape[2], D64 = q.shape[3], Lk64 = k.shape[2];
  if (k.shape[0] != B || v.shape[0] != B || k.shape[1] != H || v.shape[1] != H ||
      k.shape[3] != D64 || v.shape[2] != Lk64 || v.shape[3] != D64)
    throw std::runtime_error("fused_sdpa_noncausal shape mismatch");
  if (D64 <= 0 || D64 > 128)
    throw std::runtime_error("fused_sdpa_noncausal requires 1 <= head_dim <= 128");
  if (Lq64 < 0 || Lk64 <= 0)
    throw std::runtime_error("fused_sdpa_noncausal requires non-empty key sequence");
  const int64_t rows64 = B * H * Lq64;
  if (rows64 > std::numeric_limits<int>::max() || Lq64 > std::numeric_limits<int>::max() ||
      Lk64 > std::numeric_limits<int>::max())
    throw std::runtime_error("fused_sdpa_noncausal shape exceeds CUDA launch range");

  NDArray out(q.shape, q.dtype, q.device);
  if (rows64 == 0) return out;
  const int rows = (int)rows64;
  const int Lq = (int)Lq64;
  const int Lk = (int)Lk64;
  const int D = (int)D64;
  // EXP-APA-3: Q-tiled K/V-reuse skeleton for the fp16 production shapes;
  // fp32 keeps the streaming skeleton (registered 1.3e-8 fp32 class).
  if (qtile_launch_sdpa(q, k, v, out, Lq, Lk, D, scale)) return out;
  constexpr int threads = 128;
  DISPATCH_FLOAT(q.dtype, T, {
    if (D <= 64) {
      require_cuda_storage("fused_sdpa_noncausal", {{"q", &q}, {"k", &k}, {"v", &v}, {"out", &out}});
      fused_sdpa_noncausal_kernel<T, 64><<<rows, threads>>>(
          static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
          static_cast<T*>(v.data_ptr()), static_cast<T*>(out.data_ptr()),
          Lq, Lk, D, scale);
    } else {
      require_cuda_storage("fused_sdpa_noncausal", {{"q", &q}, {"k", &k}, {"v", &v}, {"out", &out}});
      fused_sdpa_noncausal_kernel<T, 128><<<rows, threads>>>(
          static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
          static_cast<T*>(v.data_ptr()), static_cast<T*>(out.data_ptr()),
          Lq, Lk, D, scale);
    }
  });
  cuda_check_last("fused_sdpa_noncausal");
  return out;
}

// ------------------------------------------- fused non-causal INT4-bulk APA
// EXP-APA-2 (HY3D DiT). Fuses the app-level "composed" APA chain
// (ColdCast hy3d_tc/apa.py, EXP-APA-1) into two kernels:
//
//   1. apa_int4_pack_kernel — per-key symmetric INT4 quantization of K,
//      ONE group per D<=128 key vector (EXP-APA-1's convention: D=64 < the
//      engine affine group_size 128 -> a single group). The grid mirrors the
//      composed instrument BIT FOR BIT: amax over |k| in fp32, scale =
//      amax * (float)(1.0/7.0), zero-guarded to 1.0, codes =
//      clamp(roundf(x * (1.f/scale)), -7, 7)  — roundf (U_ROUND) and
//      reciprocal-MULTIPLY, exactly like the app's
//      (kf * safe_scale.reciprocal()).round().clamp(-qmax, qmax).
//      NOTE: this is intentionally NOT kv_int4_pack's symmetric-8 grid
//      (scale=amax/8, lrintf, divide, +8 offset) — EXP-APA-1 registered the
//      symmetric-7 grid and its semantics are settled; do not re-litigate.
//      Codes are stored biased (+7 -> [0,14]) two per byte (even element ->
//      low nibble), per-key scale in fp32.
//
//   2. apa_int4_sdpa_noncausal_kernel — one block per (b,h,query) row, four
//      warps, warp-cooperative key streaming (the apa_selective_kernel A5
//      pattern) with the fused_sdpa_noncausal online-softmax merge:
//        pass 1: bulk scores from the PACKED INT4 K (in-register dequant,
//                dq rounded to T so values equal the composed fp16 kq
//                tensor), accumulating sum/sumsq of |bulk| for the engine's
//                registered Gaussian-quantile threshold
//                thr = mean + z * std (APA paper 2.1 step 2, population
//                variance / ddof=0 like ops::var).
//        pass 2: re-walk keys (recompute-not-store, the apa_selective
//                choice: ~2.3 KB shared/block instead of a 17.8 KB bulk-
//                score cache, keeping occupancy), refine keys with
//                |bulk| >= thr by an exact full-precision K dot
//                (mix_scores_kernel semantics: out = refine ? exact : bulk,
//                nothing dropped), stream the blended score through the
//                online softmax and accumulate V (full precision) —
//                denominator exact over ALL keys.
//      No Lq x Lk score/weight/mask tensor ever exists in global memory.
//
// fp16 parity with the composed path (the K-EQ gate class): when T is
// __half and r < 1, bulk and refined scores are rounded to fp16 before the
// threshold test / blend / softmax, mirroring the fp16 GEMM-output tensors
// the composed chain feeds to where()/softmax(). With refine_all (r >= 1)
// there is no bulk pass and scores stay fp32 — the kernel then IS the
// fused_sdpa_noncausal math (the K-SDPA gate class, 3643efe: fp32 <=1.3e-8,
// fp16 <=3.8e-6 vs blocked fp32 reference at DiT shapes). expf (not __expf)
// keeps softmax parity with U_EXP.
//
// THE THRESHOLD IS AN fp16 LADDER, OVERFLOW INCLUDED (EXP-APA-2 finding).
// The composed chain computes thr = mean + z*std through ENGINE OPS on fp16
// tensors: reduce_sum stores the RAW ROW SUM as fp16 BEFORE mul_scalar's
// 1/cnt — at the DiT single-stream sites sum(|bulk|) exceeds 65504 for many
// rows (measured: 207/142144 rows at the first single block, 108129/142144
// at the last), the fp16 sum saturates to +inf, thr becomes +inf and those
// rows refine NOTHING (pure bulk INT4 attention). A "better" fp32 threshold
// is NOT parity: a 1-ulp thr16 shift alone moves the output rel-fro by up
// to 1.6e-1 at the last single block (scores ~361 +/- 0.6 live on a 0.25-
// step fp16 lattice, so the mask is lattice-tie dominated), and the naive
// fp32 sumsq - mean^2 form is catastrophically cancelled there (4862 rows
// with negative variance; realized refine 0.22 vs composed 0.16). So for
// __half inputs pass 1 replicates the composed value ladder exactly:
//   sum16   = f2h(fp32-tree-sum of |bulk16|)         (reduce_sum output)
//   mean16  = f2h(h2f(sum16) * (float)(1.0/cnt))     (mul_scalar)
//   d16_j   = f2h(|bulk16_j| - h2f(mean16))          (sub)
//   dd16_j  = f2h(h2f(d16_j)^2)                      (mul)
//   var16   = f2h(h2f(f2h(fp32-tree-sum dd)) * inv)  (reduce_sum+mul_scalar)
//   std16   = f2h(sqrtf(h2f(var16)))                 (sqrt)
//   sz16    = f2h(h2f(std16) * zthr)                 (mul_scalar z)
//   thr     = h2f(f2h(h2f(mean16) + h2f(sz16)))      (add)
// The only remaining nondeterminism vs the engine is fp32 SUM ORDER (tree
// here vs sequential-per-row there), which flips an f2h rounding with
// probability ~3e-4/row and costs ~1e-4 rel-fro (measured estimate) — the
// gate's reduction-order slack. float32 inputs keep the pure fp32 two-sweep
// (composed fp32 has no rounding ladder and fp32 sums cannot overflow here).
// Bulk scores are cached in dynamic shared memory ((Lk)*sizeof(T), capped in
// the launcher), so keys are packed-INT4-read ONCE and pass 2 re-reads only
// the cache plus full-precision K rows for refined keys.
namespace {

constexpr float kApaInt4InvQmax = (float)(1.0 / 7.0);  // matches ew_scalar's (float) cast

class ApaDfStageTimer {
 public:
  explicit ApaDfStageTimer(float* accumulator) : accumulator_(accumulator) {
    if (!accumulator_) return;
    if (cudaEventCreate(&start_) != cudaSuccess ||
        cudaEventCreate(&stop_) != cudaSuccess)
      throw_after_consuming("APAMQ-DF1 cudaEventCreate failed");
    if (cudaEventRecord(start_) != cudaSuccess)
      throw_after_consuming("APAMQ-DF1 cudaEventRecord(start) failed");
  }
  void finish() {
    if (!accumulator_ || finished_) return;
    if (cudaEventRecord(stop_) != cudaSuccess ||
        cudaEventSynchronize(stop_) != cudaSuccess)
      throw_after_consuming("APAMQ-DF1 CUDA event completion failed");
    float value = 0.f;
    if (cudaEventElapsedTime(&value, start_, stop_) != cudaSuccess)
      throw_after_consuming("APAMQ-DF1 cudaEventElapsedTime failed");
    *accumulator_ += value;
    finished_ = true;
  }
  // ENG8A-F1 R-F3. Prior art: the CUDA Runtime error model (cudaGetLastError returns and resets); ENG8-A R-A3.
  ~ApaDfStageTimer() {
    if (start_ && cudaEventDestroy(start_) != cudaSuccess) cudaGetLastError();
    if (stop_ && cudaEventDestroy(stop_) != cudaSuccess) cudaGetLastError();
  }

 private:
  float* accumulator_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
  bool finished_ = false;
};

template <typename T>
__global__ void apa_int4_pack_kernel(const T* __restrict__ k,
                                     uint8_t* __restrict__ codes,
                                     float* __restrict__ kscale,
                                     int64_t nkeys, int D) {
  // One warp per key vector; lanes stride the packed bytes (element pairs).
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t key = (int64_t)blockIdx.x * (blockDim.x >> 5) + warp;
  constexpr unsigned FULL = 0xffffffffu;
  if (key >= nkeys) return;
  const T* krow = k + key * D;

  float amax = 0.f;
  for (int d = lane; d < D; d += 32) amax = fmaxf(amax, fabsf(ld<T>(krow, d)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_down_sync(FULL, amax, off));
  amax = __shfl_sync(FULL, amax, 0);

  const float scale = amax * kApaInt4InvQmax;
  const float safe = scale > 0.f ? scale : 1.f;   // composed: where(scale>0, scale, 1)
  const float recip = 1.f / safe;                 // composed: safe_scale.reciprocal()
  const int half_d = (D + 1) >> 1;
  for (int b = lane; b < half_d; b += 32) {
    const float x0 = ld<T>(krow, 2 * b);
    const float x1 = (2 * b + 1 < D) ? ld<T>(krow, 2 * b + 1) : 0.f;
    float c0 = roundf(x0 * recip);                // U_ROUND == roundf
    float c1 = roundf(x1 * recip);
    c0 = c0 < -7.f ? -7.f : (c0 > 7.f ? 7.f : c0);
    c1 = c1 < -7.f ? -7.f : (c1 > 7.f ? 7.f : c1);
    const int q0 = (int)c0 + 7;                   // biased nibble [0,14]
    const int q1 = (int)c1 + 7;
    codes[key * half_d + b] = (uint8_t)((q1 << 4) | q0);
  }
  if (lane == 0) kscale[key] = safe;
}

// V1 append packer.  Source K may be a growing [B,KV,S,D] view while the
// destination is capacity-strided persistent storage.  Every launch touches
// only [row0,row0+nrows) for every batch/KV-head pair.
template <typename T>
__global__ void apa_int4_pack_rows_kernel(
    const T* __restrict__ k, uint8_t* __restrict__ codes,
    float* __restrict__ kscale, int64_t batch_kv, int src_s, int dst_s,
    int row0, int nrows, int D) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t logical = (int64_t)blockIdx.x * (blockDim.x >> 5) + warp;
  const int64_t total = batch_kv * nrows;
  constexpr unsigned FULL = 0xffffffffu;
  if (logical >= total) return;
  const int64_t kvbh = logical / nrows;
  const int row = row0 + (int)(logical - kvbh * nrows);
  const T* krow = k + (kvbh * src_s + row) * D;
  const int half_d = (D + 1) >> 1;
  uint8_t* crow = codes + (kvbh * dst_s + row) * half_d;

  float amax = 0.f;
  for (int d = lane; d < D; d += 32)
    amax = fmaxf(amax, fabsf(ld<T>(krow, d)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_down_sync(FULL, amax, off));
  amax = __shfl_sync(FULL, amax, 0);
  const float scale = amax * kApaInt4InvQmax;
  const float safe = scale > 0.f ? scale : 1.f;
  const float recip = 1.f / safe;
  for (int b = lane; b < half_d; b += 32) {
    const float x0 = ld<T>(krow, 2 * b);
    const float x1 = 2 * b + 1 < D ? ld<T>(krow, 2 * b + 1) : 0.f;
    // Keep F-A1's round-away-from-zero `roundf` convention.  The F-A2 int8-Q
    // lesson is that changing this tie rule silently changes the integer bulk
    // operating point; V1 is storage-only and must not do that.
    float c0 = roundf(x0 * recip);
    float c1 = roundf(x1 * recip);
    c0 = c0 < -7.f ? -7.f : (c0 > 7.f ? 7.f : c0);
    c1 = c1 < -7.f ? -7.f : (c1 > 7.f ? 7.f : c1);
    crow[b] = (uint8_t)((((int)c1 + 7) << 4) | ((int)c0 + 7));
  }
  if (lane == 0) kscale[kvbh * dst_s + row] = safe;
}

// In-register dequant of one packed byte -> two bulk-K values. For __half
// inputs the composed instrument materializes dq K as an fp16 tensor
// (dq.astype(input_dtype)); rounding through __float2half reproduces those
// exact values so the bulk dot walks the same numbers.
template <typename T>
__device__ __forceinline__ void apa_int4_dequant2(uint8_t byte, float safe,
                                                  float& dq0, float& dq1) {
  const float c0 = (float)((int)(byte & 0xF) - 7);
  const float c1 = (float)((int)(byte >> 4) - 7);
  dq0 = c0 * safe;
  dq1 = c1 * safe;
  if constexpr (std::is_same<T, __half>::value) {
    dq0 = __half2float(__float2half(dq0));
    dq1 = __half2float(__float2half(dq1));
  }
}

// F-A1 causal/selective INT4 helpers.  Unlike the EXP-APA-2 fp16 composed
// path, selective attention keeps its established fp32 score/statistics
// semantics: packed codes are dequantized in registers and accumulated in
// fp32 for every input dtype.  This deliberately does not use EXP-APA-2's
// fp16 materialization-rounding special case in apa_int4_dequant2.
template <typename T>
__device__ __forceinline__ float apa_selective_int4_dot_warp(
    const float* __restrict__ qsh, const uint8_t* __restrict__ cj,
    float safe, int D) {
  constexpr unsigned FULL = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const int packed_d = (D + 1) >> 1;
  float dot = 0.f;
  for (int b = lane; b < packed_d; b += 32) {
    const uint8_t byte = cj[b];
    const float dq0 = (float)((int)(byte & 0xF) - 7) * safe;
    const float dq1 = (float)((int)(byte >> 4) - 7) * safe;
    dot += qsh[2 * b] * dq0;
    if (2 * b + 1 < D) dot += qsh[2 * b + 1] * dq1;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    dot += __shfl_down_sync(FULL, dot, off);
  return __shfl_sync(FULL, dot, 0);
}

template <typename T>
__device__ __forceinline__ float apa_selective_int4_dot_serial(
    const float* __restrict__ qsh, const uint8_t* __restrict__ cj,
    float safe, int D) {
  const int packed_d = (D + 1) >> 1;
  float dot = 0.f;
  for (int b = 0; b < packed_d; ++b) {
    const uint8_t byte = cj[b];
    const float dq0 = (float)((int)(byte & 0xF) - 7) * safe;
    const float dq1 = (float)((int)(byte >> 4) - 7) * safe;
    dot += qsh[2 * b] * dq0;
    if (2 * b + 1 < D) dot += qsh[2 * b + 1] * dq1;
  }
  return dot;
}

template <typename T>
__device__ __forceinline__ float apa_selective_exact_dot_warp(
    const float* __restrict__ qsh, const T* __restrict__ kj, int D) {
  constexpr unsigned FULL = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  float dot = 0.f;
  for (int d = lane; d < D; d += 32) dot += qsh[d] * ld<T>(kj, d);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    dot += __shfl_down_sync(FULL, dot, off);
  return __shfl_sync(FULL, dot, 0);
}

template <typename T>
__device__ __forceinline__ float apa_selective_exact_dot_serial(
    const float* __restrict__ qsh, const T* __restrict__ kj, int D) {
  float dot = 0.f;
  for (int d = 0; d < D; ++d) dot += qsh[d] * ld<T>(kj, d);
  return dot;
}

// One-block-per-query F-A1 path.  This is the selective family's existing
// WCOOP/per-thread algorithm with kq reads replaced by transient packed-code
// reads.  Pass 1 computes population mean/variance of |bulk*scale|; pass 2
// keeps every key, replacing only selected bulk scores with exact-K scores.
template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_int4_kernel(
    const T* q, const T* k, const uint8_t* codes, const float* kscale,
    const T* v, T* out, int B, int H, int L, int S, int D, int VD,
    float scale, float zthr, int is_causal, int KVH, int group,
    int packed_d, int code_s) {
  const int row = blockIdx.x;
  const int i = row % L;
  const int bh = row / L;
  const int b = bh / H;
  const int h = bh % H;
  const int kv_h = h / group;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = nt >> 5;
  constexpr unsigned FULL = 0xffffffffu;

  const T* qrow = q + (int64_t)row * D;
  const int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const uint8_t* cbase = codes + kvbh * code_s * packed_d;
  const float* sbase = kscale + kvbh * code_s;
  const T* vbase = v + kvbh * S * VD;
  const int s_max = is_causal ? ((S - L) + i + 1) : S;

  __shared__ float qsh[DMAX];
  __shared__ float red[256];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const float dot = apa_selective_int4_dot_warp<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D);
      const float a = fabsf(dot * scale);
      sum += a;
      sumsq += a * a;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const float dot = apa_selective_int4_dot_serial<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D);
      const float a = fabsf(dot * scale);
      sum += a;
      sumsq += a * a;
    }
  }
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float total = red[0];
  __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float total_sq = red[0];
  __syncthreads();
  const float mean = total / (float)s_max;
  const float var = total_sq / (float)s_max - mean * mean;
  const float thr = mean + zthr * sqrtf(fmaxf(var, 0.f));

  float m = -1e30f, l = 0.f;
  constexpr int ACCN = WCOOP ? ((DMAX + 31) / 32) : DMAX;
  float acc[ACCN];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;
  } else {
    for (int d = 0; d < VD; ++d) acc[d] = 0.f;
  }

  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      float bulk = apa_selective_int4_dot_warp<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D) * scale;
      float score = bulk;
      if (fabsf(bulk) >= thr)
        score = apa_selective_exact_dot_warp<T>(
            qsh, kbase + (int64_t)j * D, D) * scale;
      const float m_new = fmaxf(m, score);
      const float corr = __expf(m - m_new);
      const float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) {
        const int d = lane + dl * 32;
        if (d < VD) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
      }
      m = m_new;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      float bulk = apa_selective_int4_dot_serial<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D) * scale;
      float score = bulk;
      if (fabsf(bulk) >= thr)
        score = apa_selective_exact_dot_serial<T>(
            qsh, kbase + (int64_t)j * D, D) * scale;
      const float m_new = fmaxf(m, score);
      const float corr = __expf(m - m_new);
      const float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      for (int d = 0; d < VD; ++d)
        acc[d] = acc[d] * corr + w * ld<T>(vj, d);
      m = m_new;
    }
  }

  red[tid] = m;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  const float gmax = red[0];
  __syncthreads();
  const float rescale = __expf(m - gmax);
  red[tid] = (WCOOP && lane != 0) ? 0.f : l * rescale;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float denom = red[0];
  __syncthreads();

  __shared__ float wpart[4][DMAX];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      const int d = lane + dl * 32;
      if (d < VD) wpart[warp][d] = acc[dl] * rescale;
    }
  } else {
    for (int d = 0; d < VD; ++d) {
      float val = acc[d] * rescale;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(FULL, val, off);
      if (lane == 0) wpart[warp][d] = val;
    }
  }
  __syncthreads();
  T* orow = out + (int64_t)row * VD;
  const float inv = denom > 0.f ? 1.f / denom : 0.f;
  for (int d = tid; d < VD; d += nt) {
    float value = 0.f;
    for (int w = 0; w < nwarp; ++w) value += wpart[w][d];
    st<T>(orow, d, value * inv);
  }
}

// DF2 V4 stats stage 1a: one exact sum/sumsq partial per (query row, key
// partition). V2 optionally writes each fp32 bulk score while the packed K
// bytes are resident, so the later split stage never rereads packed K.
template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_int4_stats_splitk_kernel(
    const T* q, const uint8_t* codes, const float* kscale,
    float* partial_sum, float* partial_sumsq, float* bulk_cache,
    int B, int H, int L, int S, int D, float scale, int is_causal, int KVH,
    int group, int packed_d, int code_s, int stats_parts,
    int stats_part_keys) {
  const int row = blockIdx.x;
  const int part = blockIdx.y;
  const int i = row % L;
  const int bh = row / L;
  const int b = bh / H;
  const int h = bh % H;
  const int kv_h = h / group;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = nt >> 5;
  const int s_max = is_causal ? ((S - L) + i + 1) : S;
  const int j0 = part * stats_part_keys;
  const int j1 = min(s_max, j0 + stats_part_keys);
  const int64_t partial_idx = (int64_t)row * stats_parts + part;
  const T* qrow = q + (int64_t)row * D;
  const int64_t kvbh = (int64_t)b * KVH + kv_h;
  const uint8_t* cbase = codes + kvbh * code_s * packed_d;
  const float* sbase = kscale + kvbh * code_s;
  __shared__ float qsh[DMAX];
  __shared__ float red[256];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = j0 + warp; j < j1; j += nwarp) {
      const float bulk = apa_selective_int4_dot_warp<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D) * scale;
      if (bulk_cache && lane == 0)
        bulk_cache[(int64_t)row * S + j] = bulk;
      const float a = fabsf(bulk);
      sum += a;
      sumsq += a * a;
    }
  } else {
    for (int j = j0 + tid; j < j1; j += nt) {
      const float bulk = apa_selective_int4_dot_serial<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D) * scale;
      if (bulk_cache) bulk_cache[(int64_t)row * S + j] = bulk;
      const float a = fabsf(bulk);
      sum += a;
      sumsq += a * a;
    }
  }
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  if (tid == 0) partial_sum[partial_idx] = red[0];
  __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  if (tid == 0) partial_sumsq[partial_idx] = red[0];
}

// DF2 V4 stats stage 1b: tiny per-row reduction of the partition partials.
// This is the only new fp32 association boundary versus monolithic stats.
__global__ void apa_selective_int4_stats_reduce_kernel(
    const float* partial_sum, const float* partial_sumsq, float* thr_out,
    int L, int S, float zthr, int is_causal, int stats_parts) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int i = row % L;
  const int s_max = is_causal ? ((S - L) + i + 1) : S;
  const int64_t base = (int64_t)row * stats_parts;
  __shared__ float red[256];
  float sum = 0.f;
  for (int p = tid; p < stats_parts; p += blockDim.x)
    sum += partial_sum[base + p];
  red[tid] = sum;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float total = red[0];
  __syncthreads();
  sum = 0.f;
  for (int p = tid; p < stats_parts; p += blockDim.x)
    sum += partial_sumsq[base + p];
  red[tid] = sum;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    const float mean = total / (float)s_max;
    const float var = red[0] / (float)s_max - mean * mean;
    thr_out[row] = mean + zthr * sqrtf(fmaxf(var, 0.f));
  }
}

// DF1 monolithic stats stage: same full-range population statistics as the
// original one-block-per-query kernel. Retained as the V4-off oracle.
template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_int4_stats_kernel(
    const T* q, const uint8_t* codes, const float* kscale, float* thr_out,
    float* bulk_cache,
    int B, int H, int L, int S, int D, float scale, float zthr,
    int is_causal, int KVH, int group, int packed_d, int code_s) {
  const int row = blockIdx.x;
  const int i = row % L;
  const int bh = row / L;
  const int b = bh / H;
  const int h = bh % H;
  const int kv_h = h / group;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = nt >> 5;
  const T* qrow = q + (int64_t)row * D;
  const int64_t kvbh = (int64_t)b * KVH + kv_h;
  const uint8_t* cbase = codes + kvbh * code_s * packed_d;
  const float* sbase = kscale + kvbh * code_s;
  const int s_max = is_causal ? ((S - L) + i + 1) : S;
  __shared__ float qsh[DMAX];
  __shared__ float red[256];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  float sum = 0.f, sumsq = 0.f;
  if constexpr (WCOOP) {
    for (int j = warp; j < s_max; j += nwarp) {
      const float dot = apa_selective_int4_dot_warp<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D);
      const float bulk = dot * scale;
      if (bulk_cache && lane == 0) bulk_cache[(int64_t)row * S + j] = bulk;
      const float a = fabsf(bulk);
      sum += a;
      sumsq += a * a;
    }
  } else {
    for (int j = tid; j < s_max; j += nt) {
      const float dot = apa_selective_int4_dot_serial<T>(
          qsh, cbase + (int64_t)j * packed_d, sbase[j], D);
      const float bulk = dot * scale;
      if (bulk_cache) bulk_cache[(int64_t)row * S + j] = bulk;
      const float a = fabsf(bulk);
      sum += a;
      sumsq += a * a;
    }
  }
  red[tid] = (WCOOP && lane != 0) ? 0.f : sum;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float total = red[0];
  __syncthreads();
  red[tid] = (WCOOP && lane != 0) ? 0.f : sumsq;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    const float mean = total / (float)s_max;
    const float var = red[0] / (float)s_max - mean * mean;
    thr_out[row] = mean + zthr * sqrtf(fmaxf(var, 0.f));
  }
}

// Split-K stage 2: one online-softmax partial per key partition.  The common
// apa_selective_merge_kernel performs stage 3, so its storage and merge order
// remain identical to the established bf16-kq decode family.
template <typename T, int DMAX, bool WCOOP>
__global__ void apa_selective_int4_split_kernel(
    const T* q, const T* k, const uint8_t* codes, const float* kscale,
    const T* v, const float* thr_in, const float* bulk_cache,
    float* part_m, float* part_l,
    float* part_acc, int B, int H, int L, int S, int D, int VD, float scale,
    int is_causal, int KVH, int group, int packed_d, int code_s,
    int num_parts, int part_keys) {
  const int row = blockIdx.x;
  const int part = blockIdx.y;
  const int i = row % L;
  const int bh = row / L;
  const int b = bh / H;
  const int h = bh % H;
  const int kv_h = h / group;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = nt >> 5;
  constexpr unsigned FULL = 0xffffffffu;
  const int s_max = is_causal ? ((S - L) + i + 1) : S;
  const int j0 = part * part_keys;
  const int j1 = min(s_max, j0 + part_keys);
  const int64_t part_row = (int64_t)row * num_parts + part;
  float* pacc = part_acc + part_row * VD;
  if (j0 >= j1) {
    if (tid == 0) {
      part_m[part_row] = -1e30f;
      part_l[part_row] = 0.f;
    }
    for (int d = tid; d < VD; d += nt) pacc[d] = 0.f;
    return;
  }

  const T* qrow = q + (int64_t)row * D;
  const int64_t kvbh = (int64_t)b * KVH + kv_h;
  const T* kbase = k + kvbh * S * D;
  const uint8_t* cbase = codes + kvbh * code_s * packed_d;
  const float* sbase = kscale + kvbh * code_s;
  const T* vbase = v + kvbh * S * VD;
  const float thr = thr_in[row];
  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += nt) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  float m = -1e30f, l = 0.f;
  constexpr int ACCN = WCOOP ? ((DMAX + 31) / 32) : DMAX;
  float acc[ACCN];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;
  } else {
    for (int d = 0; d < VD; ++d) acc[d] = 0.f;
  }

  if constexpr (WCOOP) {
    for (int j = j0 + warp; j < j1; j += nwarp) {
      float bulk = bulk_cache ? bulk_cache[(int64_t)row * S + j]
                              : apa_selective_int4_dot_warp<T>(
                                    qsh, cbase + (int64_t)j * packed_d,
                                    sbase[j], D) * scale;
      float score = bulk;
      if (fabsf(bulk) >= thr)
        score = apa_selective_exact_dot_warp<T>(
            qsh, kbase + (int64_t)j * D, D) * scale;
      const float m_new = fmaxf(m, score);
      const float corr = __expf(m - m_new);
      const float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      #pragma unroll
      for (int dl = 0; dl < ACCN; ++dl) {
        const int d = lane + dl * 32;
        if (d < VD) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
      }
      m = m_new;
    }
  } else {
    for (int j = j0 + tid; j < j1; j += nt) {
      float bulk = bulk_cache ? bulk_cache[(int64_t)row * S + j]
                              : apa_selective_int4_dot_serial<T>(
                                    qsh, cbase + (int64_t)j * packed_d,
                                    sbase[j], D) * scale;
      float score = bulk;
      if (fabsf(bulk) >= thr)
        score = apa_selective_exact_dot_serial<T>(
            qsh, kbase + (int64_t)j * D, D) * scale;
      const float m_new = fmaxf(m, score);
      const float corr = __expf(m - m_new);
      const float w = __expf(score - m_new);
      l = l * corr + w;
      const T* vj = vbase + (int64_t)j * VD;
      for (int d = 0; d < VD; ++d)
        acc[d] = acc[d] * corr + w * ld<T>(vj, d);
      m = m_new;
    }
  }

  __shared__ float red[256];
  red[tid] = m;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  const float pmax = red[0];
  __syncthreads();
  const float rescale = __expf(m - pmax);
  red[tid] = (WCOOP && lane != 0) ? 0.f : l * rescale;
  __syncthreads();
  for (int off = nt / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float pl = red[0];
  __syncthreads();
  __shared__ float wpart[4][DMAX];
  if constexpr (WCOOP) {
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      const int d = lane + dl * 32;
      if (d < VD) wpart[warp][d] = acc[dl] * rescale;
    }
  } else {
    for (int d = 0; d < VD; ++d) {
      float val = acc[d] * rescale;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(FULL, val, off);
      if (lane == 0) wpart[warp][d] = val;
    }
  }
  __syncthreads();
  for (int d = tid; d < VD; d += nt) {
    float value = 0.f;
    for (int w = 0; w < nwarp; ++w) value += wpart[w][d];
    pacc[d] = value;
  }
  if (tid == 0) {
    part_m[part_row] = pmax;
    part_l[part_row] = pl;
  }
}

template <typename T>
static NDArray apa_selective_int4_splitk_dispatch(
    const NDArray& q, const NDArray& k, const NDArray& codes,
    const NDArray& kscales, const NDArray& v, float scale, float zthr,
    bool is_causal, int B, int H, int L, int S, int D, int VD, int KVH,
    int group, int cap, int packed_d, int code_s, float* stage_ms) {
  const int rows = B * H * L;
  const bool cache_bulk = apa_df_env_enabled("TC_APAMQ_DF_V2");
  const bool split_stats = apa_df_env_enabled("TC_APAMQ_DF_V4");
  const ApaInt4StageLayout layout = apa_int4_stage_layout(
      "apa_selective_int4", rows, S, apa_df_env_enabled("TC_APAMQ_DF_V3"), cache_bulk,
      split_stats);
  checked_split_parts("apa_selective_int4", "split-K part count", layout.split_parts);
  if (split_stats) checked_split_parts("apa_selective_int4", "split stats part count", layout.stats_parts);
  NDArray out({(int64_t)B, (int64_t)H, (int64_t)L, (int64_t)VD},
              q.dtype, q.device);
  NDArray thr_ws({(int64_t)rows}, DType::Float32, q.device);
  NDArray part_m({(int64_t)rows * layout.split_parts},
                 DType::Float32, q.device);
  NDArray part_l({(int64_t)rows * layout.split_parts},
                 DType::Float32, q.device);
  NDArray part_acc({(int64_t)rows * layout.split_parts * VD},
                   DType::Float32, q.device);
  NDArray stats_sum_ws, stats_sumsq_ws;
  if (split_stats) {
    stats_sum_ws = NDArray({(int64_t)rows * layout.stats_parts},
                           DType::Float32, q.device);
    stats_sumsq_ws = NDArray({(int64_t)rows * layout.stats_parts},
                             DType::Float32, q.device);
  }
  NDArray bulk_ws;
  if (cache_bulk)
    bulk_ws = NDArray({(int64_t)rows * S}, DType::Float32, q.device);
  constexpr int threads = 128;
  auto launch = [&](auto dmax_tag, auto wcoop_tag) {
    constexpr int DMAX = decltype(dmax_tag)::value;
    constexpr bool WCOOP = decltype(wcoop_tag)::value;
    ApaDfStageTimer stats_timer(stage_ms ? &stage_ms[1] : nullptr);
    if (split_stats) {
      dim3 stats_grid((unsigned)rows, (unsigned)layout.stats_parts);
      require_cuda_storage("apa_selective_int4_splitk_stats_partials", {{"q", &q}, {"codes", &codes}, {"kscales", &kscales}, {"stats_sum_ws", &stats_sum_ws}, {"stats_sumsq_ws", &stats_sumsq_ws}, {"bulk_ws", cache_bulk ? &bulk_ws : nullptr}});
      apa_selective_int4_stats_splitk_kernel<T, DMAX, WCOOP>
          <<<stats_grid, threads>>>(
              static_cast<T*>(q.data_ptr()),
              static_cast<uint8_t*>(codes.data_ptr()),
              static_cast<float*>(kscales.data_ptr()),
              static_cast<float*>(stats_sum_ws.data_ptr()),
              static_cast<float*>(stats_sumsq_ws.data_ptr()),
              cache_bulk ? static_cast<float*>(bulk_ws.data_ptr()) : nullptr,
              B, H, L, S, D, scale, is_causal ? 1 : 0, KVH, group, packed_d,
              code_s, layout.stats_parts, layout.stats_part_keys);
      cuda_check_last("apa_selective_int4_splitk_stats_partials");
      require_cuda_storage("apa_selective_int4_splitk_stats_reduce", {{"stats_sum_ws", &stats_sum_ws}, {"stats_sumsq_ws", &stats_sumsq_ws}, {"thr_ws", &thr_ws}});
      apa_selective_int4_stats_reduce_kernel<<<rows, threads>>>(
          static_cast<float*>(stats_sum_ws.data_ptr()),
          static_cast<float*>(stats_sumsq_ws.data_ptr()),
          static_cast<float*>(thr_ws.data_ptr()), L, S, zthr,
          is_causal ? 1 : 0, layout.stats_parts);
      cuda_check_last("apa_selective_int4_splitk_stats_reduce");
    } else {
      require_cuda_storage("apa_selective_int4_monolithic_stats", {{"q", &q}, {"codes", &codes}, {"kscales", &kscales}, {"thr_ws", &thr_ws}, {"bulk_ws", cache_bulk ? &bulk_ws : nullptr}});
      apa_selective_int4_stats_kernel<T, DMAX, WCOOP><<<rows, threads>>>(
          static_cast<T*>(q.data_ptr()),
          static_cast<uint8_t*>(codes.data_ptr()),
          static_cast<float*>(kscales.data_ptr()),
          static_cast<float*>(thr_ws.data_ptr()),
          cache_bulk ? static_cast<float*>(bulk_ws.data_ptr()) : nullptr,
          B, H, L, S, D, scale, zthr, is_causal ? 1 : 0, KVH, group,
          packed_d, code_s);
      cuda_check_last("apa_selective_int4_monolithic_stats");
    }
    stats_timer.finish();
    dim3 grid((unsigned)rows, (unsigned)layout.split_parts);
    ApaDfStageTimer split_timer(stage_ms ? &stage_ms[2] : nullptr);
    require_cuda_storage("apa_selective_int4_splitk_split", {{"q", &q}, {"k", &k}, {"codes", &codes}, {"kscales", &kscales}, {"v", &v}, {"thr_ws", &thr_ws}, {"bulk_ws", cache_bulk ? &bulk_ws : nullptr}, {"part_m", &part_m}, {"part_l", &part_l}, {"part_acc", &part_acc}});
    apa_selective_int4_split_kernel<T, DMAX, WCOOP><<<grid, threads>>>(
        static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
        static_cast<uint8_t*>(codes.data_ptr()),
        static_cast<float*>(kscales.data_ptr()), static_cast<T*>(v.data_ptr()),
        static_cast<float*>(thr_ws.data_ptr()),
        cache_bulk ? static_cast<float*>(bulk_ws.data_ptr()) : nullptr,
        static_cast<float*>(part_m.data_ptr()),
        static_cast<float*>(part_l.data_ptr()),
        static_cast<float*>(part_acc.data_ptr()), B, H, L, S, D, VD, scale,
        is_causal ? 1 : 0, KVH, group, packed_d, code_s,
        layout.split_parts, layout.split_part_keys);
    cuda_check_last("apa_selective_int4_splitk_split");
    split_timer.finish();
    ApaDfStageTimer merge_timer(stage_ms ? &stage_ms[3] : nullptr);
    require_cuda_storage("apa_selective_int4_splitk_merge", {{"part_m", &part_m}, {"part_l", &part_l}, {"part_acc", &part_acc}, {"out", &out}});
    apa_selective_merge_kernel<T, DMAX><<<rows, threads>>>(
        static_cast<float*>(part_m.data_ptr()),
        static_cast<float*>(part_l.data_ptr()),
        static_cast<float*>(part_acc.data_ptr()), nullptr,
        static_cast<T*>(out.data_ptr()), H, VD, layout.split_parts, 0);
    cuda_check_last("apa_selective_int4_splitk_merge");
    merge_timer.finish();
  };
  if (cap <= 64)
    launch(std::integral_constant<int, 64>{}, std::false_type{});
  else if (cap <= 128)
    launch(std::integral_constant<int, 128>{}, std::true_type{});
  else if (cap <= 256)
    launch(std::integral_constant<int, 256>{}, std::true_type{});
  else
    launch(std::integral_constant<int, 512>{}, std::true_type{});
  return out;
}

template <typename T, int DMAX>
__global__ void apa_int4_sdpa_noncausal_kernel(
    const T* __restrict__ q, const T* __restrict__ k,
    const uint8_t* __restrict__ codes, const float* __restrict__ kscale,
    const T* __restrict__ v, T* __restrict__ out,
    int Lq, int Lk, int D, float scale, float zthr, float inv_cnt,
    int refine_all) {
  const int row = blockIdx.x;  // flattened (B,H,Lq) query row
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = blockDim.x >> 5;  // fixed at four for the launcher
  constexpr unsigned FULL = 0xffffffffu;
  // Round scores to fp16 on the fp16 path (composed-path value parity); the
  // all-refine path stays fp32 like fused_sdpa_noncausal.
  constexpr bool kIsHalf = std::is_same<T, __half>::value;

  const T* qrow = q + (int64_t)row * D;
  const int64_t bh = row / Lq;
  const T* kbase = k + bh * (int64_t)Lk * D;
  const int half_d = D >> 1;
  const uint8_t* cbase = codes + bh * (int64_t)Lk * half_d;
  const float* sbase = kscale + bh * (int64_t)Lk;
  const T* vbase = v + bh * (int64_t)Lk * D;

  __shared__ float qsh[DMAX];
  for (int d = tid; d < D; d += blockDim.x) qsh[d] = ld<T>(qrow, d);
  __syncthreads();

  __shared__ float red[128];
  // Per-row bulk-score cache (dynamic; launcher passes Lk * sizeof(T)).
  extern __shared__ unsigned char apa_smem_raw[];
  T* sbulk = reinterpret_cast<T*>(apa_smem_raw);

  // Pass 1: bulk INT4 scores -> shared cache + the composed-parity quantile
  // threshold ladder. Skipped entirely under refine_all (r >= 1).
  float thr = -3.0e38f;
  if (!refine_all) {
    for (int j = warp; j < Lk; j += nwarp) {
      const uint8_t* cj = cbase + (int64_t)j * half_d;
      const float safe = sbase[j];
      float dot = 0.f;
      for (int b = lane; b < half_d; b += 32) {
        float dq0, dq1;
        apa_int4_dequant2<T>(cj[b], safe, dq0, dq1);
        dot += qsh[2 * b] * dq0 + qsh[2 * b + 1] * dq1;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        dot += __shfl_down_sync(FULL, dot, off);
      if (lane == 0) st<T>(sbulk, j, dot * scale);  // fp16 rounding via st<half>
    }
    __syncthreads();

    // Sweep A: fp32 tree-sum of |bulk| -> engine reduce_sum + mul_scalar
    // ladder (fp16 sum saturation INCLUDED for __half).
    float part = 0.f;
    for (int j = tid; j < Lk; j += blockDim.x) part += fabsf(ld<T>(sbulk, j));
    red[tid] = part;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (tid < off) red[tid] += red[tid + off];
      __syncthreads();
    }
    const float total = red[0];
    __syncthreads();
    float meanv;
    if constexpr (kIsHalf) {
      const __half sum16 = __float2half(total);            // reduce_sum output (may be +inf)
      const __half mean16 = __float2half(__half2float(sum16) * inv_cnt);  // mul_scalar
      meanv = __half2float(mean16);
    } else {
      meanv = total * inv_cnt;
    }

    // Sweep B: fp32 tree-sum of the composed (a - mean)^2 chain.
    float part2 = 0.f;
    for (int j = tid; j < Lk; j += blockDim.x) {
      const float a = fabsf(ld<T>(sbulk, j));
      if constexpr (kIsHalf) {
        const __half d16 = __float2half(a - meanv);        // sub
        const float df = __half2float(d16);
        part2 += __half2float(__float2half(df * df));      // mul
      } else {
        const float d = a - meanv;
        part2 += d * d;
      }
    }
    red[tid] = part2;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (tid < off) red[tid] += red[tid + off];
      __syncthreads();
    }
    const float total_dd = red[0];
    __syncthreads();
    if constexpr (kIsHalf) {
      const __half ddsum16 = __float2half(total_dd);       // reduce_sum output
      const __half var16 = __float2half(__half2float(ddsum16) * inv_cnt);  // mul_scalar
      const __half std16 = __float2half(sqrtf(__half2float(var16)));       // sqrt
      const __half sz16 = __float2half(__half2float(std16) * zthr);        // mul_scalar z
      thr = __half2float(__float2half(meanv + __half2float(sz16)));        // add
    } else {
      const float var = total_dd * inv_cnt;                // population (ddof=0), ops::var
      thr = meanv + sqrtf(var) * zthr;
    }
  }

  // Pass 2: blend + online softmax + V accumulation (fused_sdpa_noncausal
  // streaming state); bulk scores come from the shared cache.
  // APA-MF2.1 item 2: max identity (was -3.0e38f). APA-MF2.2 (N1): Lk >= 1 does not make
  // every score finite (fp32 overflow of finite operands; the fp16 bulk store rounds
  // |score| > 65504 to -inf), so the per-key step is guarded as in fused_sdpa_noncausal.
  float m = -INFINITY;
  float l = 0.f;
  constexpr int ACCN = (DMAX + 31) / 32;
  float acc[ACCN];
  #pragma unroll
  for (int dl = 0; dl < ACCN; ++dl) acc[dl] = 0.f;

  for (int j = warp; j < Lk; j += nwarp) {
    float score = 0.f;
    bool refine = true;
    if (!refine_all) {
      const float bulk = ld<T>(sbulk, j);
      score = bulk;
      refine = fabsf(bulk) >= thr;  // mix_scores: refine = |ranking| >= thr
    }
    if (refine) {
      const T* kj = kbase + (int64_t)j * D;
      float ex = 0.f;
      for (int d = lane; d < D; d += 32) ex += qsh[d] * ld<T>(kj, d);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        ex += __shfl_down_sync(FULL, ex, off);
      float exact = __shfl_sync(FULL, ex, 0) * scale;
      if (kIsHalf && !refine_all) exact = __half2float(__float2half(exact));
      score = exact;
    }

    const float m_new = fmaxf(m, score);
    // APA-MF2.2 (N1) guard, FlashAttention-2 Check_inf (Dao 2023; unverified -- lead to
    // check): reference 0 while the running max is -inf, so a -inf first score gives
    // corr = w = 0 instead of NaN; finite m_new is used unchanged (bytes as MF2/fd32b6d).
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float corr = expf(m - m_ref);
    const float w = expf(score - m_ref);
    l = l * corr + w;
    const T* vj = vbase + (int64_t)j * D;
    #pragma unroll
    for (int dl = 0; dl < ACCN; ++dl) {
      const int d = lane + dl * 32;
      if (d < D) acc[dl] = acc[dl] * corr + w * ld<T>(vj, d);
    }
    m = m_new;
  }

  // Merge the four warp-local online-softmax partials (fused_sdpa_noncausal
  // merge, including the r2 barrier between the max and denom reductions).
  red[tid] = lane == 0 ? m : -INFINITY;  // APA-MF2.1: max identity (was -3.0e38f)
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  const float gmax = red[0];
  __syncthreads();
  // APA-MF2.2 Amendment 1 (item 3): fully blocked row -> reference 0, output 0 (fd32b6d's
  // value), as in fused_sdpa_noncausal; finite gmax unchanged. FlashAttention-2 combine guard.
  const float g_ref = gmax == -INFINITY ? 0.f : gmax;
  const float rescale = expf(m - g_ref);

  red[tid] = lane == 0 ? l * rescale : 0.f;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  const float inv_denom = red[0] > 0.f ? 1.f / red[0] : 0.f;

  __shared__ float partial[4][DMAX];
  #pragma unroll
  for (int dl = 0; dl < ACCN; ++dl) {
    const int d = lane + dl * 32;
    if (d < D) partial[warp][d] = acc[dl] * rescale;
  }
  __syncthreads();

  T* outrow = out + (int64_t)row * D;
  for (int d = tid; d < D; d += blockDim.x) {
    float total = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) total += partial[w][d];
    st<T>(outrow, d, total * inv_denom);
  }
}

// --------------------------------------------- EXP-APA-3: Q-tiled skeleton
// The EXP-APA-2 kernels above are ONE-QUERY-ROW-PER-BLOCK: every query row
// re-streams all of K and V from global memory, so at the DiT joint shape
// (2,16,4442,64) the pure streaming skeleton costs 152 ms/call against the
// cuBLAS-composed 37 ms (EXP-APA-2 K-PERF receipt) — a data-reuse deficit,
// not an APA cost (the APA machinery adds only ~45 ms on top).
//
// This Q-tiled rewrite is flash-attention-shaped:
//   * a TILE of kQtTQ=64 query rows is resident per CTA (Q staged once into
//     shared memory, held for the whole call),
//   * K/V (and, for APA, the packed-INT4 bulk K) are staged through shared
//     memory in kQtTK=32-key tiles and REUSED by all 64 resident queries, so
//     K/V global traffic drops by ~64x vs the streaming skeleton,
//   * QK^T (exact and INT4-dequant bulk) runs on tensor cores: WMMA
//     m16n16k16 HMMA, fp16 operands, fp32 accumulators — products of fp16
//     values are exact in fp32, so this is the same value class as the
//     streaming kernel's fp32 shfl-tree dot, differing only in summation
//     ORDER (the gates' allowed reduction-order slack),
//   * softmax weights and the PV accumulation stay fp32 on CUDA cores
//     (fp16 P-fragments through HMMA would put ~2^-11 relative rounding on
//     every softmax weight and break the registered K-SDPA gate class of
//     fp32-weight streaming; PV is ~80 GFLOP at the DiT shape — cheap).
//
// dp4a/IMMA for the INT4 bulk pass was evaluated and REJECTED on semantics,
// not speed: the registered bulk score is full-precision-fp16 Q dotted with
// PER-ELEMENT fp16-ROUNDED dequantized K (f2h(code*scale)); an integer dot
// would require quantizing Q and would abandon the per-element dq rounding —
// both change bulk values on the lattice-tie-dominated threshold mask
// (EXP-APA-2 measured up to 1.6e-1 rel-fro per fp16 ulp of threshold
// motion). The bit-faithful bulk pass is dequant-HMMA by construction.
//
// APA two-pass structure on this skeleton: the fp16 threshold ladder needs
// mean16 BEFORE the per-element (a-mean16)^2 terms, and the blend needs thr
// before any weight, so the key axis is walked three times (sum, dd-sum,
// blend). A 64-query bulk-score cache would be Tq*Lk*2B = 568 KB — far past
// shared memory — so instead of caching, walks 2 and 3 RECOMPUTE the bulk
// scores from the packed codes (32 B/key vs 128 B/key fp16 K) through the
// exact same dequant+MMA+f2h(x*scale) path; the recomputation is
// deterministic, so all three walks see bit-identical bulk16 values, which
// is what the EXP-APA-2 shared-cache achieved. No Lq x Lk tensor and no
// global workspace of any kind is materialized.
//
// fp32 inputs KEEP the streaming skeleton: TF32/HMMA tensor-core paths
// cannot hold the registered fp32 K-SDPA class (1.3e-8), and fp32 CUDA-core
// tiles would be a separate kernel for a dtype the DiT never runs at
// attention (EXP-APA-2 dtype table: attention compute is fp16). Dispatch is
// internal only — same ops, same signatures; TC_ATTN_QTILE=0 forces the
// legacy streaming path (A/B receipts + the EXP-APA-2 reference outputs).
//
// Shared-memory budget per CTA (all static, no dynamic smem):
//   Qs 64x72 fp16 = 9216 B, Ks 32x72 fp16 = 4608 B, Vs 32x72 fp16 = 4608 B,
//   Ss 64x36 fp32 = 9216 B (scores, then reused as the fp32 weight tile),
//   APA only: DQs 32x72 fp16 = 4608 B, Sb 64x40 fp16 = 5120 B.
//   APA total ~36.5 KB (2 CTAs/SM on sm_89), SDPA ~27.6 KB (3 CTAs/SM).
namespace qtile {

constexpr int kTQ = 64;        // query rows resident per CTA
constexpr int kTK = 32;        // K/V tile depth staged through shared memory
constexpr int kD = 64;         // padded head_dim (actual D <= 64 zero-filled)
constexpr int kLdH = kD + 8;   // fp16 tile leading dim (bank skew, mult of 8)
constexpr int kLdS = kTK + 4;  // fp32 score tile leading dim (mult of 4)
constexpr int kLdB = kTK + 8;  // fp16 bulk tile leading dim (mult of 8)
constexpr int kThreads = 128;  // 4 warps x 16 query rows each

// Stage a (rows_valid x D) fp16 global tile into zero-padded smem
// [tile_rows][kLdH]. 16-byte vector path when rows are 16B-aligned (D%8==0).
__device__ __forceinline__ void stage_half(const __half* __restrict__ g,
                                           int rows_valid, int D,
                                           int tile_rows,
                                           __half* __restrict__ sh) {
  const int tid = threadIdx.x;
  if ((D & 7) == 0) {
    constexpr int vpr = kD / 8;  // uint4 slots per padded row
    const int dv = D / 8;
    for (int i = tid; i < tile_rows * vpr; i += blockDim.x) {
      const int r = i / vpr, c8 = i - r * vpr;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (r < rows_valid && c8 < dv)
        val = *reinterpret_cast<const uint4*>(g + (int64_t)r * D + c8 * 8);
      *reinterpret_cast<uint4*>(sh + r * kLdH + c8 * 8) = val;
    }
  } else {
    for (int i = tid; i < tile_rows * kD; i += blockDim.x) {
      const int r = i / kD, c = i - r * kD;
      __half val = __float2half(0.f);
      if (r < rows_valid && c < D) val = g[(int64_t)r * D + c];
      sh[r * kLdH + c] = val;
    }
  }
}

// Dequantize a packed-INT4 key tile into zero-padded fp16 smem. The fp16
// values are the SAME __float2half(code * safe) the composed instrument
// materializes and apa_int4_dequant2 reproduces — the dq rounding is
// load-bearing for the threshold mask.
__device__ __forceinline__ void stage_bulk_dq(const uint8_t* __restrict__ cbase,
                                              const float* __restrict__ sbase,
                                              int64_t j0, int rows_valid, int D,
                                              __half* __restrict__ sh) {
  const int tid = threadIdx.x;
  const int half_d = D >> 1;
  constexpr int pairs = kD / 2;
  for (int i = tid; i < kTK * pairs; i += blockDim.x) {
    const int r = i / pairs, b = i - r * pairs;
    float d0 = 0.f, d1 = 0.f;
    if (r < rows_valid && b < half_d) {
      const uint8_t byte = cbase[(j0 + r) * half_d + b];
      const float safe = sbase[j0 + r];
      d0 = (float)((int)(byte & 0xF) - 7) * safe;
      d1 = (float)((int)(byte >> 4) - 7) * safe;
    }
    sh[r * kLdH + 2 * b] = __float2half(d0);
    sh[r * kLdH + 2 * b + 1] = __float2half(d1);
  }
}

// One warp computes its 16-row band of the (kTQ x kTK) score tile:
// C = A_band(16 x kD) * B^T(kD x kTK) via m16n16k16 HMMA, fp32 accumulate.
// Bt is the K-layout (kTK x kLdH) smem tile; loading it col_major with
// ldm=kLdH reads it as K^T. Ends with __syncwarp so the band is readable
// across the lanes of this warp (no CTA-wide sync required: bands are
// warp-disjoint).
__device__ __forceinline__ void mma_scores(const __half* __restrict__ Qs,
                                           const __half* __restrict__ Bt,
                                           float* __restrict__ Ss, int warp) {
  using namespace nvcuda;
  #pragma unroll
  for (int n = 0; n < kTK / 16; ++n) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    #pragma unroll
    for (int kk = 0; kk < kD / 16; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
      wmma::load_matrix_sync(a, Qs + (16 * warp) * kLdH + kk * 16, kLdH);
      wmma::load_matrix_sync(b, Bt + (16 * n) * kLdH + kk * 16, kLdH);
      wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(Ss + (16 * warp) * kLdS + 16 * n, c, kLdS,
                            wmma::mem_row_major);
  }
  __syncwarp();
}

// kAPA=true : APA at r<1 — INT4 bulk + per-row selection statistics +
//             mix_scores blend + fp16 score rounding. kLadder picks the
//             statistics (EXP-APA-4/K2):
//   kLadder=false (v2 DEFAULT): fp32 Welford running mean/M2 over |bulk16|
//             [Welford 1962, "Note on a method for calculating corrected
//             sums of squares and products"; lane-pair combination via the
//             parallel merge of Chan/Golub/LeVeque 1983]. ONE stats walk
//             (Welford needs no pre-computed mean, so the ladder's second
//             walk is reclaimed). The bulk16 VALUES keep EXP-APA-2's
//             registered semantics (f2h(fp32-MMA x scale)); only the
//             selection statistics leave the fp16 lattice. Chosen over the
//             naive fp32 sumsq - mean^2 shortcut because EXP-APA-2 measured
//             that form catastrophically cancelled at DiT magnitudes
//             (|bulk| ~ 361 +/- 0.6 -> 4,862 negative variances); Welford's
//             update keeps the running M2 a sum of non-negative terms, so
//             variance stays finite and non-negative and r means r at every
//             block (the fp16 ladder saturated sum16 to +inf on up to 76%
//             of rows at the last single-stream block and refined NOTHING).
//   kLadder=true (TC_APA_THR=ladder16): the EXP-APA-2/3 fp16 overflow
//             ladder, byte-for-byte (walks 1-2 below untouched) — the
//             preserved forensic instrument.
// kAPA=false: exact streaming SDPA math (fused_sdpa_noncausal semantics and
//             the APA refine_all case) — scores stay fp32, no bulk walks,
//             kLadder unused.
// refine_count (nullable): TC_APA_FRAC=1 instrumentation — refined (row,key)
//             pairs accumulated with one warp-reduced atomicAdd per warp.
// Row ownership: warp w owns rows 16w..16w+15; a LANE PAIR owns one row
// (sub = lane&1 -> score columns [16*sub,16*sub+16) of each K tile and
// output columns [32*sub, 32*sub+32)); per-row softmax state (m, l) and the
// threshold statistics live in registers, pair-combined with shfl_xor.
template <bool kAPA, bool kLadder>
__global__ void __launch_bounds__(kThreads)
attn_noncausal_f16_kernel(const __half* __restrict__ q,
                          const __half* __restrict__ k,
                          const uint8_t* __restrict__ codes,
                          const float* __restrict__ kscale,
                          const __half* __restrict__ v,
                          __half* __restrict__ out, int Lq, int Lk, int D,
                          int num_qtiles, float scale, float zthr,
                          float inv_cnt,
                          unsigned long long* __restrict__ refine_count) {
  const int tile = blockIdx.x % num_qtiles;
  const int64_t bh = blockIdx.x / num_qtiles;
  const int q0 = tile * kTQ;
  const int qrows = min(kTQ, Lq - q0);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int half_d = D >> 1;
  constexpr unsigned FULL = 0xffffffffu;

  const __half* qbase = q + (bh * Lq + q0) * (int64_t)D;
  const __half* kbase = k + bh * (int64_t)Lk * D;
  const __half* vbase = v + bh * (int64_t)Lk * D;
  const uint8_t* cbase = kAPA ? codes + bh * (int64_t)Lk * half_d : nullptr;
  const float* sbase = kAPA ? kscale + bh * (int64_t)Lk : nullptr;

  __shared__ __half Qs[kTQ * kLdH];
  __shared__ __half Ks[kTK * kLdH];
  __shared__ __half Vs[kTK * kLdH];
  __shared__ float Ss[kTQ * kLdS];
  __shared__ __half DQs[kAPA ? kTK * kLdH : 2];
  __shared__ __half Sb[kAPA ? kTQ * kLdB : 2];

  stage_half(qbase, qrows, D, kTQ, Qs);
  __syncthreads();

  const int rloc = 16 * warp + (lane >> 1);  // CTA-local query row
  const int sub = lane & 1;
  const int ntiles = (Lk + kTK - 1) / kTK;

  float thr = -3.0e38f;  // refine-everything unless the APA stats say else
  if constexpr (kAPA && !kLadder) {
    // Stats walk (v2 DEFAULT, EXP-APA-4): SHIFTED fp32 Welford running
    // mean/M2 over the |bulk16| row, one walk. Formulation (cited):
    // Welford 1962 one-pass updates applied to x_j = |bulk16_j| - shift
    // with shift = the row's FIRST |bulk16| value (the shifted one-pass
    // form Chan/Golub/LeVeque 1983 recommend); each lane of the row's lane
    // pair runs its own sequential Welford over its key columns
    // (16*sub..16*sub+15 of each tile, ascending tiles), the two lane
    // states merge with the Chan parallel formula (both lanes share the
    // row shift), variance is shift-invariant, and mean = shift + mean_x.
    // WHY shifted (K2-STATS receipt): unshifted one-pass error grows with
    // the row's conditioning kappa = mean/std — at the DiT single-stream
    // near-constant rows (|bulk| ~ 361 +/- 0.6, kappa ~ 600) measured std
    // rel err vs fp64 was 5.4e-3-class; shifting re-centers kappa to O(1)
    // and lands mean/std/thr in the registered 1e-6 class. The naive fp32
    // sumsq - mean^2 shortcut stays banned (EXP-APA-2: 4,862 negative
    // variances on those same rows). Bulk16 values ride the identical
    // deterministic dequant+MMA+f2h(x*scale) path as the blend walk.
    float wn = 0.f, wmean = 0.f, wm2 = 0.f, wshift = 0.f;
    for (int t = 0; t < ntiles; ++t) {
      const int64_t j0 = (int64_t)t * kTK;
      const int jrows = min(kTK, Lk - (int)j0);
      stage_bulk_dq(cbase, sbase, j0, jrows, D, DQs);
      __syncthreads();
      mma_scores(Qs, DQs, Ss, warp);
      if (t == 0)  // row's first |bulk16|; column 0 valid (Lk >= 1), both
                   // pair lanes read the same smem slot -> identical shift
        wshift = fabsf(__half2float(__float2half(Ss[rloc * kLdS] * scale)));
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int j = 16 * sub + c;
        if (j < jrows) {
          const float a =
              fabsf(__half2float(__float2half(Ss[rloc * kLdS + j] * scale)));
          const float x = a - wshift;
          wn += 1.f;                       // exact: wn <= Lk < 2^24
          const float d = x - wmean;
          wmean += d / wn;
          wm2 += d * (x - wmean);          // non-negative increment class
        }
      }
      __syncthreads();
    }
    // Pair merge (Chan et al. 1983); empty-side states carry zero weight.
    const float on = __shfl_xor_sync(FULL, wn, 1);
    const float om = __shfl_xor_sync(FULL, wmean, 1);
    const float o2 = __shfl_xor_sync(FULL, wm2, 1);
    const float nab = wn + on;             // = Lk >= 1 (launcher-enforced)
    const float dm = om - wmean;
    const float meanx = wmean + dm * (on / nab);
    const float m2 = wm2 + o2 + dm * dm * (wn * (on / nab));
    const float var = fmaxf(m2 / nab, 0.f);  // population (ddof=0), ops::var
    thr = (wshift + meanx) + sqrtf(var) * zthr;
  }
  if constexpr (kAPA && kLadder) {
    // Walk 1: bulk INT4 scores -> fp32 sum of |bulk16| per row, then the
    // engine reduce_sum/mul_scalar fp16 ladder (saturation to +inf INCLUDED
    // — the EXP-APA-2 finding; those rows refine nothing).
    float psum = 0.f;
    for (int t = 0; t < ntiles; ++t) {
      const int64_t j0 = (int64_t)t * kTK;
      const int jrows = min(kTK, Lk - (int)j0);
      stage_bulk_dq(cbase, sbase, j0, jrows, D, DQs);
      __syncthreads();
      mma_scores(Qs, DQs, Ss, warp);
      float part = 0.f;
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int j = 16 * sub + c;
        if (j < jrows)
          part += fabsf(__half2float(__float2half(Ss[rloc * kLdS + j] * scale)));
      }
      psum += part;
      __syncthreads();
    }
    psum += __shfl_xor_sync(FULL, psum, 1);
    const __half sum16 = __float2half(psum);              // reduce_sum output
    const __half mean16 =
        __float2half(__half2float(sum16) * inv_cnt);      // mul_scalar
    const float meanv = __half2float(mean16);

    // Walk 2: composed (a - mean)^2 fp16 chain -> variance/threshold ladder.
    // Bulk scores are recomputed through the identical deterministic path,
    // so the a values are bit-identical to walk 1's.
    float psum2 = 0.f;
    for (int t = 0; t < ntiles; ++t) {
      const int64_t j0 = (int64_t)t * kTK;
      const int jrows = min(kTK, Lk - (int)j0);
      stage_bulk_dq(cbase, sbase, j0, jrows, D, DQs);
      __syncthreads();
      mma_scores(Qs, DQs, Ss, warp);
      float part = 0.f;
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int j = 16 * sub + c;
        if (j < jrows) {
          const float a =
              fabsf(__half2float(__float2half(Ss[rloc * kLdS + j] * scale)));
          const __half d16 = __float2half(a - meanv);     // sub
          const float df = __half2float(d16);
          part += __half2float(__float2half(df * df));    // mul
        }
      }
      psum2 += part;
      __syncthreads();
    }
    psum2 += __shfl_xor_sync(FULL, psum2, 1);
    const __half ddsum16 = __float2half(psum2);           // reduce_sum output
    const __half var16 =
        __float2half(__half2float(ddsum16) * inv_cnt);    // mul_scalar
    const __half std16 = __float2half(sqrtf(__half2float(var16)));  // sqrt
    const __half sz16 = __float2half(__half2float(std16) * zthr);   // mul z
    thr = __half2float(__float2half(meanv + __half2float(sz16)));   // add
  }

  // Walk 3 (the only walk for SDPA/refine_all): blend + online softmax + PV.
  float m = -3.0e38f;
  float l = 0.f;
  unsigned int nref = 0;  // TC_APA_FRAC: refined pairs this lane (kAPA only)
  float o[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;

  for (int t = 0; t < ntiles; ++t) {
    const int64_t j0 = (int64_t)t * kTK;
    const int jrows = min(kTK, Lk - (int)j0);
    stage_half(kbase + j0 * D, jrows, D, kTK, Ks);
    stage_half(vbase + j0 * D, jrows, D, kTK, Vs);
    if constexpr (kAPA) stage_bulk_dq(cbase, sbase, j0, jrows, D, DQs);
    __syncthreads();

    if constexpr (kAPA) {
      // Bulk tile first (same f2h(x*scale) as walks 1-2), frozen into Sb,
      // then the exact tile overwrites the same warp-owned Ss band.
      mma_scores(Qs, DQs, Ss, warp);
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int j = 16 * sub + c;
        Sb[rloc * kLdB + j] = __float2half(Ss[rloc * kLdS + j] * scale);
      }
      __syncwarp();
    }
    mma_scores(Qs, Ks, Ss, warp);

    // Score finalize + tile max (2 lanes per row; pair-combined).
    float sv[16];
    float tmax = -3.0e38f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int j = 16 * sub + c;
      float s = -3.0e38f;
      if (j < jrows) {
        if constexpr (kAPA) {
          // mix_scores: refine = |bulk| >= thr -> exact (fp16-rounded), else
          // the bulk score is KEPT (nothing dropped).
          const float e16 = __half2float(
              __float2half(Ss[rloc * kLdS + j] * scale));
          const float bk = __half2float(Sb[rloc * kLdB + j]);
          const bool refine = fabsf(bk) >= thr;
          if (refine_count != nullptr && rloc < qrows)
            nref += refine ? 1u : 0u;      // padding rows excluded
          s = refine ? e16 : bk;
        } else {
          s = Ss[rloc * kLdS + j] * scale;  // fp32, unrounded (SDPA class)
        }
        tmax = fmaxf(tmax, s);
      }
      sv[c] = s;
    }
    tmax = fmaxf(tmax, __shfl_xor_sync(FULL, tmax, 1));
    const float m_new = fmaxf(m, tmax);
    const float corr = expf(m - m_new);

    float wsum = 0.f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int j = 16 * sub + c;
      float w = 0.f;
      if (j < jrows) {
        w = expf(sv[c] - m_new);  // expf: U_EXP parity, as the legacy kernel
        wsum += w;
      }
      Ss[rloc * kLdS + j] = w;  // Ss band becomes the fp32 weight tile
    }
    l = l * corr + (wsum + __shfl_xor_sync(FULL, wsum, 1));
    m = m_new;
    __syncwarp();  // pair lane's weight columns must be visible below

    // PV on CUDA cores: fp32 weights x fp16 V, fp32 accumulate (the
    // streaming kernel's precision class). Lane owns 32 output columns.
    #pragma unroll
    for (int i = 0; i < 32; ++i) o[i] *= corr;
    for (int j = 0; j < jrows; ++j) {
      const float w = Ss[rloc * kLdS + j];
      const __half2* vrow =
          reinterpret_cast<const __half2*>(Vs + j * kLdH + 32 * sub);
      #pragma unroll
      for (int i2 = 0; i2 < 16; ++i2) {
        const float2 vv = __half22float2(vrow[i2]);
        o[2 * i2] += w * vv.x;
        o[2 * i2 + 1] += w * vv.y;
      }
    }
    __syncthreads();  // Ks/Vs/DQs/Ss are re-staged next tile
  }

  const float inv = l > 0.f ? 1.f / l : 0.f;
  if (rloc < qrows) {
    __half* orow = out + (bh * Lq + q0 + rloc) * (int64_t)D;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int c = 32 * sub + i;
      if (c < D) orow[c] = __float2half(o[i] * inv);
    }
  }

  if constexpr (kAPA) {
    // TC_APA_FRAC flush: warp-reduce the lane counts, one atomic per warp.
    if (refine_count != nullptr) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        nref += __shfl_down_sync(FULL, nref, off);
      if (lane == 0 && nref > 0)
        atomicAdd(refine_count, (unsigned long long)nref);
    }
  }
}

// TC_ATTN_QTILE=0 forces the legacy streaming skeleton (bit-identical
// EXP-APA-2 reference outputs + A/B perf receipts). Read per call so one
// process can compare both paths.
inline bool enabled() {
  const char* e = std::getenv("TC_ATTN_QTILE");
  return !(e && std::strcmp(e, "0") == 0);
}

// EXP-APA-4 (K2): threshold-statistics mode for the Q-tile APA kernel.
// Default (unset / "welford") = fp32 Welford selection statistics (v2);
// TC_APA_THR=ladder16 = the EXP-APA-2/3 fp16 overflow ladder, preserved
// bit-faithfully (forensics + A/B lever). Read per call. The legacy
// streaming kernels (TC_ATTN_QTILE=0) are the frozen EXP-APA-2 instrument
// and always run the ladder regardless of TC_APA_THR.
inline bool thr_ladder16() {
  const char* e = std::getenv("TC_APA_THR");
  if (!e || !*e || std::strcmp(e, "welford") == 0) return false;
  if (std::strcmp(e, "ladder16") == 0) return true;
  throw std::runtime_error("TC_APA_THR must be 'welford' or 'ladder16'");
}

// EXP-APA-4 realized-refine-fraction instrumentation (TC_APA_FRAC=1): a
// process-global device counter of refined (row,key) pairs plus a host-side
// denominator, accumulated across calls until tc::apa_refine_stats(reset)
// reads them. Null counter pointer = instrumentation off (no atomics).
inline bool frac_enabled() {
  const char* e = std::getenv("TC_APA_FRAC");
  return e && std::strcmp(e, "1") == 0;
}
unsigned long long* g_refine_dev = nullptr;
unsigned long long g_refine_total = 0;

}  // namespace qtile

bool qtile_launch_sdpa(const NDArray& q, const NDArray& k, const NDArray& v,
                       NDArray& out, int Lq, int Lk, int D, float scale) {
  if (q.dtype != DType::Float16 || D > 64 || !qtile::enabled()) return false;
  const int num_qtiles = (int)ceil_div_nonneg(Lq, qtile::kTQ);
  const int64_t blocks =
      (int64_t)q.shape[0] * q.shape[1] * num_qtiles;  // <= rows64 <= INT_MAX
  require_cuda_storage("fused_sdpa_noncausal[qtile]", {{"q", &q}, {"k", &k}, {"v", &v}, {"out", &out}});
  qtile::attn_noncausal_f16_kernel<false, false>
      <<<(unsigned)blocks, qtile::kThreads>>>(
          static_cast<__half*>(q.data_ptr()), static_cast<__half*>(k.data_ptr()),
          nullptr, nullptr, static_cast<__half*>(v.data_ptr()),
          static_cast<__half*>(out.data_ptr()), Lq, Lk, D, num_qtiles, scale,
          0.f, 0.f, nullptr);
  cuda_check_last("fused_sdpa_noncausal[qtile]");
  return true;
}
}  // namespace

static void apa_int4_append_workspace(const NDArray& k,
                                      ApaInt4Workspace& workspace,
                                      float* pack_ms) {
  const int64_t S64 = k.shape[2];
  if (S64 <= workspace.valid_rows) return;
  const int64_t nrows64 = S64 - workspace.valid_rows;
  const int64_t batch_kv = workspace.batch * workspace.kv_heads;
  const int64_t vectors = batch_kv * nrows64;
  const int64_t blocks64 = (vectors + 3) / 4;
  if (blocks64 > std::numeric_limits<unsigned>::max())
    throw std::runtime_error("apa_int4_workspace append grid exceeds CUDA range");
  constexpr int threads = 128;
  ApaDfStageTimer timer(pack_ms);
  DISPATCH_FLOAT(k.dtype, T, {
    require_cuda_storage("apa_int4_workspace_append_pack", {{"k", &k}, {"workspace.codes", &workspace.codes}, {"workspace.scales", &workspace.scales}});
    apa_int4_pack_rows_kernel<T><<<(unsigned)blocks64, threads>>>(
        static_cast<T*>(k.data_ptr()),
        static_cast<uint8_t*>(workspace.codes.data_ptr()),
        static_cast<float*>(workspace.scales.data_ptr()), batch_kv,
        (int)S64, (int)workspace.capacity, (int)workspace.valid_rows,
        (int)nrows64, (int)workspace.head_dim);
  });
  cuda_check_last("apa_int4_workspace_append_pack");
  timer.finish();
  workspace.valid_rows = S64;
}

static NDArray apa_selective_attention_int4_impl(
    const NDArray& q, const NDArray& k, const NDArray& v,
    ApaInt4Workspace* workspace, float scale, float zthr, bool is_causal,
    float* stage_ms) {
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4)
    throw std::runtime_error("apa_selective_int4 expects q/k/v rank 4");
  if (q.dtype != k.dtype || q.dtype != v.dtype)
    throw std::runtime_error("apa_selective_int4 dtype mismatch");
  if (q.dtype != DType::Float32 && q.dtype != DType::Float16 &&
      q.dtype != DType::BFloat16)
    throw std::runtime_error(
        "apa_selective_int4 supports float32/float16/bfloat16 only");
  if (q.device.type != k.device.type || q.device.index != k.device.index ||
      q.device.type != v.device.type || q.device.index != v.device.index)
    throw std::runtime_error("apa_selective_int4 device mismatch");

  const int64_t B64 = q.shape[0], H64 = q.shape[1], L64 = q.shape[2];
  const int64_t D64 = q.shape[3], KVH64 = k.shape[1], S64 = k.shape[2];
  const int64_t VD64 = v.shape[3];
  if (B64 < 0 || H64 <= 0 || L64 < 0 || D64 <= 0 || KVH64 <= 0 ||
      S64 <= 0 || VD64 <= 0)
    throw std::runtime_error("apa_selective_int4 requires positive geometry");
  if (k.shape[0] != B64 || k.shape[3] != D64 ||
      v.shape[0] != B64 || v.shape[1] != KVH64 || v.shape[2] != S64)
    throw std::runtime_error("apa_selective_int4 shape mismatch");
  if (H64 % KVH64 != 0)
    throw std::runtime_error(
        "apa_selective_int4 requires query_heads divisible by kv_heads");
  if (is_causal && S64 < L64)
    throw std::runtime_error(
        "apa_selective_int4 bottom-right causal requires S >= L");
  const int64_t cap64 = D64 > VD64 ? D64 : VD64;
  if (cap64 > TC_APA_MAXD)
    throw std::runtime_error(
        "apa_selective_int4 head/value dim exceeds TC_APA_MAXD (512)");
  const int64_t rows64 = saturating_extent_product({B64, H64, L64});
  const int64_t nkeys64 = B64 * KVH64 * S64;
  if (B64 > std::numeric_limits<int>::max() ||
      H64 > std::numeric_limits<int>::max() ||
      L64 > std::numeric_limits<int>::max() ||
      S64 > std::numeric_limits<int>::max() ||
      D64 > std::numeric_limits<int>::max() ||
      VD64 > std::numeric_limits<int>::max() ||
      KVH64 > std::numeric_limits<int>::max() ||
      rows64 > std::numeric_limits<int>::max())
    throw std::runtime_error("apa_selective_int4 shape exceeds CUDA launch range");

  NDArray out({B64, H64, L64, VD64}, q.dtype, q.device);
  if (rows64 == 0) return out;
  const int B = (int)B64, H = (int)H64, L = (int)L64;
  const int S = (int)S64, D = (int)D64, VD = (int)VD64;
  const int KVH = (int)KVH64, group = H / KVH;
  const int cap = (int)cap64;
  const int packed_d = (D + 1) >> 1;
  constexpr int threads = 128;

  NDArray local_codes, local_scales;
  NDArray* codes = nullptr;
  NDArray* kscales = nullptr;
  int code_s = S;
  if (workspace) {
    if (workspace->batch != B64 || workspace->kv_heads != KVH64 ||
        workspace->head_dim != D64 || workspace->source_dtype != k.dtype ||
        workspace->device.type != k.device.type ||
        workspace->device.index != k.device.index)
      throw std::runtime_error("apa_int4_workspace geometry/dtype/device mismatch");
    if (S64 > workspace->capacity)
      throw std::runtime_error("apa_int4_workspace capacity exceeded");
    require_cuda_storage("apa_selective_attention_int4_workspace", {{"q", &q}, {"k", &k}, {"v", &v}, {"workspace.codes", &workspace->codes}, {"workspace.scales", &workspace->scales}});
    apa_int4_append_workspace(k, *workspace, stage_ms ? &stage_ms[0] : nullptr);
    codes = &workspace->codes;
    kscales = &workspace->scales;
    code_s = (int)workspace->capacity;
  } else {
    // V-off contract: retain the original call-local allocation and exact
    // whole-cache pack launch.  This block is intentionally unchanged apart
    // from the event hooks used only by the profiler.
    local_codes = NDArray({B64, KVH64, S64, (int64_t)packed_d},
                          DType::Uint8, q.device);
    local_scales = NDArray({B64, KVH64, S64}, DType::Float32, q.device);
    codes = &local_codes;
    kscales = &local_scales;
    const int64_t pack_blocks64 = (nkeys64 + 3) / 4;
    if (pack_blocks64 > std::numeric_limits<unsigned>::max())
      throw std::runtime_error("apa_selective_int4 pack grid exceeds CUDA range");
    ApaDfStageTimer pack_timer(stage_ms ? &stage_ms[0] : nullptr);
    DISPATCH_FLOAT(q.dtype, T, {
      require_cuda_storage("apa_selective_int4_pack", {{"k", &k}, {"codes", codes}, {"kscales", kscales}});
      apa_int4_pack_kernel<T><<<(unsigned)pack_blocks64, threads>>>(
          static_cast<T*>(k.data_ptr()),
          static_cast<uint8_t*>(codes->data_ptr()),
          static_cast<float*>(kscales->data_ptr()), nkeys64, D);
    });
    cuda_check_last("apa_selective_int4_pack");
    pack_timer.finish();
  }

  DISPATCH_FLOAT(q.dtype, T, {
    const int override_path = apa_selective_path_override();
    if (override_path == 2 && L != 1)
      throw std::runtime_error(
          "apa_selective_int4: TC_APA_SELECTIVE_PATH=2 requires L==1");
    const bool use_splitk = (override_path == 2 && L == 1) ||
        (override_path == 0 && apa_selective_use_splitk((int)rows64, S, L));
    if (use_splitk) {
      out = apa_selective_int4_splitk_dispatch<T>(
          q, k, *codes, *kscales, v, scale, zthr, is_causal, B, H, L, S, D,
          VD, KVH, group, cap, packed_d, code_s, stage_ms);
    } else {
      auto launch = [&](auto dmax_tag, auto wcoop_tag) {
        constexpr int DMAX = decltype(dmax_tag)::value;
        constexpr bool WCOOP = decltype(wcoop_tag)::value;
        require_cuda_storage("apa_selective_attention_int4_impl", {{"q", &q}, {"k", &k}, {"v", &v}, {"codes", codes}, {"kscales", kscales}, {"out", &out}});
        apa_selective_int4_kernel<T, DMAX, WCOOP><<<(unsigned)rows64, threads>>>(
            static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
            static_cast<uint8_t*>(codes->data_ptr()),
            static_cast<float*>(kscales->data_ptr()),
            static_cast<T*>(v.data_ptr()), static_cast<T*>(out.data_ptr()),
            B, H, L, S, D, VD, scale, zthr, is_causal ? 1 : 0, KVH, group,
            packed_d, code_s);
      };
      if (cap <= 64) {
        if (apa_selective_decode_shaped((int)rows64, L))
          launch(std::integral_constant<int, 64>{}, std::false_type{});
        else
          launch(std::integral_constant<int, 64>{}, std::true_type{});
      } else if (cap <= 128) {
        launch(std::integral_constant<int, 128>{}, std::true_type{});
      } else if (cap <= 256) {
        launch(std::integral_constant<int, 256>{}, std::true_type{});
      } else {
        launch(std::integral_constant<int, 512>{}, std::true_type{});
      }
      cuda_check_last("apa_selective_int4");
    }
  });
  return out;
}

NDArray apa_selective_attention_int4(const NDArray& q, const NDArray& k,
                                     const NDArray& v, float scale,
                                     float zthr, bool is_causal) {
  return apa_selective_attention_int4_impl(q, k, v, nullptr, scale, zthr,
                                           is_causal, nullptr);
}

std::shared_ptr<ApaInt4Workspace> apa_int4_workspace_create(
    const NDArray& k, int64_t capacity) {
  if (k.ndim() != 4)
    throw std::runtime_error("apa_int4_workspace expects K rank 4");
  if (k.dtype != DType::Float32 && k.dtype != DType::Float16 &&
      k.dtype != DType::BFloat16)
    throw std::runtime_error("apa_int4_workspace dtype unsupported");
  if (!k.device.is_cuda())
    throw std::runtime_error("apa_int4_workspace requires CUDA K");
  const int64_t B = k.shape[0], KVH = k.shape[1], S = k.shape[2], D = k.shape[3];
  if (B <= 0 || KVH <= 0 || S < 0 || D <= 0 || D > TC_APA_MAXD)
    throw std::runtime_error("apa_int4_workspace invalid geometry");
  if (capacity == 0) capacity = S;
  if (capacity < S || capacity > std::numeric_limits<int>::max())
    throw std::runtime_error("apa_int4_workspace invalid capacity");
  auto workspace = std::make_shared<ApaInt4Workspace>();
  workspace->batch = B;
  workspace->kv_heads = KVH;
  workspace->capacity = capacity;
  workspace->head_dim = D;
  workspace->source_dtype = k.dtype;
  workspace->device = k.device;
  workspace->codes = NDArray({B, KVH, capacity, (D + 1) / 2},
                             DType::Uint8, k.device);
  workspace->scales = NDArray({B, KVH, capacity}, DType::Float32, k.device);
  apa_int4_append_workspace(k, *workspace, nullptr);
  return workspace;
}

void apa_int4_workspace_reset(ApaInt4Workspace& workspace) {
  workspace.valid_rows = 0;
}

NDArray apa_selective_attention_int4_workspace(
    const NDArray& q, const NDArray& k, const NDArray& v,
    ApaInt4Workspace& workspace, float scale, float zthr, bool is_causal) {
  return apa_selective_attention_int4_impl(q, k, v, &workspace, scale, zthr,
                                           is_causal, nullptr);
}

std::vector<float> apa_selective_attention_int4_profile(
    const NDArray& q, const NDArray& k, const NDArray& v,
    ApaInt4Workspace* workspace, float scale, float zthr, bool is_causal,
    int warmup, int repeats, int profile_append_rows) {
  if (warmup < 0 || repeats <= 0 || profile_append_rows < 0 ||
      profile_append_rows >= k.shape[2])
    throw std::runtime_error(
        "apa_int4_profile requires warmup>=0, repeats>0, 0<=append_rows<S");
  // ENG8H-F2 R-HG1. Prior art: scope guards (Alexandrescu and Marginean, 2000); exception safety, the strong
  // guarantee for the rewound field (Abrahams, 1998). Ours: which field is restored.
  struct ValidRowsRestore {
    ApaInt4Workspace* workspace;
    int64_t saved;
    int uncaught = std::uncaught_exceptions();
    ~ValidRowsRestore() {
      if (workspace && std::uncaught_exceptions() > uncaught) workspace->valid_rows = saved;
    }
  } restore{workspace, workspace ? workspace->valid_rows : 0};
  auto rewind_append = [&]() {
    if (workspace && profile_append_rows > 0)
      workspace->valid_rows = std::min(restore.saved, k.shape[2] - profile_append_rows);  // ENG8H-F3 R-HH1; prior art: none known to me
  };
  for (int i = 0; i < warmup; ++i) {
    rewind_append();
    (void)apa_selective_attention_int4_impl(q, k, v, workspace, scale, zthr,
                                            is_causal, nullptr);
  }
  std::vector<float> stage_ms(4, 0.f);
  for (int i = 0; i < repeats; ++i) {
    rewind_append();
    (void)apa_selective_attention_int4_impl(q, k, v, workspace, scale, zthr,
                                            is_causal, stage_ms.data());
  }
  for (float& value : stage_ms) value /= (float)repeats;
  return stage_ms;
}

std::vector<int64_t> apa_int4_decode_plan(int64_t rows, int64_t sequence,
                                         bool grid_fill, bool cache_bulk,
                                         bool split_stats) {
  if (rows <= 0 || rows > std::numeric_limits<int>::max() || sequence <= 0 ||
      sequence > std::numeric_limits<int>::max())
    throw std::runtime_error("apa_int4_decode_plan requires positive int geometry");
  const ApaInt4StageLayout layout = apa_int4_stage_layout(
      "apa_int4_decode_plan", (int)rows, (int)sequence, grid_fill, cache_bulk, split_stats);
  return {layout.stats_parts,
          layout.stats_part_keys,
          layout.split_parts,
          layout.split_part_keys,
          rows * (int64_t)layout.stats_parts,
          split_stats ? rows : 0,
          rows * (int64_t)layout.split_parts,
          rows};
}

// EXP-APA-4 (K2): read (and optionally reset) the TC_APA_FRAC counters.
std::pair<unsigned long long, unsigned long long> apa_refine_stats(bool reset) {
  unsigned long long refined = 0;
  if (qtile::g_refine_dev != nullptr) {
    if (cudaMemcpy(&refined, qtile::g_refine_dev, sizeof(refined),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
      throw_after_consuming("apa_refine_stats: counter copy failed");
    if (reset &&
        cudaMemset(qtile::g_refine_dev, 0, sizeof(refined)) != cudaSuccess)
      throw_after_consuming("apa_refine_stats: counter reset failed");
  }
  const unsigned long long total = qtile::g_refine_total;
  if (reset) qtile::g_refine_total = 0;
  return {refined, total};
}

NDArray apa_int4_sdpa_noncausal(const NDArray& q, const NDArray& k,
                                const NDArray& v, float scale, float zthr,
                                bool refine_all) {
  if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4)
    throw std::runtime_error("apa_int4_sdpa_noncausal expects q/k/v rank 4");
  if (q.dtype != k.dtype || q.dtype != v.dtype)
    throw std::runtime_error("apa_int4_sdpa_noncausal dtype mismatch");
  if (q.device.type != k.device.type || q.device.index != k.device.index ||
      q.device.type != v.device.type || q.device.index != v.device.index)
    throw std::runtime_error("apa_int4_sdpa_noncausal device mismatch");
  if (q.dtype != DType::Float16 && q.dtype != DType::Float32)
    throw std::runtime_error("apa_int4_sdpa_noncausal supports float16/float32 only");

  const int64_t B = q.shape[0], H = q.shape[1];
  const int64_t Lq64 = q.shape[2], D64 = q.shape[3], Lk64 = k.shape[2];
  if (k.shape[0] != B || v.shape[0] != B || k.shape[1] != H || v.shape[1] != H ||
      k.shape[3] != D64 || v.shape[2] != Lk64 || v.shape[3] != D64)
    throw std::runtime_error("apa_int4_sdpa_noncausal shape mismatch");
  if (D64 <= 0 || D64 > 128 || (D64 & 1))
    throw std::runtime_error("apa_int4_sdpa_noncausal requires even head_dim in [2,128]");
  if (Lq64 < 0 || Lk64 <= 0)
    throw std::runtime_error("apa_int4_sdpa_noncausal requires non-empty key sequence");
  const int64_t rows64 = B * H * Lq64;
  const int64_t nkeys64 = B * H * Lk64;
  if (rows64 > std::numeric_limits<int>::max() || Lq64 > std::numeric_limits<int>::max() ||
      Lk64 > std::numeric_limits<int>::max())
    throw std::runtime_error("apa_int4_sdpa_noncausal shape exceeds CUDA launch range");

  NDArray out(q.shape, q.dtype, q.device);
  if (rows64 == 0) return out;
  const int Lq = (int)Lq64;
  const int Lk = (int)Lk64;
  const int D = (int)D64;
  constexpr int threads = 128;
  // engine mean = mul_scalar(sum, 1.0/cnt): double reciprocal cast to float.
  const float inv_cnt = (float)(1.0 / (double)Lk64);
  // EXP-APA-3: Q-tiled skeleton for fp16 D<=64 (no Lk-dependent shared
  // memory, so no key-length cap); fp32 and D>64 keep the streaming
  // skeleton. TC_ATTN_QTILE=0 forces legacy (the EXP-APA-2 reference).
  const bool use_qtile =
      (q.dtype == DType::Float16 && D <= 64 && qtile::enabled());
  // Per-row bulk cache in dynamic shared memory (legacy path only); stay
  // under the 48 KB default static+dynamic budget (DiT joint is 4442 keys =
  // 8.9 KB fp16).
  const size_t smem = refine_all ? 0 : (size_t)Lk * dtype_size(q.dtype);
  if (!use_qtile && smem > 44 * 1024)
    throw std::runtime_error(
        "apa_int4_sdpa_noncausal: key sequence too long for the shared bulk "
        "cache (S*sizeof(dtype) must be <= 44KB); use the composed path");

  // Bulk-K INT4 codes (2/byte) + per-key fp32 scale. Query-independent,
  // packed once per call; skipped entirely under refine_all.
  NDArray codes({B, H, Lk64, D64 / 2}, DType::Uint8, q.device);
  NDArray kscales({B, H, Lk64}, DType::Float32, q.device);
  if (use_qtile) {
    if (!refine_all) {
      const int warps_per_block = threads / 32;
      const int64_t pack_blocks =
          (nkeys64 + warps_per_block - 1) / warps_per_block;
      check_int_value("apa_int4_sdpa_noncausal", "pack launch grid", pack_blocks);
      require_cuda_storage("apa_int4_pack", {{"k", &k}, {"codes", &codes}, {"kscales", &kscales}});
      apa_int4_pack_kernel<__half><<<(unsigned)pack_blocks, threads>>>(
          static_cast<__half*>(k.data_ptr()),
          static_cast<uint8_t*>(codes.data_ptr()),
          static_cast<float*>(kscales.data_ptr()), nkeys64, D);
      cuda_check_last("apa_int4_pack");
    }
    const int num_qtiles = (int)ceil_div_nonneg(Lq, qtile::kTQ);
    const int64_t blocks = (int64_t)B * H * num_qtiles;  // <= rows64
    if (refine_all) {
      // r >= 1: no bulk pass; the kernel is exact streaming SDPA (fp32
      // scores, no fp16 rounding) — same as the legacy refine_all contract.
      // TC_APA_THR is deliberately not consulted (threshold-free path).
      require_cuda_storage("apa_int4_sdpa_noncausal", {{"q", &q}, {"k", &k}, {"v", &v}, {"out", &out}});
      qtile::attn_noncausal_f16_kernel<false, false>
          <<<(unsigned)blocks, qtile::kThreads>>>(
              static_cast<__half*>(q.data_ptr()),
              static_cast<__half*>(k.data_ptr()), nullptr, nullptr,
              static_cast<__half*>(v.data_ptr()),
              static_cast<__half*>(out.data_ptr()), Lq, Lk, D, num_qtiles,
              scale, 0.f, 0.f, nullptr);
    } else {
      // TC_APA_FRAC=1: lazily allocate the process-global refined-pair
      // counter and accumulate the denominator (padding rows never count).
      unsigned long long* frac_ptr = nullptr;
      if (qtile::frac_enabled()) {
        if (qtile::g_refine_dev == nullptr) {
          if (cudaMalloc(&qtile::g_refine_dev, sizeof(unsigned long long)) !=
                  cudaSuccess ||
              cudaMemset(qtile::g_refine_dev, 0, sizeof(unsigned long long)) !=
                  cudaSuccess)
            throw_after_consuming(
                "apa_int4_sdpa_noncausal: TC_APA_FRAC counter alloc failed");
        }
        frac_ptr = qtile::g_refine_dev;
        qtile::g_refine_total +=
            (unsigned long long)rows64 * (unsigned long long)Lk;
      }
      if (qtile::thr_ladder16()) {
        require_cuda_storage("apa_int4_sdpa_noncausal", {{"q", &q}, {"k", &k}, {"v", &v}, {"codes", &codes}, {"kscales", &kscales}, {"out", &out}});
        qtile::attn_noncausal_f16_kernel<true, true>
            <<<(unsigned)blocks, qtile::kThreads>>>(
                static_cast<__half*>(q.data_ptr()),
                static_cast<__half*>(k.data_ptr()),
                static_cast<uint8_t*>(codes.data_ptr()),
                static_cast<float*>(kscales.data_ptr()),
                static_cast<__half*>(v.data_ptr()),
                static_cast<__half*>(out.data_ptr()), Lq, Lk, D, num_qtiles,
                scale, zthr, inv_cnt, frac_ptr);
      } else {
        require_cuda_storage("apa_int4_sdpa_noncausal[qtile]", {{"q", &q}, {"k", &k}, {"v", &v}, {"codes", &codes}, {"kscales", &kscales}, {"out", &out}});
        qtile::attn_noncausal_f16_kernel<true, false>
            <<<(unsigned)blocks, qtile::kThreads>>>(
                static_cast<__half*>(q.data_ptr()),
                static_cast<__half*>(k.data_ptr()),
                static_cast<uint8_t*>(codes.data_ptr()),
                static_cast<float*>(kscales.data_ptr()),
                static_cast<__half*>(v.data_ptr()),
                static_cast<__half*>(out.data_ptr()), Lq, Lk, D, num_qtiles,
                scale, zthr, inv_cnt, frac_ptr);
      }
    }
    cuda_check_last("apa_int4_sdpa_noncausal[qtile]");
    return out;
  }
  DISPATCH_FLOAT(q.dtype, T, {
    if (!refine_all) {
      const int warps_per_block = threads / 32;
      const int64_t pack_blocks = (nkeys64 + warps_per_block - 1) / warps_per_block;
      check_int_value("apa_int4_sdpa_noncausal", "pack launch grid", pack_blocks);
      require_cuda_storage("apa_int4_pack", {{"k", &k}, {"codes", &codes}, {"kscales", &kscales}});
      apa_int4_pack_kernel<T><<<(unsigned)pack_blocks, threads>>>(
          static_cast<T*>(k.data_ptr()),
          static_cast<uint8_t*>(codes.data_ptr()),
          static_cast<float*>(kscales.data_ptr()), nkeys64, D);
      cuda_check_last("apa_int4_pack");
    }
    if (D <= 64) {
      require_cuda_storage("apa_int4_sdpa_noncausal", {{"q", &q}, {"k", &k}, {"v", &v}, {"codes", &codes}, {"kscales", &kscales}, {"out", &out}});
      apa_int4_sdpa_noncausal_kernel<T, 64><<<(unsigned)rows64, threads, smem>>>(
          static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
          static_cast<uint8_t*>(codes.data_ptr()),
          static_cast<float*>(kscales.data_ptr()),
          static_cast<T*>(v.data_ptr()), static_cast<T*>(out.data_ptr()),
          Lq, Lk, D, scale, zthr, inv_cnt, refine_all ? 1 : 0);
    } else {
      require_cuda_storage("apa_int4_sdpa_noncausal", {{"q", &q}, {"k", &k}, {"v", &v}, {"codes", &codes}, {"kscales", &kscales}, {"out", &out}});
      apa_int4_sdpa_noncausal_kernel<T, 128><<<(unsigned)rows64, threads, smem>>>(
          static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
          static_cast<uint8_t*>(codes.data_ptr()),
          static_cast<float*>(kscales.data_ptr()),
          static_cast<T*>(v.data_ptr()), static_cast<T*>(out.data_ptr()),
          Lq, Lk, D, scale, zthr, inv_cnt, refine_all ? 1 : 0);
    }
  });
  cuda_check_last("apa_int4_sdpa_noncausal");
  return out;
}

// ------------------------------------------------------------ fused RMSNorm
// One block per row; replaces the 9-launch / 9-alloc unfused chain
// (cast-up, mul, reduce, mul_scalar, add_scalar, pow, mul, mul-weight,
// cast-down) with a single kernel and a single output allocation. Numerics
// mirror the chain: fp32 accumulate, ms = ssum * (1/D), inv = powf(ms+eps,
// -0.5f) (matching ew_pow), out = (x_f32 * inv) * w, one rounding at the
// store. Only the summation ORDER differs (tree vs serial reduce).
namespace {
template <typename XT, typename OT>
__global__ void rms_norm_kernel(const XT* x, const float* w, OT* o,
                                int64_t D, float inv_d, float eps) {
  // fp64 accumulation: costs nothing (bandwidth-bound) and makes the mean
  // MORE accurate than the fp32 serial chain — measured to keep ppl inside
  // the +-0.05 gate where fp32 tree-reduce drifted 0.004 past it.
  __shared__ double sh[kT];
  const XT* xr = x + (int64_t)blockIdx.x * D;
  OT* orow = o + (int64_t)blockIdx.x * D;
  double ss = 0.0;
  for (int64_t c = threadIdx.x; c < D; c += blockDim.x) {
    float v = ld<XT>(xr, c);
    ss += (double)v * (double)v;
  }
  sh[threadIdx.x] = ss;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  float inv = powf((float)(sh[0] * (double)inv_d) + eps, -0.5f);
  for (int64_t c = threadIdx.x; c < D; c += blockDim.x)
    st<OT>(orow, c, ld<XT>(xr, c) * inv * w[c]);
}
}  // namespace

// ----------------------------------------------------- fused causal softmax
// Row-wise softmax with the BOTTOM-RIGHT-aligned causal bound computed from
// indices: row i of L queries over S keys sees columns 0..(S-L)+i (the
// rectangular KV-cache/prefix case; square reduces to standard causal). No
// mask tensor exists — masked columns are never read or written non-zero.
// Numerics: replaces eager's [+(-1e4) bias, max, sub, exp(->16-bit tensor),
// sum, div] chain. With the -1e4 bias eager's masked terms underflow to
// exactly 0.0, so skipping them is equivalent; max is order-independent; the
// sum here accumulates UNROUNDED fp32 expf values in fp64 (eager serially
// fp32-sums 16-bit-rounded exps) — strictly more accurate, single rounding
// at the store. One kernel + one alloc, ~3 row passes vs eager's ~6.
// NOTE: single-pass online softmax (Phase 3.2, incl. shape-dispatched) tried and
// REVERTED — best +8-11% < 15% gate; KERNEL_OPT_IMPLEMENTATION_LEDGER 2026-07-07.
namespace {
template <typename T>
__global__ void causal_softmax_kernel(const T* x, T* o, int64_t L, int64_t S) {
  __shared__ float shm[kT];
  __shared__ double shd[kT];
  int64_t row = blockIdx.x;
  int64_t i = row % L;                  // query index within the L rows
  int64_t visible = S - L + i + 1;      // bottom-right causal bound (S >= L)
  const T* xr = x + row * S;
  T* orow = o + row * S;

  // APA-MF2.1 item 2 (review F1): max starts at -inf (was -3.0e38f: a visible score
  // below it -- fp32 -3.3e38, bf16 -3.38e38 -- left m at the sentinel, every exp
  // underflowed and inv = 1/0 gave 0*inf = NaN). Unchanged for every row whose visible
  // max >= -3.0e38f. A row whose visible entries are all -inf stays NaN (as before).
  // Prior art: FlashAttention-2 (Dao 2023) m = -inf; PyTorch softmax -inf identity.
  float mx = -INFINITY;
  for (int64_t c = threadIdx.x; c < visible; c += blockDim.x)
    mx = fmaxf(mx, ld<T>(xr, c));
  shm[threadIdx.x] = mx;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if ((int)threadIdx.x < s)
      shm[threadIdx.x] = fmaxf(shm[threadIdx.x], shm[threadIdx.x + s]);
    __syncthreads();
  }
  float m = shm[0];

  double ss = 0.0;
  for (int64_t c = threadIdx.x; c < visible; c += blockDim.x)
    ss += (double)expf(ld<T>(xr, c) - m);
  shd[threadIdx.x] = ss;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if ((int)threadIdx.x < s) shd[threadIdx.x] += shd[threadIdx.x + s];
    __syncthreads();
  }
  float inv = (float)(1.0 / shd[0]);

  for (int64_t c = threadIdx.x; c < S; c += blockDim.x)
    st<T>(orow, c, c < visible ? expf(ld<T>(xr, c) - m) * inv : 0.0f);
}
}  // namespace

NDArray causal_softmax(const NDArray& scores) {
  if (scores.ndim() < 2) throw std::runtime_error("causal_softmax needs >=2D scores");
  int64_t L = scores.shape[scores.ndim() - 2];
  int64_t S = scores.shape[scores.ndim() - 1];
  if (S < L) throw std::runtime_error("causal_softmax: S < L (queries outnumber keys)");
  if (S > 0) check_int_value("causal_softmax", "rows (launch grid)", scores.numel() / S);
  NDArray out(scores.shape, scores.dtype, scores.device);
  // ENG1 E4 (DIV0-LAST1): the empty-result guard now runs before the division (S = 0 was a host division by zero,
  // undefined behaviour); the S < L refusal above still runs first, so S = 0 is empty only when L = 0. Prior art:
  // PyTorch softmax on an empty dimension (unverified -- lead to check: "torch.softmax empty").
  if (S == 0 || scores.numel() == 0) return out;
  int64_t rows = scores.numel() / S;
  DISPATCH_FLOAT(scores.dtype, T, {
    require_cuda_storage("causal_softmax", {{"scores", &scores}, {"out", &out}});
    causal_softmax_kernel<T><<<(int)rows, kT>>>(
        static_cast<T*>(scores.data_ptr()), static_cast<T*>(out.data_ptr()), L, S);
  });
  cuda_check_last("causal_softmax");
  return out;
}

NDArray rms_norm(const NDArray& x, const NDArray& w, double eps, DType out_dtype) {
  if (x.ndim() < 1) throw std::runtime_error("rms_norm needs >=1D input");
  if (w.dtype != DType::Float32)
    throw std::runtime_error("rms_norm expects fp32 weight (chain stores fp32)");
  int64_t D = x.shape[x.ndim() - 1];
  if (w.numel() != D) throw std::runtime_error("rms_norm weight/dim mismatch");
  if (D > 0) check_int_value("rms_norm", "rows (launch grid)", x.numel() / D);
  NDArray out(x.shape, out_dtype, x.device);
  // ENG1 E4 (DIV0-LAST1): the empty-result guard now runs before the division (D = 0 was a host division by zero,
  // undefined behaviour). Prior art: PyTorch's RMSNorm/layer norms return an empty tensor of the input's shape for
  // empty input (unverified -- lead to check: "torch.nn.functional.rms_norm empty").
  if (D == 0 || x.numel() == 0) return out;
  int64_t rows = x.numel() / D;
  DISPATCH_FLOAT(x.dtype, XT, {
    DISPATCH_FLOAT(out_dtype, OT, {
      require_cuda_storage("rms_norm", {{"x", &x}, {"w", &w}, {"out", &out}});
      rms_norm_kernel<XT, OT><<<(int)rows, kT>>>(
          static_cast<XT*>(x.data_ptr()), static_cast<float*>(w.data_ptr()),
          static_cast<OT*>(out.data_ptr()), D, 1.0f / (float)D, (float)eps);
    });
  });
  cuda_check_last("rms_norm");
  return out;
}

// ------------------------------------------------------- ring-buffer write
// In-place block write of L rows into a (.., CAP, D) buffer at ring
// positions (start + l) % CAP. THE decode-cache primitive: replaces the
// per-token cat+trim pair that allocated/copied the whole cache every
// step (~670MB/token across Gemma 4's 40 sliding layers — measured
// 0.8s/tok decode past 1K context from allocator churn alone).
// MUTATES buf: inference-only (throws under grad), and callers own the
// sharing contract — a written buffer must never be aliased by a held
// cache (copy on save/mount).
template <typename T>
__global__ void write_rows_kernel(T* __restrict__ buf,
                                  const T* __restrict__ src,
                                  int64_t CAP, int64_t L, int64_t D,
                                  int64_t start, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t d = i % D;
  int64_t l = (i / D) % L;
  int64_t b = i / (D * L);
  // BWD-F2 R4 (review BWDF1R1-F04): the host passes start already reduced to [0, CAP) and l < L <= CAP, so the ring
  // row is start + l or start + l - CAP; written as a comparison against CAP - start, no intermediate leaves
  // [0, CAP). Before, (start + l) % CAP overflowed int64 for start near INT64_MAX (INT64_MAX + 1 wraps to INT64_MIN,
  // and INT64_MIN % 3 = -2, a write before the buffer). For start in [0, CAP) the row is the old (start + l) % CAP.
  // Prior art: the standard overflow-free circular-buffer wrap (compare against the distance to the end instead of
  // adding then reducing); CERT INT32-C (unverified -- lead to check: "circular buffer index overflow modulo").
  int64_t row = (l < CAP - start) ? start + l : l - (CAP - start);
  buf[(b * CAP + row) * D + d] = src[i];
}

static int64_t product_dims(const Shape& shape, int first, int last);  // defined below (row-cache helpers)

void write_rows(NDArray& buf, const NDArray& src, int64_t start) {
  // BWD-F1 Amendment 1 C2: the messages name the operands (0 = buf, 1 = src) and their shapes; old texts are the
  // prefixes. Added terms, all on the host before any launch: buf and src on one device (and a CUDA device when there
  // is anything to copy); start >= 0 (the ring index (start + l) % CAP is negative for a negative start); the leading
  // extents compared as products of the leading dims (before: numel / (CAP * D), a host division by zero when CAP or
  // D is 0, and numel / (Ls * D) likewise). For CAP * D > 0 the products equal the old quotients, so accepted calls
  // are unchanged. Prior art: no prior art known to me beyond the ring-buffer arithmetic itself.
  const std::string ops_text = " (operand 0 buf " + copy_operand_text(buf) + ", operand 1 src " +
                               copy_operand_text(src) + ")";
  if (buf.dtype != src.dtype)
    throw std::runtime_error("write_rows: dtype mismatch" + ops_text);
  if (buf.ndim() < 2 || src.ndim() < 2)
    throw std::runtime_error("write_rows: need >=2D buf and src" + ops_text);
  // BWD-F2 R1 (BWDF1R1-F03), check what is read: the device term applies only when a copy will run (src has
  // elements). An empty write copies nothing and returns, as in Build B (which returned None for an empty write across
  // devices); BWD-F1 refused it.
  if (src.numel() > 0 && !same_device(buf.device, src.device))
    throw std::runtime_error("write_rows: device mismatch" + ops_text);
  int64_t D = buf.shape[buf.ndim() - 1];
  int64_t CAP = buf.shape[buf.ndim() - 2];
  int64_t Ls = src.shape[src.ndim() - 2];
  if (src.shape[src.ndim() - 1] != D)
    throw std::runtime_error("write_rows: last-dim mismatch" + ops_text);
  int64_t lead_b = product_dims(buf.shape, 0, buf.ndim() - 2);
  int64_t lead_s = product_dims(src.shape, 0, src.ndim() - 2);
  if (lead_b != lead_s)
    throw std::runtime_error("write_rows: leading-dim mismatch" + ops_text);
  if (Ls > CAP)
    throw std::runtime_error("write_rows: src rows exceed capacity" + ops_text);
  if (start < 0)
    throw std::runtime_error("write_rows: start " + std::to_string(start) + " is negative" + ops_text);
  int64_t n = src.numel();
  if (n && !buf.device.is_cuda())
    throw std::runtime_error("write_rows: CUDA tensors required" + ops_text);
  // BWD-F2 R4 (BWDF1R1-F04): reduce start modulo CAP on the host when a copy will run (n > 0 gives Ls >= 1 and
  // CAP >= Ls, so CAP > 0); the kernel's wrap then stays inside [0, CAP) without overflow. (start % CAP + l) % CAP
  // equals (start + l) % CAP wherever the latter did not overflow, so accepted writes land on the same rows.
  if (n) start %= CAP;
  if (n) {
    // write_rows is a raw row copy — works for any POD type. uint8 is
    // dispatched explicitly (the float-only DISPATCH_FLOAT macro throws
    // on it) so quantized KV-storage rings (uint8 kb/vb + scale buffers)
    // can ring-write in place exactly like the bf16 rings.
    if (buf.dtype == DType::Uint8) {
      require_cuda_storage("write_rows", {{"buf", &buf}, {"src", &src}});
      write_rows_kernel<uint8_t><<<nblk(n), kT>>>(
          static_cast<uint8_t*>(buf.data_ptr()),
          static_cast<uint8_t*>(src.data_ptr()), CAP, Ls, D, start, n);
      cuda_check_last("write_rows");
    } else {
      DISPATCH_FLOAT(buf.dtype, T, {
        require_cuda_storage("write_rows", {{"buf", &buf}, {"src", &src}});
        write_rows_kernel<T><<<nblk(n), kT>>>(
            static_cast<T*>(buf.data_ptr()),
            static_cast<T*>(src.data_ptr()), CAP, Ls, D, start, n);
      });
      cuda_check_last("write_rows");
    }
    buf.mark_modified();
  }
}

// -------------------------------------------------------- cache row splice
// Functional arena surgery: output = old[:head] + insert + old[tail_start:].
// Copies raw bytes so bf16/fp16/fp32/uint8 cache payloads all share the same
// kernel and exact-storage semantics.
__global__ void splice_rows_bytes_kernel(
    uint8_t* __restrict__ out, const uint8_t* __restrict__ old_cache,
    const uint8_t* __restrict__ insert, int64_t old_seq, int64_t insert_seq,
    int64_t out_seq, int64_t row_bytes, int64_t head_tokens,
    int64_t tail_start, int64_t nbytes) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nbytes) return;
  int64_t out_stride = out_seq * row_bytes;
  int64_t old_stride = old_seq * row_bytes;
  int64_t insert_stride = insert_seq * row_bytes;
  int64_t outer = i / out_stride;
  int64_t rem = i - outer * out_stride;
  int64_t row = rem / row_bytes;
  int64_t byte = rem - row * row_bytes;
  const uint8_t* src = nullptr;
  if (row < head_tokens) {
    src = old_cache + outer * old_stride + row * row_bytes + byte;
  } else if (row < head_tokens + insert_seq) {
    int64_t ins_row = row - head_tokens;
    src = insert + outer * insert_stride + ins_row * row_bytes + byte;
  } else {
    int64_t tail_row = tail_start + (row - head_tokens - insert_seq);
    src = old_cache + outer * old_stride + tail_row * row_bytes + byte;
  }
  out[i] = *src;
}

__global__ void export_rows_bytes_kernel(
    uint8_t* __restrict__ out, const uint8_t* __restrict__ cache,
    int64_t old_seq, int64_t out_seq, int64_t row_bytes,
    int64_t start, int64_t nbytes) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nbytes) return;
  int64_t out_stride = out_seq * row_bytes;
  int64_t old_stride = old_seq * row_bytes;
  int64_t outer = i / out_stride;
  int64_t rem = i - outer * out_stride;
  int64_t row = rem / row_bytes;
  int64_t byte = rem - row * row_bytes;
  out[i] = cache[outer * old_stride + (start + row) * row_bytes + byte];
}

// BWD-F2 R7 (review BWDF1R1-F08): emptiness first, then a checked product. Before, the leading-extent product
// multiplied in axis order, so empty views such as [2^32, 2^32, 0, 3, 1] overflowed int64 before the 0 was reached
// (Build B divided numel by the inner extents and got 0). A range with a zero extent is 0 (the exact count, and what
// the old product gave whenever it did not overflow); otherwise every extent is >= 1 and the product is bounded by the
// operand's element count, checked anyway. Prior art: P1T-FIX2's numel_of rule (this file); GCC's
// __builtin_mul_overflow (2015). Ours: its use for the row-cache leading and inner counts.
static int64_t product_dims(const Shape& shape, int first, int last) {
  for (int i = first; i < last; ++i)
    if (shape[i] == 0) return 0;
  int64_t out = 1;
  for (int i = first; i < last; ++i)
    if (__builtin_mul_overflow(out, shape[i], &out))
      throw std::overflow_error("row-cache op: the product of extents " + std::to_string(first) + ".." +
                                std::to_string(last - 1) + " of " + bcast_shape_text(shape) + " overflows int64");
  return out;
}

// BWD-F2 R10 (review BWDF1R1-F11): the dim refusal keeps the old text "<op>: dim out of range" as its prefix and adds
// the dim, the rank and the operand's position and shape (`operand`, the caller's context text). Prior art: P1T's
// contextual shape/dtype diagnostics in this repo; ours: this site.
static int normalize_dim(int dim, int nd, const char* where, const std::string& operand = std::string()) {
  int d = dim < 0 ? dim + nd : dim;
  if (d < 0 || d >= nd)
    throw std::runtime_error(std::string(where) + ": dim out of range: dim " + std::to_string(dim) + " for rank " +
                             std::to_string(nd) + operand);
  return d;
}

// BWD-F2 R10 (BWDF1R1-F11): a refusal raised while scanning a list of pairs or layers names the index. The exception
// keeps its type (pybind11 maps overflow_error and runtime_error to different Python types) and its text, followed by
// the position. Prior art: none known to me beyond exception chaining with context.
template <typename F>
static void with_index(const char* what, size_t i, size_t n, F&& f) {
  const std::string tag = " [" + std::string(what) + " " + std::to_string(i) + " of " + std::to_string(n) + "]";
  try {
    f();
  } catch (const std::overflow_error& e) {
    throw std::overflow_error(std::string(e.what()) + tag);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(std::string(e.what()) + tag);
  }
}

// BWD-F2 R7 (BWDF1R1-F08): checked sum of three extents (splice_rows' output extent; the arena's tail start).
static int64_t checked_add3(int64_t a, int64_t b, int64_t c, const std::string& what) {
  int64_t s = 0;
  if (__builtin_add_overflow(a, b, &s) || __builtin_add_overflow(s, c, &s))
    throw std::overflow_error(what + " overflows int64");
  return s;
}

// BWD-F3 E4 (review BWDF1R2-F07): a row-cache check runs the output's byte bound, the NDArray constructor's own
// function (ndarray_checked_nbytes), on the output shape it will construct, so a pair op refuses an output that
// cannot be built before any pair's allocation or launch. Before, splice_rows_check proved the new extent fits int64
// but left the byte bound to the constructor: in a pair list, an earlier pair allocated and launched before a later
// pair's output ([0, 2^62, 2] uint8: 2^63 bytes, counting the zero as 1) was refused. The text keeps the
// constructor's, after "<op>: the output " and before the operands. Called by export_rows_check, splice_rows_check,
// evict_rows_check, export_rope_rows_check and rope_apply_check, i.e. by every pair preflight (export_row_pair,
// export_row_pairs, swap_row_pairs_with_rope, evict_row_pairs, and the arena through swap or evict). Splice is the
// op that grows an extent past its operands'; the others' outputs have no larger extents than an operand's, but an
// operand can itself lie beyond the byte bound: an empty tensor reshaped to [0, 2^62, 2] (uint8) is a valid view
// (no bytes are allocated for it), and export_rows of its whole span has the same output shape, which this check
// refuses (BWD-F4 H3, review BWDF1R3-F03; before, this text said only splice can fire it). For an operand that was
// built by the constructor, the bound holds already and the call cannot fire. It is kept for one rule at every
// preflight. Prior art: the check-then-act split; ENG3-F1's byte bound (this file). No other prior art
// known to me. Ours: running the constructor's bound in the preflight.
static void preflight_out_bound(const char* op, const Shape& out_shape, DType dtype, const std::string& ctx) {
  try {
    (void)ndarray_checked_nbytes(out_shape, dtype);
  } catch (const std::overflow_error& e) {
    throw std::overflow_error(std::string(op) + ": the output " + e.what() + ctx);
  }
}

// BWD-F1 Amendment 1 C2: the row-cache copy ops' checks as host functions, so the paired/batched ops below can run
// every pair's checks before any pair's allocation or launch. Terms and old message texts (now prefixes, followed by
// the operand shapes) are unchanged; `start + len > old_seq` is written as `len > old_seq - start` (no overflow).
// Prior art: none known to me beyond the check-then-act split.
int export_rows_check(const NDArray& cache, int dim, int64_t start, int64_t len) {
  const std::string t = " (operand 0 cache " + copy_operand_text(cache) + ", dim " + std::to_string(dim) +
                        ", start " + std::to_string(start) + ", length " + std::to_string(len) + ")";
  if (!cache.device.is_cuda())
    throw std::runtime_error("export_rows: CUDA tensor required" + t);
  if (cache.ndim() == 0)
    throw std::runtime_error("export_rows: rank must be nonzero" + t);
  int d = normalize_dim(dim, cache.ndim(), "export_rows", t);
  int64_t old_seq = cache.shape[d];
  if (start < 0 || len < 0 || start > old_seq || len > old_seq - start)
    throw std::runtime_error("export_rows: invalid span" + t);
  Shape out_shape = cache.shape;  // BWD-F3 E4: the output's byte bound in the preflight (cannot fire: len <= old_seq)
  out_shape[d] = len;
  preflight_out_bound("export_rows", out_shape, cache.dtype, t);
  return d;
}

NDArray export_rows(const NDArray& cache, int dim, int64_t start,
                    int64_t len) {
  const int d = export_rows_check(cache, dim, start, len);
  int64_t old_seq = cache.shape[d];
  Shape out_shape = cache.shape;
  out_shape[d] = len;
  NDArray out(out_shape, cache.dtype, cache.device);
  // BWD-F2 R7: the inner-row byte count is formed only when bytes are copied (then every extent is >= 1 and the
  // product is bounded by the cache's byte count); an empty export with huge inner extents no longer multiplies.
  int64_t nbytes = out.numel() * (int64_t)dtype_size(cache.dtype);
  int64_t row_bytes = nbytes > 0 ? product_dims(cache.shape, d + 1, cache.ndim()) * (int64_t)dtype_size(cache.dtype)
                                 : 0;
  if (nbytes > 0) {
    require_cuda_storage("export_rows", {{"cache", &cache}, {"out", &out}});
    export_rows_bytes_kernel<<<nblk(nbytes), kT>>>(
        static_cast<uint8_t*>(out.data_ptr()),
        static_cast<const uint8_t*>(cache.data_ptr()),
        old_seq, len, row_bytes, start, nbytes);
    cuda_check_last("export_rows");
  }
  return out;
}

int splice_rows_check(const NDArray& old_cache, const Shape& insert_shape, DType insert_dtype,
                      const Device& insert_device, int dim, int64_t head_tokens, int64_t tail_start) {
  const std::string t = " (operand 0 old_cache " + copy_operand_text(old_cache) + ", operand 1 insert " +
                        bcast_shape_text(insert_shape) + " " + dtype_name(insert_dtype) + " on " +
                        insert_device.str() + ", dim " + std::to_string(dim) + ", head " +
                        std::to_string(head_tokens) + ", tail_start " + std::to_string(tail_start) + ")";
  if (old_cache.dtype != insert_dtype)
    throw std::runtime_error("splice_rows: dtype mismatch" + t);
  if (old_cache.device.type != insert_device.type ||
      old_cache.device.index != insert_device.index)
    throw std::runtime_error("splice_rows: device mismatch" + t);
  if (!old_cache.device.is_cuda())
    throw std::runtime_error("splice_rows: CUDA tensors required" + t);
  if (old_cache.ndim() == 0 || (int)insert_shape.size() != old_cache.ndim())
    throw std::runtime_error("splice_rows: rank mismatch" + t);
  int d = normalize_dim(dim, old_cache.ndim(), "splice_rows", t);
  for (int i = 0; i < old_cache.ndim(); ++i) {
    if (i != d && old_cache.shape[i] != insert_shape[i])
      throw std::runtime_error("splice_rows: shape mismatch outside splice dim" + t);
  }
  int64_t old_seq = old_cache.shape[d];
  if (head_tokens < 0 || tail_start < head_tokens || tail_start > old_seq)
    throw std::runtime_error("splice_rows: invalid head/tail" + t);
  // BWD-F2 R7 (BWDF1R1-F08): the output extent head + insert + (old - tail) as a checked sum, here in the check so a
  // batched op refuses it before any pair's work (each term is >= 0 after the line above).
  Shape out_shape = old_cache.shape;
  out_shape[d] = checked_add3(head_tokens, insert_shape[d], old_seq - tail_start, "splice_rows: the output extent" + t);
  // BWD-F3 E4 (BWDF1R2-F07): the output's byte bound, here in the check, so a pair op refuses it before any pair's
  // allocation or launch (before, only the constructor checked it, after earlier pairs had run).
  preflight_out_bound("splice_rows", out_shape, old_cache.dtype, t);
  return d;
}

NDArray splice_rows(const NDArray& old_cache, const NDArray& insert,
                    int dim, int64_t head_tokens, int64_t tail_start) {
  const int d = splice_rows_check(old_cache, insert.shape, insert.dtype, insert.device, dim, head_tokens,
                                  tail_start);
  int64_t old_seq = old_cache.shape[d];
  int64_t insert_seq = insert.shape[d];
  Shape out_shape = old_cache.shape;
  out_shape[d] = head_tokens + insert_seq + (old_seq - tail_start);  // checked in splice_rows_check
  NDArray out(out_shape, old_cache.dtype, old_cache.device);
  int64_t nbytes = out.numel() * (int64_t)dtype_size(old_cache.dtype);
  // BWD-F2 R7: the inner-row byte count only when bytes are copied (see export_rows).
  int64_t row_bytes = nbytes > 0
      ? product_dims(old_cache.shape, d + 1, old_cache.ndim()) * (int64_t)dtype_size(old_cache.dtype) : 0;
  if (nbytes > 0) {
    require_cuda_storage("splice_rows", {{"old_cache", &old_cache}, {"insert", &insert}, {"out", &out}});
    splice_rows_bytes_kernel<<<nblk(nbytes), kT>>>(
        static_cast<uint8_t*>(out.data_ptr()),
        static_cast<const uint8_t*>(old_cache.data_ptr()),
        static_cast<const uint8_t*>(insert.data_ptr()),
        old_seq, insert_seq, out_shape[d], row_bytes, head_tokens,
        tail_start, nbytes);
    cuda_check_last("splice_rows");
  }
  return out;
}

int evict_rows_check(const NDArray& old_cache, int dim, int64_t head_tokens, int64_t drop_tokens) {
  const std::string t = " (operand 0 old_cache " + copy_operand_text(old_cache) + ", dim " + std::to_string(dim) +
                        ", head " + std::to_string(head_tokens) + ", drop " + std::to_string(drop_tokens) + ")";
  if (!old_cache.device.is_cuda())
    throw std::runtime_error("evict_rows: CUDA tensor required" + t);
  if (old_cache.ndim() == 0)
    throw std::runtime_error("evict_rows: rank must be nonzero" + t);
  int d = normalize_dim(dim, old_cache.ndim(), "evict_rows", t);
  int64_t old_seq = old_cache.shape[d];
  if (head_tokens < 0 || drop_tokens < 0 || head_tokens > old_seq ||
      drop_tokens > old_seq - head_tokens)
    throw std::runtime_error("evict_rows: drop exceeds live tail" + t);
  Shape out_shape = old_cache.shape;  // BWD-F3 E4: the output's byte bound (cannot fire: the extent only shrinks)
  out_shape[d] = old_seq - drop_tokens;
  preflight_out_bound("evict_rows", out_shape, old_cache.dtype, t);
  return d;
}

NDArray evict_rows(const NDArray& old_cache, int dim, int64_t head_tokens,
                   int64_t drop_tokens) {
  const int d = evict_rows_check(old_cache, dim, head_tokens, drop_tokens);
  Shape insert_shape = old_cache.shape;
  insert_shape[d] = 0;
  NDArray empty(insert_shape, old_cache.dtype, old_cache.device);
  return splice_rows(old_cache, empty, d, head_tokens, head_tokens + drop_tokens);
}

// ------------------------------------------------------ fused RoPE apply
// out = x * cos[pos0+l] + rotate_half(x) * sin[pos0+l], one launch.
// The composed chain (2 table slices + 2 x-slices + neg + cat + 2 muls
// + add) is ~8 Python-dispatched launches PER TENSOR — at 2 tensors x
// 40 sliding layers that was ~14 ms of pure launch overhead per decoded
// token on the Gemma 4 port. Tables are (T, D) in x's dtype; rotation
// math in fp32. Inference-only.
template <typename T>
__global__ void rope_kernel(const T* __restrict__ x, const T* __restrict__ cs,
                            const T* __restrict__ sn, T* __restrict__ y,
                            int64_t pos0, int64_t L, int64_t D, int64_t n,
                            float sin_sign, int pair_swap) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t d = i % D;
  int64_t l = (i / D) % L;
  int64_t half = D >> 1;
  int64_t base = i - d;
  auto src_d = [half, pair_swap](int64_t dd) {
    return pair_swap ? ((dd < half) ? 2 * dd : 2 * (dd - half) + 1) : dd;
  };
  float xv = ld<T>(x, base + src_d(d));
  float xr = (d < half)
      ? -ld<T>(x, base + src_d(d + half))
      : ld<T>(x, base + src_d(d - half));
  int64_t t = (pos0 + l) * D + d;
  st<T>(y, i, xv * ld<T>(cs, t) + xr * ld<T>(sn, t) * sin_sign);
}

// BWD-F2 R3 (review BWDF1R1-F01, F05): the one validator of the RoPE tables, shared by rope_apply, export_rope_rows,
// the export and swap preflights and (through swap) the arena path. The kernels read rows [pos0, pos0 + rows) of BOTH
// tables at (pos0 + l) * D + d, so both tables must be (T, D) with T covering that span. Terms, in order, each with
// the caller's old text as the message prefix and `ctx` (the operand shapes, positions, pair) after it:
//  * dtype equality with the data (Build B's term, always);
//  * shape: both tables rank 2 with D columns (Build B checked cos's rank; sin's shape[1] was read on any rank);
//  * span, with subtraction-based bounds: 0 <= pos0, pos0 <= T and rows <= T - pos0 for cos AND sin (Build B checked
//    pos0 + L <= cos rows only, so a shorter sin table was read past its end and a negative pos0 read before both);
//  * only when the kernel will read (`reads`): both tables on the data's device, and a supported floating dtype (the
//    launch dtype DISPATCH_FLOAT would refuse after allocating). An empty call reads nothing and keeps Build B's
//    result (R1's rule: dtype and device terms only where bytes are read).
// (BWD-F2 held the rank, shape and span terms for every call, as R1 keeps rank and extent checks for every operand;
// BWD-F3 moves the span under `reads`, E1, and widens the rank term, E2.)
// BWD-F3 (review BWDF1R2-F01, F02, F08), the terms now, in order:
//  * dtype equality with the data, for every call (D1: a RoPE table's floating dtype must match the data's; this
//    closes F08 by ruling and is Build B's term too);
//  * layout (E2, F02): each table is a contiguous (T, D) storage: rank 2, or a rank above 2 whose extra (trailing)
//    extents are all 1, with D columns. The kernels index the flattened storage at (pos0 + l) * D + d, which is the
//    same element for [T, D] and [T, D, 1, ...] (NDArray storage is always contiguous). Ranks below 2, and extra
//    extents other than 1, are refused. Build B read sin's [T, D, 1] correctly and refused cos's; both are accepted;
//  * span (E1, F01), only when the kernel reads (`reads`: the launch has elements): the read rows [pos0, pos0 + rows)
//    lie in both tables, with subtraction-based bounds. An empty launch (rows = 0, D = 0 or an empty outer extent)
//    reads no table row and passes whatever the tables' lengths and pos0 (BWD-F2 refused it when a table was short);
//  * device and launch dtype, only when the kernel reads (BWD-F2's R1 terms, unchanged).
// The span term is unchanged for every launch that reads, so every refusal and result with elements is BWD-F2's.
// Prior art: the RoPE formulation (Su et al., 2021, "RoFormer: Enhanced Transformer with Rotary Position Embedding"),
// whose cos/sin tables are indexed by absolute position; taken as the read pattern. Subtraction-based bounds: CERT
// INT30-C/INT32-C style (unverified -- lead to check). The trailing-singleton layout rule: NumPy's squeeze of
// size-one axes leaves the same contiguous buffer (no specific prior art known to me for its use here). Ours: the
// shared validator, its term order and the reads condition on the span.
static bool rope_table_layout_ok(const NDArray& t, int64_t D) {
  // BWD-F4 H2 (review BWDF1R3-F02): a table above the engine's rank ceiling is refused (ruling D1: TC_MAX_DIMS = 8),
  // so [T, D, 1, 1, 1, 1, 1, 1, 1] (rank 9) is no longer accepted by the trailing-singleton rule. Rank 8 and below
  // are unchanged. No prior art known to me (the ceiling is this engine's own D1 ruling).
  if (t.ndim() < 2 || t.ndim() > TC_MAX_DIMS || t.shape[1] != D) return false;
  for (int i = 2; i < t.ndim(); ++i)
    if (t.shape[i] != 1) return false;
  return true;
}

static void rope_tables_check(const char* op, const char* xname, DType xdtype, const Device& xdevice, int64_t D,
                       int64_t rows, int64_t pos0, const NDArray& cs, const NDArray& sn, bool reads,
                       const std::string& ctx) {
  const std::string o(op);
  if (cs.dtype != xdtype || sn.dtype != xdtype)
    throw std::runtime_error(o + ": table/" + xname + " dtype mismatch" + ctx);
  if (!rope_table_layout_ok(cs, D) || !rope_table_layout_ok(sn, D))
    throw std::runtime_error(o + ": tables must be (T, D)" + ctx);
  if (reads && (pos0 < 0 || rows < 0 || pos0 > cs.shape[0] || rows > cs.shape[0] - pos0 || pos0 > sn.shape[0] ||
                rows > sn.shape[0] - pos0))
    throw std::runtime_error(o + ": position past table end" + ctx);
  if (reads && (!same_device(cs.device, xdevice) || !same_device(sn.device, xdevice)))
    throw std::runtime_error(o + ": tables must be on the " + xname + "'s device" + ctx);
  if (reads && !float_dtype(xdtype))
    throw std::runtime_error(o + ": op supports float32/float16/bfloat16 only" + ctx);
}

static std::string rope_ctx(const char* xname, const NDArray& x, const NDArray& cs, const NDArray& sn, int64_t pos0) {
  return std::string(" (") + xname + " " + copy_operand_text(x) + ", cos " + copy_operand_text(cs) + ", sin " +
         copy_operand_text(sn) + ", pos0 " + std::to_string(pos0) + ")";
}

// rope_apply's own refusals (Build B's texts), then the shared table validator; used by rope_apply and by the swap
// preflight on each rope insert, so both refuse the same inputs with the same texts.
static void rope_apply_check(const NDArray& x, const NDArray& cs, const NDArray& sn, int64_t pos0) {
  if (x.ndim() < 2) throw std::runtime_error("rope_apply needs >=2D input" + rope_ctx("x", x, cs, sn, pos0));
  const int64_t D = x.shape[x.ndim() - 1], L = x.shape[x.ndim() - 2];
  if (D % 2) throw std::runtime_error("rope_apply: odd head_dim" + rope_ctx("x", x, cs, sn, pos0));
  rope_tables_check("rope_apply", "x", x.dtype, x.device, D, L, pos0, cs, sn, x.numel() > 0,
                    rope_ctx("x", x, cs, sn, pos0));
  preflight_out_bound("rope_apply", x.shape, x.dtype, rope_ctx("x", x, cs, sn, pos0));  // BWD-F3 E4 (output = x)
}

NDArray rope_apply(const NDArray& x, const NDArray& cs, const NDArray& sn,
                   int64_t pos0, bool inverse, bool pair_swap) {
  rope_apply_check(x, cs, sn, pos0);  // BWD-F2 R3: every term before the allocation
  int64_t D = x.shape[x.ndim() - 1];
  int64_t L = x.shape[x.ndim() - 2];
  NDArray out(x.shape, x.dtype, x.device);
  int64_t n = x.numel();
  if (n) {
    DISPATCH_FLOAT(x.dtype, T, {
      require_cuda_storage("rope_apply", {{"x", &x}, {"cs", &cs}, {"sn", &sn}, {"out", &out}});
      rope_kernel<T><<<nblk(n), kT>>>(
          static_cast<T*>(x.data_ptr()), static_cast<T*>(cs.data_ptr()),
          static_cast<T*>(sn.data_ptr()), static_cast<T*>(out.data_ptr()),
          pos0, L, D, n, inverse ? -1.0F : 1.0F, pair_swap ? 1 : 0);
    });
    cuda_check_last("rope_apply");
  }
  return out;
}

template <typename T>
__global__ void export_rope_rows_kernel(
    const T* __restrict__ cache, const T* __restrict__ cs,
    const T* __restrict__ sn, T* __restrict__ out, int64_t old_seq,
    int64_t out_seq, int64_t D, int64_t start, int64_t pos0,
    int64_t n, float sin_sign, int pair_swap) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t d = i % D;
  int64_t l = (i / D) % out_seq;
  int64_t outer = i / (out_seq * D);
  int64_t half = D >> 1;
  int64_t src_base = (outer * old_seq + start + l) * D;
  auto src_d = [half, pair_swap](int64_t dd) {
    return pair_swap ? ((dd < half) ? 2 * dd : 2 * (dd - half) + 1) : dd;
  };
  float xv = ld<T>(cache, src_base + src_d(d));
  float xr = (d < half)
      ? -ld<T>(cache, src_base + src_d(d + half))
      : ld<T>(cache, src_base + src_d(d - half));
  int64_t t = (pos0 + l) * D + d;
  st<T>(out, i, xv * ld<T>(cs, t) + xr * ld<T>(sn, t) * sin_sign);
}

// BWD-F1 Amendment 1 C2: export_rope_rows copies cache rows with the rope tables. Added terms (before: unchecked):
// sn rank 2 (sn.shape[1] was read on any rank), sn rows covering the span like cs's (a shorter sn was read past its
// end), and the tables on the cache's device. Old message texts are the prefixes, followed by the operand shapes.
int export_rope_rows_check(const NDArray& cache, const NDArray& cs, const NDArray& sn, int dim, int64_t start,
                           int64_t len, int64_t pos0) {
  const std::string t = " (operand 0 cache " + copy_operand_text(cache) + ", operand 1 cos " + copy_operand_text(cs) +
                        ", operand 2 sin " + copy_operand_text(sn) + ", dim " + std::to_string(dim) + ", start " +
                        std::to_string(start) + ", length " + std::to_string(len) + ", pos0 " +
                        std::to_string(pos0) + ")";
  if (!cache.device.is_cuda())
    throw std::runtime_error("export_rope_rows: CUDA tensor required" + t);
  if (cache.ndim() < 2)
    throw std::runtime_error("export_rope_rows: needs >=2D input" + t);
  int d = normalize_dim(dim, cache.ndim(), "export_rope_rows", t);
  if (d != cache.ndim() - 2)
    throw std::runtime_error("export_rope_rows: seq dim must be -2" + t);
  int64_t D = cache.shape[cache.ndim() - 1];
  int64_t old_seq = cache.shape[d];
  if (D % 2) throw std::runtime_error("export_rope_rows: odd head_dim" + t);
  if (start < 0 || len < 0 || start > old_seq || len > old_seq - start)
    throw std::runtime_error("export_rope_rows: invalid span" + t);
  // BWD-F2 R3: the shared table validator (same terms as BWD-F1's, plus the launch dtype; the device term now applies
  // only when the export reads, which restores Build B's (0, 0, 2) result for an empty export with a host table, R1).
  // The export reads when its output has elements: the cache's shape with the seq extent replaced by len.
  Shape out_shape = cache.shape;
  out_shape[d] = len;
  rope_tables_check("export_rope_rows", "cache", cache.dtype, cache.device, D, len, pos0, cs, sn,
                    numel_of(out_shape) > 0, t);
  preflight_out_bound("export_rope_rows", out_shape, cache.dtype, t);  // BWD-F3 E4 (cannot fire: len <= old_seq)
  return d;
}

NDArray export_rope_rows(const NDArray& cache, const NDArray& cs,
                         const NDArray& sn, int dim, int64_t start,
                         int64_t len, int64_t pos0, bool inverse,
                         bool pair_swap) {
  const int d = export_rope_rows_check(cache, cs, sn, dim, start, len, pos0);
  int64_t D = cache.shape[cache.ndim() - 1];
  int64_t old_seq = cache.shape[d];
  Shape out_shape = cache.shape;
  out_shape[d] = len;
  NDArray out(out_shape, cache.dtype, cache.device);
  int64_t n = out.numel();
  if (n) {
    DISPATCH_FLOAT(cache.dtype, T, {
      require_cuda_storage("export_rope_rows", {{"cache", &cache}, {"cs", &cs}, {"sn", &sn}, {"out", &out}});
      export_rope_rows_kernel<T><<<nblk(n), kT>>>(
          static_cast<T*>(cache.data_ptr()), static_cast<T*>(cs.data_ptr()),
          static_cast<T*>(sn.data_ptr()), static_cast<T*>(out.data_ptr()),
          old_seq, len, D, start, pos0, n, inverse ? -1.0F : 1.0F,
          pair_swap ? 1 : 0);
    });
    cuda_check_last("export_rope_rows");
  }
  return out;
}

std::tuple<NDArray, NDArray> export_row_pair(
    const NDArray& raw_cache, const NDArray& rope_cache, const NDArray& cs,
    const NDArray& sn, int raw_dim, int rope_dim, int64_t raw_start,
    int64_t rope_start, int64_t len, int64_t pos0, bool inverse,
    bool pair_swap) {
  // BWD-F2 R3 (review BWDF1R1-F05): a pair op validates both sides before any work. Before, the raw export ran (and
  // allocated and launched) before the RoPE side was checked. Prior art: the check-then-act split (no specific prior
  // art known to me). Ours: its use here.
  export_rows_check(raw_cache, raw_dim, raw_start, len);
  export_rope_rows_check(rope_cache, cs, sn, rope_dim, rope_start, len, pos0);
  NDArray raw = export_rows(raw_cache, raw_dim, raw_start, len);
  NDArray rope = export_rope_rows(
      rope_cache, cs, sn, rope_dim, rope_start, len, pos0, inverse,
      pair_swap);
  return std::make_tuple(raw, rope);
}

std::tuple<std::vector<NDArray>, std::vector<NDArray>> export_row_pairs(
    const std::vector<NDArray>& raw_caches,
    const std::vector<NDArray>& rope_caches, const NDArray& cs,
    const NDArray& sn, int raw_dim, int rope_dim,
    const std::vector<int64_t>& raw_starts,
    const std::vector<int64_t>& rope_starts, int64_t len, int64_t pos0,
    bool inverse, bool pair_swap) {
  size_t n = raw_caches.size();
  if (rope_caches.size() != n || raw_starts.size() != n ||
      rope_starts.size() != n) {
    throw std::runtime_error("export_row_pairs: input list size mismatch");
  }
  // BWD-F1 Amendment 1 C2: every pair's checks before any pair's allocation or launch. BWD-F2: the RoPE check now
  // carries the launch dtype (R3, F05), and a refusal names the pair (R10, F11).
  for (size_t i = 0; i < n; ++i)
    with_index("pair", i, n, [&] {
      export_rows_check(raw_caches[i], raw_dim, raw_starts[i], len);
      export_rope_rows_check(rope_caches[i], cs, sn, rope_dim, rope_starts[i], len, pos0);
    });
  std::vector<NDArray> raw_out;
  std::vector<NDArray> rope_out;
  raw_out.reserve(n);
  rope_out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto out = export_row_pair(raw_caches[i], rope_caches[i], cs, sn, raw_dim,
                               rope_dim, raw_starts[i], rope_starts[i], len,
                               pos0, inverse, pair_swap);
    raw_out.push_back(std::get<0>(out));
    rope_out.push_back(std::get<1>(out));
  }
  return std::make_tuple(raw_out, rope_out);
}

std::tuple<std::vector<NDArray>, std::vector<NDArray>> swap_row_pairs_with_rope(
    const std::vector<NDArray>& raw_caches,
    const std::vector<NDArray>& rope_caches,
    const std::vector<NDArray>& raw_inserts,
    const std::vector<NDArray>& rope_inserts, const NDArray& cs,
    const NDArray& sn, int raw_dim, int rope_dim, int64_t head_tokens,
    int64_t tail_start, int64_t pos0, bool pair_swap) {
  size_t n = raw_caches.size();
  if (rope_caches.size() != n || raw_inserts.size() != n ||
      rope_inserts.size() != n) {
    throw std::runtime_error("swap_row_pairs_with_rope: input list size mismatch");
  }
  // BWD-F1 Amendment 1 C2: every pair's checks before any pair's allocation or launch: both splices, and rope_apply's
  // own refusal conditions for the rope insert (the same terms and texts as rope_apply, which still checks them; the
  // rope insert keeps its input's shape, dtype and device, so the rope splice is checked on the input).
  // BWD-F2 R3 (review BWDF1R1-F01, F05): the rope insert goes through rope_apply's own check (the shared table
  // validator: both tables' read spans, shape, device and launch dtype), not a partial copy of it; R10: a refusal
  // names the pair.
  for (size_t i = 0; i < n; ++i)
    with_index("pair", i, n, [&] {
      splice_rows_check(raw_caches[i], raw_inserts[i].shape, raw_inserts[i].dtype, raw_inserts[i].device, raw_dim,
                        head_tokens, tail_start);
      const NDArray& x = rope_inserts[i];
      rope_apply_check(x, cs, sn, pos0);
      splice_rows_check(rope_caches[i], x.shape, x.dtype, x.device, rope_dim, head_tokens, tail_start);
    });
  std::vector<NDArray> raw_out;
  std::vector<NDArray> rope_out;
  raw_out.reserve(n);
  rope_out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    raw_out.push_back(splice_rows(raw_caches[i], raw_inserts[i], raw_dim,
                                  head_tokens, tail_start));
    NDArray rope_insert = rope_apply(rope_inserts[i], cs, sn, pos0, false,
                                     pair_swap);
    rope_out.push_back(splice_rows(rope_caches[i], rope_insert, rope_dim,
                                   head_tokens, tail_start));
  }
  return std::make_tuple(raw_out, rope_out);
}

std::tuple<std::vector<NDArray>, std::vector<NDArray>> evict_row_pairs(
    const std::vector<NDArray>& raw_caches,
    const std::vector<NDArray>& rope_caches, int raw_dim, int rope_dim,
    int64_t head_tokens, int64_t drop_tokens) {
  size_t n = raw_caches.size();
  if (rope_caches.size() != n) {
    throw std::runtime_error("evict_row_pairs: input list size mismatch");
  }
  // BWD-F1 Amendment 1 C2: every pair's checks before any pair's allocation or launch.
  for (size_t i = 0; i < n; ++i)
    with_index("pair", i, n, [&] {  // BWD-F2 R10: a refusal names the pair
      evict_rows_check(raw_caches[i], raw_dim, head_tokens, drop_tokens);
      evict_rows_check(rope_caches[i], rope_dim, head_tokens, drop_tokens);
    });
  std::vector<NDArray> raw_out;
  std::vector<NDArray> rope_out;
  raw_out.reserve(n);
  rope_out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    raw_out.push_back(evict_rows(raw_caches[i], raw_dim, head_tokens,
                                 drop_tokens));
    rope_out.push_back(evict_rows(rope_caches[i], rope_dim, head_tokens,
                                  drop_tokens));
  }
  return std::make_tuple(raw_out, rope_out);
}

std::tuple<std::vector<NDArray>, std::vector<NDArray>, int64_t>
arena_row_pair_transaction(
    const std::vector<NDArray>& raw_caches,
    const std::vector<NDArray>& rope_caches,
    const std::vector<NDArray>& raw_inserts,
    const std::vector<NDArray>& rope_inserts, const NDArray& cs,
    const NDArray& sn, int raw_dim, int rope_dim, int64_t sink_tokens,
    int64_t current_mount_tokens, int64_t arena_width, bool pair_swap) {
  size_t layers = raw_caches.size();
  if (rope_caches.size() != layers) {
    throw std::runtime_error("arena_row_pair_transaction: cache list size mismatch");
  }
  if (sink_tokens < 0 || current_mount_tokens < 0 || arena_width < 0) {
    throw std::runtime_error("arena_row_pair_transaction: negative arena state");
  }
  if (raw_inserts.empty() && rope_inserts.empty()) {
    auto out = evict_row_pairs(raw_caches, rope_caches, raw_dim, rope_dim,
                               sink_tokens, current_mount_tokens);
    return std::make_tuple(std::get<0>(out), std::get<1>(out), (int64_t)0);
  }
  if (raw_inserts.size() != layers || rope_inserts.size() != layers) {
    throw std::runtime_error("arena_row_pair_transaction: insert list size mismatch");
  }
  // BWD-F2 R10 (BWDF1R1-F11): dim refusals name the layer and the insert's shape (old texts are the prefixes).
  auto ins_text = [&](const char* which, size_t i, const NDArray& a) {
    return std::string(" (layer ") + std::to_string(i) + " of " + std::to_string(layers) + ", " + which +
           " insert " + copy_operand_text(a) + ")";
  };
  int rd = normalize_dim(raw_dim, raw_inserts[0].ndim(),
                         "arena_row_pair_transaction raw", ins_text("raw", 0, raw_inserts[0]));
  int pd = normalize_dim(rope_dim, rope_inserts[0].ndim(),
                         "arena_row_pair_transaction rope", ins_text("rope", 0, rope_inserts[0]));
  int64_t mount_tokens = raw_inserts[0].shape[rd];
  if (mount_tokens < 0 || mount_tokens > arena_width) {
    throw std::runtime_error("arena_row_pair_transaction: mount exceeds arena width" +
                             ins_text("raw", 0, raw_inserts[0]) + ", arena width " + std::to_string(arena_width));
  }
  if (rope_inserts[0].shape[pd] != mount_tokens) {
    throw std::runtime_error("arena_row_pair_transaction: insert token mismatch" +
                             ins_text("rope", 0, rope_inserts[0]) + ", mount " + std::to_string(mount_tokens));
  }
  for (size_t i = 1; i < layers; ++i) {
    int rdi = normalize_dim(raw_dim, raw_inserts[i].ndim(),
                            "arena_row_pair_transaction raw", ins_text("raw", i, raw_inserts[i]));
    int pdi = normalize_dim(rope_dim, rope_inserts[i].ndim(),
                            "arena_row_pair_transaction rope", ins_text("rope", i, rope_inserts[i]));
    if (raw_inserts[i].shape[rdi] != mount_tokens ||
        rope_inserts[i].shape[pdi] != mount_tokens) {
      throw std::runtime_error("arena_row_pair_transaction: layer token mismatch" + ins_text("raw", i, raw_inserts[i]) +
                               "," + ins_text("rope", i, rope_inserts[i]) + ", mount " + std::to_string(mount_tokens));
    }
  }
  // BWD-F2 R7 (review BWDF1R1-F08): validate the arena span before forming tail_start = sink + current mount (both
  // are >= 0 here; their sum overflowed int64 unchecked before). The swap's preflight then checks the span against
  // every cache. Prior art: GCC's __builtin_add_overflow (2015); ours: the placement.
  const int64_t tail_start = checked_add3(sink_tokens, current_mount_tokens, 0,
                                          "arena_row_pair_transaction: sink_tokens " + std::to_string(sink_tokens) +
                                              " + current_mount_tokens " + std::to_string(current_mount_tokens));
  auto out = swap_row_pairs_with_rope(
      raw_caches, rope_caches, raw_inserts, rope_inserts, cs, sn, raw_dim,
      rope_dim, sink_tokens, tail_start, sink_tokens,
      pair_swap);
  return std::make_tuple(std::get<0>(out), std::get<1>(out), mount_tokens);
}

// -------------------------------------------- fused Gated DeltaNet step
// One decode token through one GDN layer in ONE launch (inference-only).
// Folds the l2norm(q,k), gate math (sigmoid / softplus / exp) and the
// delta-rule state update + readout that the composed path spends ~40
// Python-dispatched launches on. Reference math = HF Qwen3.5
// torch_recurrent_gated_delta_rule (decay applied BEFORE the delta
// correction; l2norm uses SUM + eps; q scaled 1/sqrt(Dk) after norm).
//
//   q,k:  (B, Hk, Dk) fp32  RAW post-conv heads (kernel maps v-head h
//                            to kq-head h / (H/Hk) and l2norms inside)
//   v:    (B, H,  Dv) fp32
//   a,b:  (B, H)      fp32  raw in_proj_a / in_proj_b outputs
//   A_neg,dt_bias: H fp32 elements (-exp(A_log), dt_bias)
//   state:(B, H, Dk, Dv) fp32 — FUNCTIONAL: a NEW state is returned
//   out:  (B, H, Dv) fp32
//
// Launch: grid (Dv/4, H, B), block (32, 4) — each warp owns one state
// COLUMN j; lane l holds rows l, l+32, ... in registers (Dk<=256).
// Yang, Kautz and Hatamizadeh (2024), Gated Delta Networks: serial recurrence.
// Project-Tensor gated_delta_step_kernel (2026): warp column. Local: retain across tokens.
// Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", arXiv 2412.06464 (ICLR 2025).
__device__ __forceinline__ void gated_delta_token(
    const float* qr, const float* kr, const float* v, const float* a,
    const float* b, const float* A_neg, const float* dtb, float* out,
    float* sl, int64_t row, int h, int j, int Dk, int Dv) {
  const int R = Dk >> 5, lane = threadIdx.x;
  float kl[8], ql[8];
  float sk = 0.f, sq = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) if (r < R) {
    const int i = lane + (r << 5);
    kl[r] = kr[i];
    ql[r] = qr[i];
    sk += kl[r] * kl[r];
    sq += ql[r] * ql[r];
  }
  for (int off = 16; off; off >>= 1) {
    sk += __shfl_down_sync(0xffffffffu, sk, off);
    sq += __shfl_down_sync(0xffffffffu, sq, off);
  }
  sk = __shfl_sync(0xffffffffu, sk, 0);
  sq = __shfl_sync(0xffffffffu, sq, 0);
  const float rk = rsqrtf(sk + 1e-6f);
  const float rq = rsqrtf(sq + 1e-6f) * rsqrtf((float)Dk);
  const float av = a[row] + dtb[h];
  const float softplus = fmaxf(av, 0.f) + log1pf(expf(-fabsf(av)));
  const float alpha = expf(A_neg[h] * softplus);
  const float beta = 1.f / (1.f + expf(-b[row]));
  float kv = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) if (r < R) {
    kv += sl[r] * (kl[r] * rk);
  }
  for (int off = 16; off; off >>= 1)
    kv += __shfl_down_sync(0xffffffffu, kv, off);
  kv = __shfl_sync(0xffffffffu, kv, 0);
  const float delta =
      (v[row * Dv + j] - alpha * kv) * beta;
  float o = 0.f;
#pragma unroll
  for (int r = 0; r < 8; ++r) if (r < R) {
    sl[r] = __fmaf_rn(alpha, sl[r], (kl[r] * rk) * delta);
    o += sl[r] * (ql[r] * rq);
  }
  for (int off = 16; off; off >>= 1)
    o += __shfl_down_sync(0xffffffffu, o, off);
  if (lane == 0) out[row * Dv + j] = o;
}

__device__ __forceinline__ void gated_delta_sequence(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ a,
    const float* __restrict__ b, const float* __restrict__ A_neg,
    const float* __restrict__ dtb, const float* __restrict__ state_in,
    float* __restrict__ state_out, float* __restrict__ out,
    int H, int Hk, int Dk, int Dv, int L) {
  const int j = blockIdx.x * blockDim.y + threadIdx.y;
  const int h = blockIdx.y, bb = blockIdx.z, lane = threadIdx.x;
  const int hk = h / (H / Hk);
  const int64_t base = ((int64_t)bb * H + h) * Dk * Dv + j;
  float sl[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) if (r * 32 < Dk)
    sl[r] = state_in[base + (int64_t)(lane + 32 * r) * Dv];
  for (int t = 0; t < L; ++t) {
    const int64_t token = (int64_t)bb * L + t;
    const int64_t offset = (token * Hk + hk) * Dk;
    gated_delta_token(q + offset, k + offset, v, a, b, A_neg, dtb, out,
                      sl, token * H + h, h, j, Dk, Dv);
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) if (r * 32 < Dk)
    state_out[base + (int64_t)(lane + 32 * r) * Dv] = sl[r];
}

__global__ void gated_delta_step_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ a,
    const float* __restrict__ b, const float* __restrict__ A_neg,
    const float* __restrict__ dtb, const float* __restrict__ state_in,
    float* __restrict__ state_out, float* __restrict__ out,
    int H, int Hk, int Dk, int Dv) {
  gated_delta_sequence(q, k, v, a, b, A_neg, dtb, state_in, state_out, out,
                       H, Hk, Dk, Dv, 1);
}

__global__ void gated_delta_prefill_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ a,
    const float* __restrict__ b, const float* __restrict__ A_neg,
    const float* __restrict__ dtb, const float* __restrict__ state_in,
    float* __restrict__ state_out, float* __restrict__ out,
    int H, int Hk, int Dk, int Dv, int L) {
  gated_delta_sequence(q, k, v, a, b, A_neg, dtb, state_in, state_out, out,
                       H, Hk, Dk, Dv, L);
}

template <typename Kernel, typename... Extra>
static void launch_gated_delta(
    const char* op, Kernel kernel, const NDArray& q, const NDArray& k,
    const NDArray& v, const NDArray& a, const NDArray& b, const NDArray& A_neg,
    const NDArray& dt_bias, const NDArray& state, NDArray& out, NDArray& new_state,
    int B, int H, int Hk, int Dk, int Dv, Extra... extra) {
  dim3 grid(Dv / 4, H, B), block(32, 4);
  require_cuda_storage(op, {{"q", &q}, {"k", &k}, {"v", &v}, {"a", &a}, {"b", &b}, {"A_neg", &A_neg}, {"dt_bias", &dt_bias}, {"state", &state}, {"new_state", &new_state}, {"out", &out}});
  kernel<<<grid, block>>>(
      static_cast<float*>(q.data_ptr()), static_cast<float*>(k.data_ptr()),
      static_cast<float*>(v.data_ptr()), static_cast<float*>(a.data_ptr()),
      static_cast<float*>(b.data_ptr()),
      static_cast<float*>(A_neg.data_ptr()),
      static_cast<float*>(dt_bias.data_ptr()),
      static_cast<float*>(state.data_ptr()),
      static_cast<float*>(new_state.data_ptr()),
      static_cast<float*>(out.data_ptr()), H, Hk, Dk, Dv, extra...);
  cuda_check_last(op);
}

static constexpr const char* gated_delta_names[] = {"q", "k", "v", "a", "b", "A_neg", "dt_bias", "state"};

static void check_gated_delta_devices(const char* op, const NDArray* const (&ins)[8]) {
  // Project-Tensor ENG8-H and ENG-DNPF1-F3 (2026): storage refusal and device mismatch diagnostic.
  int first_cuda = 0;
  while (first_cuda < 8 && !ins[first_cuda]->device.is_cuda()) ++first_cuda;
  for (int i = first_cuda + 1; i < 8; ++i)
    if (ins[i]->device.is_cuda() && ins[first_cuda]->device.index != ins[i]->device.index)
      throw std::runtime_error(std::string(op) + ": device mismatch between " +
                               gated_delta_names[first_cuda] + " and " + gated_delta_names[i]);
}

std::pair<NDArray, NDArray> gated_delta_step(
    const NDArray& q, const NDArray& k, const NDArray& v,
    const NDArray& a, const NDArray& b, const NDArray& A_neg,
    const NDArray& dt_bias, const NDArray& state) {
  const NDArray* ins[8] = {&q, &k, &v, &a, &b, &A_neg, &dt_bias, &state};
  check_gated_delta_devices("gated_delta_step", ins);
  for (int t = 0; t < 8; ++t)
    if (ins[t]->dtype != DType::Float32)
      throw std::runtime_error("gated_delta_step: all inputs must be fp32");
  if (state.ndim() != 4 || v.ndim() != 3 || q.ndim() != 3)
    throw std::runtime_error("gated_delta_step: bad ranks");
  for (int d = 0; d < 4; ++d) check_int_extent("gated_delta_step", "state", state.shape, d);
  check_int_extent("gated_delta_step", "v", v.shape, 1);
  check_int_extent("gated_delta_step", "q", q.shape, 1);
  if (state.shape[2] % 32 || state.shape[2] > 256 || state.shape[3] % 4)
    throw std::runtime_error("gated_delta_step: Dk%32==0<=256, Dv%4==0");
  if (v.shape[1] != state.shape[1])
    throw std::runtime_error("gated_delta_step: head mismatch");
  if (q.shape[1] == 0)
    throw std::runtime_error("gated_delta_step: q.shape[1] = 0 gives 0 key heads; refused");
  if (state.shape[1] % q.shape[1])
    throw std::runtime_error("gated_delta_step: head mismatch");
  const int B = (int)state.shape[0], H = (int)state.shape[1];
  const int Dk = (int)state.shape[2], Dv = (int)state.shape[3];
  const int Hk = (int)q.shape[1];
  NDArray out({(int64_t)B, (int64_t)H, (int64_t)Dv}, DType::Float32,
              state.device);
  NDArray new_state(state.shape, DType::Float32, state.device);
  launch_gated_delta("gated_delta_step", gated_delta_step_kernel, q, k, v, a, b,
                     A_neg, dt_bias, state, out, new_state, B, H, Hk, Dk, Dv);
  return {out, new_state};
}

std::pair<NDArray, NDArray> gated_delta_prefill(
    const NDArray& q, const NDArray& k, const NDArray& v,
    const NDArray& a, const NDArray& b, const NDArray& A_neg,
    const NDArray& dt_bias, const NDArray& state) {
  const NDArray* ins[8] = {&q, &k, &v, &a, &b, &A_neg, &dt_bias, &state};
  check_gated_delta_devices("gated_delta_prefill", ins);
  for (int t = 0; t < 8; ++t)
    if (ins[t]->dtype != DType::Float32)
      throw std::runtime_error("gated_delta_prefill: all inputs must be fp32");
  const char* op = "gated_delta_prefill";
  if (state.ndim() != 4 || q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 ||
      a.ndim() != 3 || b.ndim() != 3)
    throw std::runtime_error("gated_delta_prefill: bad ranks");
  for (int i : {7, 0, 1, 2, 3, 4})
    for (int d = 0; d < ins[i]->ndim(); ++d)
      check_int_extent(op, gated_delta_names[i], ins[i]->shape, d);
  const int B = state.shape[0], H = state.shape[1], Dk = state.shape[2], Dv = state.shape[3];
  const int L = q.shape[1], Hk = q.shape[2];
  if (!L)
    throw std::runtime_error("gated_delta_prefill: q.shape[1] must be positive");
  if (!B || !H || !Dk || !Dv || B > 65535 || H > 65535)
    throw std::runtime_error("gated_delta_prefill: state extents must be positive with B,H <= 65535");
  if (!Hk || H % Hk)
    throw std::runtime_error("gated_delta_prefill: q.shape[2] must be positive and divide state.shape[1]");
  if (Dk % 32 || Dk > 256 || Dv % 4)
    throw std::runtime_error("gated_delta_prefill: state requires Dk%32==0<=256, Dv%4==0");
  auto mismatch = [op](const char* name, const Shape& actual, const Shape& expected, const char* suffix = "") {
    throw std::runtime_error(std::string(op) + ": " + name + " shape " + bcast_shape_text(actual) +
                             ", expected " + bcast_shape_text(expected) + suffix);
  };
  const Shape q_shape{B, L, Hk, Dk}, v_shape{B, L, H, Dv}, gate_shape{B, L, H};
  if (q.shape != q_shape) mismatch("q", q.shape, q_shape);
  if (k.shape != q_shape) mismatch("k", k.shape, q_shape);
  if (v.shape != v_shape) mismatch("v", v.shape, v_shape);
  if (a.shape != gate_shape) mismatch("a", a.shape, gate_shape);
  if (b.shape != gate_shape) mismatch("b", b.shape, gate_shape);
  if (A_neg.numel() != H) mismatch("A_neg", A_neg.shape, {H}, " after flattening");
  if (dt_bias.numel() != H) mismatch("dt_bias", dt_bias.shape, {H}, " after flattening");
  require_cuda_storage(op, {{"q", &q}, {"k", &k}, {"v", &v}, {"a", &a},
                            {"b", &b}, {"A_neg", &A_neg}, {"dt_bias", &dt_bias}, {"state", &state}});
  NDArray out(v.shape, DType::Float32, state.device);
  NDArray new_state(state.shape, DType::Float32, state.device);
  launch_gated_delta(op, gated_delta_prefill_kernel, q, k, v, a, b, A_neg,
                     dt_bias, state, out, new_state, B, H, Hk, Dk, Dv, L);
  return {out, new_state};
}

// Yang, Kautz and Hatamizadeh, Gated Delta Networks (2024), recurrence.
// Yang et al., Parallelizing Linear Transformers with the Delta Rule over Sequence Length
// (2024), WY and chunking. flash-linear-attention (2024), chunked precedent.
// ENG-GDNC-D1/D1-F1 (2026), equations, replay and reverse pass. CUDA Programming
// Guide (2024), tiled matrix products. Local panel solves and workspace layout.
// Unverified — lead to check by title.
#ifndef GDNC_CHUNK
#define GDNC_CHUNK 128
#endif
namespace gdnc {
constexpr int C = GDNC_CHUNK;
static_assert(C == 64 || C == 128);
constexpr const char* op = "gated_delta_chunked";

struct Chunk {
  int H, J, K, V, L, start, n;
  int64_t base;
  float *q, *k, *v, *a, *b, *rate, *bias, *y, *dy;
  float *dq, *dk, *dv, *da, *db;
  float *X, *G, *Q, *Khat, *iq, *ik, *r, *beta, *w;
  float *gram, *qk, *D, *M, *P, *kx, *qx, *U;
  float *T, *kg, *Z, *dP, *dM, *dGram, *dRatio, *dbGram, *dQ, *dK;
  double *dp, *tail;

  __device__ int64_t row(int h, int i) const {
    return ((base + h / H) * L + start + i) * H + h % H;
  }
  __device__ int64_t key(int j, int i) const {
    return (((base + j / J) * L + start + i) * J + j % J) * K;
  }
};

template<class T>
__device__ T sum128(T x) {
  __shared__ T sums[4];
  int t = threadIdx.x;
  for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
  __syncthreads();
  if (!(t % 32)) sums[t / 32] = x;
  __syncthreads();
  return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

__global__ void prepare(Chunk s) {
  int i = blockIdx.x, j = blockIdx.y, t = threadIdx.x, u = j * s.n + i;
  int64_t off = s.key(j, i);
  float qq = 0, kk = 0;
  for (int d = t; d < s.K; d += 128) {
    float q = s.q[off+d], k = s.k[off+d];
    qq += q*q;
    kk += k*k;
  }
  float iq = rsqrtf(sum128(qq) + 1e-6f), ik = rsqrtf(sum128(kk) + 1e-6f);
  if (!t) { s.iq[u] = iq; s.ik[u] = ik; }
  for (int d = t; d < s.K; d += 128) {
    s.Q[u*s.K+d] = s.q[off+d] * iq * rsqrtf(float(s.K));
    s.Khat[u*s.K+d] = s.k[off+d] * ik;
  }
}

__global__ void gates(Chunk s) {
  __shared__ float g[C];
  int h = blockIdx.x, i = threadIdx.x, u = h*s.n + i;
  if (i < s.n) {
    int64_t row = s.row(h,i);
    float x = s.a[row] + s.bias[h%s.H];
    g[i] = s.rate[h%s.H] * (fmaxf(x,0.f) + log1pf(expf(-fabsf(x))));
    s.beta[u] = 1.f / (1.f + expf(-s.b[row]));
  }
  __syncthreads();
  // Higham (1993), recursive summation error bounds. Local widened column segments.
  // Unverified — lead to check "The Accuracy of Floating Point Summation".
  if (i < s.n) {
    double segment = 0;
    for (int j = 0; j < s.n; ++j) {
      segment += g[j];
      if (j == i) {
        s.r[u] = expf(float(segment));
        segment = 0;
      }
      s.D[(h*s.n+j)*s.n+i] = j < i ? 0.f : expf(float(segment));
    }
    s.w[u] = expf(float(segment));
  }
}

struct Plane {
  float* ptr;
  int group = 1;
  bool trans = false;
  float* scale = nullptr;

  __device__ float get(int h, int i, int j, int m, int n) const {
    if (i >= m || j >= n) return 0.f;
    int row = trans ? j : i, rows = trans ? n : m;
    float val = ptr[int64_t(h/group)*m*n + (trans ? j*m+i : i*n+j)];
    return scale ? val * scale[h*rows+row] : val;
  }
};

__global__ void product(Plane A, Plane B, float* dst, int m, int n, int k,
                        float sign, bool add, float* residual, float* decay) {
  __shared__ float a[32][16], b[16][32];
  const int t = threadIdx.x, y = blockIdx.y*32, x = blockIdx.x*32, h = blockIdx.z;
  float acc[8] = {};
  for (int l = 0; l < k; l += 16) {
    for (int f = t; f < 512; f += 128) {
      a[f/16][f%16] = A.get(h,y+f/16,l+f%16,m,k);
      b[f/32][f%32] = B.get(h,l+f/32,x+f%32,k,n);
    }
    __syncthreads();
#pragma unroll
    for (int d = 0; d < 16; ++d)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        acc[r] += a[t/32+4*r][d]*b[d][t%32];
    __syncthreads();
  }
  for (int r = 0; r < 8; ++r) {
    int i = y+t/32+4*r, j = x+t%32;
    if (i < m && j < n) {
      int64_t off = (int64_t(h)*m+i)*n+j;
      float v = sign*acc[r];
      if (add) v += dst[off];
      if (residual) v += decay[h*k+k-1]*residual[off];
      dst[off] = v;
    }
  }
}

template<bool Reverse>
__global__ void factors(Chunk s) {
  int h = blockIdx.z, j = 32*blockIdx.x + threadIdx.x%32, n = s.n;
  for (int l = threadIdx.x/32; l < 32; l += 4) {
    int i = 32*blockIdx.y + l;
    if (i >= n || j >= n) continue;
    int u = h*n+i, f = u*n+j;
    float beta = s.beta[u];
    if (!Reverse) {
      float d = s.D[f];
      s.M[f] = (i == j) + (i > j ? beta*d*s.gram[f] : 0.f);
      s.P[f] = d*s.qk[f];
    } else {
      float d = s.D[f], dm = i > j ? -s.dM[f] : 0.f;
      s.dbGram[f] = dm*d*s.gram[f];
      s.dGram[f] = dm*beta*d;
      float dp = s.dP[f]*d;
      s.dP[f] = dp;
      s.dRatio[f] = i > j ? dp*s.qk[f] + dm*beta*d*s.gram[f] : 0.f;
    }
  }
}

enum Stage { RHS, Readout, Adjoint, Value };
template<Stage stage>
__global__ void features(Chunk s) {
  int h = blockIdx.z, j = 32*blockIdx.x + threadIdx.x%32;
  for (int l = threadIdx.x/32; l < 32; l += 4) {
    int i = 32*blockIdx.y + l;
    if (i >= s.n || j >= s.V) continue;
    int u = h*s.n+i, f = u*s.V+j;
    int64_t off = s.row(h,i)*s.V+j;
    if (stage == RHS) {
      s.U[f] = s.beta[u]*(s.v[off]-s.r[u]*s.kx[f]);
      if (s.dy) s.T[f] = s.dy[off];
    }
    if (stage == Readout) s.y[off] = s.r[u]*s.qx[f] + s.kx[f];
    if (stage == Adjoint) s.Z[f] += s.w[u]*s.kg[f];
    if (stage == Value) s.dv[off] = s.kg[f] = s.beta[u]*s.Z[f];
  }
}

__global__ void solve(float* M, float* U, int n, int V, bool transpose) {
  __shared__ float panel[16][32], diag[16][17];
  int h = blockIdx.y, t = threadIdx.x, lane = t%32, col = blockIdx.x*32 + lane;
  M += h*n*n;
  U += h*n*V;
  for (int base = 0; base < n; base += 16) {
    int width = min(16, n-base);
    for (int f = t; f < 256; f += 128) {
      int i = base+f/16, j = base+f%16;
      if (i < n && j < n) diag[f/16][f%16] = transpose ? M[(n-1-j)*n+n-1-i] : M[i*n+j];
    }
    __syncthreads();
    if (t < 32 && col < V) {
      for (int l = 0; l < width; ++l) {
        int i = transpose ? n-1-base-l : base+l;
        float rhs = U[i*V+col];
        for (int j = 0; j < l; ++j) rhs -= diag[l][j]*panel[j][lane];
        panel[l][lane] = U[i*V+col] = rhs / diag[l][l];
      }
    }
    __syncthreads();
    for (int r = base+width+t/32; r < n; r += 4) {
      if (col >= V) continue;
      int i = transpose ? n-1-r : r;
      float rhs = U[i*V+col];
      for (int j = 0; j < width; ++j)
        rhs -= (transpose ? M[(n-1-base-j)*n+i] : M[i*n+base+j])*panel[j][lane];
      U[i*V+col] = rhs;
    }
    __syncthreads();
  }
}

__global__ void reduce_rows(Chunk s) {
  int h = blockIdx.y, i = blockIdx.x, t = threadIdx.x, n = s.n, u = h*n+i;
  // Higham (1993), wider summation; GDNC-B1-REV2 (2026), gate endpoints. Unverified — lead to check.
  float db = 0;
  double dp = 0, tail = 0;
  for (int j = t; j < s.V; j += 128) {
    int f = u*s.V+j;
    float kx = s.kx[f];
    db += s.Z[f]*(s.v[s.row(h,i)*s.V+j]-s.r[u]*kx);
    dp += s.r[u]*(s.T[f]*s.qx[f]-s.beta[u]*s.Z[f]*kx);
    if (i+1 < n) tail += s.w[u]*s.U[f]*s.kg[f];
  }
  if (t < n) {
    db += s.dbGram[u*n+t];
    dp += double(s.dRatio[u*n+t])-s.dRatio[(h*n+t)*n+i];
  }
  db = sum128(db);
  dp = sum128(dp);
  tail = sum128(tail);
  if (!t) {
    float beta = s.beta[u];
    s.db[s.row(h,i)] = db*beta*(1.f/(1.f+expf(s.b[s.row(h,i)])));
    s.dp[u] = dp-tail;
    s.tail[u] = tail;
  }
}

__global__ void reverse_scan(Chunk s) {
  int h = blockIdx.x, t = threadIdx.x, n = s.n;
  double dot = 0;
  for (int d = t; d < s.K*s.V; d += 128) {
    int64_t f = int64_t(h)*s.K*s.V+d;
    dot += s.X[f]*s.G[f];
  }
  double end = sum128(dot)*s.r[h*n+n-1];
  end += sum128(t < n ? s.tail[h*n+t] : 0.f);
  if (!t) {
    for (int i = n-1; i >= 0; --i) {
      end += s.dp[h*n+i];
      s.dp[h*n+i] = end;
    }
  }
}

__global__ void chain(Chunk s) {
  int i = blockIdx.x, h = blockIdx.y;
  int64_t row = s.row(h,i);
  float x = s.a[row]+s.bias[h%s.H];
  s.da[row] = float(s.dp[h*s.n+i])*s.rate[h%s.H]/(1.f+expf(-x));
}

__global__ void pull_norm(Chunk s) {
  int j = blockIdx.y, i = blockIdx.x, t = threadIdx.x, u = j*s.n+i;
  int64_t off = s.key(j,i);
  int group = s.H/s.J;
  float qq = 0, kk = 0, dq[2] = {}, dk[2] = {};
  for (int d = t; d < s.K; d += 128) {
    for (int h = j*group; h < (j+1)*group; ++h) {
      int f = (h*s.n+i)*s.K+d;
      dq[d/128] += s.dQ[f];
      dk[d/128] += s.dK[f];
    }
    dq[d/128] *= rsqrtf(float(s.K));
    qq += dq[d/128]*(s.q[off+d]*s.iq[u]);
    kk += dk[d/128]*s.Khat[u*s.K+d];
  }
  qq = sum128(qq);
  kk = sum128(kk);
  for (int d = t; d < s.K; d += 128) {
    s.dq[off+d] = (dq[d/128]-qq*(s.q[off+d]*s.iq[u]))*s.iq[u];
    s.dk[off+d] = (dk[d/128]-kk*s.Khat[u*s.K+d])*s.ik[u];
  }
}

static float* ptr(const NDArray& x) { return static_cast<float*>(x.data_ptr()); }

static std::vector<NDArray> run(const std::vector<NDArray>& raw, bool save,
                                const NDArray* entries, const NDArray* dy) {
  if (raw.size() != 7) throw std::runtime_error("gated_delta_chunked: expected seven inputs");
  const NDArray &q = raw[0], &k = raw[1], &v = raw[2], &a = raw[3], &b = raw[4];
  const NDArray* inputs[8] = {&q,&k,&v,&a,&b,&raw[5],&raw[6],&q};
  check_gated_delta_devices(op, inputs);
  for (const auto& x : raw)
    if (x.dtype != DType::Float32) throw std::runtime_error("gated_delta_chunked: all inputs must be fp32");
  if (q.ndim()!=4 || k.ndim()!=4 || v.ndim()!=4 || a.ndim()!=3 || b.ndim()!=3)
    throw std::runtime_error("gated_delta_chunked: bad ranks");
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < raw[i].ndim(); ++j)
      check_int_extent(op, gated_delta_names[i], raw[i].shape, j);
  const int B=q.shape[0], L=q.shape[1], J=q.shape[2], K=q.shape[3], H=v.shape[2], V=v.shape[3];
  if (!B || !L || !J || !K || !H || !V || B>65535 || H>65535 || K>256 || V>256 || H%J)
    throw std::runtime_error("gated_delta_chunked: invalid extents");
  if (k.shape!=q.shape || v.shape!=Shape{B,L,H,V} || a.shape!=Shape{B,L,H} || b.shape!=a.shape ||
      raw[5].numel()!=H || raw[6].numel()!=H)
    throw std::runtime_error("gated_delta_chunked: shape mismatch");
  require_cuda_storage(op, {{"q",&q},{"k",&k},{"v",&v},{"a",&a},{"b",&b},
                            {"A_neg",&raw[5]},{"dt_bias",&raw[6]}});
  int chunks = (L-1)/C+1;
  const Shape bank_shape{chunks,B,H,K,V};
  if (dy) {
    for (auto x : {entries, dy})
      if (!x || x->dtype!=q.dtype || !x->device.is_cuda() || x->device.index!=q.device.index)
        throw std::runtime_error("gated_delta_chunked: invalid backward operand");
    if (entries->shape!=bank_shape || dy->shape!=v.shape)
      throw std::runtime_error("gated_delta_chunked: backward shape mismatch");
  }
  CheckedDeviceGuard guard(q.device.index, op);
  auto alloc = [&](Shape shape) { return NDArray(shape, q.dtype, q.device); };
  Chunk s{};
  s.H=H; s.J=J; s.K=K; s.V=V; s.L=L;
  s.q=ptr(q); s.k=ptr(k); s.v=ptr(v); s.a=ptr(a); s.b=ptr(b);
  s.rate=ptr(raw[5]); s.bias=ptr(raw[6]);
  std::vector<NDArray> result;
  const int batch = std::min(B,65535/H), heads = batch*H;
  const int64_t state = int64_t(heads)*K*V, stride = int64_t(B)*H*K*V;
  // CUDA 11.2 (2020), stream-ordered release; apa_session_release (2026), scoped ownership. Unverified — lead to check.
  {
    NDArray carry;
    float* bank = nullptr;
    if (dy) {
      for (int i=0; i<5; ++i) result.push_back(alloc(raw[i].shape));
      s.dq=ptr(result[0]); s.dk=ptr(result[1]); s.dv=ptr(result[2]);
      s.da=ptr(result[3]); s.db=ptr(result[4]); s.dy=ptr(*dy);
      bank = ptr(*entries);
      carry = alloc({state});
      s.G = ptr(carry);
    } else {
      result.push_back(alloc(v.shape));
      s.y=ptr(result[0]);
      if (save) {
        result.push_back(alloc(bank_shape));
        bank = ptr(result[1]);
      } else {
        carry = alloc({2*state});
      }
    }
    const int64_t rows=int64_t(heads)*std::min(C,L), square=rows*std::min(C,L);
    const int64_t feature=rows*std::max(K,V);
    NDArray workspace=alloc({(dy ? 10 : 5)*square + (dy ? 10 : 5)*feature + (dy ? 9 : 5)*rows});
    float* cursor=ptr(workspace);
    if (dy) {
      s.dp=reinterpret_cast<double*>(cursor);
      s.tail=s.dp+rows;
      cursor+=4*rows;
    }
    for (auto p : {&s.iq,&s.ik,&s.r,&s.beta,&s.w}) { *p=cursor; cursor+=rows; }
    for (auto p : {&s.gram,&s.qk,&s.D,&s.M,&s.P}) { *p=cursor; cursor+=square; }
    for (auto p : {&s.Q,&s.Khat,&s.kx,&s.qx,&s.U}) { *p=cursor; cursor+=feature; }
    if (dy) {
      for (auto p : {&s.dP,&s.dM,&s.dGram,&s.dRatio,&s.dbGram}) { *p=cursor; cursor+=square; }
      for (auto p : {&s.T,&s.kg,&s.Z,&s.dQ,&s.dK}) { *p=cursor; cursor+=feature; }
    }
    std::initializer_list<std::pair<const char*,const NDArray*>> buffers = {
        {"q",&q},{"k",&k},{"v",&v},{"a",&a},{"b",&b},{"A_neg",&raw[5]},{"dt_bias",&raw[6]},
        {"workspace",&workspace},{"carry",carry.defined() ? &carry : nullptr},
        {"bank",dy ? entries : save ? &result[1] : nullptr},{"dy",dy},
        {"out",dy ? nullptr : &result[0]},{"dq",dy ? &result[0] : nullptr},
        {"dk",dy ? &result[1] : nullptr},{"dv",dy ? &result[2] : nullptr},
        {"da",dy ? &result[3] : nullptr},{"db",dy ? &result[4] : nullptr}};
    for (int base=0; base<B; base+=batch) {
      s.base=base;
      int count=std::min(batch,B-base), bh=count*H, group=H/J;
      float* initial=dy ? s.G : save ? bank+int64_t(base)*H*K*V : ptr(carry);
      require_cuda_storage(op, buffers);
      check_cuda_status(cudaMemsetAsync(initial,0,int64_t(bh)*K*V*sizeof(float),0),op,"cudaMemsetAsync");
      auto tiles=[&](int m,int n) { return dim3((n+31)/32,(m+31)/32,bh); };
      auto mm=[&](Plane A,Plane B,float* dst,int m,int n,int k,bool add=false,
                  float sign=1.f,float* residual=nullptr) {
        require_cuda_storage(op, buffers);
        product<<<tiles(m,n),128>>>(A,B,dst,m,n,k,sign,add,residual,s.r);
      };
      for (int step=0; step<chunks; ++step) {
        int chunk = dy ? chunks-1-step : step;
        int n = s.n = std::min(C,L-chunk*C);
        s.start=chunk*C;
        s.X=bank ? bank+chunk*stride+int64_t(base)*H*K*V : initial+(chunk%2)*state;
        dim3 keys(n,count*J), cols((V+31)/32,bh);
        require_cuda_storage(op, buffers);
        prepare<<<keys,128>>>(s);
        require_cuda_storage(op, buffers);
        gates<<<bh,128>>>(s);
        Plane Q{s.Q,group}, Key{s.Khat,group}, KT{s.Khat,group,true};
        mm(Key,KT,s.gram,n,n,K);
        mm(Q,KT,s.qk,n,n,K);
        require_cuda_storage(op, buffers);
        factors<false><<<tiles(n,n),128>>>(s);
        mm(Key,{s.X},s.kx,n,V,K);
        mm(Q,{s.X},s.qx,n,V,K);
        require_cuda_storage(op, buffers);
        features<RHS><<<tiles(n,V),128>>>(s);
        require_cuda_storage(op, buffers);
        solve<<<cols,128>>>(s.M,s.U,n,V,false);
        if (!dy) {
          mm({s.P},{s.U},s.kx,n,V,n);
          require_cuda_storage(op, buffers);
          features<Readout><<<tiles(n,V),128>>>(s);
          if (chunk+1 < chunks) {
            float* next=bank ? s.X+stride : initial+((chunk+1)%2)*state;
            mm(KT,{s.U,1,false,s.w},next,K,V,n,false,1.f,s.X);
          }
        } else {
          mm({s.T},{s.U,1,true},s.dP,n,n,V);
          mm({s.P,1,true},{s.T},s.Z,n,V,n);
          mm(Key,{s.G},s.kg,n,V,K);
          require_cuda_storage(op, buffers);
          features<Adjoint><<<tiles(n,V),128>>>(s);
          require_cuda_storage(op, buffers);
          solve<<<cols,128>>>(s.M,s.Z,n,V,true);
          mm({s.Z},{s.U,1,true},s.dM,n,n,V);
          require_cuda_storage(op, buffers);
          factors<true><<<tiles(n,n),128>>>(s);
          require_cuda_storage(op, buffers);
          reduce_rows<<<dim3(n,bh),128>>>(s);
          require_cuda_storage(op, buffers);
          reverse_scan<<<bh,128>>>(s);
          require_cuda_storage(op, buffers);
          chain<<<dim3(n,bh),1>>>(s);
          require_cuda_storage(op, buffers);
          features<Value><<<tiles(n,V),128>>>(s);
          Plane rt{s.T,1,false,s.r}, rdv{s.kg,1,false,s.r}, XT{s.X,1,true};
          mm(rt,XT,s.dQ,n,K,V);
          mm({s.dP},Key,s.dQ,n,K,n,true);
          mm({s.U,1,false,s.w},{s.G,1,true},s.dK,n,K,V);
          mm({s.dP,1,true},Q,s.dK,n,K,n,true);
          mm({s.dGram},Key,s.dK,n,K,n,true);
          mm({s.dGram,1,true},Key,s.dK,n,K,n,true);
          mm(rdv,XT,s.dK,n,K,V,true,-1.f);
          require_cuda_storage(op, buffers);
          pull_norm<<<keys,128>>>(s);
          if (chunk) {
            mm({s.Q,group,true},rt,s.G,K,V,n,false,1.f,s.G);
            mm(KT,rdv,s.G,K,V,n,true,-1.f);
          }
        }
        cuda_check_last(op);
      }
    }
  }
  guard.restore();
  return result;
}
}

std::vector<NDArray> gated_delta_chunked(const std::vector<NDArray>& inputs, bool save) {
  return gdnc::run(inputs,save,nullptr,nullptr);
}

std::vector<NDArray> gated_delta_chunked_backward(const std::vector<NDArray>& inputs,
                                                 const NDArray& bank, const NDArray& dy) {
  return gdnc::run(inputs,false,&bank,&dy);
}

// APA_SP1_ADDITION_BEGIN kernel_and_launcher
// APA-SP1: ascending-prefix BULK maximum, distinct from the mixed-score
// softmax maximum. A skipped key stays below final_bulk_max-delta; an early
// refinement may be conservative. This is NOT z-score-equivalent APA.
// One warp/CTA/row: coalesced dimensions, strictly ascending key visits.
// SP1.1 decode uses conservative partition-local prefixes; prefill stays SP1.
template <typename T, int CAP, bool DIAGNOSTICS>
__global__ void apa_selective_sp_kernel(
    const T* q, const T* k, const T* kq, const T* v, const T* sinks,
    T* out, uint8_t* selected, int H, int L, int S, int D, int VD,
    int KVH, int group, float scale, float delta, bool causal) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const int i = row % L, bh = row / L, h = bh % H, b = bh / H;
  const int64_t kvbh = (int64_t)b * KVH + h / group;
  const int smax = causal ? S - L + i + 1 : S;
  constexpr int N = (CAP + 31) / 32;
  constexpr unsigned FULL = 0xffffffffu;
  float qr[N], acc[N];
  #pragma unroll
  for (int t = 0; t < N; ++t) {
    const int d = lane + 32 * t;
    qr[t] = d < D ? ld<T>(q, (int64_t)row * D + d) : 0.f;
    acc[t] = 0.f;
  }
  float bulk_max = -INFINITY, m = -INFINITY, denom = 0.f;
  for (int j = 0; j < smax; ++j) {
    const int64_t koff = (kvbh * S + j) * D;
    float dot = 0.f;
    #pragma unroll
    for (int t = 0; t < N; ++t) {
      const int d = lane + 32 * t;
      if (d < D) dot += qr[t] * ld<T>(kq, koff + d);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(FULL, dot, off);
    const float bulk = __shfl_sync(FULL, dot, 0) * scale;
    bulk_max = fmaxf(bulk_max, bulk);
    const bool refine = bulk >= bulk_max - delta;
    float score = bulk;
    if (refine) {
      float ex = 0.f;
      #pragma unroll
      for (int t = 0; t < N; ++t) {
        const int d = lane + 32 * t;
        if (d < D) ex += qr[t] * ld<T>(k, koff + d);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        ex += __shfl_down_sync(FULL, ex, off);
      score = __shfl_sync(FULL, ex, 0) * scale;
    }
    if constexpr (DIAGNOSTICS) {
      if (lane == 0) selected[(int64_t)row * S + j] = refine ? 1 : 0;
    }
    const float next = fmaxf(m, score);
    const float correction = __expf(m - next);
    const float weight = __expf(score - next);
    denom = denom * correction + weight;
    #pragma unroll
    for (int t = 0; t < N; ++t) {
      const int d = lane + 32 * t;
      if (d < VD)
        acc[t] = acc[t] * correction + weight * ld<T>(v, (kvbh * S + j) * VD + d);
    }
    m = next;
  }
  if constexpr (DIAGNOSTICS) {
    for (int j = smax + lane; j < S; j += 32)
      selected[(int64_t)row * S + j] = 0;
  }
  if (sinks) {
    const float sink = ld<T>(sinks, h);
    const float next = fmaxf(m, sink);
    const float correction = __expf(m - next);
    denom = denom * correction + __expf(sink - next);
    #pragma unroll
    for (int t = 0; t < N; ++t) acc[t] *= correction;
  }
  const float inv = denom > 0.f ? 1.f / denom : 0.f;
  #pragma unroll
  for (int t = 0; t < N; ++t) {
    const int d = lane + 32 * t;
    if (d < VD) st<T>(out, (int64_t)row * VD + d, acc[t] * inv);
  }
}

#include "apa_sp1_1.cuh"

NDArray apa_selective_attention_sp(const NDArray& q, const NDArray& k,
    const NDArray& kq, const NDArray& v, float scale, float delta,
    bool is_causal, const NDArray* sinks, NDArray* selected) {
  const char* flag = std::getenv("TC_APA_SP");
  if (!flag || std::strcmp(flag, "1") != 0)
    throw std::runtime_error("apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)");
  if (!std::isfinite(scale) || scale <= 0.f || !std::isfinite(delta) || delta < 0.f)
    throw std::runtime_error("apa_sp: scale must be finite positive; delta finite nonnegative");
  if (q.ndim() != 4 || k.ndim() != 4 || kq.ndim() != 4 || v.ndim() != 4)
    throw std::runtime_error("apa_sp: q/k/kq/v must be rank four");
  if (q.dtype != DType::Float32 && q.dtype != DType::Float16 && q.dtype != DType::BFloat16)
    throw std::runtime_error("apa_sp: supports float32, float16, bfloat16 only");
  for (const NDArray* a : {&q, &k, &kq, &v}) {
    if (a->dtype != q.dtype || !a->device.is_cuda() || a->device.index != q.device.index)
      throw std::runtime_error("apa_sp: inputs must share CUDA device and dtype");
    for (int64_t n : a->shape)
      if (n <= 0 || n > std::numeric_limits<int>::max())
        throw std::runtime_error("apa_sp: dimensions must be positive and fit int");
  }
  const int64_t B = q.shape[0], H = q.shape[1], L = q.shape[2], D = q.shape[3];
  const int64_t KVH = k.shape[1], S = k.shape[2], VD = v.shape[3];
  if (k.shape != kq.shape || k.shape[0] != B || k.shape[3] != D ||
      v.shape[0] != B || v.shape[1] != KVH || v.shape[2] != S || H % KVH != 0)
    throw std::runtime_error("apa_sp: shape/GQA mismatch");
  if (is_causal && S < L)
    throw std::runtime_error("apa_sp: bottom-right causal requires S >= L");
  const int cap = (int)(D > VD ? D : VD);
  if (cap > TC_APA_MAXD || B > std::numeric_limits<int>::max() / H / L)
    throw std::runtime_error("apa_sp: dimension cap or launch range exceeded");
  if (sinks && (sinks->ndim() != 1 || sinks->shape[0] != H ||
      sinks->dtype != q.dtype || !sinks->device.is_cuda() || sinks->device.index != q.device.index))
    throw std::runtime_error("apa_sp: sinks must be [H] with matching dtype/device");
  const int rows = (int)(B * H * L);
  NDArray out({B,H,L,VD}, q.dtype, q.device);
  if (selected) *selected = NDArray({B,H,L,S}, DType::Uint8, q.device);
  DISPATCH_FLOAT(q.dtype, T, {
    if (L == 1) {
      apa_selective_sp_splitk_dispatch<T>(q,k,kq,v,sinks,out,selected,scale,delta,
          (int)H,(int)S,(int)D,(int)VD,(int)KVH,rows,cap);
    } else {
    auto launch = [&](auto cap_tag, auto diagnostic_tag) {
      constexpr int CAP = decltype(cap_tag)::value;
      constexpr bool DIAG = decltype(diagnostic_tag)::value;
      require_cuda_storage("apa_selective_attention_sp", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"sinks", sinks}, {"selected", selected}, {"out", &out}});
      apa_selective_sp_kernel<T,CAP,DIAG><<<rows,32>>>(
          static_cast<T*>(q.data_ptr()), static_cast<T*>(k.data_ptr()),
          static_cast<T*>(kq.data_ptr()), static_cast<T*>(v.data_ptr()),
          sinks ? static_cast<T*>(sinks->data_ptr()) : nullptr,
          static_cast<T*>(out.data_ptr()),
          selected ? static_cast<uint8_t*>(selected->data_ptr()) : nullptr,
          (int)H,(int)L,(int)S,(int)D,(int)VD,(int)KVH,(int)(H/KVH),scale,delta,is_causal);
    };
    auto dispatch_cap = [&](auto diag) {
      if (cap <= 64) launch(std::integral_constant<int,64>{},diag);
      else if (cap <= 128) launch(std::integral_constant<int,128>{},diag);
      else if (cap <= 256) launch(std::integral_constant<int,256>{},diag);
      else launch(std::integral_constant<int,512>{},diag);
    };
    if (selected) dispatch_cap(std::true_type{});
    else dispatch_cap(std::false_type{});
    }
  });
  cuda_check_last("apa_selective_sp");
  return out;
}
#include "apa_sp2.cuh"
// APA_SP1_ADDITION_END kernel_and_launcher

// BP-KERNEL-4 BEGIN: appended so all historical byte offsets stay fixed.
// Prior art: FlashAttention (Dao et al. 2022), FA-2 (Dao 2023): taken
// query-owned tiles, two-pass recomputation and online softmax rescaling.
// NVIDIA WMMA (2017; BF16 2020): taken 16x16x16 fragment API, via bk3.
// Ours: APA z-score statistics over visible |bulk| and masked exact tile.
// Unverified — lead to check "FlashAttention 2022", "FlashAttention-2 2023",
// "CUDA WMMA BF16". No order-statistic percentile or local tile threshold.
namespace bk4 {
using namespace bk3;
// Diagnostic specialization alone reads clocks/writes masks. clock64 cycles
// are CTA elapsed phase work, NOT additive wall time across resident CTAs.
// Prior art: NVIDIA clock64 instrumentation (CUDA 2007+), taken; phase split ours.
template<bool DIAG>
__global__ void forward(const BF* q,const BF* k,const BF* kq,const BF* v,
    BF* out,float* lse,float* thr,unsigned char* selected,float* cycles,
    int H,int KVH,int L,int S,int D,int VD,float scale,float zthr,bool causal) {
  int tid=threadIdx.x,warp=tid/32,qi=blockIdx.x*16,bh=blockIdx.y;
  int kh=(bh/H)*KVH+(bh%H)/(H/KVH);
  int64_t qb=(int64_t)bh*L*D,kb=(int64_t)kh*S*D,vb=(int64_t)kh*S*VD;
  __shared__ __align__(32) BF qs[16*128],ks[16*128],kqs[16*128],vs[16*128],ps[256];
  __shared__ __align__(32) float score[256],acc[16*128],tmp[16*128];
  __shared__ float sums[16],squares[16],th[16],m[16],den[16],corr[16];
  unsigned long long tick=0;float phase[7]={0,0,0,0,0,0,0};
  if constexpr(DIAG) {if(tid==0)tick=clock64();}
  for(int n=tid;n<16*128;n+=128) {
    int i=n/128,d=n%128;
    qs[n]=(qi+i<L && d<D)?q[qb+(int64_t)(qi+i)*D+d]:__float2bfloat16(0.f);
    acc[n]=0.f;
  }
  if(tid<16) {sums[tid]=squares[tid]=den[tid]=0.f;m[tid]=-1e30f;}
  __syncthreads();
  if constexpr(DIAG) {if(tid==0){phase[0]+=float(clock64()-tick);tick=clock64();}}
  int limit=causal?min(S,S-L+qi+16):S;
  for(int pass=0;pass<2;++pass) {
    for(int kj=0;kj<limit;kj+=16) {
      bool exceptional=false;
      for(int n=tid;n<16*128;n+=128) {
        int j=kj+n/128,d=n%128;
        kqs[n]=(j<S && d<D)?kq[kb+(int64_t)j*D+d]:__float2bfloat16(0.f);
        if(pass) {
          ks[n]=(j<S && d<D)?k[kb+(int64_t)j*D+d]:__float2bfloat16(0.f);
          vs[n]=(j<S && d<VD)?v[vb+(int64_t)j*VD+d]:__float2bfloat16(0.f);
          exceptional |= causal && j>=S-L+qi+1 && !isfinite(__bfloat162float(vs[n]));
        }
      }
      bool masked_tile=__syncthreads_or(exceptional);
      if constexpr(DIAG) {if(tid==0){phase[0]+=float(clock64()-tick);tick=clock64();}}
      if(warp==0) scores(qs,kqs,score,D);
      __syncthreads();
      if constexpr(DIAG) {if(tid==0){phase[1]+=float(clock64()-tick);tick=clock64();}}
      if(!pass) {
        if(tid<16 && qi+tid<L) {
          int count=causal?S-L+qi+tid+1:S;
          for(int j=0;j<16 && kj+j<count;++j) {
            float a=fabsf(score[tid*16+j]*scale);
            sums[tid]+=a;squares[tid]+=a*a;
          }
        }
        __syncthreads();
        if constexpr(DIAG) {if(tid==0){phase[2]+=float(clock64()-tick);tick=clock64();}}
      } else {
        for(int n=tid;n<256;n+=128) {
          int i=n/16,j=n%16,count=causal?S-L+qi+i+1:S;
          bool visible=qi+i<L && kj+j<count;
          float bulk=score[n]*scale;
          bool sel=visible && fabsf(bulk)>=th[i];
          if constexpr(DIAG) {
            if(qi+i<L && kj+j<S) selected[((int64_t)bh*L+qi+i)*S+kj+j]=sel;
          }
          float ex=0.f;
          if(sel) for(int d=0;d<D;++d) ex+=__bfloat162float(qs[i*128+d])*__bfloat162float(ks[j*128+d]);
          score[n]=visible?(sel?ex*scale:bulk):-1e30f;
        }
        __syncthreads();
        if constexpr(DIAG) {if(tid==0){phase[3]+=float(clock64()-tick);tick=clock64();}}
        if(tid<16) {
          int count=causal?S-L+qi+tid+1:S;
          float nm=m[tid];
          for(int j=0;j<16;++j) nm=fmaxf(nm,score[tid*16+j]);
          float c=__expf(m[tid]-nm),total=0.f;
          for(int j=0;j<16;++j) {
            float p=(qi+tid<L && kj+j<count)?__expf(score[tid*16+j]-nm):0.f;
            total+=p;ps[tid*16+j]=__float2bfloat16_rn(p);
          }
          corr[tid]=c;den[tid]=den[tid]*c+total;m[tid]=nm;
        }
        __syncthreads();
        if constexpr(DIAG) {if(tid==0){phase[4]+=float(clock64()-tick);tick=clock64();}}
        // Dao et al. (2022), causal tile masking. ENG7 retains the original WMMA dot for each row.
        int passes=masked_tile?min(16,L-qi):1;
        for(int r=0;r<passes;++r) {
          if(masked_tile) {
            for(int n=tid;n<16*128;n+=128) {
              int j=kj+n/128,d=n%128;
              vs[n]=(j<S-L+qi+r+1 && d<VD)?v[vb+(int64_t)j*VD+d]:__float2bfloat16(0.f);
            }
            __syncthreads();
          }
          for(int col=warp*16;col<128;col+=64) {
            CF frag;wmma::fill_fragment(frag,0.f);
            outer(ps,vs,col,frag);
            wmma::store_matrix_sync(tmp+col,frag,128,wmma::mem_row_major);
          }
          __syncthreads();
          int begin=masked_tile?r*128:0, end=masked_tile?begin+128:16*128;
          for(int n=begin+tid;n<end;n+=128) acc[n]=acc[n]*corr[n/128]+tmp[n];
          __syncthreads();
        }
        if constexpr(DIAG) {if(tid==0){phase[5]+=float(clock64()-tick);tick=clock64();}}
      }
    }
    if(!pass) {
      if(tid<16 && qi+tid<L) {
        float count=float(causal?S-L+qi+tid+1:S),mean=sums[tid]/count;
        th[tid]=mean+zthr*sqrtf(fmaxf(squares[tid]/count-mean*mean,0.f));
        thr[(int64_t)bh*L+qi+tid]=th[tid];
      }
      // Padded rows have no visible pairs; initialize their threshold too.
      if(tid<16 && qi+tid>=L)th[tid]=0.f;
      __syncthreads();
      if constexpr(DIAG) {if(tid==0){phase[2]+=float(clock64()-tick);tick=clock64();}}
    }
  }
  for(int n=tid;n<16*128;n+=128) {
    int i=n/128,d=n%128;
    if(qi+i<L && d<VD) out[((int64_t)bh*L+qi+i)*VD+d]=__float2bfloat16_rn(acc[n]/den[i]);
  }
  if(tid<16 && qi+tid<L)lse[(int64_t)bh*L+qi+tid]=m[tid]+logf(fmaxf(den[tid],1e-30f));
  __syncthreads();
  if constexpr(DIAG) {
    if(tid==0) {
      phase[6]+=float(clock64()-tick);
      for(int p=0;p<7;++p)cycles[((int64_t)bh*gridDim.x+blockIdx.x)*7+p]=phase[p];
    }
  }
}
// Shipped a uses WCOOP for L>1 (and pinned D=96). Match its warp reduction
// exactly for the selection receipt; tiny decode uses the shipped serial dot.
// Prior art: CUDA warp shuffle reduction (NVIDIA 2013), taken from shipped a.
__global__ void a_mask(const BF* q,const BF* kq,const float* thr,unsigned char* mask,
    int H,int KVH,int L,int S,int D,float scale,bool causal,bool wcoop) {
  int row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32,i=row%L;
  int kh=(row/L/H)*KVH+(row/L%H)/(H/KVH);
  for(int j=warp;j<S;j+=4) {
    float dot=0.f;
    if(wcoop) {
      for(int d=lane;d<D;d+=32) dot+=__bfloat162float(q[(int64_t)row*D+d])*__bfloat162float(kq[((int64_t)kh*S+j)*D+d]);
      for(int off=16;off>0;off>>=1)dot+=__shfl_down_sync(0xffffffff,dot,off);
    } else if(lane==0) {
      for(int d=0;d<D;++d)dot+=__bfloat162float(q[(int64_t)row*D+d])*__bfloat162float(kq[((int64_t)kh*S+j)*D+d]);
    }
    if(lane==0)mask[(int64_t)row*S+j]=(!causal || j<S-L+i+1) && fabsf(dot*scale)>=thr[row];
  }
}
} // bk4
std::tuple<NDArray,NDArray,NDArray,NDArray,NDArray> apa_selective_fwd_bk4(
    const NDArray& q,const NDArray& k,const NDArray& kq,const NDArray& v,
    float scale,float zthr,bool causal,const std::string& variant,bool diagnostic) {
  if(variant!="a" && variant!="h")throw std::runtime_error("BP-KERNEL-4: expected a/h");
  if(q.ndim()!=4 || k.ndim()!=4 || v.ndim()!=4 || kq.shape!=k.shape)throw std::runtime_error("BP-KERNEL-4: rank/shape");
  int64_t B=q.shape[0],H=q.shape[1],L=q.shape[2],D=q.shape[3],KVH=k.shape[1],S=k.shape[2],VD=v.shape[3];
  if(B<=0 || H<=0 || KVH<=0 || H%KVH || L<=0 || S<L || D<=0 || VD<=0 || D>128 || VD>128 || B*H*L>2147483647 || S>2147483647 || B*H>65535 ||
      k.shape!=Shape{B,KVH,S,D} || v.shape!=Shape{B,KVH,S,VD} || !std::isfinite(scale) || !std::isfinite(zthr))throw std::runtime_error("BP-KERNEL-4: geometry/scalar");
  for(auto x:{&q,&k,&kq,&v})if(!x->defined() || !x->device.is_cuda() || x->device.index!=q.device.index || x->dtype!=DType::BFloat16)throw std::runtime_error("BP-KERNEL-4: same CUDA BF16 required");
  NDArray out,lse,thr,mask,cycles;
  if(diagnostic) {
    mask=NDArray::zeros({B,H,L,S},DType::Uint8,q.device);
    cycles=NDArray::zeros({B,H,(L+15)/16,7},DType::Float32,q.device);
  }
  if(variant=="a") {
    std::tie(out,lse,thr)=apa_selective_fwd_train(q,k,kq,v,scale,zthr,causal);
    if(diagnostic)require_cuda_storage("apa_selective_fwd_bk4", {{"q", &q}, {"kq", &kq}, {"thr", &thr}, {"mask", &mask}});
    if(diagnostic)bk4::a_mask<<<B*H*L,128>>>((bk4::BF*)q.data_ptr(),(bk4::BF*)kq.data_ptr(),(float*)thr.data_ptr(),(unsigned char*)mask.data_ptr(),H,KVH,L,S,D,scale,causal,!((D>VD?D:VD)<=64 && apa_selective_decode_shaped(B*H*L,L)));
  } else {
    out=NDArray({B,H,L,VD},q.dtype,q.device);lse=NDArray({B,H,L},DType::Float32,q.device);thr=NDArray({B,H,L},DType::Float32,q.device);
    auto launch=[&](auto tag){constexpr bool DIAG=decltype(tag)::value;
      require_cuda_storage("apa_selective_fwd_bk4", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"out", &out}, {"lse", &lse}, {"thr", &thr}, {"mask", DIAG ? &mask : nullptr}, {"cycles", DIAG ? &cycles : nullptr}});
      bk4::forward<DIAG><<<dim3((L+15)/16,B*H),128>>>((bk4::BF*)q.data_ptr(),(bk4::BF*)k.data_ptr(),(bk4::BF*)kq.data_ptr(),(bk4::BF*)v.data_ptr(),(bk4::BF*)out.data_ptr(),(float*)lse.data_ptr(),(float*)thr.data_ptr(),DIAG?(unsigned char*)mask.data_ptr():nullptr,DIAG?(float*)cycles.data_ptr():nullptr,H,KVH,L,S,D,VD,scale,zthr,causal);
    };
    if(diagnostic)launch(std::true_type{});else launch(std::false_type{});
  }
  cuda_check_last("apa_selective_fwd_bk4");
  return {out,lse,thr,mask,cycles};
}
std::tuple<NDArray,NDArray,NDArray> apa_selective_fwd_train_variant(
    const NDArray& q,const NDArray& k,const NDArray& kq,const NDArray& v,
    float scale,float zthr,bool causal,const std::string& variant) {
  if(variant=="a")return apa_selective_fwd_train(q,k,kq,v,scale,zthr,causal);
  auto r=apa_selective_fwd_bk4(q,k,kq,v,scale,zthr,causal,variant,false);
  return {std::get<0>(r),std::get<1>(r),std::get<2>(r)};
}
// BP-KERNEL-4 END
}  // namespace tc

// APA-P1 port: Git three-way merge (2005), survey S5 dry run; inherited
// Project-Tensor SPQ1/SPQ4/SPQ6/EB2b/EB3/EB4 (2026), unchanged numerics.
#ifdef TC_APA_PACKED
// APA_SPO2_D1_BEGIN include
namespace tc {
#include "apa_spo/d1.cuh"
#include "apa_spo/launcher.cuh"
}
// APA_SPO2_D1_END include

#endif  // TC_APA_PACKED
