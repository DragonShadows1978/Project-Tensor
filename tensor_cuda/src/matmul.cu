// matmul.cu: batched matrix multiply via cuBLAS.
//
// Row-major C(M,N) = A(M,K) @ B(K,N). cuBLAS is column-major, so we compute
// C^T = B^T @ A^T by swapping operands: a column-major gemm with (N,M,K) and
// ldc=N produces exactly the row-major (M,N) result. Batched over leading dims
// with a simple per-batch loop (strided-batched is a later optimization).

#include "tc/core.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tc {

namespace {
cublasHandle_t g_handle = nullptr;
cublasHandle_t handle() {
  if (!g_handle) cublasCreate(&g_handle);
  return g_handle;
}
}  // namespace

// ENG4 (ENG-MM1, M2-M5): the operand predicate shared by this forward and ops::matmul_backward (ops.cpp).
// It reads shapes, dtypes and devices only; it makes no CUDA call, so every refusal below happens before the
// output allocation, the cuBLAS handle and the GEMM.
//
// Prior art: the strided-batched GEMM contract (cuBLAS documentation, cublas<t>gemmStridedBatched and
// cublasGemmStridedBatchedEx: matrix i of B starts at B + i * strideB, so strideB = 0 reuses one matrix, and the
// caller must make every batchCount-strided matrix lie inside its buffer; the batched BLAS proposal, Dongarra et
// al., 2017 -- year and title unverified, lead to check: "batched BLAS standard strided").
// NumPy's matmul broadcasting rule (numpy.matmul docs: leading dimensions broadcast, the result takes the broadcast
// batch shape) is the reference for which pairs are meaningful; this predicate accepts only the subset the GEMM
// below computes as written (equal batch shapes, or a single B matrix) and adds no broadcasting. Ours: the class
// split (a)/(b)/(c) that matches the backward the engine already differentiates, the refusal set, and the shared
// placement. The INT_MAX checks mirror the fp32 backward's (ops.cpp, BWD) for the int arguments of the cuBLAS API.
namespace {
std::string shape_text(const Shape& s) {
  std::string t = "[";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i) t += ", ";
    t += std::to_string(s[i]);
  }
  return t + "]";
}

std::string operand_text(const NDArray& a, const NDArray& b, bool trans_b) {
  return "A " + shape_text(a.shape) + " on " + a.device.str() + ", B " + shape_text(b.shape) + " on " +
         b.device.str() + ", trans_b=" + (trans_b ? "true" : "false");
}

MatmulOperandPlan refuse(MatmulOperandPlan p, MatmulOperandIssue issue, const std::string& what, const NDArray& a,
                         const NDArray& b, bool trans_b) {
  p.issue = issue;
  p.detail = what + " (" + operand_text(a, b, trans_b) + ")";
  return p;
}
}  // namespace

// ENG4-F3 Z1 (ENG4-REV3 F01): NDArray::zeros (kernels.cu, unchanged) discards cudaMemset's returned status, and F2
// read the thread's last-error slot afterwards instead, so a failed fill was seen only through the slot and an
// unrelated earlier error left pending there could be raised under the fill's label. This helper allocates exactly as
// NDArray::zeros does (the NDArray constructor), fills with cudaMemset (CUDA) or std::memset (host), and checks the
// fill's own return status; zero bytes make no fill and no CUDA call. It never reads or clears the slot.
// Prior art: the CUDA Runtime API's per-call return status, separate from its last-error slot (cudaGetLastError /
// cudaPeekAtLastError; CUDA 12.6 Runtime API); TensorCUDA's per-call status checks (ops.cpp check_backward_cuda).
// Ours: the helper and its two call sites.
NDArray zeros_checked(const Shape& shape, DType dtype, Device device, const char* where) {
  NDArray out(shape, dtype, device);
  const int64_t n = out.numel();
  if (n == 0) return out;
  const size_t bytes = static_cast<size_t>(n) * dtype_size(dtype);
  if (device.is_cuda()) {
    require_cuda_storage(where, {{"out", &out}});
    const cudaError_t status = cudaMemset(out.data_ptr(), 0, bytes);
    if (status != cudaSuccess) {
      std::runtime_error report(std::string(where) + ": cudaMemset failed: " + cudaGetErrorName(status) + ": " +
                                cudaGetErrorString(status));
      cudaGetLastError();
      throw report;
    }
  } else {
    std::memset(out.data_ptr(), 0, bytes);
  }
  return out;
}

MatmulOperandPlan matmul_operand_plan(const NDArray& a, const NDArray& b, bool trans_b) {
  MatmulOperandPlan p;
  const int nda = a.ndim(), ndb = b.ndim();
  if (nda < 2 || ndb < 2) return refuse(p, MatmulOperandIssue::Rank, "both operands need rank >= 2", a, b, trans_b);
  if (a.dtype != b.dtype)
    return refuse(p, MatmulOperandIssue::Dtype,
                  std::string("dtypes differ: A ") + dtype_name(a.dtype) + ", B " + dtype_name(b.dtype), a, b,
                  trans_b);
  // ENG4-F1 X1 (ENG4R1-F01): the GEMM below supports these three dtypes only. The check sits here, before the
  // forward allocates its output (a CUDA allocation for CUDA operands), instead of in the dispatch's final else.
  if (a.dtype != DType::Float32 && a.dtype != DType::Float16 && a.dtype != DType::BFloat16)
    return refuse(p, MatmulOperandIssue::UnsupportedDtype, std::string("operand dtype ") + dtype_name(a.dtype), a,
                  b, trans_b);
  // trans_b: C = alpha * A @ B^T with B stored row-major (N, K).
  p.m = a.shape[nda - 2];
  p.k = a.shape[nda - 1];
  p.kb = trans_b ? b.shape[ndb - 1] : b.shape[ndb - 2];
  p.n = trans_b ? b.shape[ndb - 2] : b.shape[ndb - 1];
  if (p.k != p.kb)
    return refuse(p, MatmulOperandIssue::InnerDim,
                  "inner dimensions differ: A's K " + std::to_string(p.k) + ", B's K " + std::to_string(p.kb), a, b,
                  trans_b);
  // M4: one device for both operands (a host and a CUDA operand, or two CUDA indices, are refused).
  if (a.device.type != b.device.type || a.device.index != b.device.index)
    return refuse(p, MatmulOperandIssue::Device, "operands are on different devices", a, b, trans_b);
  // M4: the cuBLAS API takes M, N, K, the leading dimensions (K or N) and the batch count as int.
  if (p.m > INT_MAX || p.n > INT_MAX || p.k > INT_MAX)
    return refuse(p, MatmulOperandIssue::Dim,
                  "GEMM dimension above INT_MAX: M " + std::to_string(p.m) + ", N " + std::to_string(p.n) + ", K " +
                      std::to_string(p.k),
                  a, b, trans_b);
  // Batch = product of A's leading dims. ENG4-F2 Y1 (ENG4R2-F01): a metadata reshape of a zero-element tensor can
  // carry leading extents whose plain product overflows int64 (for example 2^32 x 2^32 x 0), so the product is no
  // longer formed blindly. If any leading extent is 0 the batch is 0 (and passes the INT_MAX check); otherwise the
  // extents are multiplied one at a time and the pair is refused (BatchCount) as soon as the next product would
  // exceed INT_MAX, which keeps every intermediate product <= INT_MAX: no signed overflow is reachable. Values are
  // unchanged wherever the old product did not overflow (the same extents, multiplied in the same order).
  // Prior art: checked multiplication before overflow (CERT C INT32-C; GCC/Clang __builtin_mul_overflow, GCC 5,
  // 2015); the division-before-multiplication bound is the INT32-C form. Ours: the zero-first rule and the placement.
  for (int d = 0; d < nda - 2; ++d) p.out_shape.push_back(a.shape[d]);
  p.out_shape.push_back(p.m);
  p.out_shape.push_back(p.n);
  bool zero_leading = false;
  for (int d = 0; d < nda - 2; ++d) zero_leading = zero_leading || a.shape[d] == 0;
  p.batch = zero_leading ? 0 : 1;
  for (int d = 0; d < nda - 2 && !zero_leading; ++d) {
    const int64_t extent = a.shape[d];  // >= 1 here (no zero; NDArray extents are never negative)
    if (extent > INT_MAX / p.batch)
      return refuse(p, MatmulOperandIssue::BatchCount,
                    "GEMM batch count above INT_MAX: the product of A's leading extents exceeds " +
                        std::to_string(INT_MAX) + " at leading dimension " + std::to_string(d) + " (" +
                        std::to_string(p.batch) + " x " + std::to_string(extent) + ")",
                    a, b, trans_b);
    p.batch *= extent;
  }
  // M2/M3: the batch classes. The stride rule is the forward's original one, (ndb == nda) -> B stride K*N, else 0,
  // so every accepted pair keeps its pre-ENG4 strides (rank 2 x rank 2 is class (b) with an empty batch shape).
  if (nda == ndb) {
    // (b) equal ranks: the batch shapes must be equal dimension by dimension (a count match is not enough: equal
    // counts with different shapes pair matrices that NumPy would not pair). An all-ones B batch under a larger A
    // batch is refused too: no new broadcasting this round.
    for (int d = 0; d < nda - 2; ++d)
      if (a.shape[d] != b.shape[d])
        return refuse(p, MatmulOperandIssue::BatchShape,
                      "equal ranks need equal batch shapes, dimension by dimension", a, b, trans_b);
    p.batched_b = true;
  } else if (ndb > 2) {
    // (c) unequal ranks with a batched B: B is one matrix only if every leading extent is 1.
    for (int d = 0; d < ndb - 2; ++d)
      if (b.shape[d] != 1)
        return refuse(p, MatmulOperandIssue::BatchShape,
                      "unequal ranks need B rank 2 or a B batch of ones (every leading B extent 1)", a, b, trans_b);
    p.batched_b = false;
  } else {
    p.batched_b = false;  // (a) B rank 2 under a batched A
  }
  return p;
}

NDArray matmul(const NDArray& a, const NDArray& b, float alpha, bool trans_b) {
  // ENG4: every operand check runs here, before any CUDA call (allocation, handle, GEMM). The first three messages
  // keep their pre-ENG4 text as a prefix.
  const MatmulOperandPlan plan = matmul_operand_plan(a, b, trans_b);
  switch (plan.issue) {
    case MatmulOperandIssue::None: break;
    case MatmulOperandIssue::Rank: throw std::runtime_error("matmul needs >=2D inputs: " + plan.detail);
    case MatmulOperandIssue::Dtype: throw std::runtime_error("matmul dtype mismatch: " + plan.detail);
    case MatmulOperandIssue::InnerDim: throw std::runtime_error("matmul inner dim mismatch: " + plan.detail);
    case MatmulOperandIssue::UnsupportedDtype:
      throw std::runtime_error("matmul supports float32/float16/bfloat16 only: " + plan.detail);
    default: throw std::runtime_error("matmul refused: " + plan.detail);
  }

  // ENG4-F1 X2 (ENG4R1-F02): zero-size GEMMs never reach cuBLAS. Before, they did: K = 0 passed lda = 0 and N = 0
  // passed ldc = 0, both invalid (cuBLAS requires every leading dimension >= max(1, rows)); the status was discarded
  // and a nonempty K = 0 output was left unwritten. Now an empty output (M, N or the batch count 0) is returned as
  // is, and K = 0 with a nonempty output returns zeros, which is NumPy's matmul result for these shapes and what the
  // fp32 backward already returns (ops.cpp, `if (!k)`). Both use the predicate's own out_shape and K.
  // Prior art: cuBLAS documentation (lda/ldb/ldc >= max(1, rows)); NumPy's matmul on zero-size operands (an empty
  // result, or zeros when the contracted dimension is 0, the empty sum); the BLAS reference xGEMM quick-return
  // (M = 0 or N = 0 returns; K = 0 with beta = 0 sets C = 0). Ours: placement after the predicate.
  if (numel_of(plan.out_shape) == 0) return NDArray(plan.out_shape, a.dtype, a.device);  // 0 bytes: no allocation
  // ENG4-F2 Y3 / ENG4-F3 Z2: the K = 0 zeros come from zeros_checked, which checks cudaMemset's own return status
  // (a failed fill raises "matmul zero fill: cudaMemset failed: ...") and never reads the last-error slot.
  if (plan.k == 0) return zeros_checked(plan.out_shape, a.dtype, a.device, "matmul zero fill");

  // trans_b: C = alpha * A @ B^T with B stored row-major (N, K) — consumes the
  // operand without a materialized transpose copy (cuBLAS reads it via OP_T).
  int64_t M = plan.m, K = plan.k;
  int64_t Kb = plan.kb;
  int64_t N  = plan.n;

  // Batch = product of a's leading dims (b matches it or is one matrix: the predicate above).
  int64_t batch = plan.batch;
  Shape out_shape = plan.out_shape;
  bool b_batched = plan.batched_b;  // == (ndb == nda) for every accepted pair

  NDArray out(out_shape, a.dtype, a.device);
  int64_t strideA = M * K, strideB = Kb * N, strideC = M * N;
  // b may be a 2D operand broadcast across the batch: stride 0 reuses it (cuBLAS
  // strided-batched supports a zero stride). Collapse the former per-batch loop
  // into a single strided-batched launch — one kernel-launch + cuBLAS heuristic
  // pick for the whole batch instead of `batch` of them.
  int64_t sB = b_batched ? strideB : 0;
  float beta = 0.f;
  void* ap = a.data_ptr();
  void* bp = b.data_ptr();
  void* cp = out.data_ptr();
  // Column-major view: first operand slot holds B. Row-major B(N,K) read via
  // OP_T is the col-major (K,N) buffer with ld=K — same bytes, no copy.
  cublasOperation_t opB = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  int ldb = trans_b ? (int)K : (int)N;

  cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
  require_cuda_storage("matmul", {{"a", &a}, {"b", &b}, {"out", &out}});
  if (a.dtype == DType::Float32) {
    status = cublasSgemmStridedBatched(
        handle(), opB, CUBLAS_OP_N, (int)N, (int)M, (int)K,
        &alpha, reinterpret_cast<const float*>(bp), ldb, sB,
        reinterpret_cast<const float*>(ap), (int)K, strideA,
        &beta, reinterpret_cast<float*>(cp), (int)N, strideC, (int)batch);
  } else if (a.dtype == DType::Float16) {
    status = cublasGemmStridedBatchedEx(
        handle(), opB, CUBLAS_OP_N, (int)N, (int)M, (int)K,
        &alpha, bp, CUDA_R_16F, ldb, sB, ap, CUDA_R_16F, (int)K, strideA,
        &beta, cp, CUDA_R_16F, (int)N, strideC, (int)batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  } else if (a.dtype == DType::BFloat16) {
    status = cublasGemmStridedBatchedEx(
        handle(), opB, CUBLAS_OP_N, (int)N, (int)M, (int)K,
        &alpha, bp, CUDA_R_16BF, ldb, sB, ap, CUDA_R_16BF, (int)K, strideA,
        &beta, cp, CUDA_R_16BF, (int)N, strideC, (int)batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  } else {
    // unreachable since ENG4-F1 X1 (the predicate refuses other dtypes before the allocation); kept as a guard
    throw std::runtime_error("matmul supports float32/float16/bfloat16 only");
  }
  cuda_check_last("matmul");
  // ENG4-F1 X2: the GEMM's own status is no longer discarded. (The CUDA error check above runs first, so a missing
  // device keeps its pre-F1 message.) Prior art: cuBLAS documentation, cublasStatus_t and cublasGetStatusName.
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("matmul: cuBLAS GEMM returned ") + cublasGetStatusName(status) + " (" +
                             std::to_string(static_cast<int>(status)) + ")");
  return out;
}

namespace {
template<class Word> __device__ bool nonfinite_word(Word value, Word exponent) {
  return (value & exponent) == exponent;
}

template<class Word>
__global__ void mark_nonfinite_keys(const Word* value, unsigned int* keys, int64_t n,
                                    int cols, int keys_per_batch, Word exponent) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i < n; i += (int64_t)gridDim.x * blockDim.x) {
    if (nonfinite_word(value[i], exponent)) atomicOr(keys + (i / cols) % keys_per_batch, 1u);
  }
}

template<class Word>
__global__ void select_values(Word* output, const Word* value, int64_t n, int cols,
                              int keys, int lo, int hi, Word exponent) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i < n; i += (int64_t)gridDim.x * blockDim.x) {
    int key = (i / cols) % keys;
    Word v = value[i];
    output[i] = (key < lo || key >= hi) && nonfinite_word(v, exponent) ? Word(0) : v;
  }
}

void pv_check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::runtime_error report(std::string("causal PV: ") + cudaGetErrorString(status));
    cudaGetLastError();
    throw report;
  }
}

// ENG7 SB2 (2026), IEEE 754 exponent test. A2 shares the scan across causal PV callers.
template<class Word>
std::vector<int> nonfinite_keys(const NDArray& value, int keys, int cols, Word exponent, int first_key) {
  int grid = (int)std::min<int64_t>(65535, (value.numel() - 1) / 256 + 1);
  NDArray flags = zeros_checked({keys}, DType::Float32, value.device, "causal PV key flags");
  require_cuda_storage("causal PV mark keys", {{"value", &value}, {"flags", &flags}});
  mark_nonfinite_keys<<<grid, 256>>>(static_cast<const Word*>(value.data_ptr()),
      static_cast<unsigned int*>(flags.data_ptr()), value.numel(), cols, keys, exponent);
  cuda_check_last("causal PV mark keys");
  std::vector<unsigned int> host(keys - first_key);
  require_cuda_storage("causal PV key flags", {{"flags", &flags}});
  pv_check(cudaMemcpy(host.data(), static_cast<unsigned int*>(flags.data_ptr()) + first_key,
                      host.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
  std::vector<int> exceptional;
  for (int k = first_key; k < keys; ++k) if (host[k - first_key]) exceptional.push_back(k);
  return exceptional;
}

// Dao et al. (2022), predicate masking. ENG7 groups equal visibility of exceptional V keys around the original GEMM.
template<class Word>
NDArray causal_pv_typed(const NDArray& weights, const NDArray& value, int rows,
                        int64_t first, int window, const MatmulOperandPlan& plan, Word exponent) {
  int keys = plan.k, cols = plan.n;
  int grid = (int)std::min<int64_t>(65535, (value.numel() - 1) / 256 + 1);
  auto exceptional = nonfinite_keys(value, keys, cols, exponent, 0);
  if (exceptional.empty()) return matmul(weights, value);
  NDArray filtered(value.shape, value.dtype, value.device);
  NDArray out(plan.out_shape, weights.dtype, weights.device);
  // ENG8A-F1 R-F1. Prior art: saturating arithmetic before a clamp (CERT INT32-C).
  auto bounds = [&](int r) {
    int hi = (int)std::clamp<int64_t>(std::clamp<int64_t>(first, -int64_t(rows) - 1, keys) + r + 1, 0, keys);
    return std::pair<int,int>{window > 0 ? std::max(0, hi - window) : 0, hi};
  };
  auto visible = [&](std::pair<int,int> range) {
    return std::make_pair(std::lower_bound(exceptional.begin(), exceptional.end(), range.first),
                          std::lower_bound(exceptional.begin(), exceptional.end(), range.second));
  };
  for (int r = 0; r < rows;) {
    auto range = bounds(r);
    auto span = visible(range);
    int end = r + 1;
    while (end < rows && visible(bounds(end)) == span) ++end;
    bool mask = span.first != exceptional.begin() || span.second != exceptional.end();
    if (mask) {
      require_cuda_storage("causal PV select", {{"value", &value}, {"filtered", &filtered}});
      select_values<<<grid, 256>>>(static_cast<Word*>(filtered.data_ptr()), static_cast<const Word*>(value.data_ptr()),
                                   value.numel(), cols, keys, range.first, range.second, exponent);
      cuda_check_last("causal PV select");
    }
    NDArray group = matmul(weights, mask ? filtered : value);
    if (r == 0 && end == rows) return group;
    size_t offset = (size_t)r * cols * sizeof(Word);
    size_t width = (size_t)(end - r) * cols * sizeof(Word);
    for (int64_t start = 0; start < out.numel(); start += (int64_t)rows * cols) {
      size_t byte = (size_t)start * sizeof(Word) + offset;
      require_cuda_storage("causal PV", {{"group", &group}, {"out", &out}});
      pv_check(cudaMemcpyAsync(static_cast<char*>(out.data_ptr()) + byte,
                               static_cast<const char*>(group.data_ptr()) + byte,
                               width, cudaMemcpyDeviceToDevice));
    }
    r = end;
  }
  return out;
}
} // namespace

std::vector<int> masked_nonfinite_keys(const NDArray& weights, const NDArray& value) {
  const auto plan = matmul_operand_plan(weights, value, false);
  if (plan.issue != MatmulOperandIssue::None || !value.device.is_cuda() || plan.m < 2 ||
      plan.k < plan.m || !plan.n || !plan.batch) return {};
  int first_key = static_cast<int>(plan.k - plan.m + 1);
  if (value.dtype == DType::Float32)
    return nonfinite_keys(value, plan.k, plan.n, uint32_t(0x7f800000), first_key);
  return nonfinite_keys(value, plan.k, plan.n,
                        uint16_t(value.dtype == DType::Float16 ? 0x7c00 : 0x7f80), first_key);
}

// ENG8-A R-A4/R-A5: the same scan from key 0, for a general mask and tc.causal_pv. Prior art: ENG7 SB2 (this repo).
std::vector<int> nonfinite_value_keys(const NDArray& weights, const NDArray& value) {
  const auto plan = matmul_operand_plan(weights, value, false);
  if (plan.issue != MatmulOperandIssue::None || !value.device.is_cuda() || !plan.k || !plan.m || !plan.n ||
      !plan.batch) return {};
  if (value.dtype == DType::Float32)
    return nonfinite_keys(value, plan.k, plan.n, uint32_t(0x7f800000), 0);
  return nonfinite_keys(value, plan.k, plan.n, uint16_t(value.dtype == DType::Float16 ? 0x7c00 : 0x7f80), 0);
}

NDArray causal_pv(const NDArray& weights, const NDArray& value, int chunk_rows,
                  int64_t first_query, int window) {
  const auto plan = matmul_operand_plan(weights, value, false);
  if (plan.issue != MatmulOperandIssue::None || !value.device.is_cuda() || !plan.k ||
      !plan.m || !plan.n || !plan.batch) return matmul(weights, value);
  if (chunk_rows <= 0 || plan.m % chunk_rows != 0) throw std::logic_error("causal PV row geometry");
  if (value.dtype == DType::Float32)
    return causal_pv_typed(weights, value, chunk_rows, first_query, window, plan, uint32_t(0x7f800000));
  return causal_pv_typed(weights, value, chunk_rows, first_query, window, plan,
                         uint16_t(value.dtype == DType::Float16 ? 0x7c00 : 0x7f80));
}

}  // namespace tc
