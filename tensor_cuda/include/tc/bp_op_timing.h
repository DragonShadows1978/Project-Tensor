#pragma once
// BP-CENSUS-1, opt-in/default-OFF observation only.
// Prior art: NVIDIA CUDA events / controlled operator profiling (CUDA system,
// 2007 onward; exact documentation year unverified — lead to check
// "CUDA events elapsed time profiler overhead"). Nested exclusive accounting
// follows call-tree profilers (gprof, Graham/Kessler/McKusick, 1982;
// unverified — lead to check). Ours: GRAPA boundaries and boundary memory tags.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>
#include <stdexcept>

namespace tc { namespace bp {
struct Sample {
  size_t used = 0, total = 0, pool_used = 0, pool_reserved = 0;
};
struct Row {
  std::string name;
  float inclusive_ms = 0, exclusive_ms = 0, child_ms = 0;
  Sample before, after;
  cudaEvent_t start = nullptr, stop = nullptr;
  size_t id = 0;
};
inline constexpr const char* source_pin = "a9effc827e8fe76bea1af05c636546517ee63cf7d1fa0bb2739a91a6acd5ed38";
inline thread_local bool enabled = false;
inline thread_local std::vector<Row> rows;
inline thread_local std::vector<size_t> stack;
inline thread_local size_t next_id = 0;
// ENG8A-F2 R-G4. Prior art: the CUDA Runtime error model (cudaGetLastError returns and resets); P1T-FIX8 report-first.
inline void check(cudaError_t e) {
  if (e == cudaSuccess) return;
  std::runtime_error report(cudaGetErrorString(e));
  cudaGetLastError();
  throw report;
}
inline Sample sample() {
  Sample s; size_t free = 0;
  check(cudaMemGetInfo(&free, &s.total)); s.used = s.total - free;
  int dev = 0; cudaMemPool_t pool;
  check(cudaGetDevice(&dev)); check(cudaDeviceGetDefaultMemPool(&pool, dev));
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &s.pool_used));
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &s.pool_reserved));
  return s;
}
inline cudaEvent_t wall_start = nullptr, wall_stop = nullptr;
inline void wall_begin() {
  check(cudaDeviceSynchronize());
  check(cudaEventCreate(&wall_start)); check(cudaEventCreate(&wall_stop));
  check(cudaEventRecord(wall_start, 0));
}
inline float wall_end() {
  check(cudaEventRecord(wall_stop, 0)); check(cudaEventSynchronize(wall_stop));
  float ms = 0; check(cudaEventElapsedTime(&ms, wall_start, wall_stop));
  check(cudaEventDestroy(wall_start)); check(cudaEventDestroy(wall_stop));
  wall_start = wall_stop = nullptr; return ms;
}
inline void configure(bool on) {
  if (!stack.empty()) throw std::runtime_error("BP timer has unclosed scopes");
  const char* value = std::getenv("TC_OP_TIMING");
  if (on && (!value || std::strcmp(value, "1")))
    throw std::runtime_error("BP timing requires TC_OP_TIMING=1");
  enabled = on; rows.clear(); next_id = 0;
}
inline size_t begin(const std::string& name) {
  if (!enabled) return static_cast<size_t>(-1);
  check(cudaDeviceSynchronize());
  Row row; row.name = name; row.before = sample();
  check(cudaEventCreate(&row.start)); check(cudaEventCreate(&row.stop));
  check(cudaEventRecord(row.start, 0));
  row.id = next_id;
  rows.push_back(row); stack.push_back(rows.size() - 1);
  return next_id++;
}
inline void end(size_t index) {
  if (index == static_cast<size_t>(-1)) return;
  if (stack.empty() || rows.at(stack.back()).id != index)
    throw std::runtime_error("BP timer stack mismatch");
  Row& row = rows.at(stack.back());
  check(cudaEventRecord(row.stop, 0)); check(cudaEventSynchronize(row.stop));
  check(cudaEventElapsedTime(&row.inclusive_ms, row.start, row.stop));
  row.after = sample();
  row.exclusive_ms = row.inclusive_ms - row.child_ms;
  check(cudaEventDestroy(row.start)); row.start = nullptr;
  check(cudaEventDestroy(row.stop)); row.stop = nullptr;
  stack.pop_back();
  if (!stack.empty()) rows.at(stack.back()).child_ms += row.inclusive_ms;
}
inline void quiet(cudaError_t e) noexcept {
  if (e != cudaSuccess) cudaGetLastError();
}
// ENG8A-F3 R-K5. Prior art: scope guards (Alexandrescu and Marginean, 2000).
inline void drop(size_t index) noexcept {
  if (std::none_of(stack.begin(), stack.end(), [&](size_t at) { return rows[at].id == index; })) return;
  while (!stack.empty()) {
    const size_t at = stack.back();
    stack.pop_back();
    const bool own = rows[at].id == index;
    if (rows[at].start) quiet(cudaEventDestroy(rows[at].start));
    if (rows[at].stop) quiet(cudaEventDestroy(rows[at].stop));
    rows.erase(rows.begin() + static_cast<std::ptrdiff_t>(at));
    if (own) return;
  }
}
// ENG8A-F2 R-G4. Prior art: C++17 std::uncaught_exceptions (N4259, Sutter 2014).
struct Scope {
  size_t index;
  int unwinding;
  explicit Scope(const std::string& name): index(begin(name)), unwinding(std::uncaught_exceptions()) {}
  ~Scope() noexcept(false) {
    if (std::uncaught_exceptions() > unwinding) drop(index);
    else end(index);
  }
};
} }
