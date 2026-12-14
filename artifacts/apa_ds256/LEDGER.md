# APA DS256 ledger

- 2026-12-14 · Read the supplied House Rules, AGENTS.md, DS1DEF session,
  SPQ1 preparation and EB3 selector. Base 6b5c257a. Created the authorized
  BlackOrchardLabs fork and branch apa/decode-width-256. No upstream edits.
  Acting as PR lead for the requested commits. No subagents.
- Source inspection: D128 is fixed in the public wrapper, cache allocator,
  prepare shared storage, and EB3 launch templates. A shape-only change
  would be wrong. Prior art: Project-Tensor DS1DEF, SPQ1, EB3 (2026),
  TurboQuant (Zandieh et al., 2025) for normalized rotation and Lloyd-Max
  codes as implemented here, Flash-Decoding (2023) for chunk reduction.
  Our work is a D256 adaptation. No new selection or quantization rule.
- Built base with CUDA 13.0, CMake Release, sm_120, pybind11 v2.12.0.
  Adapter source changes in tensor_cuda/src/apa_spo and bindings.cpp.
  Initial overlapping incremental builds discarded. First binding build
  reported “error: ‘same_device’ was not declared in this scope”. This
  helper is local to CUDA. Checked CUDA device type and index directly in
  the host binding. Use a separate clean build tree for the tested binary.
- Clean Release build passed. CPU before any device gates: g++ -std=c++17
  -O3 -Wall -Wextra cpu.cpp -o cpu && ./cpu (cpu.txt). Both widths passed,
  3/3 injected host defects detected. Identity rotation and a controlled
  codebook isolate selection in this test. The CUDA test uses actual tables.
- Replay plumbing: source dependency file for the scratch Strata build
  pointed at a different prefill tree than the terminal symlink. Rebuilt
  the capture object from the recorded dependency before use. The only
  additions copy out K/V at cache input and Q after positional encoding.
  No instrumented executable in the service. Benchmark method fixed before
  scoring: FP32 cuBLAS batched GEMMs and stable softmax on BF16-rounded
  operands expanded to floats. Compare synchronized wall latency for
  repeated direct calls, including the session binding and output allocation.
  Dense uses preallocated buffers. Report payload sizes, not process peak.
  Prior art: cuBLAS strided batch (NVIDIA, 2017), max-shift normalization
  (Milakov & Gimelshein, 2018). Harness only.
- GPU synthetic · Clean baseline module SHA-256
  0a896b92c26d1c2171e08961fcf6f79bca4bfab1636298cd8a309b02aec47668.
  Tested module f96fe5d6fad8aa39668de37c372d6e0ffe5b99892589a0c1583cdf3dec51e0e5.
  Compiled the C++ replay with compile.sh. Ran replay base with the original
  package and replay test with the new one, then cmp on both D128 outputs.
  8192 bytes identical (outputs.sha256). See base.txt and synthetic.txt for
  both widths. TensorCUDA BF16, B=2, H=16, KVH=2, S=517. Seeded 257 rows
  and appended 260. Empty decode and overflow refused, result survived
  rejected append, compact seed matched. Compared each GPU refinement bit
  with an independent scalar running maximum of the emitted bulk scores.
- Model capture · One deterministic synthetic garden inventory prompt on
  Qwen4 35B-A3B OpenUncensored Q4_K_M. The capture build used the original
  model projections. 27141 input tokens, zero reused. Read K and V before
  cache quantization and post-RoPE Q at 2047 and 16383 (zero-based).
  Appended only consecutive rows with a file-position check. Stopped the
  model before timing replay. Rechecked all 30 file hashes (tensors.sha256).
  No raw model data committed.
- GPU replay · CUDA 13.0.88, GCC 13.3, sm_120, RTX 5090, driver 580.196.11.
  Ran replay replay with the candidate. All 20 layer/length cases completed.
  Outputs, full-reference errors, selection rates and per-layer timing
  medians in layers.csv. Raw paired timings in pairs.csv, 240 rows in order
  (length, attention ordinal, pair index, APA us, dense us). Sum of selected
  pairs divided by all query/key pairs is the mean of the same-length
  fractions. The timing summary averages the ten layer medians for each arm.
  No other GPU compute client was listed before replay.
- Supplemental host regression after registered gates · CUDA 13 build,
  tests/test_apa_ds1def_host.py, 40 passed and one timeout, interrupted
  during the next alignment check. Verbatim exception with local root removed:
  `subprocess.TimeoutExpired: Command '['/usr/bin/python3', '-B', '-P', '<root>/final/tensor_cuda/tests/test_apa_ds1def_host.py', 'session_checks', 'alignment']' timed out after 60 seconds`.
  tests/support/cudart_count.c and the test's DEVICE_QUERY target
  libcudart.so.12. The process mapped libcudart.so.13. This is a compatibility
  lead, not proof of cause. No timeout or assertion changed. Requested the
  same unmodified host suite against a separate CUDA 12.8 build.
- Host suite with CUDA 12.8.93 (libcudart.so.12) passed 99/99, 19.11 s
  (host12.txt). Both invocations used CUDA_VISIBLE_DEVICES='' and
  python3 -B -m pytest -p no:cacheprovider -q tests/test_apa_ds1def_host.py
  from the respective package trees. CUDA 13 host shim timeout not claimed fixed.
- Supplemental binary check: cuobjdump --dump-sass on both sm_120
  extensions. 831 base and 848 candidate function records. Hashing the
  instruction words per function, 119 base hashes were absent from the
  candidate multiset even ignoring symbol names. For example, one UMOV
  immediate was 0x0 vs 0x200. This was a different-path rebuild with
  new instantiations. No attribution of the differences. D128 output
  equality is limited to the measured test. No compiled-code parity claim.
- Scope: author-run gates only. Independent blind review is for the
  maintainer or a separate lead. No changes to host tests, unrelated
  builds, model code in deployment, or default routing.
