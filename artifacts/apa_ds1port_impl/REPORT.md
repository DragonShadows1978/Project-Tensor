# APA-DS1PORT-I1 Amendments 5 and 6

**CPU and staging gates passed.** All 495 runnable commands returned dry-run exit 78. Compact EB3 and EB4 timing, live correctness and mutation gates, the 32K memory diagnosis and the lead’s L160 archive rerun remain pending. The two-device witness is unscored on the one-device host. [Final seal](STAGED_MANIFEST.sha256) · [Every command and dry-run exit](RESEAL_A6.json)

## A5 harness changes

- Corrected 11 slice sites that used an end row where TensorCUDA requires a length. The 51-site census records each call, intended interval, extent, shape, dtype and observed native no-device boundary. The H1 receipt also records 148 binds, four forwarding observers, real ticket inputs and all ten compact timing operand preparations. [Slice census](SLICE_CENSUS_A5.json) · [H1](HARNESS_HOST_CHECK_A5.json)
- The compact governor uses FP32 Q/K/V made by exact upcast of the original BF16 values. Quantization and governor decode share the exact bound K object. The positive raw packed dump supplies a tuple, and the public workspace route resolves to a tuple. The registered raw-workspace TypeError remains in the replay with the A3.2 address comparison. [Adaptation diffs and reasons](COPY_DEPS.json)
- Copied 89 external pytest inputs into each of B, B_hooks, P and P_hooks and checked the source/copy digests. Loaded the three ticket inputs through the unchanged helper in both hooks exports. Verified the 86 absolute reader paths in process-private read-only mounts. Restored the SP2 registration, two archived script fixtures and three Gemma assets against their pins. The census records eight inherited source-to-pin mismatches for the unchanged suite assertions. [Test read census](TEST_READS_A5.json) · [Exact-path proof](TEST_READ_PATHS_CPU_A5.json)
- The Qwen3-1.7B 32K SP-tk8 arm budgets 4,063,479,808 bytes of checkpoint tensors, 5,190,094,336 bytes of resident cache and 12,589,056 bytes of staging. This leaves 3,618,738,688 bytes relative to 12 GiB before allocator pools, reconstructions, activations and context. The failure occurred during prefill. The delegated dimension-copy implementation allocates 67,108,864 bytes for the V slice at 32K while the same-sized K slice is live. The B-only diagnostic captures free and total memory at arm start and right before the slice that reports `cudaMallocAsync failed: out of memory`. [Budget](COPY_MEMORY_A5.json) · [Prior failure](gpu/copy-q17-32768/B-SP-tk8.log) · [Diagnostic command](RESEAL_A6.json)

## A6 API and CPU gates

| Gate | Result |
| --- | --- |
| A6.2 stubs | Both pitched entry names raised the exact R9 RuntimeError on the real non-packed import before allocation. |
| A6.3 rows | Missing and stale metadata, double-invalid operands, wrong dtype, wrong format and prefill overlap all produced their registered refusals. Each preserved bytes and revisions and made zero intercepted CUDA calls. |
| G3 | 18 scalar and 36 operand-first cases passed. Four public row refusals preserved bytes and binding with zero intercepted CUDA calls. |
| G7 | 17 compact catalogue rows matched B with zero intercepted CUDA calls. The positive counter control counted three. Targeted pytest had four passes and eleven skips. |
| G8 CPU | Zero differences over 6,232 IDs and 13 collection skips. Each export had 3,167 passes, 2,222 call failures, 15 setup errors and 828 skipped IDs. Both pytest invocations exited 1. |
| G0 and G6 | Verified eleven modules, 48 source files per export, the fuzz-zero port replay and each of the six one-edit mutants. Executed gates used empty CUDA visibility. Edits stayed inside the whitelist and no git writes or deletions occurred. |

[Stub receipt](A6_STUBS.json) · [Refusal and counter evidence](HOST_P.json) · [G3/G7/G8 summary](A4_CPU.json) · [G8 per-phase comparison](G8_CPU_COMPARISON.json) · [Source and module map](G0_SOURCES.json)

The initial G8 comparison differed in the `shutdown_wait_us` value of one DLPack failure. Retained B recorded 1 µs, P recorded 0 µs, and two fresh B runs recorded 0 µs. The comparison applies the standing L09 timing exception to that single JSON value in the call reason. The outcome and remaining text still compare exactly. [Clock evidence](G8_CLOCK_A6.json)

The surviving pybind entry requires `rows`. Omitted `valid_rows` defaults to -1 to preserve the native refusal. Passing `tq=False` reaches the existing format refusal. The overlap rule uses **Storage object identity**. The engine refuses incoming K rows, prefill K and incoming V rows that share either destination's Storage. K and V destinations must have separate Storage objects. [Binding](../../tensor_cuda/src/bindings.cpp#L3049) · [Launcher checks](../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L175)

The retired caller-writes form was used by one direct replay call, six calls through the capacity helpers and the dynamic host checker. The product workspace already supplied rows. The consumer grep found zero entry-name hits across the three registered roots. The census includes the pitched EB3 and EB4 callers and the non-packed stub exercise. [Before](A6_WORKTREE_CALLERS_BEFORE.txt) · [After](A6_WORKTREE_CALLERS_AFTER.txt) · [Consumers](A6_CONSUMER_CALLERS.txt)

## Compact timing and resources

The ten cells are EB3 and EB4 at Qwen3-1.7B lengths 2,048, 8,192 and 32,768 and Qwen3-4B lengths 2,048 and 8,192. Each has 12 paired blocks with alternating BP/PB order, eight warmups and 64 timed calls per arm. Operand construction, packing and V quantization precede timing. The score is the ratio of arithmetic mean block times with 50,000 paired bootstrap resamples, seed 20261130, and a one-sided 95% upper bound. Each bound must be at most 1.05. The offline scorer returned exit 1 and ten unscored cells without live receipts. [Timing commands and exits](RESEAL_A6.json) · [Scorer](../../scripts/apa_ds1port_score.py)

Static cuobjdump reproduced six changed families out of eleven. Affected EB3 bulk-swap instantiations used 107 instead of 109 and 112 instead of 114 registers. EB3 select-PV register counts shifted in ten instantiations. Two EB4 mixed-select instantiations used 48 instead of 64 stack bytes. Half, BF16 and FP32 prepare used 37 instead of 38 registers. Per-instantiation resources are recorded in full. [Intended changes](INTENDED_CHANGES.json) · [Build B resource output](A6_RESOURCES_B.txt) · [Build P resource output](A6_RESOURCES_P.txt)

## Builds, re-seal and deviations

The export anchor was `baad71f5c`. P, P_hooks, MD1–MD6 and P_nonpacked were rebuilt. P's auxiliary modules reproduced their prior bytes. B and B_hooks still verify against their original receipts. The overlay SHA-256 is `2e8524de7c14285c7697ddc3505151306f55963ffe2eb12e47ffbfb0a8d7b060`. The complete port patch SHA-256 is `cd9e3107bc60956798aed2845c747965fd1b6923b975fb525ad19b67732b3af6`. [Build and source cross-check](G0_SOURCES.json) · [A6 overlay](A6_HEAD.patch) · [Full port](PORT_A6.patch)

L118 lists 374 previously runnable commands re-sealed for the P-family and harness changes, 120 new compact blocks and one B-only memory diagnostic. Every prior command had a P-family arm. The historical B seals and receipts are retained. The new output directories end in `-r6`. The two-device line carries `not_runnable: one device` and is outside the mutation prerequisites. [L118](RESEAL_A6.json) · [Dry-run journal](DRY_RUNS.jsonl) · [Previous seal](round5/STAGED_MANIFEST.sha256)

The first candidate's format-flag removal was revised after finding the six calls in the copied capacity helpers. The final rows binding preserves their exact refusal messages. H1 was refined to exercise the registered batch, head and carrier shapes before producing the final seal. All sampled floor checks were ready. Earlier build trees are retained at `tensor_cuda/build-ds1port/round5` and `tensor_cuda/build-ds1port/round6_first`. Scratch is under `/tmp/ds1port_impl_r6` and the existing `/tmp/ds1port_impl_scratch`. [Disk receipts](DISK_R6.jsonl) · [File list](L160_STATUS_R6.txt.gz) · [Previous implementation and device rules](round5/REPORT.md)

## Prior art

Project-Tensor’s DS1PORT harness and blind resource review (2026) supply the block cadence and static resource census. Efron and Tibshirani (1993) supply the paired bootstrap. NVIDIA CUDA 12.6 (2024) supplies cuobjdump and memory telemetry. Linux mount namespaces (Linux 2.4.19, 2002), Bubblewrap (2016) and pybind11 (Jakob, 2016) supply exact-path fixture staging and native test access. This round adds the compact population and restored fixture bindings. Bibliography unverified — lead to check the named systems, people and years. No prior art known to me for the two API cleanups beyond the existing contracts.

## CHANGELOG

2026-12-01, APA-DS1PORT-I1 A5/A6, registrations `3a5cb7f85` and `83d5d21a6`. Added non-packed R9 stubs for pitched EB3 and EB4 and retired the caller-writes pitched append overload. Preserved registered refusals through the rows binding. Recorded six intentional compiled-resource changes in EB3 bulk swap, EB3 select-PV, EB4 mixed select and the three SPQ1 prepare dtypes. Corrected and re-sealed the validation harness and registered paired compact timings. Implementation commit pending lead review.
