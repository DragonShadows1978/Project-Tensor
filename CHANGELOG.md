# Changelog

Notable changes to Project-Tensor's production branch, newest first. Each entry names its merge commit; the commit
message and the linked records carry the full evidence. The engine's per-order log is
[`tensor_cuda/CHANGELOG.md`](tensor_cuda/CHANGELOG.md).

From November 2026 on, each engine change merged only after a review by a model other than the one that wrote it,
and CPU and GPU checks against the previous production build. Earlier entries predate that process.

## 2026-12

- **Chunked Gated DeltaNet training op and memory readout (ENG-GDNC; `2ed2251e`).** New `gated_delta_chunked` trains
  the DeltaNet layers of GRM's 0.8B and 4B on our own engine: 128 tokens per chunk, one saved state per chunk, and an
  analytic backward for q, k, v, a and b, with in-chunk decays and the gate adjoint summed in fp64. On the card, the
  worst error is 0.0038 of the limit for the output and 0.0011 for any gradient over 714 rows. One real LoRA step
  takes 2.08 s and 4.9 GB on the 0.8B at 2,400 tokens, and 7.37 s and 11.6 GB on the 4B. New `memory_stats()` and
  `reset_memory_high()` read the device and pool counters. No default or existing result changes. Engine module
  E4 `ef8f53f9` installed with the merge. Record: `artifacts/gdnc_promotion/PROMOTION.md`.
- **Fused Gated DeltaNet prefill (ENG-DNPF1; `8d878c10`).** New inference-only op `gated_delta_prefill` runs the
  gated delta recurrence over a whole prompt in one launch, with the state in registers, instead of one engine call per
  token. Its outputs and final state are bit for bit those of chained `gated_delta_step` calls, which share its
  per-token routine. On the 4B's layer shape at 207 tokens it takes 1.03 ms against 36.3 ms for chained steps. In the
  talk, with GRM's change that calls it, the 4B's first word went from 1.13 s to 0.24 s over 29 turns, and Frontier's
  behaviour test passed. Both gated-delta entries now refuse operands on different CUDA devices before any allocation.
  `_norm_ppf` is memoized. No default or signature changes. Record: `artifacts/dnpf1_promotion/PROMOTION.md`.
- **Partition carry is the packed SP default (CARRY-PROM; `bcbd3241`).** With `TC_APA_SP=1` and packed keys, packed
  prefill over more than 2,048 keys now resets the refinement running maximum every 2,048 keys, as packed decode
  already did. The refined set at a query therefore no longer depends on how a prompt is split into calls. Chosen by the
  sealed A/B CARRY-AB2: KL at 0.996 to 1.234 times the flash noise floor in four cells (Qwen3-1.7B and Qwen3-4B,
  prefill and decode; bar 1.5; the old rule scored 1.752 in 1.7B prefill), and a worst upper 95% time bound of 1.046
  against the old rule over 12 cells (bar 1.05). At 2,048 keys or fewer, and on decode, results are unchanged.
  `TC_APA_SP_CARRY=split` gives the previous behaviour; `row` and `partition` select a rule explicitly, and dense
  storage refuses them. `_spo2.packed_prefill` takes a new `carry` keyword whose default keeps the old behaviour. See
  [docs/APA.md](docs/APA.md). Record: `artifacts/carry_prom_promotion/PROMOTION.md`.
- **Packed APA non-finite norms and append revisions (ENG10; `8c539cb5`).** On every packed APA route (EB3 and EB4
  decode, compact and pitched, and `ApaDecodeSession`), a key whose stored norm is non-finite now makes every output
  row that reads it non-finite, as [docs/APA.md](docs/APA.md) non-finite clause 3 says. Rows that do not read that key,
  and clean runs, stay bit for bit equal to the previous build. `packed_append`, `packed_append_pitched` and the session
  append update the revision of each codes and scales buffer they write, so the saved-storage check from ENG9 sees those
  writes. Exit-hook tests wait on conditions and the documented schedule instead of fixed sleeps. No signature or
  default changes.
- **Autograd and engine backlog fixes (ENG9-A, ENG9-B, ENG9-C; `5a1d4859`).** An operand receives a gradient only when
  its edge was active at the forward and it still requires grad when that backward starts, so frozen tensors no longer
  get `.grad`. Grad mode (`no_grad`, `set_grad_enabled`) is per thread. A backward refuses, naming the op, slot and
  revisions, when storage it saved was written in place after the forward. `gemm_apa` refuses an out-of-range causal
  `row0` before any CUDA call. `tc_signal`'s exit guard is quiet in a process without a CUDA device that never asked it
  for device work. No signature or default changes. The add-on's per-order log is
  [`tc_signal/CHANGELOG.md`](tc_signal/CHANGELOG.md).
- **Engine defect fixes from the December survey (ENG8-A, ENG8-H, NARROW; `6f23891f`).** Every CUDA launch, cuBLAS,
  cub and copy operand now refuses host storage first. Extents above `INT_MAX` are refused before allocation. Packed
  APA entries restore the current device. Error slots report the call's own status. Causal visibility bounds hold in
  `causal_pv` and composed SDPA. `nan_to_num`'s gradient is 0 at non-finite inputs. Calls that were undefined now
  raise; no signature or default changes.
- **`ApaDecodeSession`, the engine-owned APA decode session (APA-DS1DEF; `6b5c257a`).** The engine owns a
  capacity-sized K/V cache and decodes from it in place, at 1.06 to 1.13x flash in whole-model time per decode token on
  Qwen3-1.7B and Qwen3-4B, with quality at 1.01 to 1.02 times the flash noise floor and output bitwise equal to the
  existing APA path.
  Opt-in; no existing entry changes. See [docs/APA.md section 9](docs/APA.md#9-the-engine-owned-decode-session-apa-ds1def-2026-12).
- **Capacity-backed APA decode (DS1 port; `6010c96e`).** `apa_eb3_pitched`, `apa_eb4_pitched` and
  `ApaSpq1Workspace.append_pitched` let APA decode read K and V in place instead of copying the prefix every token:
  1.08 to 1.12x flash per token over five cells (Qwen3-1.7B at 2K, 8K and 32K tokens; Qwen3-4B at 2K and 8K).
- **Causal-visibility fixes (ENG7-PX; `2ae7d04f`).** A causal encoder layer is causal. Masked non-finite values no
  longer reach earlier rows in dense SDPA, composed APA, SB2 or BK4. Sentinel-masked keys get no weight in the legacy
  and sink blends. Sparse APA refines per row with a fixed-order kernel.
- **Tests run from a clean checkout (TV1; `ed346be0`).** 26 tests build their cases in code, 50 tests of code outside
  the engine move out of the default run, and native diagnostics skip by name when the engine build is absent.
- **Operand contracts (ENG6; `d92d6108`).** The engine refuses bad operands before any work: an int4 validator,
  embedding index range checks, storage free-status checks, and zero-divisor and integer-range refusals. Accepted
  results are unchanged.

## 2026-11

- **Input checks before work (BWD hardening and ENG5-S; `7a21f68e`).** Shapes, axes and CUDA statuses are checked
  before any work, so bad inputs raise instead of corrupting memory or hiding GPU failures.
- **Matmul shape contract (ENG4; `75c85de6`).** Matmul computes only the operand shapes it handles correctly and
  refuses the rest before any device work.
- **TensorCUDA's own backward pass (BWD; `f7282b1d`).** Backward through the engine's ops, `tc_signal`'s convolutions
  and norms, and the Kokoro decoder chain, with public convolution backward calls.
- **Packed prefill and the non-finite norm guard (APA-PF2; `952c6b0e`).** Prefill runs on packed keys with the same
  keep-or-compress decisions as decode, and packed decode refuses to drop a key whose stored norm is non-finite.
- **Host tensors without a GPU (ENG3; `7af8036b`, `3138cf54`).** CUDA-free core host paths, bit-exact host casts and a
  correct bool export, with checked allocation and strict device handling.
- **Selective-precision attention with packed key storage as the default (APA-P1; `a2182a4e`).** `tensor_cuda.apa_sp2`
  stores 4-bit key codes and norms with no dense key tensor, and attends over them. See
  [docs/APA.md section 8](docs/APA.md#8-the-shipped-selective-precision-path-apa-p1).
- **Dtype refusals (ENG2; `2478a4d0`).** Unsupported dtypes are refused instead of silently building float32; four
  half-precision norm layers compute their statistics in float32.
- **Six engine defects fixed (ENG1; `d7887e5e`):** `reshape(-1)`, half-precision `pow` backward, zero extents, pool
  dimensions, and test writes.
- **`nn.GroupNorm` fixed (GN1; `65109aed`):** every call failed before.

## 2026-10

- **Lab reports cited by APA paper v2 (`0e1dea3c`)**, docs and receipts only.
- **APA certificates in Lean 4 (X5; `6fefe126`, `3d28f2f8`).** Five single-pass rules are proved with Mathlib and
  reviewed twice cross-model; see [lean/apa_certs](lean/apa_certs/README.md).
- **DLPack interop and the `tc_signal` add-on (P1-T; `3a678e06`).** Zero-copy exchange with other CUDA libraries and a
  separate signal-ops package, merged on the owner's review override with two MINOR diagnostics findings open; see
  [the promotion record](docs/P1T_PROMOTION_RECORD.md).
- **APA regression tests (REGT1 `2f2dd931`, REGT2 `9df5bef7`)** and the **APA mask-fix chain (MF1 to MF2.2;
  `a28e28ef`)**: fully blocked rows return 0, and the reduction identities are fixed.

## 2026-09

- **Backward-cost work on APA (BP-KERNEL-1 to 4; `17343eca`, `0b8c6438`).** Tiled tensor-core APA backward and forward
  training kernels, behind explicit variant switches.
- **Single-pass selective APA (SP1 to SP5; `62a982e8`, `6c808520`, `e7ebcd33`, `07342223`).** The bulk and refine passes
  become one pass under a running-maximum rule that is exact in one pass, with a split-K decode variant. The model record
  covers MiniCPM3-4B, Gemma-4 12B and GPT-OSS-20B.

## 2026-07 and 2026-08

- **APA on MQA (APAMQ; `399edda5`, `1b80616d`, `e1e52ba5`):** why Gemma-4's MQA gave parity rather than a context
  extension, and a decode kernel that went from 10.83 to 1.89 ms.
- **Public documentation rework (DOCS1, DOCS2; August).**
- **Hunyuan3D engine ops (`3643efe6`):** fused non-causal SDPA (opt-in) and exact-erf GELU; a non-causal APA kernel for
  the visual diffusion transformer; terrain and paint kernels for other projects.
- **Trinity Nano port** with fp32 semantic parity, and the **kernel optimization program** (split-K APA decode,
  warp-cooperative key loads, and documented negative results).
- **INT2 and INT3 (`72faefc2`) and MXFP4 (`e4d39d14`, `7cfd55e3`) quantized linear kernels**, and the sink-aware APA
  blend and fused attention (`c9584dfa`, `1c2e8b0c`).
- **APA paper v1.0** with its Zenodo DOI, and the relicense from MIT to AGPL-3.0 (July 2).

## 2026-01 to 2026-06

- **The native engine.** `tensor_cuda`, a standalone C++/CUDA autograd engine, built in phases 1 to 10 (June 3):
  tensors and ops, `nn` modules, optimizers, attention and transformers, convolutions, RNNs, AMP and checkpointing.
  Then INT4 quantized linear, bf16, the fused selective APA kernel, GQA support, and Gated DeltaNet decode.
- **APA's origin.** The two-pass `apa_quant_attention` and its z-score refinement rule (May and June).
- **The CuPy library**, `tensor_gpu_v2`, and TurboQuant vector quantization (January to April). Its files are in
  [`legacy/`](legacy/README.md), apart from the package itself.
