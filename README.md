# Project-Tensor

**Project-Tensor is a from-scratch CUDA tensor and inference engine for local AI workloads, and the home of Adaptive
Precision Attention (APA).** The engine, `tensor_cuda`, is a C++/CUDA extension with its own autograd and backward
pass and a Python layer, with no PyTorch or TensorFlow dependency in the inference path. It runs quantized LLMs and the
complete Hunyuan3D image-to-3D pipeline on consumer NVIDIA GPUs.

## Adaptive Precision Attention

**APA scores every key, but spends full precision only on the softmax-dominant tail.** A low-precision bulk pass ranks
the keys, the tail that dominates the softmax is rescored at full precision, and every key stays in the softmax
denominator. It is neither sparse attention (no key is dropped) nor KV compression (score precision is a separate
decision from how the cache is stored). The [APA overview](docs/APA.md) has the mechanism and the full record.

### Newest: the engine-owned decode session (December 2026)

`tensor_cuda.ApaDecodeSession` runs APA decode at near-flash speed. The engine owns a capacity-sized K/V cache, appends
each new token's key and value in place, and decodes from it without copying the prefix. Its output is bitwise equal
to the existing APA decode path.

```python
import math
import tensor_cuda as tc

session = tc.ApaDecodeSession(capacity, batch=1, heads=16, kv_heads=8,
                              scale=1.0 / math.sqrt(128), device="cuda")
session.seed_prefill(k, v)        # the prompt's post-RoPE K/V, BF16 [B, KVH, S, 128]
# each decode step:
session.append(k_new, v_new)      # the new token's post-RoPE K/V, BF16 [B, KVH, 1, 128]
out = session.decode(q)           # its query, BF16 [B, H, 1, 128]
```

Measured on an RTX 4070 SUPER 12 GB, against flash attention on the same model, as whole-model time per decode step. The
models run in a Hugging Face Transformers (PyTorch) harness: layer 0 keeps flash attention and every other layer's
attention runs on the session. Attention alone is slower at short prefixes and faster at long ones: 1.72x flash at 2K
tokens and 0.95x at 32K on Qwen3-1.7B.

| | Qwen3-1.7B | Qwen3-4B |
|---|---|---|
| Prefix lengths measured | 2K, 8K, 32K tokens | 2K, 8K tokens |
| Speed, session over flash | 1.06 to 1.09x | 1.07 to 1.13x |
| Worst upper 95% bound (bar: under 2.0) | 1.10 | 1.17 |
| KL(flash ‖ session) over the FP32-vs-flash floor (bar: 1.5) | 1.014 | 1.017 |
| Perplexity, session vs flash | −0.14% | +0.12% |
| Perplexity, FP32 vs flash (the noise floor) | +0.09% | +0.04% |

The session differs from flash by about as much as FP32 does. The path it replaced, which copied the prefix each token,
ran at 1.96x flash at 32K tokens on Qwen3-1.7B.

**What it is not yet:**
- **Opt-in:** no model in this repository calls it by default.
- **One profile:** BF16; head dimension 128; grouped-query attention with 2 to 8 query heads per KV head; one query row
  per step.
- **No memory win yet:** the cache costs 580 bytes per key per KV head (BF16 K and V, plus 4-bit key codes and a
  scale), against flash's 512. Making APA's cache smaller than flash's is the open research line, and no consumer
  default moves until it lands.

Records:
- [docs/APA.md section 9](docs/APA.md#9-the-engine-owned-decode-session-apa-ds1def-2026-12): the API, the per-cell
  speed table, and the gaps;
- [the promotion record](artifacts/ds1def_promotion/PROMOTION.md): gates, reviews and the install;
- [the quality receipt](artifacts/apa_ds1def_impl/f1/r2/GPU_QUALITY_SCORE.json).

### How APA got here

| When | Step | Record |
|---|---|---|
| 2026-06 | Two-pass selective APA kernel (bulk pass, z-score threshold, refine pass) in the native engine | [Kernel synthesis](docs/KERNEL_OPT_SYNTHESIS.md) |
| 2026-07 | APA paper v1.0 on Zenodo; APA in a visual diffusion transformer (Hunyuan3D-2.0) | [Paper draft](docs/APA_PAPER_DRAFT.md), [visual receipts](docs/APA_VISUAL_TOKENS_PRIMER.md) |
| 2026-09 | Single pass: one walk over the keys under a running-maximum rule that is exact in one pass (SP1 to SP5) | [Single-pass record](#single-pass-selective-apa-2026-09) |
| 2026-10 | Five single-pass rules machine-checked in Lean 4 | [lean/apa_certs](lean/apa_certs/README.md) |
| 2026-11-17 | Shipped in the engine with packed key storage (4-bit codes and norms, no dense key tensor) as the default | [APA.md section 8](docs/APA.md#8-the-shipped-selective-precision-path-apa-p1) |
| 2026-11-18 | Prefill on packed keys; packed decode refuses to drop a key with a non-finite stored norm | [CHANGELOG](CHANGELOG.md#2026-11) |
| 2026-12-06 | Decode reads K and V in place from a capacity-backed cache: 1.08 to 1.12x flash per token on Qwen3-1.7B and Qwen3-4B | [CHANGELOG](CHANGELOG.md#2026-12) |
| 2026-12-08 | The engine owns the cache: `ApaDecodeSession` | [APA.md section 9](docs/APA.md#9-the-engine-owned-decode-session-apa-ds1def-2026-12) |

## Build and import the native engine

Requirements: Linux, Python 3.9+, NumPy, CMake 3.18+, a C++17 compiler, and an NVIDIA CUDA toolkit. The first CMake
configure may fetch pybind11 if it is not already cached.

```bash
git clone <repo-url>
cd Project-Tensor

# Pass the CUDA SM for your card: 86 for RTX 3070, 89 for RTX 4070 SUPER.
./tensor_cuda/build.sh 89

# Extension-load smoke test; this does not allocate a GPU tensor.
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tensor_cuda python3 -c \
  "import tensor_cuda as tc; print('tensor_cuda OK:', tc.Tensor.__name__)"
```

The build is Release by default and writes `_tensor_cuda.*.so` into `tensor_cuda/tensor_cuda/`. The repository-root
`pyproject.toml` packages the historical CuPy implementation; it is not the native-engine install path.

## What runs today

These are native-engine validation points, not an exhaustive model list. The [evidence matrix](docs/SUPPORT_MATRIX.md)
distinguishes local receipts from historical reports and `unconfirmed` cells; it was last updated on 2026-08-04 and
predates the decode session.

| Native validation point | Current public status | Evidence |
|---|---|---|
| Qwen3-1.7B, Qwen3-4B | **APA decode session**: 1.06 to 1.13x flash per decode step, quality at the FP32 noise floor (2026-12; measured in a Transformers harness with the session as the attention of layers 1 onward) | [Promotion record](artifacts/ds1def_promotion/PROMOTION.md) |
| MiniCPM3-4B | **Engine port**; **APA positive**; **single-pass positive** (SP3, 2026-09: −0.12 ppl vs two-pass at equal 10 % refine; exact to 0.0005) | [SP3 results](artifacts/apa_sp3/RESULTS.md) |
| Qwen3.5-9B | **Engine port**; **APA positive** in the historical paper | [Matrix](docs/SUPPORT_MATRIX.md) |
| [Gemma-4 12B / MQA](docs/GEMMA4_MQA_ADJUDICATION.md) | **Engine port**, **Parity-gated**; **APA neutral** (SP4G, 2026-09: single pass exact per call at 1e-6; every tail inside the model's own ±2.56 ppl noise floor; no VRAM lever) | [SP4G results](artifacts/apa_sp4g/RESULTS.md) |
| GPT-OSS-20B | **Engine port** workload; **APA positive**; **single-pass positive** (SP5, 2026-09: −29 ppl vs two-pass; exact through attention sinks; standard OOMs at 2K where APA runs) | [SP5 results](artifacts/apa_sp5/RESULTS.md) |
| Trinity Nano | **Engine port**, **Parity-gated** | [Port ledger](docs/TRINITY_NANO_PORT_LEDGER.md) |
| Hunyuan3D-2.0 shape DiT | Complete **Engine port**; **APA positive** E2E visual receipt | [Visual receipt summary](docs/APA_VISUAL_TOKENS_PRIMER.md) |
| Hunyuan3D-2.1 visual DiT + MoE | **Planned / unconfirmed** in local public receipts | [Matrix](docs/SUPPORT_MATRIX.md) |

## The engine

- **Own autograd and backward pass.** Reverse-mode autograd over the engine's ops, including convolutions, norms and
  the Kokoro text-to-speech decoder chain, with no framework underneath.
- **Quantized linear layers:** INT4 (with a decode-shaped GEMV), INT2, INT3 and MXFP4.
- **DLPack interop and the `tc_signal` add-on.** Tensors exchange data zero-copy with other CUDA libraries through
  `__dlpack__` and `tensor_cuda.from_dlpack`. Signal ops (1-D convolutions, an ONNX-semantics LSTM, norms, padding and
  upsampling) live in a separate package, [`tc_signal/`](tc_signal/README.md), that talks to the engine only through
  DLPack. They let a Kokoro-82M text-to-speech port (Project-Voice, a personal project that is not publicly available)
  run on TensorCUDA.
- **Defect program (November and December 2026).** Survey-driven rounds made the engine refuse bad operands, shapes,
  dtypes, host storage and oversized extents before any device work, and fixed causal-visibility and gradient defects.
  Frozen tensors no longer receive gradients, grad mode is per thread, and a backward refuses when a tensor it saved
  was modified in place after the forward.
  Each round merged after a cross-model review and CPU and GPU checks against the previous build; see the
  [CHANGELOG](CHANGELOG.md).

```bash
cd tc_signal && ./build.sh 89    # set PYBIND11_SOURCE_DIR to build offline
PYTHONPATH=tensor_cuda:tc_signal python3 -c "import tensor_cuda, tc_signal; print(tc_signal.__all__)"
```

## Research systems built on it

| System | Relationship to Project-Tensor | Status source |
|---|---|---|
| Adaptive Precision Attention (APA) | Allocates score precision at the attention score/softmax boundary; it is neither sparse attention nor KV compression | [APA overview](docs/APA.md) |
| Graft Runtime Memory (GRM) | Captures, stores, routes, and mounts model-native attention state through model-specific dialects | [Matrix](docs/SUPPORT_MATRIX.md) |
| ColdCast (personal project; not publicly available) | Tests APA outside text LLMs by replacing Hunyuan3D's shape transformer with a torch-free TensorCUDA implementation; supplies the Hunyuan3D-2.0 non-causal visual APA E2E gate | [Visual receipt summary](docs/APA_VISUAL_TOKENS_PRIMER.md) |

## Single-pass selective APA (2026-09)

APA's original selective kernel walks the keys twice: a bulk pass on quantized keys to build a z-score threshold, then
a refine pass. The single-pass kernels walk once under the rule `refine_j iff bulk_j ≥ max(bulk[0..j]) − δ`, which is
monotone and therefore exact in one pass; the z-score rule is provably not single-pass under irrevocable streaming.
This is the rule the shipped APA path and the decode session use. Record, all lead-run on an RTX 4070 SUPER 12 GB:

| Order | Evidence class | Result |
|---|---|---|
| [SP1 / SP1.1](docs/APA_SP1_LEDGER.md) | kernel sweep | single pass 1.1–1.9× faster on prefill, 2–6× on split-K decode, closer to dense at matched fraction |
| [SP2](docs/APA_SP2_DELTA_DERIVATION.md) | kernel sweep | provable δ = ln(1/ε) + 2·e_q refines ~100 % at 2/4-bit keys: the guarantee is vacuous there |
| [SPD1](artifacts/apa_spd1/SPEED_CHAIN.md) | kernel sweep | same-shape chain: single pass 2–4× behind engine dense on prefill, 20–50× behind torch flash (per-key scalar walk, no tensor cores) |
| [SP3 MiniCPM3-4B](artifacts/apa_sp3/RESULTS.md) | model perplexity | matched single pass 8.661 vs two-pass 8.779 vs standard 8.656 at 4-bit; refine-all = standard to 0.0005 |
| [SP4G Gemma-4 12B](artifacts/apa_sp4g/RESULTS.md) | model perplexity | every tail inside the model's bf16/fp32 noise floor (±2.56 ppl); exactness per call only |
| [SP5 GPT-OSS-20B](artifacts/apa_sp5/RESULTS.md) | model perplexity | 16-window pooled: single pass 244.2 vs two-pass 273.5 vs standard 232.3 (floor 1.5); exact through learned sinks |

Principles earned, each with three model points: the tail-choice penalty scales with the 4-bit bulk error; the
provable δ is model-dependent; exactness is a per-call property, and model-level perplexity needs the model's own
bf16/fp32 floor first; APA's memory lever exists only where the dense path materializes S×S.

**Machine-checked claims.** Five of the rules above are proved in Lean 4 with Mathlib, over real arithmetic, using only
Lean's standard axioms: a key the single pass skips stays skipped against the final maximum; the single-pass mask
contains the final-maximum mask; split-K refines at least what the global rule refines, but its output can still
differ (with an explicit counterexample); the z-score rule cannot be decided in one irrevocable pass; and the SP2 δ
certificate holds. See [lean/apa_certs](lean/apa_certs/README.md).

## Research and evaluation targets

This table names evaluation coverage, not engine or GRM certification. APA has been studied across the attention
families MHA, [MQA](docs/GEMMA4_MQA_ADJUDICATION.md), GQA, and MLA, plus MoE, NoPE/hybrid text, and bidirectional
visual attention.

| Evidence class | Targets | Operative reading |
|---|---|---|
| **APA positive** | Qwen3-1.7B and Qwen3-4B (decode session), MiniCPM3-4B, GRAPA-232M, Qwen3.5-9B, GPT-OSS-20B, Hunyuan3D-2.0 | Per-target gates and provenance remain controlling |
| **APA boundary** | TinyLlama-1.1B, OLMoE-1B-7B, Trinity Nano | Quality, cost, or geometry limits are part of the result |
| **APA neutral** | [Gemma-4 12B / MQA](docs/GEMMA4_MQA_ADJUDICATION.md) (SP4G 2026-09 supersedes the earlier negative) | Exact per call; every tail inside the model's noise floor; no memory lever |
| **APA negative** | GPT-2 PoC | Abandoned or failed registered gates |
| **External receipt** | 26B GQA model with two KV heads | Collaborator-reported; not locally reproduced |
| **Planned / unconfirmed** | Mistral-7B; Hunyuan3D-2.1 APA | No closed in-repo gate |

## Representative performance receipts

- APA decode session (2026-12): 1.06 to 1.13x flash in whole-model time per decode token on Qwen3-1.7B (2K to 32K
  tokens) and Qwen3-4B (2K and 8K); see [the promotion record](artifacts/ds1def_promotion/PROMOTION.md).
- Single-pass APA (2026-09): MiniCPM3-4B −0.12 ppl and GPT-OSS-20B −29 ppl versus two-pass at equal refine fraction,
  Gemma-4 tie; see the [single-pass record](#single-pass-selective-apa-2026-09).
- MiniCPM3-4B's historical MLA report records 675 to 21.6 ms/token and a 3K-to-32K context extension; see the
  [paper draft's evidence table](docs/APA_PAPER_DRAFT.md#41-the-agnosticism-table).
- The closed kernel program reports GPT-OSS-20B attention decode up 25–35%, expert GEMVs up 61%, and long-context
  prefill up 3.2×; see the [kernel synthesis](docs/KERNEL_OPT_SYNTHESIS.md).
- Trinity's matched-fp32 parity gate reproduced the reference top five for 8/8 steps with overall max absolute error
  6.5804e-05; see the [Trinity ledger](docs/TRINITY_NANO_PORT_LEDGER.md#2026-07-0809-t4-fp32-ab-disposition--semantic-parity-proven).
- Hunyuan3D-2.0's APA E2E gate reported 199.9 s versus 242.8 s for the standard path, with 14/14 meshes watertight; see
  the [visual receipt summary](docs/APA_VISUAL_TOKENS_PRIMER.md#3-the-modality-jump-hunyuan3d-transformer-replacement-2026-07-1314).

## Honest limits

- TensorCUDA is source-built for NVIDIA CUDA; this repository does not publish a portable CPU backend or a prebuilt
  wheel in the documented path.
- An extension import proves that the native module loads. GPU allocation, numerical parity, speed, context length,
  and memory ceilings require their own hardware-bound gates.
- Model loaders are explicit ports, not a generic Hugging Face bridge. A named engine port does not imply APA benefit
  or GRM certification.
- The APA decode session is opt-in, admits one profile (BF16, head dimension 128, grouped-query attention), and its
  cache is 580 bytes per key per KV head against flash's 512. APA's memory advantage over flash is not yet shipped.
- APA prefill remains well behind flash-class kernels: the 2026-09 speed chain measured the single pass 20–50× behind
  torch flash, because it walks keys per warp without tensor cores. Prefill speed on packed keys is an open item.
- APA has an architecture-neutral insertion point, but useful operating points are model- and geometry-dependent. The
  three-model record (SP3/SP4G/SP5) says the quality lever is the tail choice and it scales with 4-bit bulk error, and
  the memory lever exists only where the dense path materializes S×S;
  [Gemma-4 12B / MQA](docs/GEMMA4_MQA_ADJUDICATION.md) has neither and is the adjudicated neutral.
- Model-level exactness gates are meaningless on numerically chaotic models (Gemma-4 amplifies rounding-level
  differences ~30× through its depth); exactness is gated per call on identical inputs, and any sub-percent perplexity
  claim needs the model's own bf16-vs-fp32 floor measured first.
- Reported performance is hardware- and protocol-specific. The principal local receipts use RTX 3070 8GB and RTX 4070
  SUPER 12GB-class consumer cards.
- The Hunyuan3D-2.0 APA E2E receipt does not transfer to Hunyuan3D-2.1; the latter remains unconfirmed for APA until
  separately gated.
- DLPack interop and `tc_signal` were merged with two MINOR findings open, both in core error diagnostics on rare
  compound-failure paths:
  - V9-01: a cleanup failure plus report-allocation failure in the export fence loses the first CUDA error;
  - V9-02: a race between two snapshots at interpreter exit can print a failure unnamed.

  Neither affects results, memory safety or ordinary use. Multi-GPU DLPack paths are code-reviewed but were tested on
  a single GPU only.

## Repository layout

| Path | What it holds |
|---|---|
| [`tensor_cuda/`](tensor_cuda/README.md) | The native engine: C++/CUDA sources, the Python package and its tests |
| [`tc_signal/`](tc_signal/README.md) | The signal-ops add-on (DLPack only) |
| [`docs/`](docs/APA.md) | APA overview, evidence matrix, adjudications, syntheses and ledgers |
| [`lean/`](lean/apa_certs/README.md) | Lean 4 certificates for the single-pass rules |
| `artifacts/` | Receipts for every gated claim (run outputs, promotion records, review reports) |
| `orders/`, `lead/`, `logs/` | The work orders, the lead's records and run logs behind those receipts |
| `scripts/`, `tests/`, `apa_cuda/` | Harnesses, campaign tests, and the original PyTorch-extension APA kernel |
| `tensor_gpu_v2/`, `pyproject.toml` | The historical CuPy package ([notes](docs/LEGACY_TENSOR_GPU_V2.md)) |
| [`legacy/`](legacy/README.md) | Early files, mostly from the CuPy era, moved off the root in 2026-12 |
| `core/` | `trinity_nano_tc.py`, the Trinity Nano model on the engine ([port ledger](docs/TRINITY_NANO_PORT_LEDGER.md)) |
| `external/` | Third-party agent outputs kept for reference |

## Documentation

- [CHANGELOG](CHANGELOG.md)
- [APA overview](docs/APA.md), including [the shipped path](docs/APA.md#8-the-shipped-selective-precision-path-apa-p1)
  and [the decode session](docs/APA.md#9-the-engine-owned-decode-session-apa-ds1def-2026-12)
- [Master support and evidence matrix](docs/SUPPORT_MATRIX.md)
- [Gemma-4 12B / MQA adjudication](docs/GEMMA4_MQA_ADJUDICATION.md)
- [Kernel benchmark synthesis](docs/KERNEL_OPT_SYNTHESIS.md)
- [Quantization benchmark methodology and limits](docs/QUANT_SWEEP_SYNTHESIS.md)
- [Full APA paper draft](docs/APA_PAPER_DRAFT.md): a historical research report; the Gemma verdict is superseded by the
  adjudication above
- [Failure and implementation ledgers](docs/KERNEL_OPT_IMPLEMENTATION_LEDGER.md)
- [`tc_signal` add-on: API, operand contract, streams and lifetimes](tc_signal/README.md)
- [P1-T promotion record: DLPack interop and `tc_signal` review history and known issues](docs/P1T_PROMOTION_RECORD.md)
- [Engine build log: which `_tensor_cuda` binary is installed](docs/ENGINE_BUILD_LOG.md); later installs are in each
  promotion record under `artifacts/*_promotion/`
- [APA mask-fix chain (−inf/+inf reduction identities, fully blocked rows return 0)](docs/APA_MF2_REPORT.md), and
  regression tests [REGT1](docs/APA_REGT1_REPORT.md) / [REGT2](docs/APA_REGT2_REPORT.md)
- [Historical CuPy / `tensor_gpu_v2` API](docs/LEGACY_TENSOR_GPU_V2.md)

## License

Copyright (C) 2026 David Perry.

This repository is licensed under the GNU Affero General Public License v3.0 —
see [LICENSE](LICENSE). Software derived from this code, including software
served over a network, must be released under the same terms. Commercial
licensing outside the AGPL terms is available from `dave@ai-storyforge.com`.

Associated research papers are licensed CC BY 4.0 via their Zenodo records.
