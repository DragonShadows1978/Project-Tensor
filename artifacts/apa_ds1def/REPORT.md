# APA-DS1DEF-D report

Production main `6010c96e` has pitched EB3 and EB4, but the public packed SP path still uses compact ordered r2 for decode and PF2 for prefill. The packed_attention definition is at line 489, one line after the order's reference. The public packed governor admits FP32. The measured pitched EB paths require BF16 D=VD=128. No surveyed consumer calls the SP family.

The installed module hash matches r15 (`4766cc2e`). At 32K on Qwen3-1.7B, pitched EB3 was **1.124× flash** with an upper one-sided 95% bound of **1.153×**. Pitched EB4 was **1.191×**, upper95 **1.202×**. The EB3 point range **1.083–1.124×** spans five cells. AB-1's 31.7 ms of 39.7 ms is its attention-hook materialize/pack/stage phase. The design and registration are ready for the lead's rulings. The switch itself remains ungated. [R15 score](../../lead/r15_queue/SPEED_R15.json) · [Installed probe](CPU_SIGNATURES.json)

## W1 · Decode and prefill routes

File names below refer to `tensor_cuda/src/` unless specified. `B` is batch, `KVH` KV heads, `H` query heads, `S` visible keys, and `D` and `VD` the key and value head widths. A compact copy writes `K=B·KVH·S·D·bK` and `V=B·KVH·S·VD·bV` payload bytes. `KQ=B·KVH·S·D·bQ`, `VI=B·KVH·S·VD`, and `VS=4·B·KVH·S`. Use `H` after any GQA head expansion. Tensor `slice`, `cat` and transpose materialize their outputs (`kernels.cu:6043,1901,1657`). A concatenation's old-prefix term uses `S−N` for `N` new rows. [Full route map](ROUTE_MAP.json)

| Entry | Decode L=1 | Prefill L>1 | Exact operands and per-step materialization |
|---|---|---|---|
| Public SP dense and native direct delta | `apa_selective_attention_sp_epsilon` or direct delta → SP1.1 split-K (`apa_sp2.cuh:16`, `kernels.cu:9660`) | Dense one CTA per query row (`kernels.cu:9667`) | Caller gives compact K, V and dense Kq. No internal prefix copy. Caller slices cost K+V+KQ if used, plus reconstruction when Kq is built. |
| Public SP packed | `packed_run` → SPQ4 dispatcher → SPQ1 ordered r2, partition carry (`apa_packed.py:547`, `spq4.cuh:464`) | PF2 `packed_prefill` row carry (`apa_packed.py:542`, `packed_prefill.cuh:251`) | Compact caller K/V, capacity-owned codes/norms. No internal prefix copy. Compact extraction from capacity costs K+V. |
| Raw SPO2 `run` / dense d1 | SPO2/SPO4/SPO5 bulk/select/merge branches (`packed_launcher.cuh:63`, `launcher.cuh:285–321`) | Refuses at `launcher.cuh:184` | Compact K/Kq/V. No internal prefix copy. Caller slice cost K+V+KQ if used. |
| Raw `packed_run` r2 or tc | r2 ordered. Explicit tc uses SPQ4 INT4 or SPQ6 TQ4 on GQA, r2 on MHA (`spq4.cuh:461–473`) | Refuses at `launcher.cuh:184`, `spq4.cuh:379` or `spq6.cuh:206` | Compact K/V and packed codes/norms. No internal prefix copy. Capacity extraction costs K+V. |
| Raw PF2 `packed_prefill` | Raw launcher can run PF2 at L=1 (`packed_prefill.cuh:194–255`) | PF2 row-carry prefill | Compact K/V and capacity-backed TQ4 codes/norms. No internal prefix copy. |
| `apa_eb2b` | SPQ6 bulk → EB2b stats/choose → SPQ4 mixed PV and merge (`eb2b.cuh:214–226`) | Refuses at `eb2b.cuh:157` | Compact BF16 K/V and compact VI/VS. Capacity extraction costs K+V+VI+VS. Per-call V quantization, when done, writes VI+VS for the rows supplied. No pitched EB2b entry. |
| `apa_eb3` | EB3 rotate, bulk and select/PV/merge (`eb3.cuh:1044–1152`) | Refuses at `eb3.cuh:939` | Compact BF16 K/V, pitched code store. K+V when the caller slices. |
| `apa_eb3_pitched` | Same EB3 family with explicit S and independent K and V pitch (`eb3.cuh:975–981,1154–1157`) | Same refusal | Full capacity K/V. Zero old-prefix bytes on steady-state decode. Checked writes for new rows and one prefill handoff. |
| `apa_eb4` | EB3 rotate → EB4 bulk stats and mixed select/PV (`eb4.cuh:802–859`) | Refuses at `eb4.cuh:705` | Compact BF16 K/V and compact VI/VS. K+V+VI+VS when sliced. |
| `apa_eb4_pitched` | Same EB4 family with S and four independent pitches (`eb4.cuh:730–737,861–864`) | Same refusal | Four capacity buffers. Zero old-prefix bytes on steady-state decode. Append K/V and optionally quantize/store incoming VI/VS. |
| `apa_selective_attention`, `apa_selective_attention_sink` | Legacy optional split-K or per-row, with or without sink (`kernels.cu:3101–3145,3415–3458`) | Legacy per-row kernels | Compact caller K/Kq/V. No internal prefix copy. Caller re-concat, slice or rebuild is itemized in W3. |
| `apa_selective_attention_int4` | INT4 split-K or per-row (`kernels.cu:8261–8289`) | Per-row INT4 | Compact K/V. Stateless pack writes `B·KVH·S·(ceil(D/2)+4)`. Workspace packs new rows on incremental use. Exact K/V still compact. |
| `apa_gemm_selective_attention` | INT8 cuBLASLt bulk → zthr stats/refine → softmax/PV (`gemm_apa.cu:622–744`) | Same family with query chunk and causal bounds | Compact BF16 K/V, uncached K quant writes `B·KVH·S·(D+4)`. Cached K skips it. Causal PV can materialize a sanitized V per exceptional visibility group (`matmul.cu:274–365`). |
| `apa_blend_softmax`, sink variant | Score blend/softmax, bounded or unbounded (`kernels.cu:4452–4488,4610–4643`) | Same, with caller Lq/row0/window | Consumes score tensors. GRM's K/V cat, repeat, transpose, decode reconstruction and PV are outside the blend. Two bulk/rank score arrays occupy `2·B·H·L·S·bScore`. |
| `apa_quant_attention` | Composed Kq reconstruction, two full dot products, selection, softmax and PV (`quant.py:274–331`) | Same with optional bottom-right visibility | Caller K/V. KQ plus FP32 K-shaped quantization intermediates, optional conditional sanitized V for causal exceptional rows. |
| `apa_int4_sdpa_noncausal` | Native QTile FP16 D≤64 if enabled, otherwise per-row streaming FP16/FP32 (`kernels.cu:8405–8547`) | Same noncausal family | Compact K/V with H equal across operands. Selective packing writes `B·H·S·(D/2+4)`. Refine-all skips pack. |

DS1 r15 ran AB-1's **SP** arm with `ApaSpq1Workspace.append_pitched` and `apa_eb3_pitched` variant 0, and **SP-tk8** with `apa_eb2b_quantize` on incoming V, `append_pitched` and `apa_eb4_pitched`. Both used row carry and delta 8.1. The B compact controls used slices, compact append, `apa_eb3` or `apa_eb4`. On q17 at S32768, those compact slices write **134,217,728 B** for BF16 K/V and **168,820,736 B** with VI/VS per engaged layer and step. P copies incoming rows only, `K+V` with `N` substituted for S, plus incoming VI/VS for tk8. The prefill handoff can copy the old prefix once, with a checked native bound K copy and V managed by its producer. The measured prefill used compact slices, F-TQ4 reconstruction and Triton K1. Flash used strided Torch views, including the exact layer-0 control. [AB-1 arms](../../scripts/apa_ds1port_harness/apa_ab1_arms.py#L296) · [Native append](../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L225)

## W2 · Missing evidence before flag-free use

There are **12** runtime guards. The eight named locations are present, with four additional sites. Prior coverage ranges from diagnostic sweeps to r15 whole-model results on explicit EB3/EB4. [Evidence inventory and citations](EXPERIMENTAL.md)

| Guard | Missing evidence for the guarded use |
|---|---|
| Public dense Python | Default consumer reach, E2E timings and model policy quality on its dense registered table. |
| Public packed Python | Real default engagement and timing, separate BF16 calibration/eligibility if added, and default-route quality. |
| Shared compact SPO2/r2 | Default whole-model reach, exact raw knob/carry support and timing. Pitched r2 would need independent address parity and performance. |
| SPQ4 INT4 tc | Own consumer INT4 TC quality/timing and declared BF16/GQA/sink envelope. |
| SPQ6 TQ4 tc | Exact-entry E2E timing and quality for a real admitted policy and consumer. |
| EB3 compact/pitched | Guard-free admission/consumer verification, default-policy quality, non-finite/visibility/lifecycle proof and multi-device witness if claimed. |
| EB4 compact/pitched | Separate mixed-V and fraction quality/cost, VI/VS ownership and gate-free engagement. |
| PF2 | Default-model prefill quality/latency, BF16 handoff, boundary and peak-memory coverage if added to the session. |
| Native dense SP (extra) | Actual dense model/default evidence, scoped direct-delta exposure, unchanged host guard/error results. |
| EB2b (extra) | Own full-model quality/speed/VI-VS provisioning and fraction policy. |
| SP1.1 baseline diagnostic (extra) | Supported fixed-shape exposure, named user, refusal parity and review if opened. |
| SP2 calibration diagnostics (extra) | Supported score-dump/threshold exposure, guard/refusal parity and review if opened. |

## W3 · Counts and changes by consumer

The direct count matches the lead's **14 in five GRM core files**, **3 in two GRAPA files**, and **0 in Voice**. GRM Scribe has **0**. The expanded census contains seven GRM helper call sites plus nine private quantizer edges, and two GRAPA wrapper invocations that reach fused train or inference, two refine-all invocations that stay composed, and two table-prep producer edges. No consumer's inspected code reaches the SP family. [Per-call evidence and byte formulas](CONSUMERS.json)

| Consumer | Current state and proposed adoption |
|---|---|
| GRM Qwen3-1.7B and Qwen3-4B | Inherit Mistral's four direct call sites (two blend, fused selective, quantized reference), usually start in standard mode, and use an 8-bit bulk override when legacy APA is requested. Growing K/V tuple, default optional uint8 storage and repeated prefix work. Proposed first migration to owned BF16 TQ4 EB3 on eligible decode, with explicit owner approval for selector and KV numerics, actual loader default, preserved explicit legacy modes, and an exact capacity path for any retained exact layer. |
| GRM Mistral-7B and Qwen2.5 | Same inherited/shared entries where applicable. Preserve current growing/dequant/cat paths and 2-bit Mistral or 8-bit Qwen policy. Deferred. |
| GRM Gemma-4 | Six direct routes, two helper producers. Global ring obtains compact/dequantized prefix and optional Kq slice. Keep D512 MQA zthr/GEMM/INT4, scale 1 and sliding behavior. Deferred. |
| GRM GPT-OSS | Sink blend and fused sink. Raw prefix cat, full dense Kq and grouped repeats on blend. Keep D64, 8-bit policy, sinks and window visibility. Deferred. |
| GRM MiniCPM3 and DeepSeek V2 Lite | One direct fused site apiece plus blend producers. Keep latent/RoPE storage and expansion paths, D96/VD64 and D192/VD128 respectively. Deferred. |
| GRM Qwen3.5 | Indirect blend, growing K/V, D256 full attention and separate recurrent layers. Deferred. |
| GRAPA | Preserve training, no-grad fused inference and per-head quantize/gather. Full-window attention holds no incremental cache in the inspected forwards. Separate inference/session and quality decision required. |
| GRM Scribe and Voice | No APA migration endpoint in the inspected modules. |

## W4 · Options and decisions

- **A, capacity-aware public SP.** Add a caller-owned K/V descriptor with explicit V owner. New admission could reach all three layers once adopted. Old FP32 public SP stays compact r2, and a BF16 branch needs its own calibration or explicit numerical profile.
- **B, owned TensorCUDA session. Recommended.** New session owns K/V, packed state, prefill handoff, append and decode. Admit EB3 without the experimental flag for the supported model path. Actual default requires GRM Qwen3-1.7B and Qwen3-4B adoption. Raw entry behavior and public r2/PF2 stay on their current contracts. Closest fit to the measured EB3 mechanism and one owner for valid rows, revisions and V. EB4 is a separate mixed-V policy.
- **C, pitch ordered r2.** Preserves r2 arithmetic/carry and serves a future public FP32-capacity path. Higher kernel-port cost with no DS1 speed transfer. Still needs a consumer and admission path.
- **D, flag/config change alone.** Does not meet the consumer default requirement.

**Owner decisions.** Seal the first consumer/geometries/checkpoints and release scope. Approve or defer each Qwen3 model's standard/legacy APA → BF16 running-max TQ4 change, cache representation, exact-layer handling, direct delta versus separately calibrated epsilon and model quality thresholds. Decide graft/mount coverage, any prefill numerical changes, additional models and EB4 priority.

**Lead rulings.** Seal the typed flag-free entry and preserve public ordered r2/PF2. Freeze PF2 non-finite evidence and ENG7 visibility. Rule on late pitched range/inject/grid checks versus C1/C3's valid-rows precedence. Preserve ENG5/BWD operand and status checks, C2/C4/C5/C7 publish/source/device/ticket contracts, one stream and one producer. Freeze exact-layer zero-copy approach, scope and independent verification. [Design and conflict locations](DESIGN.md)

## W5 · Draft implementation gates

| Gate | Acceptance |
|---|---|
| G0 | Clean B/P exports, pinned installed/source equivalents, consumer/fixture and build hashes, named routes, host preflight, exact manifest dry runs to 78. |
| G1 | B vs P bitwise for unchanged/explicit opt-out callers, including old errors and experimental flag behavior. |
| G2 | Same-profile compact/pitched bitwise outputs and logits on the new route, DS1 distinct capacities, both carries and five stride mutants with named mismatch exits. |
| G3 | PF2, ENG7, SPQ4 r2, P1-S3, ENG5, BWD and DS1 C1–C7 contract, including failures before launch, non-finites, append/revision and device behavior. |
| G4 | Zero old-prefix bytes every scored decode step, with positive copy controls, real default engagement and exact-layer accounting. |
| G5 | On five DS1 cells, real default whole-model ms/token vs flash, upper one-sided 95% bound <2.0× per cell. Report point estimate ≤1.10× separately. |
| G6 | Every unchanged path P/B upper95 ≤1.05 per cell after r15-style two-direction A/A null. |
| G7 | Production suites per test ID and phase, B vs P, including real fixture discovery. |
| G8 | Each moved model's normal-default quality, preserved opt-out and prefill parity, and proof on the actual consumer entry point. |
| G9 | Lead export replay, independent blind review and scoped promotion disposition. |

No implementation gate or GPU line ran in this design round. The staged families, workers, expected exits, thresholds and checklist are in the draft for sealing. [Draft registration](REGISTRATION_DRAFT.md)

## Deviations and residuals

A memory-registry search preceded the version preflight. One exploratory `rg -E .` failed with `grep config error: unknown encoding: .`, and scoped reads replaced it. Some guessed report filenames were absent; their evidence was recovered from the actual production receipts. The first artifact verifier used the report's condensed row count against the full JSON and stopped at AssertionError. The corrected check verified 19 route records, the 17 direct consumer calls and every linked artifact. No probe repair. No product or consumer edits, build, GPU run, git write or delete. The CPU import only verifies signatures and module identity. The switch and real model quality remain unmeasured, with the Qwen3-4B/32K nonfit and DS1 two-device limit retained.

## Prior art

BLAS leading dimensions (Dongarra et al., 1988/1990), cuBLAS dimensions and NumPy strides (Harris et al., 2020) provide the pitch model. FlashAttention KV-cache decode (Dao, 2023), vLLM PagedAttention (Kwon et al., 2023), and Hugging Face Transformers StaticCache (year unverified) provide in-place/static-cache precedents. Project-Tensor P1-S3 and DS1 (2026) supply its ownership and pitch seams. The contribution here is the proposed consumer session and admission, with existing score and mixed-V rules inherited from BLASST, TurboQuant, KIVI and ThriftAttention. Timing inherits the paired bootstrap of Efron and Tibshirani (1993) and DS1's two-direction adaptation of Schuirmann (1987). Unverified — lead to check “BLASST arXiv 2512.12087”, “TurboQuant arXiv 2504.19874”, “ThriftAttention arXiv 2605.23081”, “flash_attn_with_kvcache cache_seqlens”, and “Hugging Face Transformers StaticCache introduction”. The design has no product code site. [Ledger](LEDGER.md)

## Files written

- `artifacts/apa_ds1def/` — `ROUTE_MAP.json`, `EXPERIMENTAL.md`, `CONSUMERS.json`, `DESIGN.md`, `REGISTRATION_DRAFT.md`, `REPORT.md`, `INSTRUMENTS.log`, `CPU_SIGNATURES.json`, `LEDGER.md`.
- `scripts/apa_ds1def_probe.py`.
- Preserved scratch `/tmp/ds1def_nw55GQSu/make_routes.py` and `/tmp/ds1def_nw55GQSu/make_consumers.py`. The dispatch shim owns `logs/apa_ds1def_r1.log`; the seat did not edit it.
