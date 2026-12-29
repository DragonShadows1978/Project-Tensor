# Adaptive Precision Attention (APA)

## 1. Mechanism

> **Adaptive Precision Attention (APA) scores every key, but spends full
> precision only on the softmax-dominant tail.** The remaining keys retain
> low-precision scores and still participate in the exact softmax denominator;
> no keys are dropped. APA is implemented at the attention score/softmax
> boundary and has been evaluated across causal and bidirectional attention,
> MHA/[MQA](GEMMA4_MQA_ADJUDICATION.md)/GQA/MLA organization, MoE models, NoPE
> and sliding hybrids, and a visual diffusion transformer. Results are
> model-gated, and negative results define the supported envelope.

A low-precision bulk pass ranks keys, a threshold selects the tail, and that
tail is rescored at full precision before the merged scores enter softmax. The
value path remains full precision in the evaluated implementation. The
insertion point is architecture-neutral, while useful bulk bits, thresholding,
and refine policy remain model- and geometry-dependent. Every new target
therefore owes an engagement check plus quality, memory, and speed gates.

## 2. What APA is not

- It is not sparse attention: every key remains in the softmax denominator.
- It is not KV compression: the precision used for stored KV residency is a
  separate decision from score precision during attention computation.
- It is not GRM: APA changes attention-score computation, while GRM persists,
  routes, and mounts model-native attention state.
- It is not a universal benefit claim. A common insertion point does not imply
  that every model has a profitable operating point.

## 3. Evaluated attention families and modalities

The named targets are evaluation points, not a compatibility whitelist.
“Attention families” describes MHA, [MQA](GEMMA4_MQA_ADJUDICATION.md), GQA,
and MLA organization; it does not count models.

| Attention family or modality | Evaluation targets | Evidence class |
|---|---|---|
| MHA, causal text | GPT-2 | **APA negative** / abandoned PoC in the [historical paper](APA_PAPER_DRAFT.md#44-mha-the-abandoned-proof-of-concept) |
| [MQA + sliding, causal text](GEMMA4_MQA_ADJUDICATION.md) | [Gemma-4 12B](GEMMA4_MQA_ADJUDICATION.md) | **APA negative**, adjudicated from an engaged 32K re-probe |
| GQA/hybrid, causal text | Qwen3.5-9B; TinyLlama-1.1B; external 26B kv=2 | **APA positive**, **APA boundary**, and **External receipt**; see [matrix](SUPPORT_MATRIX.md) |
| MLA, causal text | MiniCPM3-4B; GRAPA-232M | **APA positive** historical evaluations, including native training; see [paper](APA_PAPER_DRAFT.md#41-the-agnosticism-table) |
| MoE text | OLMoE-1B-7B; GPT-OSS-20B; Trinity Nano | **APA boundary**, later **APA positive**, and **APA evaluated** / split results; see [matrix](SUPPORT_MATRIX.md) |
| NoPE/hybrid text | Trinity Nano | **APA evaluated** / **APA boundary**: engaged on 14/14 eligible full layers, but token identity failed in the [ledger](TRINITY_NANO_PORT_LEDGER.md#t2--apa-selective-engagement--s8192) |
| Bidirectional visual DiT | Hunyuan3D-2.0 shape transformer | **APA positive** E2E receipt in the [visual summary](APA_VISUAL_TOKENS_PRIMER.md#3-the-modality-jump-hunyuan3d-transformer-replacement-2026-07-1314) |
| Bidirectional visual DiT + MoE | Hunyuan3D-2.1 | **Planned / unconfirmed**; the 2.0 result does not transfer |

## 4. Positive results

- MiniCPM3-4B's historical MLA evaluation reports 4-bit bulk scoring, a 0.10
  refine setting, and a 3K-to-32K context extension. GRAPA-232M supplies the
  separate “trained from birth” existence result. Both are preserved in the
  [paper's original evidence table](APA_PAPER_DRAFT.md#41-the-agnosticism-table).
- Qwen3.5-9B's historical GQA evaluation reports zero top-1 flips at its
  registered point; provenance remains the [paper draft and its evidence
  index](APA_PAPER_DRAFT.md#appendix-a--evidence-index-paths-for-the-authors-strip-before-submission).
- Hunyuan3D-2.0 is the non-causal, non-text E2E result: 14/14 meshes were
  watertight, and the promoted fused path measured 199.9 seconds versus 242.8
  seconds for the standard path. The [visual receipt summary](APA_VISUAL_TOKENS_PRIMER.md#3-the-modality-jump-hunyuan3d-transformer-replacement-2026-07-1314)
  records the quality and operating-point details.
- GPT-OSS-20B is reported as a later long-context positive in the
  [visual/text receipt summary](APA_VISUAL_TOKENS_PRIMER.md#2-what-the-text-era-established-evidence-kernel-gates--perplexity--live-session-receipts).
  Its Project-Tensor kernel work is independently summarized in the
  [kernel report](KERNEL_OPT_SYNTHESIS.md).

## 5. Boundary and negative results

- TinyLlama-1.1B and OLMoE-1B-7B used a 2-bit bulk setting below their quality
  floors and ran slower at the recorded 1024-token point. These are informative
  **APA boundary** results, not product claims; see the
  [historical table](APA_PAPER_DRAFT.md#41-the-agnosticism-table).
- Trinity Nano engaged APA only on its 14 NoPE/full layers with no sliding-layer
  leakage, but 13 of 16 greedy tokens diverged. Mean-NLL stayed close and the
  policy was not tuned, so the ledger records a split evaluation rather than a
  positive gate; see the [T2 receipt](TRINITY_NANO_PORT_LEDGER.md#t2--apa-selective-engagement--s8192).
- [Gemma-4 12B / MQA](GEMMA4_MQA_ADJUDICATION.md) is the operative negative:
  +0.4–3.3% peak VRAM, about 3.5x prefill time, +8% decode ms/token, and
  +1.55–1.92% perplexity with APA engaged. The earlier near-tie paper row came
  from scoring that did not engage APA and is historical only.
- GPT-2/MHA demonstrated the early mechanism but paid about 8% perplexity and
  was abandoned; see the [paper's PoC account](APA_PAPER_DRAFT.md#44-mha-the-abandoned-proof-of-concept).
- Mistral-7B has a predicted bulk-bit floor but no closed gate in this repo, so
  its status remains **Planned / unconfirmed**.

## 6. Selection and certification rule

**APA is a multi-KV-head mechanism.** Current selection evidence favors
multi-KV-head GQA-family sites with sufficiently long context, enough key
population for stable score statistics, and a head dimension supported by the
fused path. [Gemma-4 12B's single shared MQA KV head](GEMMA4_MQA_ADJUDICATION.md)
fails the statistical and economic axes; storage savings are not an APA result.

The collaborator-reported 26B model with two KV heads is an **External
receipt**: APA remained clean and 64K context ran where baseline attention
OOMed. It is boundary evidence for the selection rule, not a local reproduction
or a blanket certification. Each model must separately close engagement,
quality, peak-memory, prefill, and decode gates at its intended operating point.

## 7. Evidence and implementation links

- [Master evidence matrix](SUPPORT_MATRIX.md)
- [Gemma-4 12B / MQA adjudication](GEMMA4_MQA_ADJUDICATION.md)
- [APA paper draft](APA_PAPER_DRAFT.md) — historical report; its Gemma row is
  superseded by the adjudication
- [Visual-token receipt summary](APA_VISUAL_TOKENS_PRIMER.md)
- [Kernel optimization synthesis](KERNEL_OPT_SYNTHESIS.md)
- [Kernel implementation ledger](KERNEL_OPT_IMPLEMENTATION_LEDGER.md)
- [`tensor_cuda` APA kernel tests](../tensor_cuda/tests/test_apa_selective.py)

## 8. The shipped selective-precision path (APA-P1)

**Entry points.** These live in `tensor_cuda.apa_sp2`:
- `quantize_sp2_keys(k, bulk_bits, *, storage=None, capacity=None)` stores the keys.
- `apa_selective_attention_sp(...)` attends over them.

**Storage.** Packed is the shipped default.
- **How storage is chosen:** the `storage` argument wins, then `TC_APA_SP_STORAGE`, then the default `"packed"`. Only
  `"packed"` and `"dense"` are accepted.
- **What packed holds:** the 4-bit codes, the per-key norms and fixed tables, and no K-shaped dense tensor.
- **Where it applies:** packed covers 4-bit bulk at head dimensions 64 and 128 on the public fp32 route.
  - Under the default, an ineligible input takes the dense representation and records why.
  - An explicit `storage="packed"` that cannot be honoured raises an error.
  - Nothing changes 2 bits to 4.
- **Prefill:** prefill (more than one query row) on packed keys runs the packed prefill kernel
  (`_spo2.packed_prefill`, APA-PF2).
  - For the same carry rule, packed prefill and decode agree on bulk scores and refine decisions.
    Their outputs agree within tolerance and can differ in rounding.
- **Carry** (`TC_APA_SP_CARRY`) controls the running maximum used for refinement.
  - With packed keys, unset, empty or `partition` resets the maximum every 2,048 keys in both prefill and
    decode. This is the default.
  - `row` carries the maximum across the whole row in both phases. `split` restores the previous packed
    default, with whole-row prefill and partitioned decode. The rules agree through 2,048 visible keys.
  - Dense storage keeps whole-row prefill and partitioned decode with the selector unset, empty or
    `split`. It rejects `row` and `partition`.

**Non-finite contract.** This is what the packed and dense routes promise for non-finite values:
1. With finite sinks (or no sink), a NaN in q, k or v gives the same set of non-finite output rows on both routes.
   A NaN or +Inf sink makes every row of that head non-finite on the packed route; the dense route may keep some of
   them finite. Clause 2 allows that difference.
2. If any element of q, k, v or a sink is non-finite, the packed route never hides a row that the dense route makes
   non-finite.
3. On every packed route, including EB3 and EB4 compact and pitched decode and `ApaDecodeSession`, a key whose stored
   norm is non-finite, for any reason, makes every output row that reads it non-finite.
4. Finite inputs whose score or softmax arithmetic overflows fp32 are outside both routes' contract.
   - Each route follows IEEE propagation, and the two may differ: they form different sums in different orders.
   - Example: a finite key element of 1e19 against a query element of −1e23 overflows the packed bulk score to −Inf,
     which gives weight 0. The dense lane sums give NaN.

**Evidence.**
- **Model quality.** On Qwen3-1.7B and Qwen3-4B (AB-1's G1_2 rule at refine-all, 2,560 scored tokens per model), the
  ratio of mean KL to the floor is 0.88 to 0.96, against a bar of 1.50. Top-1 agreement is within the one-sided slack.
- **Review.** Four cross-model review rounds found 12, 8, 3 and 1 findings. All are fixed, or closed by the contract
  above (clause 4).

**Not covered by this release:**
- decode and prefill speed (prefill speed is tracked as APA-SP-PREFILL-SPEED);
- the memory-saving tiered design;
- installation of a rebuilt engine binary.

Decode speed is covered by the decode session in section 9.

## 9. The engine-owned decode session (APA-DS1DEF, 2026-12)

`tensor_cuda.ApaDecodeSession` is the most advanced APA path in the engine. It owns a capacity-sized K/V cache on one
CUDA device, appends new keys and values to it in place, and decodes from it without copying the prefix on each token.
It is opt-in: no existing entry, default or consumer path changes. Its output is bitwise equal to the existing APA decode
path on the same inputs.

**API** (`tensor_cuda/tensor_cuda/apa_decode_session.py`):

```python
import math
import tensor_cuda as tc

session = tc.ApaDecodeSession(capacity, batch=1, heads=16, kv_heads=8,
                              scale=1.0 / math.sqrt(128), device="cuda")
session.seed_prefill(k, v)          # the prompt's post-RoPE keys and values, BF16 [B, KVH, S, 128]
# each decode step:
session.append(k_new, v_new)        # the new token's post-RoPE key and value, BF16 [B, KVH, 1, 128]
out = session.decode(q)             # its query, BF16 [B, H, 1, 128], over every committed row
```

**Admitted profile, checked before any device work:** BF16; head dimension 128 for keys and values; grouped-query
attention with H divisible by KVH and H/KVH from 2 to 8; one query row per step; `scale` equal to float32(1/sqrt(128));
the query 8-byte aligned; calls from the thread that created the session. Every refusal
message starts with `ApaDecodeSession: `.

**How it got here:**
1. APA-P1 (2026-11-17) shipped packed key storage as the default for selective-precision attention (section 8).
2. APA-PF2 (2026-11-18) added prefill on packed keys and the non-finite norm guard.
3. DS1 (2026-12-06) added capacity-backed (pitched) decode entries that read K and V in place: 1.08 to 1.12x flash per
   token over five cells on Qwen3-1.7B (2K, 8K and 32K tokens) and Qwen3-4B (2K and 8K), behind an experimental switch.
4. DS1DEF (2026-12-08) moved the cache into the engine as `ApaDecodeSession`, without the experimental switch.

**Evidence** (lead-run on an RTX 4070 SUPER 12 GB; [promotion record](../artifacts/ds1def_promotion/PROMOTION.md)):
- **Speed**, session over flash per decode token on Qwen3-1.7B (q17) and Qwen3-4B (q4), against the owner's bar of an
  upper 95% bound under 2.0. Each ratio is whole-model decode step time in a Hugging Face Transformers (PyTorch)
  harness, with layer 0 on flash attention and layers 1 onward on the session. Attention time alone is 1.72x flash at
  q17 with 2,048 tokens and 0.95x at 32,768 tokens:

  | Cell | Capacity | Ratio | Upper 95% |
  |---|---|---|---|
  | q17, 2,048 tokens | stop row | 1.072 | 1.086 |
  | q17, 8,192 tokens | stop row | 1.081 | 1.103 |
  | q17, 32,768 tokens | stop row | 1.085 | 1.098 |
  | q4, 2,048 tokens | stop row | 1.094 | 1.112 |
  | q4, 8,192 tokens | stop row | 1.094 | 1.106 |
  | q17, 2,048 tokens | 32,768 | 1.077 | 1.096 |
  | q17, 8,192 tokens | 32,768 | 1.063 | 1.103 |
  | q4, 2,048 tokens | 16,384 | 1.069 | 1.128 |
  | q4, 8,192 tokens | 16,384 | 1.127 | 1.166 |

  The earlier compact single-pass path, which copied the prefix each token, ran at 1.959x flash at q17 with 32,768
  tokens.
- **Quality** ([receipt](../artifacts/apa_ds1def_impl/f1/r2/GPU_QUALITY_SCORE.json)), against flash, over 10 windows of
  8,192 tokens per model with the last 256 tokens of each decoded and scored:

  | Model | KL(flash ‖ session) over the FP32-vs-flash floor | Session perplexity vs flash | FP32 perplexity vs flash |
  |---|---|---|---|
  | Qwen3-1.7B | 1.014 | −0.14% | +0.09% |
  | Qwen3-4B | 1.017 | +0.12% | +0.04% |

  The bar is 1.5 times the floor (AB-1's rule). The session's difference from flash is the same size as FP32's.
- **Unchanged elsewhere:** all 839 existing compiled GPU functions have identical machine code, and the GPU test suite
  (6,974 test IDs per arm) has no differences.
- **Review:** two cross-model reviews (blind, then a confirm of the fix diff); every finding was fixed or ruled not a
  defect.

**Not covered yet:**
- **Memory.** The session stores BF16 K and V plus 4-bit key codes and a scale: 580 bytes per key per KV head,
  against flash's 512. No consumer default moves to APA until its cache is smaller than flash's; that memory line is
  open research in the lab fork.
- Prefill on packed keys (PF2) and the EB4 variant inside the session: the prompt's K/V come from a prefill computed
  elsewhere.
- Any consumer adapter or loader: no model in this repository calls the session by default yet.
