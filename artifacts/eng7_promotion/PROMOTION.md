# ENG7-PX promotion record: causal-visibility fixes (PX1-A01 to A05)

**Change.** One engine lane on ENG6 (`be1ef7b55`, contained in production main `d92d6108` with identical engine
sources). Branch `eng7px`, product fixed at `28ec3acba`. The product and test diff is 11 files in `tensor_cuda/`
(+379/−225): `core.h`, `bindings.cpp`, `gemm_apa.cu`, the new `gemm_apa_refine.cuh`, `kernels.cu`, `matmul.cu`, the
package `__init__.py`, `functional.py`, `nn.py`, `quant.py` and the regression test `test_eng7_px_visibility.py`. The
rest of the merge is receipts under `artifacts/eng7*`, the orders and the rounds' harness scripts.

PX1 found, and confirmed on device, five paths where an earlier row of a causal forward depends on later inputs:
- **A01:** `nn.TransformerEncoderLayer(is_causal=True)` passed the flag into the `attn_mask` slot, so the layer was not
  causal. Fixed: the flag is passed by keyword, as `TransformerDecoderLayer` does.
- **A02:** masked P@V (dense SDPA, composed APA, SB2's causal P@V) multiplied zero weights by future V, so a future Inf
  or NaN turned earlier rows into NaN. Fixed: when every value the call can mask is finite, the original GEMM runs
  (bitwise unchanged); when one is not, a masked route makes each masked term an exact zero. Plain matmul keeps IEEE
  semantics.
- **A03:** the BK4 tile multiply had the same exposure. Fixed: a tile holding a non-finite masked value reruns per row
  with V zeroed past that row's bound; other tiles run unchanged.
- **A04:** the legacy and sink blends with `Lq = 0` kept a sentinel-masked key in both denominators. Fixed: a key at or
  below the sentinel is masked in the statistics, both denominators and the numerator.
- **A05:** sparse GEMM APA allocated refinement slots chunk-wide from one shared cursor, so later rows could displace an
  earlier row's refinement. Fixed: per-row slices from a prefix scan (round 3), and (A4) each selected pair is refined
  by an engine warp kernel whose summation order depends on D alone, replacing a cuBLAS batched GEMM whose per-pair
  bits depend on batch count and batch index (measured by the review's staged witness on this GPU, cuBLAS 12.6.4).

**Scope.**
- *Covers:* the five paths above, on CPU and GPU.
- *Does not cover:*
  - causality passed through `attn_mask` instead of `is_causal` (ENG7REV-F04, registered successor);
  - blend kernels followed by a consumer's own matmul (ENG7REV-F05, registered successor);
  - PACKED-CURRENT-DEVICE, the packed-SP carry convention, ENG-NARROW-RESIDUALS (out of scope by the order);
  - the review's hardening and NIT items (ENG7REV2-ITEMS in the register).

**Cross-model review coverage.** See `REVIEW_RECEIPTS.md`. REV1 (Claude Opus 5.5): F01 and F02 became blockers on
the lead's witness and were fixed in A4. REV2 (Claude Opus 5.5, confirm of A4's diff): 0 blocking.

**Gate evidence.**
- GW, PX1's own witnesses: the 19 lines PX1 scored BLOCKER give NO_CONTENT_DIFFERENCE; the 75 stay
  NO_CONTENT_DIFFERENCE; the controls still detect (round 3 and A3, `f51dabc40`; the sparse lines re-run on A4).
- G1, the regression rows: 12/12 (A4 `28ec3acba`; lead L160 `f830d5826`).
- G2, finite inputs against Build B: bitwise on every route the fixes touch (A3 lines); on A4, the dense SB2 line
  BITWISE_EQUAL and the sparse SB2 line inside its bar with 0 words changed at both sizes (`e43743968`).
- G4, production's suite per test ID against Build B: 5,867 IDs with 0 differences on CPU and on the GPU (A4: CPU
  `28ec3acba`, L160 `f830d5826`; device `e43743968`).
- A4 witnesses on the GPU: W1 placement invariance (engine path and kernel), W2 bitwise against a fixed-order host
  reference, W3 accuracy (the kernel's maximum absolute error against FP64 is at most cuBLAS's at D = 64, 96 and 128).
- Mutants: one per fix reverts it and turns its GW lines back to BLOCKER (M01 to M05); M05R (a slot-dependent refine)
  is caught by W1.
- Lead L160 re-runs on git archives: round 3 `6a20345b2`, A3, A4 `f830d5826`, A5 `e3ea6d235`.

**Cost (no bar registered; stated here for the merge decision).** Build B against P, medians of interleaved runs on
PX1's shapes and the review's cases:
- eager SDPA bf16 +15.9% and the composed quant015 fp32 path +9.7% (11 of 13 runs slower each; A3 re-measure): the
  per-call finiteness check and its host sync (A02);
- dense SB2 +6.2% (median of 9 runs, range −0.8% to +12.4%);
- sparse SB2 faster: −38.5% at the review's z = 2 case and −13.0% at z = 3 (medians of 9 runs);
- the other PX1-shape cells within about ±5% (single-run noise of this instrument is up to ±40%; register item
  ENG7-COST-INSTRUMENT).

**Merged-tree check.** ENG7's base is contained in production main and main's engine sources equal the base's, so the
merged engine equals `28ec3acba`'s, the product the gates judged. At merge time the lead re-runs G4's CPU half on the
merged tree, then builds the engine from merged main, installs it with the previous binaries kept, and checks the
import from the production path, the regression test on the CPU lane and a GPU smoke.

**Approval.** To be asked via Ember (DECISION_REQUEST_FORMAT); the verbatim reply is recorded here before the merge.
