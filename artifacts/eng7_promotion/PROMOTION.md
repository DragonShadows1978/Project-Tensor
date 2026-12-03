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

**Merged-tree check (ENG7 on production main `ed346be0`, after TV1 merged).** Trial merge `d81c461d0` (no
conflicts; no file changed on both sides since ENG7's base). The merged engine sources equal `28ec3acba`'s, the product
the gates judged, and production's installed engine is main's (`git diff --quiet`, rc 0 on both). Order
`ENG7_MERGE_CHECK_M1.md`; the before arm runs production's installed engine, the after arm an engine built from a git
archive of `d81c461d0` with instd92d's configuration:
- CPU suite per test ID with TV1's tools and intended list: 6,336 before and 6,348 after IDs, 18,745 phases; the only
  differences are ENG7's 12 new test IDs, all passing (`1c74b4443`). The lead's L160 replay on a git archive of
  `1c74b4443` reproduces it (`4690de977`).
- Clean-checkout reads of ENG7's new test file: Python audit 0 unexpected reads (seat); the lead's strace run (12
  passed) shows no read of untracked checkout data: its 17 flags are system paths, scratch folders, the linker's probes
  while the test compiles its own helper library, and the suite driver's export record; the two Hugging Face cache
  paths are declared external fixtures, as in TV1-M1 (`lead/eng7m1_m3/`).
- GPU comparison, both arms, on the shards holding the 23 test modules changed since ENG7's base (with TV1's
  registration support file, the order's 24 files): 1,072 before and 1,084 after IDs, 3,250 phases; the only
  differences are ENG7's 12 new test IDs, all passing; all 22 lines at exit 0 under the lease (`c3caf93f3`).

At merge the lead builds the engine from merged main, installs it with the previous binaries kept, and checks the
import from the production path, the regression test on the CPU lane and a GPU smoke.

**Approval.** Asked 2026-12-01 23:50 EST via Ember (`20261201-235005_Project-Tensor_eng7-merge-decision.md`):
A = merge and install now, with import checks for Voice, GRAPA and GRM; B = keep it in the fork until the SDPA cost is
cut. Reply 2026-12-02 15:15:43 EST (Discord 1577780327676387492, via Ember, author verified), verbatim: "A— Ship it".
