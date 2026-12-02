# ENG6 promotion record: TensorCUDA operand contracts

**Change.** One engine lane over production main `7a21f68e` (branch `eng6`, product fixed at `1f0e52713`). The
product and test diff is 9 files in `tensor_cuda/` (+766/−104): `core.h`, `bindings.cpp`, `conv.cu`, `gemm_apa.cu`,
`kernels.cu`, `ops.cpp`, the package `__init__.py`, the regression test `test_eng6_operand_contracts.py` and its support
source `tests/support/eng6_free_inject.c`. The rest of the merge is receipts under `artifacts/eng6*`, the orders, the
rounds' scripts and `tensor_cuda/CHANGELOG.md` (new; one entry per round).

- **int4 entries** share one operand validator. Bad operands are refused before any CUDA call, naming the entry and
  operand. K = 0 keeps production's empty or zero-filled results (item INT4-K0-UNWRITTEN).
- **Embedding:**
  - weight rank, an int64 index and V = 0 with a non-empty index are checked;
  - every index is range-checked at its read in the forward gather and the backward scatter, through one persistent
    per-thread-and-device record and one 8-byte readback, so accepted calls allocate nothing;
  - the public wrapper refuses a bad weight before uploading a host index;
  - items EMBED-V0-DIV and EMBED-IDX-UNCHECKED.
- **Storage free status:** the destructor checks `cudaFree`/`cudaFreeAsync`, counts failures with the last error name,
  never throws, and consumes its own error (item NATIVE-STORAGE-FREE-STATUS).
- **Zero divisors and integer range:**
  - zero strides, groups and heads are refused;
  - extents, row counts and launch grids narrowed to `int` are refused above INT_MAX before narrowing (91 defect sites
    from two censuses);
  - ceilings are computed in int64;
  - split part counts above the grid y-limit are refused before allocation;
  - zero-first checked int64 products.

**Scope.**
- *Covers:* the entries above, on CPU and GPU.
- *Does not cover:*
  - kernel-argument and `.cuh`-header narrowing (register item ENG-NARROW-RESIDUALS);
  - the five causal-masking defects found today (PX1-A01 to A05; separate lane ENG7-PX);
  - PACKED-CURRENT-DEVICE;
  - the minor and hardening findings listed in the register (ENG6R4-F01 and earlier).

**Cross-model review coverage.** The product was written by Claude seats and reviewed by other models:
- ENG6-REV1 (Codex): stopped twice by the content filter, ten findings delivered;
- ENG6-REV2 (Gemini, `d02dffcc5`): 0 BLOCKER;
- ENG6-REV3 (Gemini, `2d03fe7a9`): 0 BLOCKER, 3 MAJOR overflow classes, which F3 fixed;
- ENG6-REV4 (Gemini confirm review of F3's diff, `f4587ce55`): 0 BLOCKER, 0 MAJOR, 1 MINOR (to the register).
Every finding was fixed or registered under the review-loop guard.

**Gate evidence.**
- G1, the regression rows: 154/154 on F3.
- G2 bitwise against production: PASS on F1, F2 and F3's GPU lines (`be1ef7b55`: G2H).
- G3, the embedding-check rules: PASS on F2's GPU lines (`986ecdb47`).
- G4, production's suite per test ID against production main: 5,919 IDs with 0 differences on CPU and GPU in F3
  (`1f0e52713`, `be1ef7b55`).
- The reviewer's own overflow probe: 0 UBSan reports on 17 witnesses (9 on the pre-F3 build).
- Mutants m01 to m19 were killed as registered.
- **Lead L160 on the lead's commit** (`84ed44c7d`): a `git archive` of `1f0e52713` rebuilt with a source map equal to
  the gated build's, G1 154/154, and G4 CPU 5,917/5,919 equal. The two others are environmental (a wall-clock rail
  under load, and a test that needs a git checkout); both pass in their environment.
- **Cost:** the embedding check adds 5 to 9 us per call on Kokoro shapes (about 16 us at T512 × 768).

**Consumers.** Voice (4 embedding calls per render, indices in range by construction) and GRAPA (one call per
micro-batch) accepted the cost on 2026-12-01 by mail. A grep of Voice's engine, GRAPA and GraftRepository found no call
at a refused shape.

**Merged-tree check.** Production main has not moved since `7a21f68e`, ENG6's base, so the merged tree is `eng6`'s
tree. Its product sources equal `1f0e52713`'s, the commit G4 (CPU and GPU) and the lead's L160 re-run judged. After the
merge, the lead builds the engine from merged main, installs it with the previous binaries kept, and checks the import
from the production path for TensorCUDA and tc_signal, the regression test on the CPU lane, and a GPU smoke.

**Approval.** Asked 2026-12-01 10:30 EST via Ember (`20261201-103050_Project-Tensor_eng6-merge-install-decision.md`):
A = merge into production and install the new engine now, with an import check for Voice and GRAPA right after;
B = wait and merge with the causal-masking fixes. Reply 2026-12-01 14:01:30 EST (Discord 1577399262969598035, via Ember),
verbatim: "A - make it so."
