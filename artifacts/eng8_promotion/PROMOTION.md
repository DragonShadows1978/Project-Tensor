# ENG8 promotion record: engine defect fixes from ENG8-A, ENG8-H and NARROW

**Change.** Branch `eng8prom` of the APA fork onto production main `6b5c257a5`, which has not moved since the three
lanes branched from it. The assembly merges:
- eng8h `29e7f2b28`;
- eng8a `859a408e7` (`8f624e5d3`);
- narrowi1 `17c10062c` (`3be5de6f7`).
Both merges were clean. On top of them sit two test-only rounds, ENG8P-S4 (`b966fce66`) and ENG8P-F1 (`1c4594080`),
and the CHANGELOG entries (ENG8P-D1).

The engine diff from main is 20 files in `tensor_cuda/` (+682/−146):
- `include/tc/`: `autograd.h`, `bp_op_timing.h`, `core.h`;
- `src/`: `kernels.cu`, `ops.cpp`, `matmul.cu`, `gemm_apa.cu`, `gemm_apa_refine.cuh`, `autograd.cpp`, `bindings.cpp`,
  `bwd_selftest.cpp`, `conv.cu`, `paint_raster.cu`, `apa_sp1_1.cuh`, `apa_sp2.cuh`, `apa_spo/eb3.cuh`, `apa_spo/eb4.cuh`
  and `apa_spo/packed_launcher.cuh`;
- the package's `__init__.py` and `functional.py`.

It also carries the lanes' test files (19 changed or new under `tensor_cuda/tests/`) and 18 CHANGELOG entries. The rest
of the merge is receipts under `artifacts/`, orders and the lanes' harness scripts.

**Why.** The owner's standing direction is that real defects are fixed, never waived. ENG8 S0 and NARROW S0
(surveys, 12-14) found the defects these lanes fix:
- **ENG8-H** (S0 item 1): engine calls could pass host storage to CUDA launches, cuBLAS, cub and copies. Every such
  call now refuses first, with "`<primitive>: <operand> must be a CUDA tensor (got host storage)`". The guard is placed
  by a source checker (GH0) with a written contract (`docs/ENG8H_GH0_LINT_CONTRACT.md`).
- **ENG8-A** (S0 items 2 to 7): current-device restore in compact packed entries; error-slot handling (reports built
  from the call's own status); causal visibility bounds in `causal_pv` and composed SDPA; argument contracts;
  `nan_to_num`'s gradient at non-finite inputs.
- **NARROW** (S0: 32 reachable integer-narrowing defects): extents above INT_MAX are refused before allocation; 64-bit
  loop counters; overflow-free midpoints and endpoints; rank-0 refusals.

**What changes for callers.** Calls that were undefined or wrong now raise. Examples are a host operand on a CUDA path,
an extent above INT_MAX, a rank-0 operand to `sort` or `apa_blend_softmax`, and a wrong-typed `causal_pv` argument.
`nan_to_num`'s backward now gives 0 where the input was non-finite; this is a deliberate gradient change. No consumer
default or signature changes. ENG8A-F3's census found no engine caller of `nan_to_num` in GRM core, GRAPA or Voice.

**Scope.**
- *Covers:* the 20 engine files and the lanes' tests, on CPU (two lanes) and GPU, with every production-suite ID held
  to its recorded outcome.
- *Does not cover:*
  - timing or cost of the guards: no lane measured the merged engine's speed;
  - the NARROW lane's source-text models are lab instruments that a hypothetical unparsed source edit could fool
    (NARROW-MODEL-LIMITS, acknowledged limitation; REV3 R3-M1, R3-T1 to R3-T4). The product was reviewed clean;
  - the registered successors ENG-SAVED-VERSION, ENG-GRADMODE-GLOBAL, ENG-FROZEN-ACCUM and the NARROW successor at
    `gemm_apa.cu:102`. They are open items, not part of this change;
  - the GH0 contract's three house-style assumptions (stable condition values, macro expansion, recognised statement
    shapes). They are written down; the checker does not verify them.

**Cross-model review coverage.** Claude Opus 5.5 seats wrote the product rounds, and Claude Sonnet 5.5 seats wrote
ENG8P-S4, ENG8P-F1 and ENG8P-D1 (tests and docs only). Codex gpt-6.2-sol wrote ENG8-H's lint rounds F5 to F8B
(`scripts/` and `docs/` only). Every review is by another model; the counts are in `REVIEW_RECEIPT.json`.
- **ENG8-A:** REV1 (Gemini via agy) and REV2 to REV6 (Codex gpt-6.3-astra high). REV6 found no new finding and every
  earlier finding fixed (`bb7162327`).
- **ENG8-H:** REV1 to REV9 (Codex gpt-6.3-astra high). The engine findings closed by REV4/REV5, and the lint findings by
  F8B. REV9 was a closed-question confirm under the owner's cap: all REV8 cases FAIL, and the real tree is unchanged.
  Its four wording items were fixed in the contract (`29e7f2b28`).
- **NARROW:** REV1B, F1-REV2 and F2-REV3 (Codex gpt-6.3-astra high). F2-REV3 found no product defect; its model
  findings are the acknowledged limitation above.

**Gate evidence.**
- **Each lane on its own tree:**
  - ENG8-A Build J: GPU T24 (`859a408e7`), every line exit 0, suite PASS.
  - ENG8-H Build H3: GPU T26 (`e49b3f59d`), GH5 and XENT rows and the suite PASS.
  - NARROW: F2 GPU T21a (`3d5f1472e`) and F3 GPU T21b (`17c10062c`), n2 PASS and cost_ab identity PASS.
- **The merged engine (ENG8-M1):**
  - Build P (module `557187c1…`) from `b966fce66`, with H3's configuration. Its CMake settings equal the installed
    engine's build: Release, packed APA on, sm_89, nvcc 12.6.
  - GH0 on P against the eng8a plus narrowi1 tree: PASS, 201 launch statements, no diff-rule failure.
  - Round 1 (`671379b27`): every production-suite and eng8h ID equals H3. It stopped on lane test files that relied on
    lab state, which ENG8P-F1 fixed.
  - Round 2 (`9f9fef6a1`), CPU lanes 99 and empty: 7,089 IDs each, 0 unexpected against the expectation table written
    before the run. The lead re-ran the classifier on a git archive of the receipts commit and got the same verdict.
  - Round 2 GPU (lead-run, 2026-12-17 20:06 to 20:16 EST, no GRM work queued): 8 of 8 lines exit 0 on the first
    attempt.
    - GH5 PASS on 21 rows: each refuses with its registered message and makes 0 launch, configuration-push, fill,
      copy, cuBLAS or attribute calls, and every CUDA operand is unchanged.
    - XENT PASS.
    - GPU suite lane: 7,094 IDs, 0 unexpected (5,906 passed, 1,075 skipped, 113 failed). The 113 failures are the same
      IDs that fail in H3's run and in the production base run `gpu_B` (APA SP3/SP4G lab-era tests and `bp_kernel_4`),
      so the change adds none.
- **Engine identity:** ENG8P-S4, ENG8P-F1 and ENG8P-D1 change tests and docs only. `git diff --quiet b966fce66 <tip>`
  over the engine paths exits 0, so Build P is the build of the promoted engine.

**Install plan** (with the merge, one approval):
1. Merge `reclaim/eng8prom` into production main.
2. Swap production's engine module for Build P:
   `tensor_cuda/build-eng8h/P/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`, sha256 `557187c1…`.
   - Before the swap, check that the merged engine paths equal `b966fce66`'s.
   - Keep the installed `aa608eac` beside it as `.pre-<time>-aa608eac`.
3. Import checks on the installed engine: Tensor's CPU and GPU smoke, and GRM's, GRAPA's and Voice's import of
   `tensor_cuda`. Mail each lead before and after.
   - GRM: P1-D is complete; its `aa608eac` pin no longer blocks an install (GRM, 12-17 20:05).
   - GRM records the engine for P2's registration.
4. Push the merge after screening.

**Approval.** Asked 2026-12-17 20:19 EST via Ember (`20261217-201911_Project-Tensor_eng8-merge-install.md`): A = merge and install now, with the current engine kept for rollback and import checks for GRM, GRAPA and Voice; B = hold it in the fork. Recommended A. Reply 2026-12-18 04:34:34 EST (Discord 1583417180073103454, via Ember, author verified), verbatim:
"A—Merge it".
