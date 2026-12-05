# ENG6-F1 Amendment 1: the public embedding wrapper refuses bad weight metadata before it uploads a list index (ENG6R-F11) (Claude; CPU)

Amends: `orders/ENG6_F1_REVIEW_FIXES.md` (`629a31f97`). That order and the ENG6 order stand except where this
amendment replaces them. Read both first. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`, the
ENG6 order's writable set, except as A1.3 says. Edits, builds and CPU runs there are AUTHORIZED. No GPU.

## Why

ENG6-REV1 r2's finding ENG6R-F11 (MAJOR;
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev/artifacts/eng6rev/findings_r2.json`)
was not in F1's rulings. The public wrapper `embedding` (`tensor_cuda/tensor_cuda/__init__.py:1393-1396`) uploads a
non-Tensor index to CUDA before the native metadata checks run. r2's CPU probe (`probes/operand_E_r2.log`, lines 4-7):
- rank-0 weight with a Tensor index: `embedding: weight must have rank >= 1 (got a rank-0 tensor)`;
- the same with a list index: `cudaMalloc failed: no CUDA-capable device is detected`;
- zero-row weight with a Tensor index: `embedding: weight has 0 rows (V = 0), so each of idx's 1 indices is out of range`;
- the same with a list index: `cudaMalloc failed: ...`.
E1 says these refusals come before any allocation or CUDA call.

## Amendment A1

- **A1.1, the seat.** Claude Opus 5.5, high effort (Agent tool). The F1 order's machine rules hold. Ceiling: 2 hours.
- **A1.2, the fix.** For a non-Tensor index, the wrapper refuses E1's weight clauses (rank 0; V = 0 with a non-empty
  index, counted on the normalized host array) before any upload or CUDA call. It uses the native entry's exact
  messages. A Tensor index takes the native path unchanged. An accepted call's result is unchanged.
- **A1.3, a separate build.** The lead is running F1's GPU lines from `tensor_cuda/build-eng6/EF1/`. Do not modify,
  rebuild or move EF1, any other existing arm, or `GPU_LINES_F1.json`. Build the new tree as arm `EF2` with
  `scripts/eng6_build.py`. Report whether EF2's compiled module is byte-identical to EF1's. A Python-only change should
  leave it identical; if it differs, say why.
- **A1.4, gates.**
  - **G1 on EF2:** all 106 F1 rows, plus one row per F11 case (rank-0 weight with a list index; V = 0 with a non-empty
    list; V = 0 with an empty list, which returns Build B's empty result). Each refusal row makes 0 CUDA calls.
  - **Mutant `m14_wrapper_uploads_first`:** EF2 with A1.2's wrapper check removed. Register it in `MUTANTS.json` before
    it runs (append only). G1's F11 rows must kill it.
  - **Census and suite subset:** list every test in production's suite that reaches `tc.embedding` or
    `nn.Embedding` (grep, with file:line). Run those test IDs on Build B and EF2 on CPU. Outcomes must be identical, or
    each difference must be named.
- **A1.5, the report.** Your final message is the report: the diff, the module comparison, G1, m14, the suite subset,
  deviations, prior art and the CHANGELOG entry. The lead files it as `artifacts/eng6/REPORT_F1_A1.md`.
- **A1.6, unchanged:** everything else in the F1 order.

## Mechanism & scope

- **Measures:** whether the public embedding wrapper refuses E1's weight clauses before any upload or CUDA call when
  the index is not a Tensor.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev/artifacts/eng6rev/findings_r2.json`
- **Exercises:** `tensor_cuda/tensor_cuda/__init__.py`'s `embedding`, G1, m14, and the embedding test subset of
  production's suite.
- **Does not cover:** the native kernels (F1, unchanged); the device chosen for an uploaded list index (HOST-COMPUTE-HMM);
  GPU lines.
- **Required evidence:** A1.5's list, with receipts under `artifacts/eng6/` named `_F1A1`.
- **Operand census:** every caller of the wrapper `embedding` in this repo (grep), and the index types each passes.
- **Baseline isolation:** Build B is the reference for accepted results; EF1 is the reference for the module bytes.
- **Forbidden configuration:** touching EF1, its package or the F1 GPU line files; any native source change.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would move the upload into a try block and re-raise. Excluded: each refusal row makes 0
  CUDA calls, and m14 must be killed.
- **L17:** n/a (no visual or experiential output).
- **L34:** Claude seat; the cross-model review of the whole fixed tree follows.
- **L41 / L47:** m14's expected failures come from this amendment, written before it runs.
- **L56:** the repair allowance is 3.
- **L59:** the registration is this amendment's commit; the start record is the Agent dispatch time in the lead's
  ledger.
- **L74:** filter risk none (a Claude seat, off Codex).
- **L76:** the lead writes nothing in the writable set while the seat runs; the lead's GPU runner only reads EF1 and
  writes under `artifacts/eng6/gpu/`.
- **L114:** Claude seat; builds in their own `MemoryMax=12G` scope.
- **L118:** the census in A1.4 covers the wrapper's consumers.
- **L127:** Claude seat: the final message is the report; the lead files it.
- **All other lessons:** as answered in the F1 order, unchanged.

## Rules

As the F1 order. NO git writes. NO subagents. No background waits. No deletes. No GPU. RED honesty. Lean code. Prior
Art Directive.

## Done

A1.5's list, with receipts verbatim.
