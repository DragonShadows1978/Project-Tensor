# ORDER ENG-DNPF1-REV1: blind review of the fused Gated DeltaNet prefill op and the quantile memo

Serves GRM's ranked list **line 1, "the first word"**. A blind, cross-model review before the owner is asked to
install. The author was a Codex seat; you are the reviewer. You review the code against the spec; you write no code.

## What to review

- **The diff:** `git diff bc259f73 610ef55ba -- tensor_cuda/src/kernels.cu tensor_cuda/include/tc/core.h
  tensor_cuda/src/bindings.cpp tensor_cuda/tensor_cuda/__init__.py tensor_cuda/tensor_cuda/quant.py` in this worktree.
  These five files are the whole product change.
- **The spec** it must meet, as the lead ruled it (summarised here; you need nothing else):
  - `gated_delta_prefill(q, k, v, a, b, A_neg, dt_bias, state)` returns `(out, new_state)`; q and k (B, L, Hk, Dk)
    fp32 raw heads, v (B, L, H, Dv), a and b (B, L, H), A_neg and dt_bias H elements, state (B, H, Dk, Dv); `out`
    (B, L, H, Dv), row t the readout after token t; `new_state` the state after token L-1.
  - Functional: every input, the state included, is unchanged; `out` and `new_state` are fresh buffers; inference
    only.
  - The same arithmetic as `gated_delta_step`, through one shared per-token device routine, so that one launch over L
    tokens equals L chained step calls bit for bit; each warp keeps its state column in registers; the step's grid.
  - Refusals before any launch: every refusal of `gated_delta_step`, plus L = 0, q, k, v, a, b disagreeing on B or L,
    and wrong ranks; a non-contiguous operand treated exactly as `gated_delta_step` treats it.
  - `gated_delta_step`'s results unchanged, bit for bit.
  - `_norm_ppf` in `quant.py` computes each distinct p once per process and returns the same float64 bits as before,
    with scipy and on the fallback branch; nothing else in `quant.py` changes.
- **The whole boundary of the new entry point** (the binding, the launcher and the kernel), not only the listed
  refusals: device placement and same device across operands, dtype, rank and extents of every operand (batch
  included), offsets and alignment, every integer product of element and byte counts of inputs and outputs (overflow
  or wrap), grid limits, and empty shapes (each dimension at zero, one at a time, including a zero Dk or Dv and B = 0).
  For each, say whether the code refuses it, handles it, or reaches a launch with it.
- **What you may also read:** the rest of `kernels.cu`, `core.h`, `bindings.cpp` and `quant.py` for context, and the
  new tests `tensor_cuda/tests/test_dnpf1_prefill.py` and `tensor_cuda/tests/dnpf1_reference.py`.

## What to report

For each finding: file:line, what is wrong, a concrete input or call sequence that shows it, and a severity:
- **blocking:** wrong results, a broken contract above, memory unsafety (out-of-bounds access, a race, an
  uninitialised read), a refusal that can be skipped, or a change to `gated_delta_step`'s results;
- **minor:** a real defect with no wrong result in the spec's range;
- **nit:** style or clarity.

Name a producing path for every blocking finding: the inputs and the line where the wrong value or access happens.
Say plainly when you find nothing in a category. Do not report on anything outside the five files' diff, except where
the diff makes an existing line wrong.

## Mechanism & scope

- **Measures:** whether the product diff meets the spec above, by reading.
- **Mechanism doc:** none (a review of a diff; the op is documented at kernels.cu:9625-9646)
- **Exercises:** the five-file product diff, read against the spec.
- **Does not cover:** running anything on the GPU; the tests' quality beyond what they show about the code; GRM's
  port; promotion and install.
- **Operand census:** the five product files' diff and the entry point's whole boundary, as listed above.
- **Baseline isolation:** the diff is against production main `bc259f73`; `gated_delta_step` at `bc259f73` is the
  reference for "unchanged".
- **Required evidence:** the final message (findings with file:line and a producing path for each blocking one).
- **Forbidden configuration:** any write, build, GPU run or git write.

## Done when

You have read the whole diff and the entry point's boundary, and each finding has its file:line and severity.

## Done

Your final message is the review: the findings in the form above, then one line, "blocking: N, minor: N, nit: N".

## Where to work

**Seat:** a Claude Opus seat. Read-only: write nothing anywhere, build nothing, run no GPU work. Read-only `git`
(`diff`, `show`, `log`) in this worktree is allowed. No subagents. Never walk `/`, `/mnt` or `/mnt/Shared`.

The worktree is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`.

**Rules:** write as if public (no personal names; home paths as `$HOME/…`). No deletes. Never kill a process you did
not start.

## Registration checklist (order-lint)

- **L21:** write as if public, as stated.
- **L44:** every finding names file:line in the diff.
- **L56:** the STOP list: any need to write a file or run GPU work.
- **L127:** a Claude seat: the final message is the review; the lead files it at
  `artifacts/dnpf1_rev1/REVIEW.md`.
- **ID reuse:** `dnpf1_rev1` and `ENG-DNPF1-REV1` are new.
- **L60:** the review covers the new entry point's whole boundary, as listed under "What to review".
- **L119:** n/a (the diff is product code, not qualification-harness code; the finding rule is stated under "What to
  report": a blocking finding names its producing path).
- **L01, L04, L16, L25:** n/a (a read-only review: no instruments, no rates, no gates, no identity lines are run).
- **All other lessons:** n/a (a read-only review with no gates, runs or writes).
