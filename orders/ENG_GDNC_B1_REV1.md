# ORDER ENG-GDNC-B1-REV1: blind review of the chunked Gated DeltaNet training op

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. A blind, cross-model review before the owner is
asked to install. The author was a Codex seat; you are the reviewer. You review the code against the spec; you write
no code.

## What to review

- **The diff:** `git diff 8a1bc85fe 530e8b440 -- tensor_cuda/src/kernels.cu tensor_cuda/include/tc/core.h
  tensor_cuda/src/bindings.cpp tensor_cuda/tensor_cuda/__init__.py` in this worktree. These four files are the whole
  product change.
- **The spec** it must meet, as the lead ruled it:
  - `gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias)` returns `out`. Operands fp32: q and k (B, L, Hk, Dk); v
    (B, L, H, Dv); a and b (B, L, H); A_neg and dt_bias, H elements each. No state operand: every row starts from a
    zero state. `out` is (B, L, H, Dv), and row t is the readout after token t, with the same per-token arithmetic as
    `gated_delta_prefill` from a zero state (up to fp32 rounding, not bitwise).
  - **Forward:** the chunked gated WY form with a unit lower triangular solve, chunk length C = 128 at compile time
    (C = 64 with `-DGDNC_CHUNK=64`). All accumulation fp32, no reduced-mantissa matrix modes.
  - **Under grad** (any of q, k, v, a, b requires grad): one node through `tc.attach_vjp`. It saves references to the
    seven raw operands plus the entry bank of ceil(L / C) states (B, H, Dk, Dv) written by the forward, and nothing
    else. The backward replays each chunk from its stored entry in reverse chunk order, carries the state adjoint
    through every chunk boundary, discards the first entry's adjoint, and returns gradients for q, k, v, a and b.
  - **Frozen operands:** A_neg and dt_bias get no gradient; if either requires grad, the op raises.
  - **Without grad:** the forward runs and no bank is kept past the call.
  - **Refusals,** each a `RuntimeError` naming the op, before any launch: a dtype other than fp32; a host operand;
    operands on different CUDA devices; wrong ranks; extents that disagree; L = 0; H not a multiple of Hk; Dk or Dv
    above 256; B or H above 65,535.
  - `gated_delta_step` and `gated_delta_prefill` unchanged, bit for bit.
- **The math:** the design the op implements is `artifacts/gdnc_d1_f1/DESIGN.md` (sections "Chunked forward",
  "Analytic chunked backward", "The kernels"), and its float64 rule is `tensor_cuda/tests/gdnc_reference.py`. Check the
  kernels against them: index mapping of key heads to value heads, the strictly lower triangular masks, the gate
  products and their cumulative sums inside a chunk, the solve and its transpose in the backward, the boundary
  adjoint, the partial last chunk, and the derivatives through the sigmoid and the softplus-style gate.
- **The whole boundary of the new entry point** (binding, launcher, kernels), not only the listed refusals: device
  placement and same device across all seven operands, dtype, rank and extents of every operand (batch included),
  non-contiguous operands, offsets and alignment, aliasing between operands, every integer product of element and byte
  counts of inputs, outputs, the bank and the workspace (overflow or wrap), grid limits, empty shapes (each dimension
  at zero, one at a time, including Dk = 0, Dv = 0, B = 0), and an allocation failure part-way through the forward or
  the backward. For each, say whether the code refuses it, handles it, or reaches a launch with it.
- **Known and out of scope, report only if this diff makes it worse:** the engine has no version check on saved
  inputs, so an in-place write to a saved operand between forward and backward is read by the backward (engine-wide
  item ENG-SAVED-VERSION).
- **What you may also read:** the rest of `kernels.cu`, `core.h`, `bindings.cpp` and `__init__.py` for context, the
  engine's autograd sources, the design and the reference named above, and the new test
  `tensor_cuda/tests/test_gdnc_b1_refusals.py`.
- **Do not read** (it keeps the review blind): `artifacts/gdnc_b1/`, `artifacts/gdnc_b1_f1/`, the orders
  `orders/ENG_GDNC_B1.md` and `orders/ENG_GDNC_B1_F1.md`, the lead ledger, and `logs/`.

## What to report

For each finding: file:line, what is wrong, a concrete input or call sequence that shows it, and a severity:
- **blocking:** wrong results, a broken contract above, memory unsafety (out-of-bounds access, a race, an
  uninitialised read), a refusal that can be skipped, a gradient that is wrong for some input in the spec's range, or a
  change to `gated_delta_step`'s or `gated_delta_prefill`'s results;
- **minor:** a real defect with no wrong result in the spec's range;
- **nit:** style or clarity.

Name a producing path for every blocking finding: the inputs and the line where the wrong value or access happens.
Say plainly when you find nothing in a category. Do not report on anything outside the four files' diff, except where
the diff makes an existing line wrong.

## Mechanism & scope

- **Measures:** whether the product diff meets the spec above, by reading.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** the four-file product diff, read against the spec, the design and the float64 reference.
- **Does not cover:** running anything on the GPU; the tests' quality beyond what they show about the code; GRM's
  port; promotion and install.
- **Operand census:** the four product files' diff and the entry point's whole boundary, as listed above.
- **Baseline isolation:** the diff is against `8a1bc85fe` (production main plus the memory readout);
  `gated_delta_step` and `gated_delta_prefill` at `8a1bc85fe` are the reference for "unchanged".
- **Required evidence:** the final message (findings with file:line and a producing path for each blocking one).
- **Forbidden configuration:** any write, build, GPU run or git write.

## Done when

You have read the whole diff and the entry point's boundary, checked the kernels against the design, and each
finding has its file:line and severity.

## Done

Your final message is the review: the findings in the form above, then one line, "blocking: N, minor: N, nit: N".

## Where to work

**Seat:** a Claude Opus seat. Read-only: write nothing anywhere, build nothing, run no GPU work. Read-only `git`
(`diff`, `show`, `log`) in this worktree is allowed. No subagents. Never walk `/`, `/mnt` or `/mnt/Shared`.

The worktree is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc` (branch
`gdnc-b1`).

**Rules:** write as if public (no personal names; home paths as `$HOME/…`). No deletes. Never kill a process you did
not start.

## Registration checklist (order-lint)

- **L21:** write as if public, as stated.
- **L44:** every finding names file:line in the diff.
- **L56:** the STOP list: any need to write a file or run GPU work.
- **L127:** a Claude seat: the final message is the review; the lead files it at `artifacts/gdnc_b1_rev1/REVIEW.md`.
- **ID reuse:** `gdnc_b1_rev1` and `ENG-GDNC-B1-REV1` are new.
- **L60:** the review covers the new entry point's whole boundary, as listed under "What to review".
- **L119:** n/a (the diff is product code, not qualification-harness code; the finding rule is stated under "What to
  report": a blocking finding names its producing path).
- **L01, L04, L16, L25:** n/a (a read-only review: no instruments, no rates, no gates, no identity lines are run).
- **L117:** consumer GRM (mail `20261230-022929`, its LoRA tuning of the 0.8B); trained q, k, v, a, b; frozen A_neg,
  dt_bias; refused if they require grad, per that ruling; no initial state.
- **L64:** the "do not read" list keeps the review blind; the review runs nothing, so no gate reads any of it.
- **L19, L32, L55:** n/a (no comparison arrays, buffers, sizing figures or bitwise gates are produced by a read-only
  review; "bitwise" and "overflow" name properties the reviewer checks by reading).
- **All other lessons:** n/a (a read-only review with no gates, runs or writes).
