# ORDER ENG-GDNC-M0-REV1: blind review of the engine's memory readout

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. A blind, cross-model review before the readout
goes into production with the chunked training op (owner's answer A, 2026-12-31). The author was a Codex seat; you are
the reviewer. You review the code against the spec; you write no code.

## What to review

- **The diff:** `git diff 9994ebc45 8a1bc85fe -- tensor_cuda/src/kernels.cu tensor_cuda/include/tc/core.h
  tensor_cuda/src/bindings.cpp tensor_cuda/tensor_cuda/__init__.py` in this worktree. These four files are the whole
  product change of the readout round.
- **The spec** it must meet, as the lead ruled it:
  - `tc.memory_stats()` returns a dict of six ints in bytes: `device_free` and `device_total` (from `cudaMemGetInfo`
    on the current device), and `pool_used_current`, `pool_used_high`, `pool_reserved_current`, `pool_reserved_high`
    (the current device's default memory pool attributes).
  - `tc.reset_memory_high()` resets the default pool's two high-water marks to the current values.
  - Both synchronize the device first, so the readings include all queued work; both raise a `RuntimeError` naming
    the function and the failing CUDA call on any CUDA error, and never return partial values.
  - Nothing else in the engine changes: no default, no allocation behaviour, no existing function's results.
- **The whole boundary:** no device or no CUDA context, a device other than 0 current, pooling on and off (the engine's
  `set_alloc_pooling`), the default pool versus any pool the engine creates itself (does the engine allocate from the
  device's default pool, so that these counters see its allocations?), integer widths and conversions into Python,
  thread safety, and what a sticky CUDA error leaves. For each, say whether the code handles it, refuses it, or returns
  a wrong value.
- **What you may also read:** the rest of the four files, `tensor_cuda/tests/test_gdnc_m0_memory_stats.py`, and the
  engine's allocator code around `init_default_pool` and `set_alloc_pooling` in `kernels.cu`.
- **Do not read** (it keeps the review blind): `artifacts/gdnc_m0/`, `orders/ENG_GDNC_M0*.md` other than this one, the
  lead ledger, and `logs/`.

## What to report

For each finding: file:line, what is wrong, a concrete input or call sequence that shows it, and a severity:
- **blocking:** a wrong reading, a broken contract above, memory unsafety, or a change to any existing result;
- **minor:** a real defect with no wrong reading in normal use;
- **nit:** style or clarity.

Name a producing path for every blocking finding. Say plainly when you find nothing in a category. Report only on the
diff, except where it makes an existing line wrong.

## Mechanism & scope

- **Measures:** whether the readout diff meets the spec above, by reading.
- **Mechanism doc:** none (a review of a 67-line diff; the spec is stated above)
- **Exercises:** the four-file diff `9994ebc45..8a1bc85fe`, read against the spec.
- **Does not cover:** running anything on the GPU; the chunked training op (reviewed in ENG-GDNC-B1-REV1 to REV3);
  promotion and install.
- **Operand census:** the four product files' diff and the readout's whole boundary, as listed above.
- **Baseline isolation:** the diff is against production main `9994ebc45`.
- **Required evidence:** the final message (findings with file:line and a producing path for each blocking one).
- **Forbidden configuration:** any write, build, GPU command or git write.

## Done when

You have read the whole diff and the readout's boundary, and each finding has its file:line and severity.

## Done

Your final message is the review: the findings in the form above, then one line, "blocking: N, minor: N, nit: N".

## Where to work

**Seat:** a Claude Opus seat. Read-only: write nothing anywhere, build nothing, run no GPU command. Read-only `git`
(`diff`, `show`, `log`) in this worktree is allowed. No subagents. Never walk `/`, `/mnt` or `/mnt/Shared`.

The worktree is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc` (branch
`gdnc-b1`).

**Rules:** write as if public (no personal names; home paths as `$HOME/…`). No deletes. Never kill a process you did
not start.

## Registration checklist (order-lint)

- **L21:** write as if public, as stated.
- **L44:** every finding names file:line in the diff.
- **L56:** the STOP list: any need to write a file or run a GPU command.
- **L127:** a Claude seat: the final message is the review; the lead files it at `artifacts/gdnc_m0_rev1/REVIEW.md`.
- **ID reuse:** `gdnc_m0_rev1` and `ENG-GDNC-M0-REV1` are new.
- **L60:** the review covers the readout's whole boundary, as listed under "What to review".
- **L64:** the "do not read" list keeps the review blind; the review runs nothing, so no gate reads any of it.
- **L69:** one identity gate only (none is run: "nothing else changes" is checked by reading the diff).
- **L82:** n/a (the seat writes nothing; the writable set is empty).
- **L90:** roles: the four product files are the reviewed diff; the test is read for context only; no file is edited.
- **L119:** n/a (the diff is product code, not qualification-harness code; a blocking finding names its producing
  path).
- **L205:** n/a (no blanket niceness rule in this order; nothing is timed).
- **L01, L04, L16, L19, L25, L32, L55:** n/a (a read-only review: no instruments, rates, gates, arrays, buffers or
  identity lines are run or produced).
- **L05, L48, L165:** n/a (a read-only review: no staged line, no dry run, no measurement or ruling on a measured
  quantity; "readings" names what the reviewed code returns).
- **All other lessons:** n/a (a read-only review with no gates, runs or writes).
