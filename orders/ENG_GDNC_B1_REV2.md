# ORDER ENG-GDNC-B1-REV2: confirm review of the fixes to REV1's findings

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. A confirm review, limited to the fix round's
diff, before the owner is asked to install. The author was a Codex seat; you are the reviewer. You write no code.

## What to review

- **The diff:** `git diff 530e8b440 1b334cb15 -- tensor_cuda/src/kernels.cu tensor_cuda/src/bindings.cpp` in this
  worktree. These two files are the whole product change of the fix round.
- **The findings it must close,** from `artifacts/gdnc_b1_rev1/REVIEW.md` (read it):
  - **B1 (blocking):** every pairwise log-decay that the forward and the backward use must carry an error of a few
    fp32 ulps of that pair's own difference (plus the rounding of each token's gate), whatever the magnitude of the
    chunk's prefix. No gate may be clamped or capped.
  - **M1:** the refusal of A_neg or dt_bias requiring grad stays at the forward entry only; the backward uses the
    node's active slots as recorded at the forward, and never reads the live flags.
  - **M2:** on the success path, `gdnc::run` calls its guard's `restore()` after the last launch and before it
    returns.
  - **N1:** the sigmoid derivative without the cancellation of `1 - beta`.
- **And nothing else moves:** signature, saved set, refusals, chunk lengths, launch count and the existing ops stay as
  they were at `530e8b440`.
- **Check the new code itself,** not only that each finding is gone: indexing of D (row and column, against its
  readers), the diagonal and the strictly lower part, r and w, the partial last chunk, shared and global memory
  bounds, synchronisation, and every reader of the removed prefix vector (none may remain).
- **What you may also read:** the rest of `kernels.cu` and `bindings.cpp`, `tensor_cuda/tensor_cuda/__init__.py`, the
  design `artifacts/gdnc_d1_f1/DESIGN.md`, the reference `tensor_cuda/tests/gdnc_reference.py`, and the new test
  `tensor_cuda/tests/test_gdnc_b1f2_guard.py`.
- **Do not read** (it keeps the review blind to the author's claims): `artifacts/gdnc_b1_f2/`, `artifacts/gdnc_b1/`,
  `artifacts/gdnc_b1_f1/`, the orders of the B1 rounds, the lead ledger and `logs/`.

## What to report

For each REV1 finding: closed or not, with file:line. Then any new finding: file:line, what is wrong, a concrete input
or call sequence, and a severity:
- **blocking:** wrong results, a broken contract above, memory unsafety, a refusal that can be skipped, or a gradient
  that is wrong for some input in the op's range;
- **minor:** a real defect with no wrong result in the op's range;
- **nit:** style or clarity.

Name a producing path for every blocking finding. Report only on the fix round's diff, except where it makes an
existing line wrong.

## Mechanism & scope

- **Measures:** whether the fix round's diff closes REV1's four findings without a new defect, by reading.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** the two-file diff `530e8b440..1b334cb15`, read against REV1's findings and the design.
- **Does not cover:** running anything on the GPU; the code outside the fix round's diff; the tests' quality; GRM's
  port; promotion and install.
- **Operand census:** the two product files' diff, and every reader of what it changes.
- **Baseline isolation:** the diff is against `530e8b440`, the reviewed state of REV1.
- **Required evidence:** the final message (per-finding status, new findings with file:line, a producing path for
  each blocking one).
- **Forbidden configuration:** any write, build, GPU run or git write.

## Done when

You have read the whole diff and every reader of what it changes, and each REV1 finding has its status.

## Done

Your final message is the review: the four statuses, the new findings in the form above, then one line,
"blocking: N, minor: N, nit: N".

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
- **L127:** a Claude seat: the final message is the review; the lead files it at `artifacts/gdnc_b1_rev2/REVIEW.md`.
- **ID reuse:** `gdnc_b1_rev2` and `ENG-GDNC-B1-REV2` are new.
- **L60:** the review covers the fix round's diff and every reader of what it changes, as listed above.
- **L117:** consumer GRM (mail `20261230-022929`); trained q, k, v, a, b; frozen A_neg, dt_bias; refused at the forward
  if they require grad, per that ruling; no initial state.
- **L119:** n/a (the diff is product code, not qualification-harness code; a blocking finding names its producing
  path; the scope is the previous round's diff, as the rule's part (c) asks).
- **L64:** the "do not read" list keeps the review blind; the review runs nothing, so no gate reads any of it.
- **L01, L04, L16, L19, L25, L32, L55:** n/a (a read-only review: no instruments, rates, gates, arrays, buffers or
  identity lines are run or produced).
- **L69:** one identity gate only (none is run: "nothing else moves" is checked by reading the diff against
  `530e8b440`).
- **L82:** n/a (the seat writes nothing; the writable set is empty).
- **L90:** roles: the two product files are the reviewed diff; the test and the design are read for context only; no
  file is edited.
- **All other lessons:** n/a (a read-only review with no gates, runs or writes).
