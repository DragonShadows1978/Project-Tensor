# ENG8H-REV5: diff-only confirm review of the ENG8H-F4 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `7e04bb67e`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H. It adds a check to TensorCUDA, the project's own CUDA engine, that refuses a non-empty tensor not on a CUDA
device before a CUDA call receives its storage. Four review and fix cycles have run so far. The fourth confirm review
(ENG8H-REV4) found no BLOCKING item, three MAJOR items and one MINOR item:
- `cross_entropy`'s A1-2 mechanism: a one-element host surrogate (R4-01) and a validation probe whose exception was
  swallowed (R4-02);
- the census missed some sequences (R4-03);
- a form feed could hide a line from the lint's diff parser (R4-04).

The fourth fix round (ENG8H-F4, also Claude) changed the code. Your job: confirm whether REV4's items are fixed, and
whether the F4 diff adds a defect. Review the F4 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev5/` in this worktree, plus the scratch directory `/tmp/eng8hrev5_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F4 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 9761507c5 7e04bb67e -- tensor_cuda/src tensor_cuda/include scripts/eng8h_gh0_lint.py
```

It covers:
- product: `ops.cpp` (`cross_entropy`), and `include/tc/core.h` with `kernels.cu` (the deferred storage check gains
  `include_empty`);
- the GH0 lint (the diff parser and the allowlist).

**Read these:**
- REV4's items: `artifacts/eng8h_rev4/findings.json` (R4-01 to R4-04), and its table (R3-05 and R3-06 were PARTLY
  FIXED).
- The fix order with the lead's rulings: `orders/ENG8H_F4_REV4_FIXES.md` (R-HI1 to R-HI5).
- **The lead's rulings after the round:**
  - R-HI1's class is "CUDA logits and a host onehot of any extents". It includes two groups the order's
    message-change bullet did not list: an empty host onehot whose broadcast or dtype error Build H2 raised after
    launches, and zero-prefix logits (for example [0,3]) with a non-empty host onehot. Both now get the class
    message. Accepted; do not report the message change for those groups.
  - Four existing rows, `test_f3_cross_entropy_empty_host_onehot_*`, assert A1-2's outcomes and now fail by ruling,
    as registered in `INTENDED_CHANGES.json`. They are registered for retirement (ENG8H-STALE4); do not report them.
  - Op closures that accumulate into an operand frozen when the op ran (ENG-FROZEN-ACCUM), saved inputs with no
    version check (ENG-SAVED-VERSION) and the global grad mode (ENG-GRADMODE-GLOBAL) are separate registered items; do
    not report them.
- The round's receipts, Build H3:
  - `artifacts/eng8h_f4/MULTI_CALL_CENSUS.json`;
  - `artifacts/eng8h_f4/GHI1_EXPECTED.json`, `GHI1_ROWS.json` and `ROWS_H3.json`;
  - `artifacts/eng8h_f4/GH0_LINT_H3.json`, `LINT_ROWS_H3.json` and `lint_change.diff`;
  - `artifacts/eng8h_f4/INTENDED_CHANGES.json` and `GHI3_*_COMPARE.json`;
  - `artifacts/eng8h_f4/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8h_f4/GPU_LINES.json`. The lead runs these lines; results may appear under `artifacts/eng8h_f4/gpu/`
    and `artifacts/eng8h_f4/suite/gpu_H3/` while you review.

**Do not read** (the author's reasoning): every `artifacts/eng8h*/REPORT*.md` except the review reports, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py`, `scripts/eng8hf2_*.py`, `scripts/eng8hf3_*.py` and `scripts/eng8hf4_*.py`, and
  `scripts/eng8h_probe.py`, `scripts/eng8h_special.py` and `scripts/eng6_probe.py`;
- `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`,
  `artifacts/eng8h_f4/census/`, `artifacts/eng8h_f4/mutants/` and `artifacts/eng8h_f4/copied/`;
- `artifacts/eng8h_f3/repro/`, `artifacts/eng8h_f3/census/`, `artifacts/eng8h_f3/mutants/`,
  `artifacts/eng8h_f3/mutants_H2/` and `artifacts/eng8h_f3/ghh2/`.

What those rows check is in `GHI1_ROWS.json`, `ROWS_H3.json` and the census.

## Questions (each with file:line and evidence)

1. **R4-01 and R4-02 (R-HI1):**
   - Are A1-2's probe, its swallowed exception and its one-element surrogate fully removed?
   - Does every input with CUDA logits and a host onehot (empty, non-empty, a view with a zero extent and a huge
     other extent, zero-prefix logits, FP32 and FP16) refuse with "ew_binary: a must be a CUDA tensor (got host
     storage)", with no CUDA work call before it?
   - Does every validation Build B makes before its first CUDA call still come first?
   - Can the armed check fire anywhere other than `cross_entropy`'s first guarded call, or stay armed after
     `cross_entropy` returns or throws (the thread-local chain, nesting, re-entry)?
   - Does `include_empty` change any other user of `DeferredStorageCheck`, or the direct check's empty exemption
     (R-H2)?
2. **R4-03 and R3-05 (R-HI2):** is the census complete in call order for the F4 diff's paths, with REV4's named
   sequences and every distinct `cross_entropy` broadcast sequence?
3. **R4-04 and R3-06 (R-HI3, R-HI4):**
   - Does the parser split only on `\n`, and keep hunk counts across every other line-break character?
   - Can any line-break character in a source file shift the lint's line-to-function map so that a changed line is
     attributed to an allowlisted function?
   - Is the allowlist exactly R-HI1's lines added and A1-2's lines removed?
4. **Regressions:** does the F4 diff change any result or message on an input Build H2 handled, other than R-HI1's
   class?
5. **New defects in the F4 diff:** a wrong result, an abort, an out-of-range index, a check after device work, or a
   state leak.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a finding not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F4 diff is in scope only
if the F4 diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: reading refusal messages by importing Build H3 with the GPU hidden
  (`CUDA_VISIBLE_DEVICES=99`). Build H3's package is `tensor_cuda/build-eng8h/H3/pkg/` (module sha256
  `01b4f8cd6c89ac640b2292e0ae4cb85711bc8f4293afd7ebdfd81c2700d65f2a`). Build H2's is `tensor_cuda/build-eng8h/H2/pkg/`
  (`cbcc2b7f6364f86a96f412273ce41eb7779a683d388dfc6af182523829f5f42c`). If a build does not import cleanly, review by
  reading and say so. Probes use small host tensors only. You may run `scripts/eng8h_gh0_lint.py`'s parser on small
  diff texts you write in your scratch directory.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F4 fixes ENG8H-REV4's items as R-HI1 to R-HI5 rule, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F4_REV4_FIXES.md`
- **Exercises:**
  - the F4 diff;
  - the census and the CPU-row receipts;
  - optional CPU probes against Builds H2 and H3.
- **Does not cover:**
  - the GPU lines (lead-run);
  - code outside the F4 diff, except where the diff makes it reachable;
  - the ruled items above;
  - ENG8-A's fixes and the narrowing fixes;
  - speed;
  - promotion.
- **Operand census:** the callers of `cross_entropy` and every constructor call of `DeferredStorageCheck`, in the
  package (grep `tensor_cuda/tensor_cuda` and `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `9761507c5` (Build H2's sources); the fix is `7e04bb67e`.
- **Required evidence:** `artifacts/eng8h_rev5/REPORT.md` and `artifacts/eng8h_rev5/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of R4-01 to R4-04, R3-05 and R3-06, FIXED, NOT FIXED or PARTLY FIXED with evidence.
    Then the new findings by severity, the probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` in this worktree before the first
    probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree. No test is run, so no suite read audit is needed.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_*.py`, `scripts/eng8hf2_*.py`, `scripts/eng8hf3_*.py`, `scripts/eng8hf4_*.py`,
  `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`, `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`,
  `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`,
  `artifacts/eng8h_f4/mutants/`, `artifacts/eng8h_f4/copied/`, `artifacts/eng8h_f3/repro/`,
  `artifacts/eng8h_f3/census/`, `artifacts/eng8h_f3/mutants/`, `artifacts/eng8h_f3/mutants_H2/`,
  `artifacts/eng8h_f3/ghh2/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F4 diff's changed lines.
  - It does hit the receipts the reviewer reads, which list runtime call names in sequences. ENG8H-REV2 to REV4 read
    the same kinds of receipts on Codex with no stop.
  - The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev5/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev5/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R4-01 to R4-04, R3-05 and R3-06, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 5;
- the probe commands with exit codes;
- the files you read.
