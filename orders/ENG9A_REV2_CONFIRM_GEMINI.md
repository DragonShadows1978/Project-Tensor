# ENG9A-REV2: narrow confirm review of the ENG9A-F1 fix diff (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-21** from branch `eng9a` at `8186d6293`. You confirm one fix round. A Claude seat wrote ENG9A-F1 to
fix the three findings of ENG9A-REV1 (a Gemini review of ENG9-A). This is a narrow confirm: the fix diff only, each
finding against its ruling, and new defects in the fix diff. Do not re-review ENG9-A as a whole.

YOUR WRITABLE TARGET is `artifacts/eng9a_rev2/` in this worktree, plus the scratch directory `/tmp/eng9arev2_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng9arev2_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`.

**The fix diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y diff ad0920d45 06bb2a16f -- tensor_cuda
```

It changes `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`, two lines of `tensor_cuda/src/bindings.cpp`
(`checkpoint_py`), `tensor_cuda/tests/test_eng9a_autograd_state.py`, and adds `test_eng9a_f1_snapshot.py` and
`test_eng9a_f1_verdict_import.py`.

**Read these:**
- The findings: `artifacts/eng9a_rev1/findings.json` (F01, F02, F03).
- The rulings: `orders/ENG9A_F1_REV1_FIXES.md` (R-F5 to R-F8) and its amendment
  `orders/ENG9A_F1_A1_CHECKPOINT_SNAPSHOT.md` (checkpoint's two sites).

**Do not read** (the author's reasoning): `artifacts/eng9a_f1/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md` entry,
and `logs/`.

## Questions (each with file:line and evidence)

1. **F01 under R-F5:** does every route that adds a gradient (`accumulate_grad` and checkpoint's two sites) now use the
   set of operands fixed at the start of the running backward call, with nested backward calls (checkpoint replay, a
   backward started inside a VJP callback) each using their own set and restoring the outer one on every exit path?
   Re-run REV1-F01's two producing paths on Build F (`tensor_cuda/build-eng9a-f1/F/module/`, sha256
   `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`, CPU with `CUDA_VISIBLE_DEVICES=99`) and report
   the results.
2. **Lifetime:** the thread-local points at a set owned by a running `backward_impl` call. Can it ever be read after
   that call returns or throws (a callback, a destructor, a later backward on the same thread)?
3. **F02 under R-F6:** does the mirror row `checkpoint_input_frozen_then_unfrozen` test what R-F6 says (frozen at
   forward, unfrozen before backward: no `.grad`), and does it fail on Build B (`tensor_cuda/build-eng9a/B/module/`)?
4. **F03 under R-F7:** are the removed lines comments only, with the Prior Art citations and order tags kept?
5. **New defects in the fix diff:** a wrong or missing gradient, a race, a use after free, or changed behaviour outside
   R-F5 to R-F8.

## Severity

- **BLOCKING:** a wrong or missing gradient, an abort, a race or a use after free on a path a caller can reach. Name the
  producing path.
- **MAJOR:** a ruling not implemented as ruled.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question. Each REV1 finding gets a status: FIXED, PARTLY
FIXED or NOT FIXED.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`) against Builds B, E (`tensor_cuda/build-eng9a/E/module/`)
  and F, loaded by path from copies under your scratch directory.
- You may run single tests by node ID. Do not run whole files or the suite.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether F01, F02 and F03 are fixed as ruled, and whether the fix diff adds a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/orders/ENG9A_F1_REV1_FIXES.md`
- **Exercises:** the fix diff; REV1's producing paths re-run on Builds B, E and F on the CPU.
- **Does not cover:** ENG9-A outside the fix diff (REV1 reviewed it); the GPU lines (lead-run in T29, PASS); ENG9-B;
  promotion.
- **Operand census:** the routes that add a gradient (`accumulate_grad`'s callers and checkpoint's two sites) and the
  callers of `backward_impl`.
- **Baseline isolation:** the prior state is `ad0920d45` (ENG9-A plus REV1's receipts); the fix is `06bb2a16f`.
- **Required evidence:** `artifacts/eng9a_rev2/REPORT.md` and `artifacts/eng9a_rev2/findings.json` (a list of
  `{id, severity, file, line, summary, producing_path, evidence}`, plus one `{id, status}` entry per REV1 finding).
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` before the first probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree only. Single-test runs read the package and Builds B, E and F.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high). The tests use an LD_PRELOAD CUDA-runtime stand-in.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng9a_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng9a_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each REV1 finding's status with evidence;
- any new finding by severity, with file:line;
- an answer to each of questions 1 to 5;
- the probe commands with exit codes.
