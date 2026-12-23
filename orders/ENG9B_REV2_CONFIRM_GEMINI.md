# ENG9B-REV2: narrow confirm review of the ENG9B-F1 fix diff (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-21** from branch `eng9b` at `d95500a93`. You confirm one fix round. A Claude seat wrote ENG9B-F1 to
fix the five findings of ENG9B-REV1 (a Gemini review of ENG9-B). This is a narrow confirm: the fix diff only, each
finding against its ruling, and new defects in the fix diff. Do not re-review ENG9-B as a whole.

YOUR WRITABLE TARGET is `artifacts/eng9b_rev2/` in this worktree, plus the scratch directory `/tmp/eng9brev2_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng9brev2_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b`.

**The fix diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b diff afc32d6ab d95500a93 -- tc_signal tensor_cuda/tests artifacts/tx3_f1
```

It changes `tc_signal/src/bindings.cpp`, `dlpack_operand.cpp`, `dlpack_operand.h`, `lstm_bindings.cpp`,
`tc_signal/tc_signal/__init__.py` and `_conv_backward.py`; it adds `tc_signal/tests/test_eng9b_f1_exit.py`,
`tensor_cuda/tests/test_eng9b_f1_verdict_import.py`, and three files ported from `7a562b646`
(`artifacts/tx3_f1/INT4_CONTRACT.md`, `tensor_cuda/tests/test_int4_reference_cpu.py`, `tensor_cuda/tests/int4_cases.py`).

**Read these:**
- The findings: `artifacts/eng9b_rev1/findings.json` (F01 to F05) and REV1's probes in `artifacts/eng9b_rev1/probes/`.
- The rulings: `orders/ENG9B_F1_REV1_FIXES.md` (R-B1 to R-B5) and its amendment `orders/ENG9B_F1_A1_AMENDMENT.md`
  (A1-1 to A1-8; A1-3 rules the form of the R-B1 fix).
- The receipts you may use as evidence: `artifacts/eng9b_f1/GBF0.json` to `GBF9.json`, `MUTANTS.json`,
  `DEVICE_ROUTES.json`, `TRACE_MODULES.json`.

**Do not read** (the author's reasoning): `artifacts/eng9b_f1/REPORT.md`, `REPORT_r1_STOP.md`, any `LEDGER*` file, any
`CHANGELOG.md` entry, and `logs/`.

## Questions (each with file:line and evidence)

1. **F01 under R-B1 and A1-3:** can any public `tc_signal.synchronize()` call, on any thread, from any callback, inside or
   outside the exit window, take the quiet path with no device? Is the quiet decision made only on the exit runner's own
   release (the native exit entry), and does the hook's choice between `_C._exit_synchronize` and a replaced
   `C.synchronize` keep `test_fix7_findings.py:197-200`'s proxy meaning? Re-run REV1's `p2a_daemon` and `p2b_reentrant`
   on Build SF (`tc_signal/build-eng9b-f1/SF/pkg/`, sha256
   `b8f395878d7474ddeedc5bf79a64f7450ec31b4e5d0a55096453bd788fe14c09`) and report the results.
2. **F02 under R-B2:** with a pre-existing non-NoDevice error in the slot, does the release still see and report it?
   With a clean slot, is the absent-device probe's own error consumed on every return path of `absent_device_code()`?
   Re-run REV1's `slot_clobber_witness` and `p3b_slot_dirty` on SF.
3. **F03 under R-B3:** is every tc_signal route that makes a CUDA runtime, driver or cuBLAS call marked before its first
   such call? Check `DEVICE_ROUTES.json` against the source: a route it misses, or a route it judges not device work that
   does make such a call, is a finding. Is leaving `_exit_hook_runner` and `_exit_synchronize` unmarked correct under
   R-B1?
4. **F04 and F05:** are the three ports byte-identical to `7a562b646`, and does every cite of them in the int4 files
   resolve? Are the code-site Prior Art citations present at both exit-rule functions, with no other comment added?
5. **New defects in the fix diff:** a false refusal or a missed refusal, a race on the new state, an exit that is now
   loud where R-S1 (a) keeps it quiet (no device ever requested, nothing pending), or changed behaviour with a device
   present.

## Severity

- **BLOCKING:** a missed or false refusal on a path a caller can reach, an abort, a race or a use after free. Name the
  producing path.
- **MAJOR:** a ruling not implemented as ruled.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question. A case shown only by editing an input no code of
ours writes is hardening, not blocking. Each REV1 finding gets a status: FIXED, PARTLY FIXED or NOT FIXED.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`) against tc_signal Builds SB
  (`tc_signal/build-eng9b/SB/pkg/`), SE (`tc_signal/build-eng9b/SE/pkg/`) and SF, with engine E
  (`tensor_cuda/build-eng9b/E/pkg/`), loaded by path from copies under your scratch directory. REV1's probes may be
  copied there and run; the runtime stand-in `tensor_cuda/tests/support/eng8_fakert.c` may be compiled there.
- You may run single tests by node ID. Do not run whole files or the suite.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether F01 to F05 are fixed as ruled, and whether the fix diff adds a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/orders/ENG9B_F1_REV1_FIXES.md`
- **Exercises:** the fix diff; REV1's producing paths re-run on Builds SE and SF on the CPU under the stand-in.
- **Does not cover:** ENG9-B outside the fix diff (REV1 reviewed it); the staged GPU lines (GBF8, lead-run later); ENG9-A
  and ENG9-C; promotion.
- **Operand census:** the callers of `synchronize_and_release_all` and the native exit entry; every tc_signal binding
  and Python function that reaches a CUDA call (the routes of R-B3).
- **Baseline isolation:** the prior state is `afc32d6ab` (ENG9-B, REV1's receipts, the F1 order, its amendment and round
  1's stop receipts; tc_signal as at `c89d32bf4`); the fix is `d95500a93`.
- **Required evidence:** `artifacts/eng9b_rev2/REPORT.md` and `artifacts/eng9b_rev2/findings.json` (a list of
  `{id, severity, file, line, summary, producing_path, evidence}`, plus one `{id, status}` entry per REV1 finding).
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests tc_signal` before the first probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree only. Single-test runs and probes read the packages, Builds SB, SE and SF, engine E
  and the stand-in built in the scratch directory.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high). The probes use an LD_PRELOAD CUDA-runtime stand-in and an
  injected error slot.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes and single tests only).
- **L119:** blocking = named producing path through tc_signal's exit hook or a public entry, shown by a probe or a
  single test; hardening = edited-input only, one fix, lead-verified; scope = `afc32d6ab..d95500a93 -- tc_signal
  tensor_cuda/tests artifacts/tx3_f1` and REV1's findings.
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng9b_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L197:** n/a (ports no file and rules no function: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng9b_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each REV1 finding's status with evidence;
- any new finding by severity, with file:line;
- an answer to each of questions 1 to 5;
- the probe commands with exit codes.
