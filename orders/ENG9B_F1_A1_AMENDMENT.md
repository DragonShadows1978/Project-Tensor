# ENG9B-F1 Amendment A1: the third int4 port, the R-B1 form, and six order fixes; resume after the R-B4 rail stop

**Amends** `orders/ENG9B_F1_REV1_FIXES.md` (`bc4f98a81`). Dispatched 2026-12-21 to the same seat, same worktree and
branch (`eng9b`). Everything in the order stands except what this amendment changes.

Follows: ENG9B_F1_REV1_FIXES.md

## Why

Round 1 stopped at R-B4's rail, as required (`artifacts/eng9b_f1/REPORT_r1_STOP.md`, `RB4_STOP.json`): the new CPU test
imports `tensor_cuda/tests/int4_cases.py`, which is absent here and present at `7a562b646`. With it added, the test passes
on CPU (`RB4_PROBE_B_plus_int4_cases.txt`: 79 passed). The seat also found six places where the order conflicts with the
tree. The lead checked them on disk: round 1's GB7 ran lane 99 only (`artifacts/eng9b/suite/cpu99_*`);
`test_fix2_findings.py:44` and `test_fix7_findings.py:51` skip at module level without a CUDA device;
`test_eng9b_verdict_import.py:10` and `:14` glob `scripts/eng9b_*.py` and exempt only `eng9b_gpu_step.py`. All are lead
order faults. This amendment fixes them.

## Changes

- **A1-1 (third port).** Add `tensor_cuda/tests/int4_cases.py` from `7a562b646`, byte for byte (sha256
  `934e01eb5fd8de8b41e472c15d3520cef570637e80a4d9d75da1449297f41be0`), to R-B4 and to the writable set. R-B4's rail now
  stops only on an import absent from this tree beyond these three files.
- **A1-2 (GBF4 scope).** GBF4's citation check covers F04's targets: every cite of `INT4_CONTRACT.md`,
  `test_int4_reference_cpu.py` and `int4_cases.py` in the int4 files resolves. Every other path the int4 files or the
  contract doc cite that does not exist here is listed in `artifacts/eng9b_f1/INT4_HISTORICAL_REFS.txt` (path, citing
  file:line, present at `7a562b646` or not), with no edit to any ported file. The new CPU test runs standalone in GBF4
  with `CUDA_VISIBLE_DEVICES=99`, because the L58 guard skips it in the suite lane; GBF6 lists it among the guard's skips.
- **A1-3 (R-B1's form, ruled).** The seat's planned form is adopted:
  - `synchronize_and_release_all()` keeps its signature;
  - a separately named native exit release carries the quiet rule, and only the exit hook calls it;
  - the hook calls it only while the module's `C.synchronize` is still tc_signal's own function, and otherwise calls the
    replacement it finds (so `test_fix7_findings.py:197-200`'s proxy keeps its meaning);
  - public `synchronize()` never takes the quiet path.
  The native trace modules that bind `&tcs::synchronize_and_release_all` (`test_fix6:309`, `test_fix7:722`,
  `test_fix8:154`) keep compiling and calling it unchanged. mBF1 now reads: "the native exit release is bypassed, and the
  quiet decision reads process-wide state that a public call can see".
- **A1-4 (GBF5 split).** On CPU, GBF5 is round 1's GB6 rows on SF. The six exit-message tests skip without a GPU, so they
  are checked in GBF8: per test ID, `tcs_F_*` against round 1's `tcs_E_*`, where all six passed on SE.
- **A1-5 (GBF6 lanes).** GBF6 runs lane 99 only, as round 1's GB7 did. Remove "and empty"; nothing goes to the lead for
  it.
- **A1-6 (import test path).** Add `tensor_cuda/tests/test_eng9b_f1_verdict_import.py` (new) to the writable set, as L191
  names it.
- **A1-7 (lease check placement).** In `scripts/eng9b_f1_gpu_step.py`, the module top level imports no engine, no CUDA
  library and nothing that touches `CUDA_VISIBLE_DEVICES`. The first statement of its `if __name__ == "__main__":` block
  runs `forge-gpu-lease-check --require-held` and refuses on a non-zero exit, before any such import. That satisfies
  L125 for the staged lines, which run it as a script, and lets round 1's import test import it. The report cites the
  file:line.
- **A1-8 (start point).** Nothing was changed in round 1; the module checks (SB, SE, engine E) stand. Start at GBF0 and
  run the order as amended.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/artifacts/eng9b_f1/REPORT_r1_STOP.md`
- **Exercises:** as the order, plus the third port and the native exit release of A1-3.
- **Does not cover:** as the order; the historical int4 references listed under A1-2 stay unedited.
- **Operand census:** as the order, plus the trace modules' direct binding of `synchronize_and_release_all` and
  `test_fix7_findings.py`'s proxy.
- **Baseline isolation:** unchanged (SB, SE and engine E reused after the sha256 checks round 1 already made; SF from a
  git archive of your tip state).
- **Required evidence:** as the order, plus `INT4_HISTORICAL_REFS.txt` and the third port's sha256.
- **Forbidden configuration:** as the order, plus any change to `synchronize_and_release_all`'s signature.

## Registration checklist (order-lint)

- **L08:** `int4_cases.py` copied byte for byte from `7a562b646` (sha256 above), like the other two ports.
- **L09:** clock files none: no file is compared whole except the three ports, compared by sha256 against their git
  objects at `7a562b646` (no clock or path field in them). line 18: "byte for byte" (that sha256 check).
- **L01:** as the order: gcc, cmake and the stand-in compiler, `--version` and a no-op each, rechecked at the restart.
- **L02:** as the order: every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L16:** the cheapest pass for A1-3 calls the native exit release unconditionally from the hook, which breaks
  `test_fix7_findings.py:303`'s proxy row on the GPU: GBF8 (per test ID against `tcs_E_*`) excludes it. The cheapest pass
  for A1-2 drops the uncited paths without listing them: `INT4_HISTORICAL_REFS.txt` is required evidence.
- **L23:** the rail now stops on an import beyond the three ports, a public signature change, an existing assertion
  change, a change to `synchronize_and_release_all`'s signature, a CPU gate FAIL, a build that fails after 3 repairs, or
  a disk floor; it covers this round only.
- **L41:** mBF1 as reworded still needs both the failure and its marker.
- **L56:** (a) slips go under Deviations: re-run and continue. (b) Each script exception is repaired at most 3 times.
- **L58:** GBF6 is lane 99 only; the new int4 CPU test is among the guard's listed skips and runs standalone in GBF4.
- **L65:** no deletes outside `/tmp` and `/mnt/ForgeRealm/tmp`.
- **L103:** as the order: each staged line refuses a module whose sha256 differs from the registered SE, SF or engine E
  module, and the report gives the sha256 map of `tc_signal/src` and the package for SF against the tip.
- **L118:** consumers of the changed exit path: round 1's GB6 rows (GBF5), the six exit-message tests and
  `test_fix7_findings.py`'s proxy (GBF8), and the three trace modules (compile and call unchanged).
- **L125:** as A1-7.
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9b_f1/REPORT.md`, with round
  1's stop report beside it.
- **All other lessons:** as answered in the order.

## Done

As the order's "## Done", plus: the native exit release (file:line) and the hook's choice between it and a replacement;
`INT4_HISTORICAL_REFS.txt`; the third port's sha256; the A1-7 lease-check file:line; every file written since round 1's
report.
