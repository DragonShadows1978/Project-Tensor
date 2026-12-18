# ENG8-H Amendment 1: R-H6 completed from the observed run; GH6 gated in both lanes; resume after the GH6 STOP

Amends: `orders/ENG8H_HOST_OPERAND_GUARD.md` (c3b3c3741). Everything there holds except what this amendment changes.
ID reuse: none

## What happened

The seat stopped RED at GH6, after GH0 to GH4 and GH10 had passed. The empty lane (`CUDA_VISIBLE_DEVICES` empty), the
only lane where R-H6's tests run, showed 24 unexpected per-ID differences. There are two causes:
- **(a) The seat's edit.** The rebased verdict in `test_bwdf2_fixes.py` matches the primitive name exactly. Build B's
  check is a prefix match, so `test_bwdf4_hardening.py::test_cpu_g1_row[h1c-mean-rank1]` and `[h1c-mean-rank2]` fail
  on E with `reduce_lastdim: ...`.
- **(b) The lead's registration.** R-H6's list came from the survey's grep, `rg -c '\["CUDA error at'`. It missed
  `test_eng6_operand_contracts.py::test_g1_admitted_unchanged[...]`: 22 IDs comparing E with ENG6's recorded Build B
  rows, which are host launches recorded as `CUDA error at <op>: no CUDA-capable device`. That is R-H6's class. The
  base order said to re-take the list by collection, but named no lane or observed run. The lesson stands: a test list
  comes from an observed run, never a grep.

The STOP was right, and so was treating the empty lane as gated.

## Rulings (binding)

- **A1-1, GH6 lanes:** GH6 is gated in both lanes, lane 99 and the empty lane. Each lane passes only with 0
  unexpected differences against `INTENDED_CHANGES.json`.
- **A1-2, R-H6 completed:** R-H6's list is the set of test IDs that the empty-lane run of Build E (after the fix
  below) shows differing from Build B for the guard-refusal reason. That run gives the list, and nothing else does.
  - It includes `test_eng6_operand_contracts.py::test_g1_admitted_unchanged[...]` (22 IDs).
  - Rebase them to accept G's refusal at the same device step, in the same form as the other R-H6 rebases. Each one
    is registered in `INTENDED_CHANGES.json` before the next after-run.
  - `test_eng6_operand_contracts.py` joins the writable set for this purpose only.
  - A differing ID whose cause is anything other than G's refusal at the step where B made its host launch is not
    rebased. It is a FAIL.
- **A1-3, the verdict:** the rebased verdicts match the primitive by prefix, as Build B's own check does, e.g.
  `re.escape(op) + r"\w*: \S+ must be a CUDA tensor \(got host storage\)"`. This applies to every R-H6 file.
- **A1-4, interpretations accepted:**
  - Deviation 2: `mxfp4_linear_launch` takes `blocks` and `scales` so that its guard sees the tensors behind the raw
    pointers.
  - Deviation 3: `NDArray::to` guards only the device side of its host/device copy.
  - The GH1 accounting of the two static-only entries.
  - Deviation 11's two behaviour changes. They are calls that make a CUDA call on host storage, which R-H1 refuses.
  - Each goes in the CHANGELOG entry.
- **A1-5, order of work on resume:**
  1. Fix the verdict (A1-3).
  2. Run the empty-lane suite on Build E to take the R-H6 list (A1-2), then rebase and register.
  3. Re-run GH6 in both lanes. Builds B and E are unchanged, unless the fix touches product code; it should not.
  4. Then GH8 (mutants).
  5. Then stage GH5, GH7 and GH9, with dry runs, host proof and lease side, as the base order says.

  The earlier GH0 to GH4 receipts stand, because no product line changes. If one does, re-run GH0 to GH4.

## Mechanism & scope

- **Measures:** as the base order, plus whether R-H6's rebases cover exactly the IDs the guard changes.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_HOST_OPERAND_GUARD.md`
- **Exercises:** as the base order, with GH6 in both lanes.
- **Does not cover:** as the base order.
- **Required evidence:**
  - as the base order;
  - the R-H6 list as taken, with the observed run's receipt;
  - `GH6_CPU99_COMPARE.json` and `GH6_CPUEMPTY_COMPARE.json` after the fix.
- **Operand census:** as the base order. Add the test IDs of `test_eng6_operand_contracts.py` that compare against
  ENG6's recorded Build B rows.
- **Baseline isolation:** Build B (`3521b5d0…`) is the reference for GH6 in both lanes, as before.
- **Forbidden configuration:**
  - as the base order;
  - rebasing a test ID whose difference is not G's refusal at the step where B made its host launch;
  - any product change made to pass GH6.

## Registration checklist (order-lint)

- **L09:** clock files none. GH6 compares each test ID's outcome only, in both lanes, never logs or timings.
- **L12:** the R-H6 list is re-taken from the observed empty-lane run of Build E (A1-2) and registered in
  `INTENDED_CHANGES.json` before the after-run. `test_eng6_operand_contracts.py` is added.
- **L35:** as the base order. A differing ID outside G's refusal class is a FAIL, never a rebase.
- **L38:** existing tests change only as R-H6 (now completed by A1-2) allows, each listed.
- **L56:** as the base order. The STOP list is unchanged. This amendment resumes after a STOP the base order caused.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: engine operand-device checks and their tests.
- **L127:** Claude seat: the final message is the report. The lead files it at `artifacts/eng8h/REPORT.md`, after the
  first report, which is kept as `artifacts/eng8h/REPORT_r1_STOP.md`.
- **All other lessons:** as the base order's checklist.

## Done

As the base order. The report also gives the R-H6 list as taken (file, IDs and reason), and both lanes' GH6 results.
