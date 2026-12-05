# TV1 round 2 Amendment 3: tests that read the engine's own build products stay in the suite; the 45 tc_signal native-diagnostic rows return; the 12 LSTM rows are settled (Codex; CPU; GPU lines staged)

Amends: `orders/TV1_R2_REWRITE_AND_RETIRE.md` (`74cfec200`), Amendment 1 (`2f5362987`) and Amendment 2 (`6cd758551`).
All stand except where this amendment replaces them. Read them in full first. This file is registered before r4 starts
and is immutable.

**Why.** r3 (run `20261130T162538Z-1103965`, `SHIM-DONE exit=0`, 6,487 s; receipts `2087d657c`) completed the CPU part:
- 26 rewrites, each killed by a named mutation;
- 6,103 unaffected IDs unchanged;
- 95 IDs moved to the lab with identical ASTs;
- 71 GPU lines staged.

But A2's rule 2 ("another project's code") swept in 45 rows that should stay in the suite. These are tc_signal's FIX-round native diagnostics:
- `test_fix2_findings.py` (2 rows);
- `test_fix3_findings.py` (2);
- `test_fix6_findings.py` (4);
- `test_fix7_findings.py` (22);
- `test_fix8_findings.py` (15).

They compile against pybind11 headers in `tensor_cuda/build/_deps/pybind11-src/include`. That directory is this
repository's own CMake build product (FetchContent puts it there during `build.sh`), not another project's code. Moving
these tests would remove engine status and lifecycle coverage from the default suite. The lead's wording in A1.1/A2 did
not separate build products from another project's code.

r3 also left 12 LSTM numeric IDs `unresolved`. When Project-Voice's fixture manifest is absent, their parametrization
is empty, and pytest skips them as an empty parameter set. The manifest's sha256 pin is checked by a separate test
with a named skip.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the
writable set as amended, with this addition: the `artifacts/p1t_fix*/lab_test_*.py` files r3 created may be emptied
back by moving their functions home. The file itself stays.

## Amendment A3

- **A3.1, a build product is not another project's code.** A test that reads a file this repository's own build creates
  (for example the CMake `_deps` sources or the built module) is classed as follows:
  - `already-ok (build product)` if it skips with a named reason when that build output is absent;
  - otherwise `rewrite`: add only that named skip, and change nothing else.
  Rule 2 keeps covering another ForgeRealm project's code (GraftRepository and the like).
- **A3.2, the 45 rows come home.** Move each of the 45 tc_signal functions back into its original file, byte for byte.
  Its AST must equal its AST at `7a21f68e`, plus the A3.1 skip if one is needed. Record each in `INTENDED_CHANGES.json`
  (corrected) and in `TRIAGE_R2.csv` under the new class.
- **A3.3, the 12 LSTM rows** are `already-ok (external pinned fixture)`. The pin sits in `test_lstm_fixture_manifest`,
  and the absent case is pytest's empty-parameter skip. No change.
- **A3.4, re-run what changed.** Re-run G3's CPU comparison and G4's AST and collection checks over the corrected
  move set. Re-stage only the GPU lines whose shards contain changed files, and dry-run them (exit 78). Every other
  receipt of r3 stands.
- **A3.5, resume.** Write r4's ledger and report as `LEDGER_R4.md` and `REPORT_R4.md`. The 8-hour ceiling is fresh,
  and the repair allowance restarts at 3.
- **A3.6, unchanged:** everything else in the order and its amendments.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1/artifacts/TV1_LEAD_RULING_R1.md`,
  with r3's `artifacts/tv1r2/REPORT_R3.md` here.
- **Exercises:** the 45 tc_signal rows, their files, and the re-run gates.
- **Does not cover:** as the order.
- **Required evidence:** as the order, with r4's ledger and report per A3.5, the corrected `INTENDED_CHANGES.json`,
  `TRIAGE_R2.csv` and G4 checks, and the re-staged lines' dry runs.
- **Operand census:** the 45 rows plus everything r3 changed.
- **Baseline isolation:** `7a21f68e` is the AST reference for the returned functions.
- **Forbidden configuration:** as the order and its amendments.

## Registration checklist (order-lint)

- **L09:** clock files: none compared (as the order).
- **L16:** the cheapest pass would leave the 45 rows in the lab and relabel them. Excluded by A3.2's AST check against
  `7a21f68e` and the default collection, which must list all 45 IDs again.
- **L17:** n/a (no visual or experiential output).
- **L35:** if a returned function cannot be made AST-identical (plus the skip), stop and report it.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit with `74cfec200`, `2f5362987` and `6cd758551`; the start record
  is the `SHIM-RUN` line of `logs/tv1r2_r4.log`.
- **L114:** big jobs rlimit 8,000,000,000 bytes each (as the order); none needs systemd in the seat.
- **All other lessons:** as answered in the order and its amendments, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes. RED honesty. Lean code, with the
CHANGELOG entry in your final message.

## Done

As the order's Done list, plus the 45 returned IDs with their classes and the re-staged lines.
