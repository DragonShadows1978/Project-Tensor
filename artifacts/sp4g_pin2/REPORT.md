<!-- SP4G-PIN2 seat report (sonnet55-high, order 7f897a0f8), filed verbatim by the lead. -->

**SP4G-PIN2 is done: all four tests moved to the lab, and G1 to G4 pass.** No git writes, no deletes, no GPU (`CUDA_VISIBLE_DEVICES` empty on every command). All work is inside `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_sp4gpin2`, plus `/tmp/sp4g_pin2_scratch/`. Branch `sp4gpin2` at `7f897a0f8` is `6010c96e` plus the order. I checked that the four production files were byte-identical to `6010c96e` before editing.

## The four moves

Each function was copied byte for byte, with the origin file's import and setup block up to and including its `APA_SP4G_Ax_MUTANT` block, under the lab header form. Every header docstring is `"""Historical pytest case from tensor_cuda/tests/test_apa_sp4g_aN.py at 6010c96e."""`, followed by the same `sys.path` line the sibling lab files use.

| Test | Production file:line at 6010c96e (now removed) | Lab file:line |
|---|---|---|
| `test_a3_registration_preservation_and_real_prefix_geometry` | `tensor_cuda/tests/test_apa_sp4g_a3.py:62-75` | `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a3.py:27` |
| `test_a4_registration_preservation_and_transitive_gate` | `tensor_cuda/tests/test_apa_sp4g_a4.py:88-103` | `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a4.py:21` |
| `test_a5_propagation_ungated_and_registration_preserved` | `tensor_cuda/tests/test_apa_sp4g_a5.py:110-124` | `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a5.py:29` |
| `test_a6_registration_preserved_and_literal_bound_failures_reported` | `tensor_cuda/tests/test_apa_sp4g_a6.py:33-50` | `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a6.py:28` |

**Whitespace.** The only non-function lines changed in each production file are the removed function's blank separator lines, so the diff is 69 deletions and nothing else.

**Unused imports kept (nothing else changed).**
- `registry` is newly unused in `test_apa_sp4g_a3.py` and `test_apa_sp4g_a4.py`. It is also the name the mutant hook may overwrite through `globals()[name]`.
- `copy` in a5, and `copy` and `nullcontext` in a6, were already unused before the move.

## Gates

All gates ran from the worktree root with `CUDA_VISIBLE_DEVICES=` and `TMPDIR=/tmp/sp4g_pin2_scratch`, under `timeout`.

**G1, AST of the lab copy equals the AST at 6010c96e: PASS (exit 0).**
- Command: `timeout 120 python /tmp/sp4g_pin2_scratch/gates.py`. It compares `ast.dump` of each function node from `git show 6010c96e:<file>` against the lab file.
- All four are equal. Receipt: `artifacts/sp4g_pin2/G1_G4_AST.json`.

**G2, collection: PASS.**
- Command: `timeout 600 python -m pytest --collect-only -q -p no:cacheprovider tensor_cuda/tests`.
- Before: 3895 tests collected, 35 errors (exit 2). After: 3891 tests collected, 35 errors (exit 2).
- The four removed IDs are the only difference (`collect_diff.txt`). `grep -c lab_test` on the after-collection gives 0.
- The 35 collection errors are identical before and after. They exist on main already; no cause was investigated.
- Collecting the four lab files by explicit path gives 4 tests collected (`lab_collect.txt`).

**G3, per-ID outcomes: PASS.**
- Command: `timeout 600 python -m pytest -q -rA -p no:cacheprovider --basetemp=<scratch> tensor_cuda/tests/test_apa_sp4g.py … _a2.py … _a7.py`.
- Before: 6 failed, 161 passed (167 IDs). After: 2 failed, 161 passed (163 IDs).
- The four gone IDs were all FAILED before. The two remaining failures are `test_compiled_d512_mqa_flag_device_scalar_guards[7-19]` and `[1-4097]`, unchanged. The other 163 IDs have identical outcomes, with zero changed outcomes and zero new IDs.
- Receipts: `suite_before.txt`, `suite_after.txt`, `G3_PER_ID.json`.

**G4, production files differ from main only by the removed function: PASS.**
- The ASTs with that function dropped from `6010c96e` equal the current ASTs for all four files, and the function is absent from each (`G1_G4_AST.json`).

**Lab files run, for information.** They fail exactly as before, `apa_sp4g_common.Red: A3/A4/A5/A6_HISTORICAL_CHANGED: tensor_cuda/tests/test_apa_sp4g.py` (`lab_run_informational.txt`). Repairing them is out of scope.

## Operand census

The grep from the order, saved in full to `artifacts/sp4g_pin2/census_order_grep.txt` (2304 lines). Its broad pattern (`registration_preserved|propagation_ungated|test_a[3-6]_registration`) also matches the sibling sp3 test names. Classified, with the four full IDs matched exactly:

- **Live code.**
  - `scripts/` has no references.
  - `tensor_cuda/` references are only the four definitions, which are now removed. `test_apa_sp3_a5.py:27` and `test_apa_sp3_a6.py:27` (`test_a5_registration_preserves_all_prior_cells_and_rails`, `test_a6_registration_old_cells_ladder_and_rails`) match only the broad pattern. They are different tests, untouched.
  - The only tooling reference is `artifacts/eng1/a1/classify_sources.py:28`, which lists the IDs as strings.
  - No other test imports the four functions. The a5 and a6 production files import only `T`, `fixture_tc`, `tensors` and `pin_records` from other test files, and those helpers stay.
- **ID-list inputs (text).**
  - `artifacts/eng1/tool/ids_regression.txt`
  - `artifacts/eng1/tool/ids_regression_candidate.txt`
  - `artifacts/eng1/tool/ids_a1_regression_candidate.txt`
  - `artifacts/apa_p1/g3_ids.tsv`
  - `artifacts/apa_p1_a1/g3_ids.tsv`
- **Historical receipts (not read by live code).** `artifacts/apa_p1*`, `apa_regt*`, `bwd*`, `eng1/eng3/eng4/eng5s/eng6/eng7*`, `ds1merge`, `tv1merge`, `tv1r2`, `p1t_*`, `apa_ds1port_impl` and similar suite and outcome JSON, XML and logs.
- **Open question for the lead.** Any later tool that reads the `ids_regression*.txt` lists or `g3_ids.tsv` as an input set will now see these four IDs missing from the default suite. I did not check whether anything still consumes those lists.

## CHANGELOG entry text

```
2026-12-07, SP4G-PIN2 (register item SP4G-HISTORICAL-PIN): moved four SP4G registration-preservation tests out of the
production suite into the lab under TV1 round 2's rule R2 and Amendment 2 rule A2.1 (rule 2: a test that reads another
project's code is retire-to-lab; these four read GraftRepository/core/*.py through preserved()/verify_sources()).
Moved, AST-identical to 6010c96e: test_a3_registration_preservation_and_real_prefix_geometry,
test_a4_registration_preservation_and_transitive_gate, test_a5_propagation_ungated_and_registration_preserved,
test_a6_registration_preserved_and_literal_bound_failures_reported, to
artifacts/apa_sp4g/lab_test_test_apa_sp4g_a{3,4,5,6}.py. The four production test files lose only those functions.
Supersedes SP4G-PIN1's route. Default collection 3895 -> 3891 (35 pre-existing collection errors unchanged);
test_apa_sp4g*.py outcomes: 167 -> 163 IDs, the 4 removed were failing, the other 163 outcomes identical (2 known
failures remain: test_compiled_d512_mqa_flag_device_scalar_guards[7-19], [1-4097]). Lab tests stay historical and fail
as before (A*_HISTORICAL_CHANGED). Commit: lead fills.
```

## Prior art

No prior art known to me. The work is a mechanical test move following TV1 round 2's rule R2. The AST-equality check uses Python's `ast.dump`.

## Files written

All under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_sp4gpin2/`.

- **Edited:**
  - `tensor_cuda/tests/test_apa_sp4g_a3.py`
  - `tensor_cuda/tests/test_apa_sp4g_a4.py`
  - `tensor_cuda/tests/test_apa_sp4g_a5.py`
  - `tensor_cuda/tests/test_apa_sp4g_a6.py`
- **New lab files:** `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a3.py`, `…_a4.py`, `…_a5.py`, `…_a6.py`.
- **Receipts in `artifacts/sp4g_pin2/`:**
  - `G1_G4_AST.json`
  - `G3_PER_ID.json`
  - `collect_before.txt`
  - `collect_after.txt`
  - `collect_diff.txt`
  - `suite_before.txt`
  - `suite_after.txt`
  - `lab_collect.txt`
  - `lab_run_informational.txt`
  - `census_order_grep.txt`
- **Scratch (under `/tmp/sp4g_pin2_scratch/`, exempt from the delete rule):** `move.py`, `gates.py`, `ids_a.txt`, `ids_b.txt`, `bt_*` basetemps, `collect_*.err`.

The read-only `git status` shows only the four modified production files, the four new lab files and `artifacts/sp4g_pin2/`.

Test run (before and after, the seven `test_apa_sp4g*.py` files):

`6 failed, 161 passed in 38.38s` before; `2 failed, 161 passed in 30.67s` after.
