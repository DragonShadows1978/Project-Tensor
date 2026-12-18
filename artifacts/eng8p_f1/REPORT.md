# ENG8P-F1 report (Claude Sonnet 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG8P_F1_CLEAN_EXPORT_TESTS.md` (`c90b40303`). The seat's check outputs are copied beside this file
from `/tmp/eng8pf1_checks/`; `edited_stand_in.py.copy` is held back (`HELD_BACK_F1.tsv`; its sha256 equals the
committed test file's). Lead verification on disk: the diff touches only the two files (+25/-3); both compile;
`F1d_compare.txt` shows 170/170 IDs equal to Build J in both lanes; the gf1 setting is limited to the `gf1_bwd_` prefix.

---

**ENG8P-F1: all five checks pass, F1a to F1e. Both files are edited; no deviations.**

R1 skips an absent arm G and the two arm-U substitution rows, and runs every other row unchanged. R2 pins the three
`gf1_bwd_*` children to `CUDA_VISIBLE_DEVICES=99`.

## F1a: diff scope
```
 tensor_cuda/tests/test_eng8a_stand_in.py   |  2 ++
 tensor_cuda/tests/test_narrow_f3_models.py | 26 +++++++++++++++++++++++---
 2 files changed, 25 insertions(+), 3 deletions(-)
```
Full diff in `F1a_diff.patch`. Load-bearing hunks: `run_row_f1` sets `env["CUDA_VISIBLE_DEVICES"] = "99"` when the row
starts with `gf1_bwd_` (tag `# ENG8P-F1`); `test_narrow_f3_models.py` adds `G_SRC` and `skip_if_arm_absent(arm)`
(skip "Build G's copied tree is absent" when arm G's copied `kernels.cu` is missing), makes the `rows` fixture a
per-arm cached getter, calls the skip in the three parametrized tests, and skips the U-arm substitution rows with
"arm U's sources are not selected (NARROWF3_PACKAGE_PARENT unset)" when the variable is unset.

AST comparison against `HEAD` (`F1a_ast.txt`):
- `test_narrow_f3_models.py`: ADDED `skip_if_arm_absent`; CHANGED `rows`, `test_a1_f2_models_site_in_range`,
  `test_a1_f2_i1_models_target_is_first_refusal`, `test_a1_rev2_substitution_fails_on_each_form`, and the top-level
  statements (the `G_SRC` assignment); unchanged 3.
- `test_eng8a_stand_in.py`: CHANGED `run_row_f1` only; unchanged 48.
- Parameter lists, test names, assertions and `record` calls: no change. The one assertion-adjacent edit is the
  failure-message expression in `test_a1_f2_models_site_in_range`, which now reads `all_rows` instead of `rows[arm]`;
  the assertion itself is unchanged.

## F1b: clean export (`/tmp/eng8pf1_clean/`)
`git archive HEAD` plus the two edited files, `NARROWF3_PACKAGE_PARENT` and `CUDA_VISIBLE_DEVICES` unset: 37 passed,
41 skipped, 0 failed, 0 errors, 78 IDs (`F1b.txt`, `F1b.xml`). 39 `-G` rows skip with R1's G reason; the two
`test_a1_rev2_substitution_fails_on_each_form[gm4_blend_lo_minus_tid-U|gm5_blend_bound_lo-U]` rows skip with R1's U
reason; all 37 other `-U` rows pass (19 site rows, 18 `i1_models` rows).

## F1c: lab layout (`/tmp/eng8pf1_lab/`)
narrowi1's `build-narrowf2/G/src_root` copied in (`diff -rq` identical) and
`NARROWF3_PACKAGE_PARENT=<narrowi1>/tensor_cuda/build-narrowf3/U/src_root/tensor_cuda`: 78 passed, 0 skipped. The ID set
equals `A1_F3_MODELS.xml`'s 78 IDs, every outcome passed, 0 differences, no other ID collected (`F1c.txt`, `F1c.xml`).

## F1d: arm P, both lanes
Module sha256 `557187c14bc2bf6d…` checked in `build-eng8h/P/pkg` and in the tree (a copy of ENG8-M1's
`/tmp/eng8m1s_tree_P` at `/tmp/eng8pf1_treeP`, with the edited file overlaid); `PYTHONPATH=<tree>/tensor_cuda`,
`--rootdir` and cwd the tree, pytest arguments and `TMPDIR` as `scripts/eng8m1_suite.py`.
- Lane 99: 166 passed, 4 skipped. Lane empty: 166 passed, 4 skipped.
- Against J (`cpu99_J`: 170 IDs for the file, 166 passed, 4 skipped): both lanes 170 IDs, 0 missing, 0 extra, 0
  outcome differences (`F1d_compare.txt`). The 4 skips are `test_gm1_hooked_toggle[A0|A1|B0|B1]`, as in J.
- The three `gf1_bwd_*` rows pass in lane empty; no other row's outcome changed in either lane.
- Baseline: `HEAD`'s file in lane empty gives 3 failed, 163 passed, 4 skipped; the 3 failures are exactly the
  `gf1_bwd_*` rows (`F1d_HEADfile_empty.txt`).
- First attempt errored (134 errors) because `--basetemp`'s parent did not exist (setup, not code); parent created and
  re-run; results above are from the re-run.

## F1e
`py_compile` exits 0 on both files (`F1e.txt`).

## Deviations
None. For R2 the fixed value is `"99"`: non-empty, and the value lane 99 already inherits, so lane-99 behaviour is
unchanged.

## Prior art
R1: no prior art known to the seat (the repo's own sibling-file skip pattern, as in `test_narrow_f3_counter.py:78`).
R2: no prior art known to the seat.

## Changelog entry
2026-12-17, ENG8P-F1 (Claude Sonnet 5.5 Agent seat). `test_narrow_f3_models.py`: rows of arm G skip when the copied G
tree is absent; the two `test_a1_rev2_substitution_fails_on_each_form[*-U]` rows skip when `NARROWF3_PACKAGE_PARENT` is
unset; the module fixture reads each arm lazily. `test_eng8a_stand_in.py`: `run_row_f1` sets
`CUDA_VISIBLE_DEVICES=99` in the child of the `gf1_bwd_*` rows only. Requirements: ENG8-M1 round 1 (RED at M4) and
rulings R1 and R2.
