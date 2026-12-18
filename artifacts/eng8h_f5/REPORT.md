# ENG8H-F5 report

R-HJ1 and R-HJ2 satisfied. The GH0 lint now preserves source line endings at
both reads that feed line numbers. The local diff-only check passed. The lead
owns independent confirm review.

| Gate | Verdict | Evidence |
|---|---|---|
| GHJ0 | PASS | The committed lint assigned both additions to `axpy_`. The line 5 conditional used `allowed_ENG8H-F1_R-HF2_hoist_condition`. Zero FAIL rows. [GHJ0_REPRO.json](GHJ0_REPRO.json) |
| GHJ1 | PASS | CPU fixture rows, CRLF pairs and statement line-number controls. [GHJ1_ROWS.json](GHJ1_ROWS.json) |
| GHJ2 | PASS | H3 whole-tree lint, replay of 21 F4 cases and the statement-guard pytest node in both CPU lanes. [GHJ2_TREE.json](GHJ2_TREE.json) |
| GHJ3 | PASS | mHJ1 killed by the bare-CR row. [MUTANTS.json](MUTANTS.json), [MUTANT_RESULTS.json](MUTANT_RESULTS.json) |
| GHJ4 | PASS | The only tracked working-tree edit is the lint. `git diff 7e04bb67e -- tensor_cuda` is empty. CPU-only runs, zero git writes and zero deletions outside scratch. [GHJ4_SCOPE.json](GHJ4_SCOPE.json) |

## Lint diff

- Before SHA-256 `fc93639226b1c0465a6752ed4225050594ef1df92e8438df8b199d3e17054cd1`
- After SHA-256 `2865a92b51ce235654ce557fb3cfeff457f99abd92e79503885b5ad7428b547b`

```diff
@@ -202 +202 @@ def lint_file(root, rel):
-    raw = open(os.path.join(root, rel)).read()
+    raw = open(os.path.join(root, rel), newline="").read()  # ENG8H-F5 R-HJ1, PEP 278 (2002), GNU diffutils
@@ -406 +406 @@ def diff_lint(root, base):
-                fnmap = function_of_lines(open(os.path.join(root, rel)).read())
+                fnmap = function_of_lines(open(os.path.join(root, rel), newline="").read())  # ENG8H-F5 R-HJ1, PEP 278 (2002), GNU diffutils
```

[lint.diff](lint.diff) · [LINT_SHA256.txt](LINT_SHA256.txt)

## GHJ1 rows

In `tensor_cuda/src/kernels.cu`, the added lines are 2 and 5 under GNU diff.
The line 2 class is `tagged_guard_statement` in `axpy_` and the line 5 class
is `FAIL_unclassified` in `other_op` for all five arms below. Line text is
shown as JSON strings so the whitespace is visible.

| Arm | Line 2 | Line 5 |
|---|---|---|
| Bare CR | `"  require_cuda_storage(\"x\",\r \r {}); // ENG8H-F1 R-HF1"` | `"  if (other.numel() > 0)"` |
| Space | `"  require_cuda_storage(\"x\",    {}); // ENG8H-F1 R-HF1"` | `"  if (other.numel() > 0)"` |
| Form feed | `"  require_cuda_storage(\"x\",\f \f {}); // ENG8H-F1 R-HF1"` | `"  if (other.numel() > 0)"` |
| Bare CR with CRLF terminators | `"  require_cuda_storage(\"x\",\r \r {}); // ENG8H-F1 R-HF1\r"` | `"  if (other.numel() > 0)\r"` |
| Space with CRLF terminators | `"  require_cuda_storage(\"x\",    {}); // ENG8H-F1 R-HF1\r"` | `"  if (other.numel() > 0)\r"` |

Both space and form-feed row lists match `7e04bb67e` exactly. In each CRLF
pair, both additions retain their line number, function and class. The line
text matches after discounting the final CR of each CRLF terminator.

| Statement fixture | GNU diff call line | Reference call site | Fixed call site | Fixed class |
|---|---:|---:|---:|---|
| Bare CR before `cudaMemcpy` | 3 | 4 | 3 | `FAIL_no_adjacent_guard` |
| LF control | 3 | 3 | 3 | `FAIL_no_adjacent_guard` |

Both fixed rows have statement line 3. The LF control row equals its reference
row in full. The two CRLF pairs cover the review's bare-CR fixture and the
space fixture with the same LF-to-CRLF conversion. [GHJ1_ROWS.json](GHJ1_ROWS.json)

## GHJ2 comparison

- The lint CLI used `/tmp/eng8hf4_src_H3` against `/tmp/eng8hf1_src_B`. Both
  verdicts were PASS. All 247 diff rows and 246 statement rows matched in
  order. The complete parsed JSON receipts also matched. [F5 H3 receipt](GH0_LINT_H3.json)
- F4 replay matched all 14 parser PASS verdicts and exact parser rows. All 7
  tree verdicts matched. The unchanged control passed and the six expected
  rejection fixtures failed, with identical failure rows and line classes.
  [GHJ2_TREE.json](GHJ2_TREE.json)
- `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded`
  passed once in each lane, `CUDA_VISIBLE_DEVICES=99` and empty, with
  `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`. The pytest cache provider was
  disabled to keep the run within the writable paths. [GHJ2_TREE.json](GHJ2_TREE.json)

## Mutant

| Mutant | Mutation | Killing row | Result |
|---|---|---|---|
| mHJ1 | Restore universal newlines at line 406 in the scratch copy. | GHJ1 bare-CR conditional in `other_op`, `FAIL_unclassified` | KILLED. The mutant assigned the conditional to `axpy_` and emitted zero FAIL rows. |

## Operand census

Grep-only caller census within `scripts/` and `tensor_cuda/tests/`.

| Operand | Calls |
|---|---|
| `lint_file` | `scripts/eng8h_gh0_lint.py:647` (main), `tensor_cuda/tests/test_eng8h_host_guard.py:211`, `scripts/eng8hf5_gates.py:90` |
| `function_of_lines` | `scripts/eng8h_gh0_lint.py:406` (diff_lint) |
| `diff_lint` | `scripts/eng8h_gh0_lint.py:648` (main), `scripts/eng8hf2_lint_rows.py:72`, `scripts/eng8hf3_lint_rows.py:92`, `scripts/eng8hf4_lint_rows.py:91`, `scripts/eng8hf5_gates.py:66` and `:180` |

[OPERAND_CENSUS.txt](OPERAND_CENSUS.txt)

## CHANGELOG

| Date | Order | Change | Ruling | Commit |
|---|---|---|---|---|
| 2026-12-15 | ENG8H-F5 | Preserve untranslated newlines in both GH0 lint source reads so line numbering counts LF only. | R-HJ1 | |

## Deviations

- A preflight grep named the absent `tensor_cuda/pyproject.toml` and returned
  exit 2. The metadata check was rerun with the root `pyproject.toml` and
  captured in fresh scratch.
- The first GHJ0 helper attempt passed a `Path` where `lint_file` expects a
  string. It raised `AttributeError: 'PosixPath' object has no attribute 'startswith'`.
  The helper now passes a string. The rerun used fresh `statement_r1/` fixtures
  and passed before the lint edit.
- The first GHJ4 verifier assumed the F5 order was the only committed difference
  between the reference and HEAD. The reference-to-HEAD diff includes prior
  review artifacts and orders. The rerun used fresh snapshots, verified
  seat-local changes against HEAD and checked the required product diff from
  `7e04bb67e`. Gate criteria were unchanged. [GHJ4_SCOPE.attempt1.json](GHJ4_SCOPE.attempt1.json)

## Files written

- `scripts/eng8h_gh0_lint.py`, `scripts/eng8hf5_gates.py`.
- Under `artifacts/eng8h_f5/`: `REGISTRATION.md`, `LEDGER.md`, `REPORT.md`,
  `GHJ0_REPRO.json`, `GHJ1_ROWS.json`, `GHJ2_TREE.json`, `GH0_LINT_H3.json`,
  `MUTANTS.json`, `MUTANT_RESULTS.json`, `GHJ4_SCOPE.json`,
  `GHJ4_SCOPE.attempt1.json`, `OPERAND_CENSUS.txt`, `LINT_SHA256.txt`, `lint.diff`.
- Under `/tmp/eng8hf5_scratch/`: `preflight.txt`, `lint_7e04bb67e.py`,
  `head_before.txt`, `head_after.txt`, `status_before.txt`, `status_after.txt`,
  `tensor_cuda_before.diff`, `tensor_cuda_after.diff`,
  `scope_r1/{head_after.txt,status_after.txt,tensor_cuda_after.diff}`,
  `{statement,statement_r1}/{cr,lf}/{base,new}/tensor_cuda/src/statement.cu`,
  `{cr_crlf,space_crlf}/{base,new}/tensor_cuda/src/kernels.cu`.
- `/tmp/eng8hf5_mut/eng8h_gh0_lint.py`.

[GHJ4_SCOPE.json](GHJ4_SCOPE.json) contains the expanded file list.

## Prior art

PEP 278 (Jack Jansen, 2002) documents universal newlines. Python 3 text I/O
provides `open(newline="")` to preserve the original endings. GNU diffutils
3.10 (Free Software Foundation, 2023) supplies the LF-counted hunk line numbers.
ENG8H-F5 applies the Python option at the two existing reads. The receipts
verify the behavior locally. External attribution is unverified — lead to
check “PEP 278 universal newline support,” “Python open newline empty string,”
and “GNU diffutils unified hunk line numbers.”
