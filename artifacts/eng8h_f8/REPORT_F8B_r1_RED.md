# ENG8H-F8B — RED

R-HM4's required contract cannot hold within R-HM5. The source checker gives `edges/else_if` a PASS even though control can reach the copy without executing the guard it credits. The case trips none of the authorized refusal rules. L35 stopped the round after GHM0, before checker edits and the after-runs.

| Gate | Acceptance | Receipt or blocker |
|---|---|---|
| GHM0 | PASS twice | `GHM0_REPRO.json` and `GHM0_REPRO_F8B.json`. All seven replays matched the recorded verdict and complete rows. |
| GHM1 | FAIL — unrun | `R_HM4_CONTRACT_BLOCKER.json`. L35 stop before fixed-checker fixtures. `GHM1_ROWS.json` unavailable. |
| GHM2 | FAIL — unrun | `R_HM4_CONTRACT_BLOCKER.json`. L35 stop before H3, F4 and pytest. `GHM2_TREE.json` and F8B `GH0_LINT_H3.json` unavailable. |
| GHM3 | FAIL — unrun | `MUTANTS.json` is registered. The L35 stop preceded the fixed baseline and all five mutant runs. `MUTANT_RESULTS.json` unavailable. |
| GHM4 | PASS | `GHM4_SCOPE.json`. HEAD and the inherited files matched their starting values. `git diff 72c3a0c6f -- tensor_cuda` was empty. |

GHM1 through GHM3 are unmet acceptance gates. No execution verdict was observed for any of them. The registered diff-only confirm follows a passing GHM0 through GHM4 and was not reached.

## R-HM4 contract blocker

The baseline replay returned `PASS {"guarded": 1} {"guard_statement": 1} launch rows 0`. It reported `guarded` for the copy at `tensor_cuda/src/kernels.cu:3`, credited the guard at LF 2 and classified the added LF 2 as `guard_statement`. The replay's complete rows match REV8. `R_HM4_CONTRACT_BLOCKER.json` records the exact rows, both source hashes and the input census.

The guard runs in `else if (mode)` after `if (bytes) {}`. The call is the body of a separate `if (mode)`. For nonzero `bytes` and `mode`, C++ takes the first branch, skips the guard and reaches the call. This is a control-flow inference from the fixture. The checker output is the CPU observation. In the checker, `strip_if` consumes the optional `else` and returns the inner condition at `scripts/eng8h_gh0_lint.py:274`. The adjacency match uses that condition at `scripts/eng8h_gh0_lint.py:414`.

Neither arm has NUL, VT, FF, an LF splice or a preprocessor line. GNU diff yields an ordinary text addition. R-HM1, R-HM2 and R-HM3 therefore leave this layout accepted. R-HM4 requires naming a checker refusal for each remaining layout that can cause a wrong PASS. R-HM5 bars adding the rule needed for this case. `docs/ENG8H_GH0_LINT_CONTRACT.md` was not created. There is no contract text that meets both requirements.

## Checker diff and SHA-256

`CHECKER.diff` is empty. Before and after SHA-256 for `scripts/eng8h_gh0_lint.py` are both `5806a3b905167ccf034e7817e75ca57a5ccab87d946e996e123bb8bc40c6d304`. The before hash is from `72c3a0c6f` and the after hash is from the worktree. See `GHM4_SCOPE.json`.

## GHM0 rows

All rows below matched the first GHM0 and the corresponding REV8 F7 receipts. Every file is `tensor_cuda/src/kernels.cu`. LF numbers are physical source lines. Complete row text and operands are in both GHM0 receipts.

| Finding | Fixture | Verdict | Statement row | Diff row |
|---|---|---|---|---|
| R8-01 | `edges/raw_gap` | PASS | `guarded`, copy LF 4, guard LF 3 | `guard_statement`, `axpy_` |
| R8-02 | `boundary/macro_split` | PASS | `[]` | `guard_statement`, `axpy_` |
| R8-03 | `boundary/bytes_after` | PASS | `guarded`, copy LF 4, guard LF 3 | `[]` |
| R8-04 | `clauses/s_str` | PASS | `guarded`, copy LF 5, guard LF 4 | `guard_statement`, `axpy_` |
| R8-05 | `clauses/intro` | PASS | `guarded`, copy LF 5, guard LF 4 | `guard_statement`, `axpy_` |
| R8-06 | `clauses/hdr_dollar` | PASS | `guarded`, copy LF 5, guard LF 4 | `guard_statement`, `axpy_` |
| R8-07 | `boundary/vt_dollar` | PASS | `[]` | `guard_statement`, `<file scope>` |

## GHM1 rows and GHM2 comparison

GHM1 produced no rows because the fixed-checker fixture runs never started. The seven R8 dispositions, siblings, clause fixtures and controls remain unverified on F8B.

GHM2 produced no F8B tree or row comparison. The inherited F7 H3 receipt records PASS with 246 statement rows and 247 diff rows. The F4 replays and both lanes of the registered pytest node were not run for F8B. See `../eng8h_f7/GH0_LINT_H3.json` and `../eng8h_f7/GHL2_TREE.json` for the historical runs.

## Mutants

| Mutant | Registered mutation | Killing row | Result |
|---|---|---|---|
| mHM1 | Remove NUL, VT and FF refusal | `boundary/bytes_after`, `FAIL_lexical_refusal`, LF 1 | Unrun |
| mHM2 | Remove the splice-after-non-blank refusal | `boundary/macro_split`, `FAIL_lexical_refusal`, LF 1 | Unrun |
| mHM3 | Remove literal-prefix define refusal and retain undef refusal | `edges/raw_gap`, `FAIL_lexical_refusal`, LF 1 | Unrun |
| mHM4 | Remove binary and missing unified hunk failure | `clause/binary_diff`, `FAIL_no_unified_diff` | Unrun |
| mHM5 | Permit guard matching across directives | `directive/if_else`, `FAIL_no_adjacent_guard`, LF 5 | Unrun |

## Operand census

Name-only grep in `scripts/` and `tensor_cuda/tests/`, with L74 exclusions. F2 through F4 locations come from the inherited F7 census. Definitions, ordinary string methods, unrelated local namesakes and mutation replacement strings are omitted.

| Callee | Call sites |
|---|---|
| `strip` | `scripts/eng8h_gh0_lint.py:489`, `scripts/eng8hf6_gates.py:195` |
| `strip_if` | `scripts/eng8h_gh0_lint.py:408,413,422,438,451` |
| `prev_stmt` | `scripts/eng8h_gh0_lint.py:409,419,435,449` |
| `lint_file` | `scripts/eng8h_gh0_lint.py:821`, `scripts/eng8hf5_gates.py:90`, `tensor_cuda/tests/test_eng8h_host_guard.py:211` |
| `function_of_lines` | `scripts/eng8h_gh0_lint.py:573` |
| `blank_preprocessor` | `scripts/eng8h_gh0_lint.py:489` |
| `diff_lint` | `scripts/eng8h_gh0_lint.py:822`, `scripts/eng8hf2_lint_rows.py:72`, `scripts/eng8hf3_lint_rows.py:92`, `scripts/eng8hf4_lint_rows.py:91`, `scripts/eng8hf5_gates.py:66,180`, `scripts/eng8hf6_gates.py:235`, `scripts/eng8hf7_gates.py:301` |

## CHANGELOG entry

| Date | Order | Change | Ruling | Commit |
|---|---|---|---|---|
| 2026-12-15 | ENG8H-F8B | Replayed the seven baseline fixtures and recorded the R-HM4 blocker. Checker diff empty. | Owner's option A and L35. R-HM4 requires a refusal for the demonstrated layout and R-HM5 bars the additional rule. | |

## Deviations

`GHM0_REPRO_F8B.json` is the fresh replay using the inherited runner with new output paths. The separate addendum retained the immutable registration and registered mutant inventory. The `CUDA_VISIBLE_DEVICES` census exited 1 for zero matches. The early stop followed L35.

The first report verification ended with `AssertionError` at line 22 because it expected the ignored `GHM4_SCOPE.json` to appear in normal Git status. Both scope and report files existed. The verification rerun used the ignored-file listing as well as Git status and wrote `/tmp/eng8hf8_setup/VERIFY_REPORT.txt`. Gate criteria and results stayed the same.

## Files written

Under `artifacts/eng8h_f8/`:

- `CHECKER.diff`
- `GHM0_REPRO_F8B.json`
- `GHM4_SCOPE.json`
- `LEDGER.md`
- `REGISTRATION_F8B.md`
- `REPORT.md`
- `R_HM4_CONTRACT_BLOCKER.json`

Under `/tmp/eng8hf8_setup/`:

- `baseline.py`
- `head.before`
- `status.before`
- `tensor_cuda.before.diff`
- `GHM0_REPRO.json`
- `runs/GHM0/edges/raw_gap.json`
- `runs/GHM0/boundary/macro_split.json`
- `runs/GHM0/boundary/bytes_after.json`
- `runs/GHM0/clauses/s_str.json`
- `runs/GHM0/clauses/intro.json`
- `runs/GHM0/clauses/hdr_dollar.json`
- `runs/GHM0/boundary/vt_dollar.json`
- `runs/contract/edges/else_if.json`
- `VERIFY_REPORT.txt`

## Prior art

McKeeman's *Differential Testing for Software* (1998) supplies the paired comparison pattern inherited from the F8 runner. ISO C++17 (2017) [stmt.if] supplies the branch semantics for the contract blocker. The order's proposed input rules draw on ISO C++17 [lex.phases], [cpp.pre] and [cpp.include], GNU diffutils binary detection (3.10, 2023), and the restricted-subset approach of MISRA C (Motor Industry Software Reliability Association, 1998). REV8 supplied the fixture and this seat replayed it against the pinned checker and checked it against the order's rule list. External references unverified — lead to check “McKeeman 1998 differential testing”, “C++17 stmt.if else branch”, “C++17 translation phases preprocessing directives header name”, “GNU diffutils binary files” and “MISRA C 1998 restricted subset”.
