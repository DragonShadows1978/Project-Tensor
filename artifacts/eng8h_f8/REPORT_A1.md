# ENG8H-F8B Amendment 1 — RED

The registered mHM7 mutation cannot be killed by `edges/op_gap`. Removing the operator exclusion leaves the whitespace-collapse check in place, and that check independently rejects the pair. The H3 source precheck found zero shared-condition credits that whitespace collapse alone would remove. L35 stopped the round before checker edits or fixed-checker runs. [Blocker receipt](R_HM7_MUTANT_BLOCKER.json)

| Gate | Acceptance | Receipt |
|---|---|---|
| GHM0 | PASS twice, inherited | [First replay](GHM0_REPRO.json), [second replay](GHM0_REPRO_F8B.json) |
| GHM1 | FAIL, unrun | [L35 blocker](R_HM7_MUTANT_BLOCKER.json) |
| GHM2 | FAIL, unrun | [H3 source precheck](R_HM7_MUTANT_BLOCKER.json), [historical H3 run](../eng8h_f7/GH0_LINT_H3.json) |
| GHM3 | FAIL, unrun | [Base registration](MUTANTS.json), [amendment registration](MUTANTS_A1.json), [L35 blocker](R_HM7_MUTANT_BLOCKER.json) |
| GHM4 | PASS | [Amendment scope receipt](GHM4_SCOPE_A1.json) |

The FAIL entries are unmet acceptance gates. No execution verdict was observed for GHM1 through GHM3.

## Checker diff and SHA-256

[CHECKER_A1.diff](CHECKER_A1.diff) is empty. Before and after SHA-256 are both `5806a3b905167ccf034e7817e75ca57a5ccab87d946e996e123bb8bc40c6d304`. The before hash is from the reference checker at `72c3a0c6f`. The after hash is from the worktree. The tracked `tensor_cuda` diff from `72c3a0c6f` is empty. [Scope receipt](GHM4_SCOPE_A1.json)

## GHM0 rows

Both GHM0 receipts agree with the REV8 F7 reference verdicts and complete rows. All sites are in `tensor_cuda/src/kernels.cu`. Line numbers count physical LF lines.

| Finding | Fixture | Verdict | Statement row | Diff row |
|---|---|---|---|---|
| R8-01 | `edges/raw_gap` | PASS | `guarded`, copy LF 4, guard LF 3 | `guard_statement`, `axpy_` |
| R8-02 | `boundary/macro_split` | PASS | `[]` | `guard_statement`, `axpy_` |
| R8-03 | `boundary/bytes_after` | PASS | `guarded`, copy LF 4, guard LF 3 | `[]` |
| R8-04 | `clauses/s_str` | PASS | `guarded`, copy LF 5, guard LF 4 | `guard_statement`, `axpy_` |
| R8-05 | `clauses/intro` | PASS | `guarded`, copy LF 5, guard LF 4 | `guard_statement`, `axpy_` |
| R8-06 | `clauses/hdr_dollar` | PASS | `guarded`, copy LF 5, guard LF 4 | `guard_statement`, `axpy_` |
| R8-07 | `boundary/vt_dollar` | PASS | `[]` | `guard_statement`, `<file scope>` |

## GHM1, R-HM6 and R-HM7

GHM1 produced no fixed-checker rows. These three diagnostic replay rows are from the reference checker at `72c3a0c6f`. Each has the complete rows and verdict recorded by REV8. [Blocker receipt](R_HM7_MUTANT_BLOCKER.json)

| Ruling | Fixture | Reference verdict | Reference statement row | Reference diff row | Registered GHM1 |
|---|---|---|---|---|---|
| R-HM6 | `edges/else_if` | PASS | `guarded`, call LF 3, guard LF 2 | `guard_statement`, `axpy_` | FAIL |
| R-HM6 control | `edges/else_guard` | PASS | `guarded`, call LF 3, guard LF 2 | `guard_statement`, `axpy_` | guarded |
| R-HM7 | `edges/op_gap` | PASS | `guarded`, call LF 3, guard LF 2 | `guard_statement`, `axpy_` | FAIL |

| R-HM7 comparison | Guard | Call | Equal |
|---|---|---|---|
| Whitespace removed | `n+++m` | `n+++m` | true |
| Whitespace runs collapsed | `n + ++m` | `n++ + m` | false |

The reference credits the adjacent conditional check. Under the full R-HM7 both conditions trip the increment exclusion and fail the collapsed comparison. Under mHM7 the exclusion is absent and the collapsed comparison still fails. The resulting placement failure would still be `FAIL_no_adjacent_guard` at `tensor_cuda/src/kernels.cu:3`. This is a direct consequence of the registered predicates. The registered mutation and killing row were kept verbatim.

The lead can re-register mHM7 against the already-required GHM1 fixture with `++` in identical guard and call conditions. Both whitespace comparisons would then pass and the operator exclusion would decide the result.

## GHM2 comparison

GHM2 produced no amendment tree comparison, F4 replay or pytest lane results. The historical F7 H3 run is PASS with 246 statement rows and 247 diff rows. The precheck traced the four direct shared-condition credits among 145 guarded statement rows to `tensor_cuda/src/kernels.cu` guard/call lines 920/922, 1072/1074, 1086/1087 and 10057/10058. All four pairs had identical condition heads. There is no evidence of the whitespace-collapse-only row difference required for the fallback. [Historical H3 run](../eng8h_f7/GH0_LINT_H3.json), [amendment source precheck](R_HM7_MUTANT_BLOCKER.json)

## Mutants

| Mutant | Registered mutation | Killing row | Result |
|---|---|---|---|
| mHM1 | Remove NUL, VT and FF refusal | `boundary/bytes_after`, `FAIL_lexical_refusal`, LF 1 | Unrun |
| mHM2 | Remove splice-after-non-blank refusal | `boundary/macro_split`, `FAIL_lexical_refusal`, LF 1 | Unrun |
| mHM3 | Remove the literal-prefix define refusal while retaining the undef refusal | `edges/raw_gap`, `FAIL_lexical_refusal`, LF 1 | Unrun |
| mHM4 | Remove the binary/unified-hunk failure row | `clause/binary_diff`, `FAIL_no_unified_diff` | Unrun |
| mHM5 | Permit guard matching across directives | `directive/if_else`, `FAIL_no_adjacent_guard`, LF 5 | Unrun |
| mHM6 | `else` statements credited through the shared-condition rule again | `edges/else_if`, `FAIL_no_adjacent_guard`, LF 3 | Unrun |
| mHM7 | the `++`, `--` and assignment exclusion removed | `edges/op_gap`, `FAIL_no_adjacent_guard`, LF 3 | Unrun. Registered assertion cannot kill this mutant. |

## Sweep, R-HM8 and contract

The REV8 fixture inventory contains 79 pairs across `edges` (36), `boundary` (27) and `clauses` (16). The fixed-checker sweep ran 0 pairs and recorded 0 PASS and 0 FAIL verdicts. There are no accepted PASS reasons, no `SWEEP_REV8.json` and no R-HM8 rule. The contract document was not created because the authorized checker changes did not start. The follow-up diff-only confirm was not reached.

## Operand census

The grep-only census rechecked the permitted paths. L74-excluded call sites come from the inherited census. Definitions, unrelated namesakes and mutation-template text are omitted.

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
| 2026-12-15 | ENG8H-F8B Amendment 1 | Replayed three baseline REV8 pairs and documented the GHM3 registration blocker. | R-HM7 and L35 | |

## Deviations

None from the registered expectations. The L35 stop is the registered action. The R-HM7 fallback was not used. A1 files carry separate names where the requested base names already hold earlier receipts, including `REPORT_A1.md` beside `REPORT.md`.

## Files written

Under `artifacts/eng8h_f8/`:

- `CHECKER_A1.diff`
- `GHM4_SCOPE_A1.json`
- `LEDGER_A1.md`
- `MUTANTS_A1.json`
- `REGISTRATION_A1.md`
- `REPORT_A1.md`
- `R_HM7_MUTANT_BLOCKER.json`

Under `/tmp/eng8hf8_a1/`:

- `head.before`
- `inherited.sha256`
- `runs/A1_preflight/edges/else_guard.json`
- `runs/A1_preflight/edges/else_if.json`
- `runs/A1_preflight/edges/op_gap.json`
- `status.before`

## Prior art

ISO C++17 (2017) [lex.pptoken] supplies the maximal-munch rule for the two operator expressions, and [stmt.if] supplies the branch semantics for `else_if`. McKeeman (1998), *Differential Testing for Software*, supplies the paired comparison pattern inherited from the F8 runner. This seat applied the order’s two whitespace comparisons and checked the fixed and mutant predicates by inspection. No checker code changed. External references unverified — lead to check “C++17 lex.pptoken longest preprocessing token”, “C++17 stmt.if else branch” and “McKeeman 1998 differential testing”.
