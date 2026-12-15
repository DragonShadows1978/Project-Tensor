# ENG8H-F7 — PASS

GH0 emits file-level refusals for the R-HL1 subset restrictions and compares R-HL2 conditions with their literal spellings. The comparison drops whitespace outside literals and preserves whitespace within literals.

| Gate | Verdict | Receipt |
|---|---|---|
| GHL0 | PASS | [GHL0_REPRO.json](GHL0_REPRO.json) |
| GHL1 | PASS | [GHL1_ROWS.json](GHL1_ROWS.json) |
| GHL2 | PASS | [GHL2_TREE.json](GHL2_TREE.json) |
| GHL3 | PASS | [MUTANT_RESULTS.json](MUTANT_RESULTS.json) |
| GHL4 | PASS | [GHL4_SCOPE.json](GHL4_SCOPE.json) |

GHL2's raw H3 receipt is byte-identical to F6. The lead's diff-only confirm review is pending under the registered subset.

## Lint diff

| Artifact | SHA-256 |
|---|---|
| Baseline lint at `7c2cca0a3` | `8143c875eef80beba2838d6907e01fda56571fd0a40bcdd40033706a6c73ef1b` |
| Fixed lint | `5806a3b905167ccf034e7817e75ca57a5ccab87d946e996e123bb8bc40c6d304` |
| [lint.diff](lint.diff) | `49a7b5ed80ee9f02c411d1199e0731533a0bebe4495b0b1e8c56628c77a1dc4e` |

## GHL0 reproduction

CPU replay on the saved baseline matched every recorded verdict and the complete statement and diff rows. The two baseline refusal reasons were `backslash-LF splice outside a preprocessor directive`.

| Finding | Fixture | Verdict | Statement row | Diff row |
|---|---|---|---|---|
| R7-01 | `edges1/mode_A` | PASS | `guarded` at LF 3 | `guard_statement` |
| R7-02 | `splice1/continued` | PASS | Zero rows | `guard_statement` |
| R7-03 | `splice1/gnu` | PASS | Zero rows | `guard_statement` |
| R7-04 | `matrix1/combining` | PASS | Zero rows | `guard_statement` |
| R7-05 | `edges1/raw_directive` | FAIL | `FAIL_lexical_refusal` at LF 2 | `FAIL_lexical_refusal` |
| R7-06 | `edges1/bom` | FAIL | `FAIL_lexical_refusal` at LF 1 | `FAIL_lexical_refusal` |

## GHL1 fixture rows

CPU replay of 62 cases. Each statement row refers to `tensor_cuda/src/kernels.cu`. Changed refusal fixtures also emitted a diff refusal with the same reason and physical LF line. The five acceptance controls reproduced the baseline verdict and full rows.

| Fixture | Lint verdict | LF line | Statement class | Reason | Diff class |
|---|---|---|---|---|---|
| `splice1/continued` | FAIL | 1 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `splice1/split` | FAIL | 1 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `splice1/outside` | FAIL | 1 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `splice1/gnu` | FAIL | 1 | `FAIL_lexical_refusal` | backslash-whitespace-LF splice | `FAIL_lexical_refusal` |
| `edges1/miss_block` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `edges1/miss_str` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `edges1/miss_char` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `edges1/miss_raw` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `matrix1/unclosed` | FAIL | 1 | `FAIL_lexical_refusal` | unterminated block comment | `FAIL_lexical_refusal` |
| `matrix1/combining` | FAIL | 1 | `FAIL_lexical_refusal` | non-ASCII or non-printable byte outside a comment or literal | `FAIL_lexical_refusal` |
| `matrix1/dollar` | FAIL | 1 | `FAIL_lexical_refusal` | dollar sign outside a comment or literal | `FAIL_lexical_refusal` |
| `edges1/gnu_space` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-whitespace-LF splice | `FAIL_lexical_refusal` |
| `edges1/combining` | FAIL | 1 | `FAIL_lexical_refusal` | non-ASCII or non-printable byte outside a comment or literal | Zero rows |
| `edges1/dollar` | FAIL | 1 | `FAIL_lexical_refusal` | dollar sign outside a comment or literal | Zero rows |
| `edges1/raw_directive` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a raw string literal | `FAIL_lexical_refusal` |
| `edges1/bom` | FAIL | 1 | `FAIL_lexical_refusal` | UTF-8 byte order mark outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/cr` | FAIL | 2 | `FAIL_lexical_refusal` | CR byte | `FAIL_lexical_refusal` |
| `subset/space_tab_lf` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-whitespace-LF splice | `FAIL_lexical_refusal` |
| `subset/line_comment` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice inside a line comment | `FAIL_lexical_refusal` |
| `subset/block_comment` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice inside a block comment | `FAIL_lexical_refusal` |
| `subset/string` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice inside a string literal | `FAIL_lexical_refusal` |
| `subset/character` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice inside a character literal | `FAIL_lexical_refusal` |
| `subset/raw` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice inside a raw string literal | `FAIL_lexical_refusal` |
| `subset/directive_comment_before` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a block comment | `FAIL_lexical_refusal` |
| `subset/directive_comment_after` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a line comment | `FAIL_lexical_refusal` |
| `subset/directive_raw_after` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a raw string literal | `FAIL_lexical_refusal` |
| `subset/directive_raw_split` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice in a directive containing a raw string literal | `FAIL_lexical_refusal` |
| `subset/directive_string_splice` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice inside a string literal | `FAIL_lexical_refusal` |
| `subset/outside_splice` | FAIL | 2 | `FAIL_lexical_refusal` | backslash-LF splice outside a preprocessor directive | `FAIL_lexical_refusal` |
| `subset/unclosed_block` | FAIL | 2 | `FAIL_lexical_refusal` | unterminated block comment | `FAIL_lexical_refusal` |
| `subset/unclosed_string` | FAIL | 2 | `FAIL_lexical_refusal` | unterminated string literal | `FAIL_lexical_refusal` |
| `subset/unclosed_character` | FAIL | 2 | `FAIL_lexical_refusal` | unterminated character literal | `FAIL_lexical_refusal` |
| `subset/unclosed_raw` | FAIL | 2 | `FAIL_lexical_refusal` | unterminated raw string literal | `FAIL_lexical_refusal` |
| `subset/control_byte` | FAIL | 2 | `FAIL_lexical_refusal` | non-ASCII or non-printable byte outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/invalid_utf8` | FAIL | 2 | `FAIL_lexical_refusal` | non-ASCII or non-printable byte outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/ucn` | FAIL | 2 | `FAIL_lexical_refusal` | backslash not before LF outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/stray_backslash` | FAIL | 2 | `FAIL_lexical_refusal` | backslash not before LF outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_1` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_2` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_3` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_4` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_5` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_6` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_7` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_8` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/trigraph_9` | FAIL | 2 | `FAIL_lexical_refusal` | trigraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/digraph_1` | FAIL | 2 | `FAIL_lexical_refusal` | digraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/digraph_2` | FAIL | 2 | `FAIL_lexical_refusal` | digraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/digraph_3` | FAIL | 2 | `FAIL_lexical_refusal` | digraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/digraph_4` | FAIL | 2 | `FAIL_lexical_refusal` | digraph outside a comment or literal | `FAIL_lexical_refusal` |
| `subset/digraph_5` | FAIL | 2 | `FAIL_lexical_refusal` | digraph outside a comment or literal | `FAIL_lexical_refusal` |
| `edges1/mode_A` | FAIL | 3 | `FAIL_no_adjacent_guard` |  | `guard_statement` |
| `edges1/mode_B` | PASS | 3 | `guarded` |  | `guard_statement` |
| `conditions/ordinary_string_parentheses` | FAIL | 3 | `FAIL_no_adjacent_guard` |  | `guard_statement` |
| `conditions/raw_parentheses` | PASS | 3 | `guarded` |  | Zero rows |
| `conditions/literal_whitespace` | FAIL | 3 | `FAIL_no_adjacent_guard` |  | `guard_statement` |
| `conditions/condition_comments` | PASS | 3 | `guarded` |  | `guard_statement` |
| `accept/ordinary_directive` | PASS | 6 | `guarded` |  | `guard_statement` |
| `accept/non_ascii_comment` | PASS | 4 | `guarded` |  | `guard_statement` |
| `accept/non_ascii_string` | PASS | 4 | `guarded` |  | `guard_statement` |
| `accept/raw_outside` | PASS | 4 | `guarded` |  | `guard_statement` |
| `accept/template_lesser_scope` | PASS | 4 | `guarded` |  | `guard_statement` |

## GHL2 H3 and inherited gates

- H3 verdict `PASS` → `PASS`. All 246 statement rows and 247 diff rows match F6 in order. All 247 diff locations and their text match the F6 GNU diff receipt across 10 changed files. Both H3 JSON receipts hash to `b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56`. [GH0_LINT_H3.json](GH0_LINT_H3.json)
- F4 verdicts match in all 14 parser cases and 7 tree cases, including six expected tree failures. `t_cr_comment_backward` retains FAIL with the inherited lexical refusal at LF line 207. [GHL2_TREE.json](GHL2_TREE.json)
- The host guard test passed once in each CPU lane, `CUDA_VISIBLE_DEVICES=99` and empty, with `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`. [GHL2_TREE.json](GHL2_TREE.json)

## GHL3 mutants

| Mutant | Killing case | Registered row | Mutant observed | Result |
|---|---|---|---|---|
| mHL1 | `matrix1/combining` | `FAIL_lexical_refusal at LF line 1` | PASS, zero statement rows | KILLED |
| mHL2 | `splice1/continued` | `FAIL_lexical_refusal at LF line 1` | FAIL, `FAIL_operand_not_covered` at LF 5 | KILLED |
| mHL3 | `splice1/gnu` | `FAIL_lexical_refusal at LF line 1` | PASS, zero statement rows | KILLED |
| mHL4 | `edges1/mode_A` | `FAIL_no_adjacent_guard at LF line 3` | PASS, `guarded` at LF 3 | KILLED |

Each mutant is a separate scratch copy. [MUTANTS.json](MUTANTS.json) · [MUTANT_RESULTS.json](MUTANT_RESULTS.json)

## Operand census

| Callee | Calls |
|---|---|
| `strip` | `scripts/eng8h_gh0_lint.py:489`, `scripts/eng8hf6_gates.py:195` |
| `strip_if` | `scripts/eng8h_gh0_lint.py:408,413,422,438,451` |
| `lint_file` | `scripts/eng8h_gh0_lint.py:821`, `scripts/eng8hf5_gates.py:90`, `tensor_cuda/tests/test_eng8h_host_guard.py:211` |
| `function_of_lines` | `scripts/eng8h_gh0_lint.py:573` |
| `blank_preprocessor` | `scripts/eng8h_gh0_lint.py:489` |
| `diff_lint` | `scripts/eng8h_gh0_lint.py:822`, `scripts/eng8hf2_lint_rows.py:72`, `scripts/eng8hf3_lint_rows.py:92`, `scripts/eng8hf4_lint_rows.py:91`, `scripts/eng8hf5_gates.py:66,180`, `scripts/eng8hf6_gates.py:235`, `scripts/eng8hf7_gates.py:301` |

The census uses name-only grep, with F6's grep receipt for the excluded F2–F4 helpers. [OPERAND_CENSUS.txt](OPERAND_CENSUS.txt)

## CHANGELOG entry

| Date | Order | Change and ruling | Commit |
|---|---|---|---|
| 2026-12-15 | ENG8H-F7 | GH0 refuses sources outside the declared lexical subset and retains literal spellings in condition equality. R-HL1 and R-HL2. | |

## Deviations

The first GHL1 run hit `FAIL_unclassified` on the diff addition for the supplemental `conditions/raw_parentheses` fixture. Its copy was already `guarded` at LF line 3. I corrected the harness to put the same candidate in both arms, isolating condition placement from the independent diff classification for an added guard with a raw semicolon. The candidate and expected guarded result stayed identical. The retry used fresh scratch. No helper exceptions occurred. [GHL1_ROWS_ATTEMPT1.json](GHL1_ROWS_ATTEMPT1.json) · [GHL1_ROWS.json](GHL1_ROWS.json)

## Files written

- `artifacts/eng8h_f7/FILES_WRITTEN.txt`
- `artifacts/eng8h_f7/GH0_LINT_H3.json`
- `artifacts/eng8h_f7/GHL0_REPRO.json`
- `artifacts/eng8h_f7/GHL1_ROWS.json`
- `artifacts/eng8h_f7/GHL1_ROWS_ATTEMPT1.json`
- `artifacts/eng8h_f7/GHL2_TREE.json`
- `artifacts/eng8h_f7/GHL4_SCOPE.json`
- `artifacts/eng8h_f7/LEDGER.md`
- `artifacts/eng8h_f7/MUTANTS.json`
- `artifacts/eng8h_f7/MUTANT_RESULTS.json`
- `artifacts/eng8h_f7/OPERAND_CENSUS.txt`
- `artifacts/eng8h_f7/REGISTRATION.md`
- `artifacts/eng8h_f7/REPORT.md`
- `artifacts/eng8h_f7/lint.diff`
- `scripts/eng8h_gh0_lint.py`
- `scripts/eng8hf7_gates.py`

The 403 scratch files are listed in [FILES_WRITTEN.txt](FILES_WRITTEN.txt). The scope receipt records an empty product diff, an empty index diff, zero GPU and build runs, zero Git writes, and zero deletions outside /tmp. [GHL4_SCOPE.json](GHL4_SCOPE.json)

## Prior art

- ISO C++11 lexical phases, comment and raw string productions, character-set rules, and alternative tokens supply the lexical rules. The trigraph roster is from C++14 and trigraphs were removed in C++17. GNU CPP 14.2 (2024) documents the whitespace-before-LF extension. MISRA C (1998) supplies the restricted-language precedent. The order supplied GH0's subset and physical-LF refusal format. External references unverified — lead to check “ISO C++14 lex.phases lex.charset lex.digraph lex.string trigraphs <::”, “GCC 14.2 CPP Initial processing backslash whitespace newline”, and “MISRA C 1998 language subset”.
- No prior art known to me for the GH0 condition equality rule. This change extracts the condition using the existing structural mask and compares the corresponding literal-preserving text.
- McKeeman (1998), “Differential Testing for Software,” supplies paired comparisons. DeMillo, Lipton and Sayward (1978), “Hints on Test Data Selection,” supplies seeded defects. The order supplies the operands and killing rows. External references unverified — lead to check those titles and publication years.
