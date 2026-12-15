# ENG8H-F6 — PASS

| Gate | Verdict | Receipt |
|---|---|---|
| GHK0 | PASS | [GHK0_REPRO.json](GHK0_REPRO.json) |
| GHK1 | PASS | [GHK1_ROWS.json](GHK1_ROWS.json) |
| GHK2 | PASS | [GHK2_TREE.json](GHK2_TREE.json), [GH0_LINT_H3.json](GH0_LINT_H3.json), [GHK2_DIFF_LOCATIONS.json](GHK2_DIFF_LOCATIONS.json) |
| GHK3 | PASS | [MUTANTS.json](MUTANTS.json), [MUTANT_RESULTS.json](MUTANT_RESULTS.json) |
| GHK4 | PASS | [GHK4_SCOPE.json](GHK4_SCOPE.json) |

The ordered gates passed. The diff-only confirm review remains with the lead under the house rules for independent review.

## Lint diff

R-HK1 replaces the masking regex sequence with left-to-right comment and literal recognition on untranslated text. The masker retains LF offsets and outer quotes. Each scanner emits a file-level \`FAIL_lexical_refusal\` with the construct and LF line when it encounters a refused source. R-HK2 covers R6-04 through that same refusal. The refusal adapter in the diff scanner acts on changed candidate files, following its existing file selection. The unified diff and digests are in [lint.diff](lint.diff) and [LINT_SHA256.txt](LINT_SHA256.txt).

| Input | SHA-256 |
|---|---|
| Before, \`f8968f372\` | \`2865a92b51ce235654ce557fb3cfeff457f99abd92e79503885b5ad7428b547b\` |
| After, worktree | \`8143c875eef80beba2838d6907e01fda56571fd0a40bcdd40033706a6c73ef1b\` |

## GHK0 and GHK1 rows

CPU fixture evidence. Numbers before status denote site / statement start, both counted by LF. The JSON contains every statement and diff row, fixture hashes and GNU diffs. [GHK0_REPRO.json](GHK0_REPRO.json), [GHK1_ROWS.json](GHK1_ROWS.json)

| Case | GHK0 verdict and rows | GHK1 verdict and rows |
|---|---|---|
| R6-01 | PASS. 4/4 \`guarded\`. \`axpy_\` diff rows are tagged guard, guard, and the allowance for \`if (other.numel() > 0)\` at LF 8. | FAIL. \`CR byte\`, LF 2, in both scanner paths. |
| R6-02 | PASS. 4/4 \`guarded\` is the only copy row. Tagged guard and guard diff rows. | FAIL. \`CR byte\`, LF 2, in both scanner paths. |
| R6-03 | PASS. 4/2 \`internal_buffer_no_tensor\`. One guard diff row. | FAIL. \`CR byte\`, LF 1, in both scanner paths. |
| R6-04 | FAIL. 5/4 \`FAIL_no_adjacent_guard\`. One guard diff row. | FAIL. \`CR byte\`, LF 1, in both scanner paths. |
| REV5 | FAIL. Tagged guard in \`axpy_\` and \`FAIL_unclassified\` in \`other_op\` for \`if (other.numel() > 0)\`. | FAIL. \`CR byte\`, LF 2, in both scanner paths. |
| Ordinary string with \`//\` | PASS, no copy row. Space counterpart 2/2 \`guarded\`. | Both PASS with identical 2/2 \`guarded\` rows and guard at 2. |
| Raw string with a quote and \`//\` | PASS, no copy row. Space counterpart 2/2 \`guarded\`. | Both PASS with identical 2/2 \`guarded\` rows and guard at 2. |
| Character literal containing a double quote | FAIL. 2/2 \`FAIL_no_adjacent_guard\`. Space counterpart 2/2 \`guarded\`. | Both PASS with identical 2/2 \`guarded\` rows and guard at 2. |
| Comment splice |  | FAIL. \`backslash-LF splice outside a preprocessor directive\`, LF 2. |
| Continued define | PASS. 6/6 \`guarded\`. | PASS. Identical rows, no refusal. |
| Unterminated string |  | FAIL. \`unterminated string literal\`, LF 2. |
| Unterminated block comment |  | FAIL. \`unterminated block comment\`, LF 2. |

Supplemental fixture evidence includes the four prefixed raw forms and both escaped-literal forms, each with exact row parity against its space counterpart. Unterminated character and raw literals each refuse at LF 2. A CR in an unchanged source file gives a statement-only refusal, and an unterminated block comment in a changed header gives a diff-only refusal. The direct mask check preserves LF offsets, quote boundaries and the digit separator. These runs exercise R-HK1's physical-LF lexer and registered refusal cases. Preprocessor conditional evaluation remains ENG8H-LINT-PP. [GHK1_ROWS.json](GHK1_ROWS.json)

## GHK2 comparison

The H3 tree and base are \`/tmp/eng8hf4_src_H3\` and \`/tmp/eng8hf1_src_B\`. F5 and F6 both returned PASS. All 246 ordered statement rows and 247 ordered diff rows match, including line text and the line numbers available in the statement rows. The rerun produces the same SHA-256 as F5, \`b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56\`. The existing diff rows carry no hunk line-number field. The GNU hunk replay verifies all 247 diff locations against both parsers and the row text. [GH0_LINT_H3.json](GH0_LINT_H3.json), [GHK2_DIFF_LOCATIONS.json](GHK2_DIFF_LOCATIONS.json)

F4 replay preserved all 14 parser and 7 tree verdicts, including six expected FAILs. The F4 CR tree case now fails with \`CR byte\` at \`tensor_cuda/src/autograd.cpp:207\`. The host-guard node \`test_source_every_statement_guarded\` passed once with \`CUDA_VISIBLE_DEVICES=99\` and once with the variable empty, using \`PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg\`. These are live CPU runs using H3 inputs and the named node. [GHK2_TREE.json](GHK2_TREE.json)

## Mutants

| Mutant | Result | Killing row |
|---|---|---|
| mHK1 | KILLED | R6-01 lost the CR refusal and returned PASS. |
| mHK2 | KILLED | The comment-splice case lost its splice refusal and returned PASS. |
| mHK3 | KILLED | The ordinary-string case lost its guarded copy row and reported \`unterminated string literal\` at LF 2. The space counterpart stayed guarded. |
| mHK4 | KILLED | The raw-string case lost its copy row and returned PASS. The space counterpart retained its guarded copy row. |

The four mutations ran as patched scratch copies against the same fixture bytes. [MUTANTS.json](MUTANTS.json), [MUTANT_RESULTS.json](MUTANT_RESULTS.json)

## Operand census

Grep-only census in \`scripts/\` and \`tensor_cuda/tests/\`. The lines below are calls into the affected lint. The raw output also contains definitions, quotes used to construct mutants and unrelated functions named \`strip\`. [OPERAND_CENSUS.txt](OPERAND_CENSUS.txt)

| Callee | Call sites |
|---|---|
| \`strip\` | \`scripts/eng8h_gh0_lint.py:289,408\`, \`scripts/eng8hf6_gates.py:195\` |
| \`lint_file\` | \`scripts/eng8h_gh0_lint.py:740\`, \`scripts/eng8hf5_gates.py:90\`, \`tensor_cuda/tests/test_eng8h_host_guard.py:211\` |
| \`function_of_lines\` | \`scripts/eng8h_gh0_lint.py:495\` |
| \`blank_preprocessor\` | \`scripts/eng8h_gh0_lint.py:408\` |
| \`diff_lint\` | \`scripts/eng8h_gh0_lint.py:741\`, \`scripts/eng8hf2_lint_rows.py:72\`, \`scripts/eng8hf3_lint_rows.py:92\`, \`scripts/eng8hf4_lint_rows.py:91\`, \`scripts/eng8hf5_gates.py:66,180\`, \`scripts/eng8hf6_gates.py:235\` |

## CHANGELOG

| Date | Order | Change | Ruling | Commit |
|---|---|---|---|---|
| 2026-12-15 | ENG8H-F6 | Scan GH0 comments and string, character and raw literals left to right while retaining LF offsets. Emit file-level refusals for CR, unapproved backslash-LF splices and unterminated constructs. | R-HK1, R-HK2, R-HK3 | |

## Deviations

One L56 helper repair. A malformed Python string in the supplementary diff-location helper produced \`SyntaxError: unterminated string literal (detected at line 335)\` before any gate process or mutant from that invocation started. The retry used \`/tmp/eng8hf6_location_retry/\` and passed. The gate registration and mutant expectations stayed fixed. [LEDGER.md](LEDGER.md), [REGISTRATION.md](REGISTRATION.md)

## Files written and scope

- Scripts \`scripts/eng8h_gh0_lint.py\` and \`scripts/eng8hf6_gates.py\`.
- Receipts under \`artifacts/eng8h_f6/\` are \`GHK0_REPRO.json\`, \`GHK1_ROWS.json\`, \`GHK2_TREE.json\`, \`GH0_LINT_H3.json\`, \`GHK2_DIFF_LOCATIONS.json\`, \`MUTANTS.json\`, \`MUTANT_RESULTS.json\` and \`GHK4_SCOPE.json\`.
- Remaining files in that directory are \`CUDA_VISIBILITY_CENSUS.txt\`, \`CUDA_VISIBILITY_H3_CENSUS.txt\`, \`FILES_WRITTEN.txt\`, \`LEDGER.md\`, \`LINT_SHA256.txt\`, \`OPERAND_CENSUS.txt\`, \`REGISTRATION.md\`, \`REPORT.md\` and \`lint.diff\`.
- All 116 scratch entries are enumerated in the inventory. They consist of the baseline and status snapshots, fixture pairs and raw CLI outputs under \`/tmp/eng8hf6_scratch/\`, plus the four patched lint copies under \`/tmp/eng8hf6_mut/\`. The retry directory is empty. [FILES_WRITTEN.txt](FILES_WRITTEN.txt)

Git reports an empty tracked product diff against \`f8968f372\`. The scope receipt records zero builds, GPU runs, Git writes and deletions outside \`/tmp\`. Both CUDA visibility override censuses were empty. [GHK4_SCOPE.json](GHK4_SCOPE.json)

## Prior art

C++11 [lex.phases], [lex.comment] and [lex.string] supply lexical order, escapes and raw literal delimiters. C++14 [lex.ppnumber] supplies digit separator handling. GNU CPP 14.2 (2024), “Initial processing,” supplies the CR, LF and CRLF context for the order's refusal rule. The implementation's contribution is retaining GH0's offsets and delivering the order's refusals through its two scanner paths. No prior art known to me for the GH0 refusal row format. External references unverified — lead to check “C++11 lex.phases lex.comment lex.string raw delimiter”, “C++14 preprocessing number digit separator” and “GCC 14.2 CPP Initial processing CR LF CRLF”.

DeMillo, Lipton and Sayward (1978) supply the seeded-defect test method. ENG8H-F6 specifies the four mutations and their killing rows. External reference unverified — lead to check “DeMillo Lipton Sayward 1978 Hints on Test Data Selection mutation testing”.
