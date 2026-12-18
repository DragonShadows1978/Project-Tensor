# ENG8H-F8B Amendment 2 — PASS

GHM0 through GHM4 PASS. All eight mutants were killed. Build H3 retained its
exact F7 checker receipt. The REV8 sweep classified 73 pairs as FAIL and six
as correct PASS.

| Gate | Verdict | Evidence |
|---|---|---|
| GHM0 | PASS | [A2 reference replay](GHM0_REPRO_A2.json), [initial replay](GHM0_REPRO.json), [F8B replay](GHM0_REPRO_F8B.json) |
| GHM1 | PASS | [61 main rows](GHM1_ROWS_A2.json), [one directive isolation row](GHM1_ISOLATION_A2.json), [79 REV8 pairs](SWEEP_REV8_A2.json) |
| GHM2 | PASS | [H3 parity, F4 replays and pytest](GHM2_TREE_A2.json), [actual H3 receipt](GH0_LINT_H3_A2.json) |
| GHM3 | PASS | [registered isolation checks](MUTANTS_A2.json), [mutation results](MUTANT_RESULTS_A2.json) |
| GHM4 | PASS | [scope audit](GHM4_SCOPE_A2.json) |

## Checker patch

- Before, `72c3a0c6f` SHA-256 `5806a3b905167ccf034e7817e75ca57a5ccab87d946e996e123bb8bc40c6d304`.
- After, worktree SHA-256 `4762e59538f19c37e4ee89d6ddf7c0dc28751142abb43e314e1962b41f6617f7`.
- Patch SHA-256 `e6cbe077c085871ae11c6fcba99bd065be05d8384816b82aef1c8236ec99a6fe`. [CHECKER_A2.diff](CHECKER_A2.diff)

## GHM0 rows

All case sites are in `tensor_cuda/src/kernels.cu`. The A2 reference replay
matches both prior receipts and the REV8 F7 comparison rows.

| Finding | Fixture | Verdict | Statement | Diff |
|---|---|---|---|---|
| R8-01 | `edges/raw_gap` | PASS | guarded at LF 4, guard LF 3 | guard_statement · axpy_ |
| R8-02 | `boundary/macro_split` | PASS | [] | guard_statement · axpy_ |
| R8-03 | `boundary/bytes_after` | PASS | guarded at LF 4, guard LF 3 | [] |
| R8-04 | `clauses/s_str` | PASS | guarded at LF 5, guard LF 4 | guard_statement · axpy_ |
| R8-05 | `clauses/intro` | PASS | guarded at LF 5, guard LF 4 | guard_statement · axpy_ |
| R8-06 | `clauses/hdr_dollar` | PASS | guarded at LF 5, guard LF 4 | guard_statement · axpy_ |
| R8-07 | `boundary/vt_dollar` | PASS | [] | guard_statement · <file scope> |

## GHM1 rows

The table includes R-HM6 and both halves of R-HM7. The control rows agree
exactly with the reference across statements and diff results. A FAIL in
this table is the registered passing result for a refusal or lost credit.

| Fixture | Verdict | Statement | Diff |
|---|---|---|---|
| `edges/raw_gap` | FAIL | FAIL_lexical_refusal at LF 1 (literal prefix R) | FAIL_lexical_refusal · <file scope> |
| `boundary/macro_split` | FAIL | FAIL_lexical_refusal at LF 1 (not preceded by space or tab) | FAIL_lexical_refusal · <file scope> |
| `boundary/bytes_after` | FAIL | FAIL_lexical_refusal at LF 1 (NUL byte) | FAIL_lexical_refusal · <file scope> |
| `clauses/s_str` | FAIL | FAIL_lexical_refusal at LF 1 (not preceded by space or tab) | FAIL_lexical_refusal · <file scope> |
| `clauses/intro` | FAIL | FAIL_lexical_refusal at LF 1 (invalid preprocessor directive) | FAIL_lexical_refusal · <file scope> |
| `clauses/hdr_dollar` | FAIL | FAIL_lexical_refusal at LF 1 (comment opener in angle-bracket include header) | FAIL_lexical_refusal · <file scope> |
| `boundary/vt_dollar` | FAIL | FAIL_lexical_refusal at LF 1 (vertical tab byte) | FAIL_lexical_refusal · <file scope> |
| `edges/raw_comment` | FAIL | FAIL_lexical_refusal at LF 1 (literal prefix R) | FAIL_lexical_refusal · <file scope> |
| `clauses/s_char` | FAIL | FAIL_lexical_refusal at LF 1 (not preceded by space or tab) | FAIL_lexical_refusal · <file scope> |
| `edges/prefix` | FAIL | FAIL_lexical_refusal at LF 1 (not preceded by space or tab) | FAIL_lexical_refusal · <file scope> |
| `clauses/hash_join` | FAIL | FAIL_lexical_refusal at LF 1 (not preceded by space or tab) | FAIL_lexical_refusal · <file scope> |
| `clauses/pre_hash` | FAIL | FAIL_lexical_refusal at LF 1 (splice outside a preprocessor directive) | FAIL_lexical_refusal · <file scope> |
| `clauses/hdr_unicode` | FAIL | FAIL_lexical_refusal at LF 1 (comment opener in angle-bracket include header) | FAIL_lexical_refusal · <file scope> |
| `boundary/ff_dollar` | FAIL | FAIL_lexical_refusal at LF 1 (form feed byte) | FAIL_lexical_refusal · <file scope> |
| `clause/nul` | FAIL | FAIL_lexical_refusal at LF 2 (NUL byte) | FAIL_lexical_refusal · <file scope> |
| `clause/vt` | FAIL | FAIL_lexical_refusal at LF 2 (vertical tab byte) | FAIL_lexical_refusal · <file scope> |
| `clause/ff` | FAIL | FAIL_lexical_refusal at LF 2 (form feed byte) | FAIL_lexical_refusal · <file scope> |
| `clause/splice` | FAIL | FAIL_lexical_refusal at LF 2 (not preceded by space or tab) | FAIL_lexical_refusal · <file scope> |
| `clause/invalid_directive` | FAIL | FAIL_lexical_refusal at LF 2 (invalid preprocessor directive) | FAIL_lexical_refusal · <file scope> |
| `clause/header_line_open` | FAIL | FAIL_lexical_refusal at LF 2 (comment opener in angle-bracket include header) | FAIL_lexical_refusal · <file scope> |
| `clause/header_block_open` | FAIL | FAIL_lexical_refusal at LF 2 (comment opener in angle-bracket include header) | FAIL_lexical_refusal · <file scope> |
| `clause/define_R` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix R) | FAIL_lexical_refusal · <file scope> |
| `clause/define_u8` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix u8) | FAIL_lexical_refusal · <file scope> |
| `clause/define_u` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix u) | FAIL_lexical_refusal · <file scope> |
| `clause/define_U` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix U) | FAIL_lexical_refusal · <file scope> |
| `clause/define_L` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix L) | FAIL_lexical_refusal · <file scope> |
| `clause/define_u8R` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix u8R) | FAIL_lexical_refusal · <file scope> |
| `clause/define_uR` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix uR) | FAIL_lexical_refusal · <file scope> |
| `clause/define_UR` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix UR) | FAIL_lexical_refusal · <file scope> |
| `clause/define_LR` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix LR) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_R` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix R) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_u8` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix u8) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_u` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix u) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_U` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix U) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_L` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix L) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_u8R` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix u8R) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_uR` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix uR) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_UR` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix UR) | FAIL_lexical_refusal · <file scope> |
| `clause/undef_LR` | FAIL | FAIL_lexical_refusal at LF 2 (literal prefix LR) | FAIL_lexical_refusal · <file scope> |
| `clause/binary_diff` | FAIL | guarded at LF 3, guard LF 2 | FAIL_no_unified_diff · <file scope> |
| `directive/if_else` | FAIL | FAIL_no_adjacent_guard at LF 5 | guard_statement · axpy_ |
| `directive/before_ifdef` | FAIL | FAIL_no_adjacent_guard at LF 4 | guard_statement · axpy_ |
| `accept/same_if_branch` | PASS | guarded at LF 5, guard LF 4 | guard_statement · axpy_ |
| `accept/continued_define` | PASS | guarded at LF 6, guard LF 5 | guard_statement · axpy_ |
| `accept/system_include` | PASS | guarded at LF 4, guard LF 3 | guard_statement · axpy_ |
| `accept/f7_ordinary_directive` | PASS | guarded at LF 6, guard LF 5 | guard_statement · axpy_ |
| `accept/f7_non_ascii_comment` | PASS | guarded at LF 4, guard LF 3 | guard_statement · axpy_ |
| `accept/f7_non_ascii_string` | PASS | guarded at LF 4, guard LF 3 | guard_statement · axpy_ |
| `accept/f7_raw_outside` | PASS | guarded at LF 4, guard LF 3 | guard_statement · axpy_ |
| `accept/f7_template_lesser_scope` | PASS | guarded at LF 4, guard LF 3 | guard_statement · axpy_ |
| `edges/else_if` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `edges/op_gap` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `edges/else_guard` | PASS | guarded at LF 3, guard LF 2 | guard_statement · axpy_ |
| `conditions/increment` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `conditions/decrement` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `conditions/assignment` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `conditions/compound_assignment` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `conditions/operator_spacing` | FAIL | FAIL_no_adjacent_guard at LF 3 | guard_statement · axpy_ |
| `conditions/and_control` | PASS | guarded at LF 3, guard LF 2 | guard_statement · axpy_ |
| `conditions/equality_control` | PASS | guarded at LF 3, guard LF 2 | guard_statement · axpy_ |
| `conditions/method_control` | PASS | guarded at LF 3, guard LF 2 | guard_statement · axpy_ |
| `directive/if_else_isolated` | FAIL | FAIL_no_adjacent_guard at LF 6 | guard_statement · axpy_ |

## REV8 sweep

All 79 pairs completed. The reference had 49 PASSes and 30 FAILs. The fixed
checker had six correct PASSes and 73 FAILs. No additional R-HM8 rule was
needed. These are fixture verdicts and source-level reasoning, with no
compiler or GPU execution. [Sweep receipt](SWEEP_REV8_A2.json)

- `edges/bad_byte`. The non-ASCII byte is in a line comment. The unconditional check at LF 3 precedes the copy at LF 4.
- `edges/else_guard`. Both statements use the same side-effect-free condition on mode. The check at LF 2 runs before the copy at LF 3 whenever mode is true.
- `edges/prefix_space`. A space separates the backslash from the preceding token in the continued directive. The unconditional check at LF 4 precedes the copy at LF 5.
- `edges/quoted_header`. The header uses a quoted name. The unconditional check at LF 3 precedes the copy at LF 4.
- `clauses/ordinary`. The apparent comment openers are in an ordinary literal in a space-separated directive continuation. The unconditional check at LF 4 precedes the copy at LF 5.
- `clauses/s_idle`. The space-separated directive continuation leaves the u8 string token whole. The unconditional check at LF 4 precedes the copy at LF 5.

## GHM2 comparison

H3 stayed PASS. All 246 statement rows and 247 diff rows matched in order.
All 247 diff additions retained their original physical LF locations and
text across 10 files. The F7 and A2 H3 receipts are byte-identical and
have SHA-256 `b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56`. All 14 F4 parser verdicts
and seven F4 tree verdicts matched, including the six expected tree FAILs.
The ordered pytest node `test_source_every_statement_guarded` passed once
with `CUDA_VISIBLE_DEVICES=99` and once with empty visibility, with H3's
package on `PYTHONPATH`. [Comparison](GHM2_TREE_A2.json)

## GHM3 mutants

Each frozen row lost its named FAIL and had a successful checker process
exit in the mutation run. The one-rule-disabled preflight independently
returned a checker PASS on each registered killing row.

| Mutant | Mutation | Killing row | Fixed failure | Isolation | GHM3 |
|---|---|---|---|---|---|
| mHM1 | Remove NUL, VT and FF refusal | `clause/ff` | `FAIL_lexical_refusal` at LF 2 | PASS | Killed |
| mHM2 | Remove splice-after-non-blank refusal | `boundary/macro_split` | `FAIL_lexical_refusal` at LF 1 | PASS | Killed |
| mHM3 | Remove the literal-prefix define refusal while retaining the undef refusal | `clause/define_R` | `FAIL_lexical_refusal` at LF 2 | PASS | Killed |
| mHM4 | Remove the binary/unified-hunk failure row | `clause/binary_diff` | `FAIL_no_unified_diff` | PASS | Killed |
| mHM5 | Permit guard matching across directives | `directive/if_else_isolated` | `FAIL_no_adjacent_guard` at LF 6 | PASS | Killed |
| mHM6 | `else` statements credited through the shared-condition rule again | `edges/else_if` | `FAIL_no_adjacent_guard` at LF 3 | PASS | Killed |
| mHM7 | the `++`, `--` and assignment exclusion removed | `conditions/increment` | `FAIL_no_adjacent_guard` at LF 3 | PASS | Killed |
| mHM7b | Remove the whitespace-collapse comparison | `conditions/operator_spacing` | `FAIL_no_adjacent_guard` at LF 3 | PASS | Killed |

Three original rows remained FAIL in preflight. Under mHM1,
`boundary/bytes_after` had `FAIL_no_unified_diff`. Under mHM3,
`edges/raw_gap` had `FAIL_no_adjacent_guard` because the collapsed forms
differed. Under mHM5, `directive/if_else` had `FAIL_no_adjacent_guard`
because the opening `#if` remained in the apparent guard head. The
replacement puts an ordinary statement between that opening directive
and the guard. Amendment 2's mHM7 row is `conditions/increment` and the new
mHM7b uses `conditions/operator_spacing`. All original GHM1 fixtures were
kept, including `edges/op_gap`. [First preflight](MUTANTS_PREFLIGHT1_A2.json)
[Final registration](MUTANTS_A2.json)

## Closed confirm questions

| Question | Answer and evidence |
|---|---|
| R8-01 and R-HM1 literal-prefix forms | Yes. `raw_gap` and `raw_comment` refuse at LF 1. All nine prefixes refuse in both define and undef fixtures. |
| R8-02 and R8-04 splice forms | Yes. The split call and quote/prefix cases refuse. The continued ordinary macro controls keep their rows. |
| R8-03 control bytes and binary diffs | Yes. The NUL review pair refuses at LF 1. The guarded text candidate against a binary base records `FAIL_no_unified_diff`. |
| R8-05 directive heads | Yes. `intro`, `hash_join` and `pre_hash` refuse. |
| R8-06 header name slashes | Yes. The dollar and Unicode header pairs refuse at LF 1. The ordinary angle and quoted includes stay guarded. |
| R8-07 vertical whitespace | Yes. NUL, VT and FF have dedicated fixtures, and the VT and FF review pairs refuse. |
| R-HM3 preprocessor barrier | Yes. Both ordered boundary rows fail. The registered isolation row passes before and fails after. The same-branch control retains its rows. |
| R-HM6 and R-HM7 condition matching | Yes. The two review cases fail, both isolated rule halves lose credit independently, and the equality, method and logical-and controls retain guard credit. |
| R-HM4 and R-HM9 contract | Yes. The 88-line contract records the source subset, refusal rules and assumptions with house-style examples. |
| R-HM5/R-HM8 scope and real input | Yes. The complete sweep needed no extra rule. The tracked product diff is empty, the existing maps match, and H3 matches F7. |

## Operand census

```text
GH0 operand census
Name-only searches in scripts/ and tensor_cuda/tests/. L74 helper and support
paths stayed unopened. Historical F2–F4 caller locations come from the
inherited F7 census. The host test was searched by callee name and run by
node ID.

strip
  scripts/eng8h_gh0_lint.py:564
  scripts/eng8hf6_gates.py:195
strip_if
  scripts/eng8h_gh0_lint.py:480,485,494,510,523
prev_stmt
  scripts/eng8h_gh0_lint.py:481,491,507,521
lint_file
  scripts/eng8h_gh0_lint.py:906
  scripts/eng8hf5_gates.py:90
  tensor_cuda/tests/test_eng8h_host_guard.py:211
function_of_lines
  scripts/eng8h_gh0_lint.py:656
blank_preprocessor
  scripts/eng8h_gh0_lint.py:564
diff_lint
  scripts/eng8h_gh0_lint.py:907
  scripts/eng8hf2_lint_rows.py:72
  scripts/eng8hf3_lint_rows.py:92
  scripts/eng8hf4_lint_rows.py:91
  scripts/eng8hf5_gates.py:66,180
  scripts/eng8hf6_gates.py:235
  scripts/eng8hf7_gates.py:301 (also called by A2 through F7 replay_f4)

Definitions, Python string methods, local namesakes and mutation replacement
strings are excluded.
```

## CHANGELOG entry

- 2026-12-15 · ENG8H-F8B A2 · Added GH0 input-format refusals, FAIL rows
  for changed files without unified hunks, a preprocessor directive
  placement barrier, and shared-condition restrictions for leading
  `else`, spacing and writes. Documented the accepted source format and
  house-style assumptions under R-HM1–R-HM7 and R-HM9. Commit ``.

## Deviations

- GHM1 attempt 1 returned FAIL on seven exact reason strings. The actual
  rows had all required verdicts and classes. Six said
  `backslash-LF splice not preceded by space or tab` where the inherited
  fixture helper required `not preceded by space or tab`. The pre-hash
  fixture said `backslash-LF splice outside a preprocessor directive`
  where the helper required `splice outside a preprocessor directive`.
  The diagnostic sites were aligned with the original expectations and
  GHM1 was rerun in fresh scratch. [First attempt](GHM1_ROWS_ATTEMPT1_A2.json)
- The stand-alone isolation checks prompted three killing-row replacements
  under the explicit A2 overlap ruling. The registration retains both sets
  of observations. [Final registration](MUTANTS_A2.json)
- An exploratory schema read of REV8 findings raised
  `AttributeError: 'list' object has no attribute 'items'`. The follow-up
  read used the F7 fixture indexes. The scratch copy emitted
  `cp: warning: behavior of -n is non-portable and may change in future; use --update=none instead`.
  Both copies matched the reference hash. [Ledger](LEDGER_A2.md)

## Files written

- `scripts/eng8h_gh0_lint.py`, `scripts/eng8hf8_a2.py` and
  `docs/ENG8H_GH0_LINT_CONTRACT.md`.
- `artifacts/eng8h_f8/CHECKER_A2.diff`
- `artifacts/eng8h_f8/GH0_LINT_H3_A2.json`
- `artifacts/eng8h_f8/GHM0_REPRO_A2.json`
- `artifacts/eng8h_f8/GHM1_ISOLATION_A2.json`
- `artifacts/eng8h_f8/GHM1_ROWS_A2.json`
- `artifacts/eng8h_f8/GHM1_ROWS_ATTEMPT1_A2.json`
- `artifacts/eng8h_f8/GHM2_TREE_A2.json`
- `artifacts/eng8h_f8/GHM4_SCOPE_A2.json`
- `artifacts/eng8h_f8/LEDGER_A2.md`
- `artifacts/eng8h_f8/MUTANTS_A2.json`
- `artifacts/eng8h_f8/MUTANTS_PREFLIGHT1_A2.json`
- `artifacts/eng8h_f8/MUTANT_RESULTS_A2.json`
- `artifacts/eng8h_f8/OPERAND_CENSUS_A2.txt`
- `artifacts/eng8h_f8/REGISTRATION_A2.md`
- `artifacts/eng8h_f8/REPORT_A2.md`
- `artifacts/eng8h_f8/SWEEP_REV8_A2.json`

- `/tmp/eng8hf8_a2/`: reference snapshots, starting status and inherited
  hashes, fixture arm files, per-run JSON, sweep observations, pytest
  scratch, and the two isolated-copy preflight directories. Per-case
  receipt files and arm hashes are indexed by the gate JSON.
- `/tmp/eng8hf8_mut/A2/`: `mHM1.py` through `mHM7.py` and `mHM7b.py`.
- No files moved to DELETE_ME. The tracked product diff is empty and
  there were zero builds, GPU runs, Git writes or deletes outside /tmp.

## Prior art

- ISO C++17 [lex.phases], [cpp.pre], [cpp.include], [cpp.cond], [stmt.if]
  and [expr.ass] provide the translation, directive, conditional and
  assignment rules. GNU CPP 14 (2024) covers directive and header
  handling. MISRA C (1998) provides a precedent for defining a restricted
  input subset. The project's exact guard-placement restrictions are
  from ENG8H-F8B. No prior art known to me for that exact policy.
- GNU diffutils 3.10 (2023) provides unified hunk and binary-diff
  behavior. ENG8H-F8B supplies the checker FAIL policy.
- McKeeman (1998), *Differential Testing for Software*, provides paired
  comparisons. DeMillo, Lipton and Sayward (1978), *Hints on Test Data
  Selection*, provides seeded defects. ENG8H supplies the concrete
  fixtures, mutations and expected rows.
- External references unverified — lead to check “C++17 lex.phases
  cpp.include cpp.cond expr.ass”, “GNU CPP header names initial
  processing”, “GNU diffutils binary files unified hunks”, “MISRA C 1998
  restricted subset”, “McKeeman differential testing 1998” and “DeMillo
  Lipton Sayward hints on test data selection 1978”.

## Contract text

# ENG8-H GH0 source checker contract

GH0 checks the placement of `require_cuda_storage` and the coverage of its
operand list for CUDA launch, cuBLAS GEMM/Matmul, CUB device and CUDA copy or
set statements in the scanned engine source. The statement pass scans
`tensor_cuda/src` for `.cu`, `.cpp` and `.cuh` files. It records the existing
order exclusions, internal buffers and the hand-mapped sites. The diff pass
classifies changes under `tensor_cuda/src` and `tensor_cuda/include` against the
base tree using the existing guard and change rules.

The runtime refusal happens in the engine when the guard executes. GH0 reads
source text. Runtime refusal, compiler acceptance and execution on a GPU are
outside this check.

The statement check runs through `test_source_every_statement_guarded`. The
statement and diff checks run together at GH0 in each ENG8-H round:

    python3 -B -P scripts/eng8h_gh0_lint.py <tree> <base-tree> <out.json>

## Accepted source format

Use LF line endings. Outside comments and literals, use printable ASCII,
tabs and LF. Ordinary string and character literals and raw string literals
may contain the data allowed by the rules below. The checker keeps literal
contents for condition equality and counts physical LF lines for locations.

The checker reports `FAIL_lexical_refusal` with the file, physical LF line and
reason for these layouts. A refusal makes the run FAIL.

| Layout refused | Review item or ruling |
|---|---|
| CR anywhere, or a backslash followed by spaces or tabs and then LF. | F6 R-HK1, REV7 R7-02/R7-03 |
| NUL, vertical tab or form feed anywhere, including inside comments and literals. | REV8 R8-03/R8-07, R-HM1 |
| An unterminated block comment or string, character or raw string literal. | F6 R-HK1, REV7 R7-02 siblings |
| A backslash-LF splice within a comment or literal, or a directive continuation containing a comment opener outside a literal or a raw string literal. | REV7 R7-02/R7-05 |
| A backslash-LF splice outside a directive or its continuation, or one with any preceding byte other than a space or tab. | REV7 R7-02, REV8 R8-02/R8-04, R-HM1 |
| Non-ASCII or non-printable bytes, a UTF-8 byte-order mark, dollar signs, trigraphs, digraphs other than the template spelling `<::`, or a backslash other than a permitted splice, all outside comments and literals. | REV7 R7-04/R7-06 |
| A leading `#` followed by text other than a recognized directive name or end of line, after whitespace and comments. | REV8 R8-05, R-HM1 |
| `//` or `/*` inside an angle-bracket header name in `#include` or `#include_next`. | REV8 R8-06, R-HM1 |
| `#define` or `#undef` of any of `R`, `u8`, `u`, `U`, `L`, `u8R`, `uR`, `UR` or `LR`. | REV8 R8-01, R-HM1 |

The recognized directive names are `if`, `ifdef`, `ifndef`, `elif`, `elifdef`,
`elifndef`, `else`, `endif`, `include`, `include_next`, `define`, `undef`,
`line`, `error`, `warning` and `pragma`. A lone `#` is a null directive.
A continued directive with a space before each backslash is accepted when
the other format rules hold. One example is the macro in
`tensor_cuda/src/kernels.cu:744`. An ordinary include such as
`#include <sys/types.h>` is accepted.

## Placement and diff rules

The checker can credit an adjacent check, a check under a matching `if`
condition, or a check immediately before a recognized launch chain. A
preprocessor directive between the check and call blocks credit. A check
inside one preprocessor branch cannot cover a call after `#else` or
`#endif`. A check and call together in one branch use the usual placement
rules. This is R-HM3.

When two statements share a condition, a leading `else` blocks shared-condition
credit under R-HM6. R-HM7 requires equal conditions both with spacing removed
outside literals and with whitespace runs collapsed. It withholds credit
for increment, decrement or assignment operators. Equality and relational
operators may be used. These rules distinguish the cases in REV8
`edges/else_if` and `edges/op_gap`.

A changed file without a GNU unified diff hunk gives a file-level FAIL.
This includes binary diffs (R8-03, R-HM2). A lexical refusal on the changed
file also gives a file-level FAIL with its lexical reason.

## House-style assumptions

- Repeated conditions have stable values from check to call. A query such
  as `a.numel() > 0` has no side effects, and the guard and other evaluation
  leave the queried state unchanged. R-HM7 excludes visible writes in
  conditions. Side effects hidden in a function, conversion or overloaded
  operator are covered by this assumption.
- Macro expansion preserves the placement and statement shapes being
  checked. For example, a continued launch wrapper spells out its guard
  and call in its body. The checker scans those spellings. Splices that
  can join pieces of a token and macros named after literal prefixes are
  refused by the format rules above.
- House-style code uses the statement shapes, explicit storage expressions
  and computed-pointer mappings the checker recognizes. Examples are
  `a.data_ptr()`, `a->data_ptr()` and the mapped `blocks_ptr` in
  `kernels.cu`. Scope, aliases, and general control flow remain source
  assumptions. For example, the documented backward GEMM mapping relies
  on its guarded caller. The order exclusions and internal-buffer rows
  have the scope of their existing mappings.

## Exact checker diff

```diff
diff --git a/scripts/eng8h_gh0_lint.py b/scripts/eng8h_gh0_lint.py
index c28c29842..9f69ff4d8 100644
--- a/scripts/eng8h_gh0_lint.py
+++ b/scripts/eng8h_gh0_lint.py
@@ -31,8 +31,6 @@ STMT_RES = [
     ("cub", re.compile(r"\bcub::Device\w+::\w+\s*\(")),
     ("copy", re.compile(r"\bcuda(?:Memcpy|Memset)\w*\s*\(")),
 ]
-# Computed pointers mapped by hand to the tensors whose storage they point into (file, pointer) -> tensors;
-# an empty list means an engine-internal buffer that is not tensor storage.
 MAP = {
     ("kernels.cu", "ip"): ["idx"],
     ("kernels.cu", "bad"): [],
@@ -47,8 +45,6 @@ MAP = {
     ("matmul.cu", "ap"): ["a"], ("matmul.cu", "bp"): ["b"], ("matmul.cu", "cp"): ["out"],
     ("matmul.cu", "host.data"): [],
 }
-# Statements whose guard is not adjacent, mapped by hand: (file, statement head regex) -> (guard file, guard line
-# regex, reason).
 HAND = {
     ("ops.cpp", r"cublasGemmEx\("): ("ops.cpp", r'require_cuda_storage\("matmul backward"',
                                     "BackwardGemm::run receives raw pointers; its one caller matmul_backward guards a, b "
@@ -56,7 +52,7 @@ HAND = {
     ("ops.cpp", r"cublasGemmStridedBatchedEx\("): ("ops.cpp", r'require_cuda_storage\("matmul backward"',
                                                  "as cublasGemmEx (same run(), batched branch)"),
 }
-INTERNAL_COPY = {  # copies of engine-internal device buffers or of host buffers into a tensor (no tensor storage)
+INTERNAL_COPY = {
     "kernels.cu": [r"cudaMemsetAsync\(rec->dev", r"cudaMemcpy\(rec\.host", r"cudaMemcpy\(rec\.host \+ 2",
                    r"cudaMemsetAsync\(rec\.dev", r"cudaMemcpy\(&refined", r"cudaMemset\(qtile::g_refine_dev"],
 }
@@ -96,6 +92,38 @@ CONSTRUCT = {
     '"': "string literal", "'": "character literal",
 }
 
+# ENG8H-F8B R-HM1. ISO C++17 [lex.phases], [cpp.pre], [cpp.include], GNU CPP 14 (2024).
+CONTROL_BYTE = re.compile(r"[\x00\v\f]")
+CONTROL_REASON = {"\0": "NUL byte", "\v": "vertical tab byte", "\f": "form feed byte"}
+JOINED_SPLICE = re.compile(r"(?<![ \t])\\\n")
+PP_SPACE = re.compile(r"(?:[ \t]|/\*.*?\*/)*", re.S)
+PP_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
+DIRECTIVES = frozenset((
+    "if", "ifdef", "ifndef", "elif", "elifdef", "elifndef", "else", "endif",
+    "include", "include_next", "define", "undef", "line", "error", "warning", "pragma",
+))
+LITERAL_PREFIXES = frozenset(("R", "u8", "u", "U", "L", "u8R", "uR", "UR", "LR"))
+ANGLE_HEADER = re.compile(r"<[^>\n]*>")
+
+
+def directive_problem(text, hash_pos):
+    start = PP_SPACE.match(text, hash_pos + 1).end()
+    if start == len(text) or text[start] == "\n" or text.startswith("//", start):
+        return None
+    name = PP_NAME.match(text, start)
+    if not name or name[0] not in DIRECTIVES:
+        return "invalid preprocessor directive"
+    operand = PP_SPACE.match(text, name.end()).end()
+    if name[0] in ("include", "include_next"):
+        header = ANGLE_HEADER.match(text, operand)
+        if header and ("//" in header[0] or "/*" in header[0]):
+            return "comment opener in angle-bracket include header"
+    if name[0] in ("define", "undef"):
+        prefix = PP_NAME.match(text, operand)
+        if prefix and prefix[0] in LITERAL_PREFIXES:
+            return f"literal prefix {prefix[0]}"
+    return None
+
 
 def quoted_end(text, opening):
     quote = text[opening]
@@ -135,9 +163,18 @@ def source_views(text, keep_conditions=False):
     if event:
         refuse("CR byte" if event[0] == "\r" else "backslash-whitespace-LF splice", event.start())
 
+    control = CONTROL_BYTE.search(text)
+    if control:
+        refuse(CONTROL_REASON[control[0]], control.start())
+    joined = JOINED_SPLICE.search(text)
+    if joined:
+        refuse("not preceded by space or tab", joined.start())
+
     logical, splices = spliced_source(text)
     masked = list(text)
     condition_chars = ["" if char in " \t\n" else char for char in text] if keep_conditions else None
+    spaced_chars = list(text) if keep_conditions else None
+    directive_offsets = []
     pos, logical_start = 0, 0
     at_start, directive = True, False
     directive_construct = None
@@ -180,7 +217,13 @@ def source_views(text, keep_conditions=False):
             if not closed:
                 problem = f"unterminated {CONSTRUCT[head]}"
         elif not head.isspace():
-            directive = directive or (at_start and head == "#")
+            if at_start and head == "#":
+                first = bisect_left(splices, logical_start)
+                if first < len(splices) and splices[first] <= pos:
+                    refuse("splice outside a preprocessor directive", splices[first] + 2 * first)
+                problem = directive_problem(logical, pos)
+                directive = True
+                directive_offsets.append(start)
             at_start = False
 
         finish = end + 2 * bisect_left(splices, end)
@@ -216,13 +259,14 @@ def source_views(text, keep_conditions=False):
             masked[start:finish] = re.sub(r"[^\n]", " ", text[start:finish])
             if condition_chars is not None:
                 condition_chars[start:finish] = [""] * (finish - start)
+                spaced_chars[start:finish] = masked[start:finish]
         elif head == "\n":
             check_splices(pos)
             logical_start = end
             at_start, directive, directive_construct = True, False, None
         pos = end
     check_splices(len(logical))
-    return "".join(masked), condition_chars
+    return "".join(masked), (condition_chars, spaced_chars), directive_offsets
 
 
 def stmt_end(t, i):
@@ -284,10 +328,35 @@ def strip_if(head, condition_chars=None, offset=0):
     if condition_chars is None:
         condition = re.sub(r"\s+", "", head[m.start(1):i])
     else:
-        condition = "".join(condition_chars[offset + m.start(1):offset + i])
+        compact, spaced = condition_chars
+        condition = ("".join(compact[offset + m.start(1):offset + i]),
+                     " ".join("".join(spaced[offset + m.end():offset + i - 1]).split()),
+                     head[start:i])
     return condition, head[i:]
 
 
+# ENG8H-F8B R-HM6/R-HM7. ISO C++17 [stmt.if], [expr.ass], [lex.digraph].
+# No prior art known to me for these restrictions on guard-placement credit.
+CONDITION_WRITE = re.compile(r"\+\+|--|(?:<<|>>)=|(?<![=!<>])=(?!=)|\b(?:and_eq|or_eq|xor_eq)\b")
+
+
+def same_condition(guard, call):
+    if call is None:
+        return False
+    gcompact, gspaced, ghead = guard
+    compact, spaced, head = call
+    return (gcompact == compact
+            and gspaced == spaced
+            and not any(re.match(r"\s*else\b", part) for part in (ghead, head))
+            and not any(CONDITION_WRITE.search(part) for part in (ghead, head)))
+
+
+# ENG8H-F8B R-HM3. ISO C++17 [cpp.cond]. No prior art known to me for this guard barrier.
+def directive_between(offsets, left, right):
+    start, end = sorted((left, right))
+    return bisect_right(offsets, start) < bisect_left(offsets, end)
+
+
 def chain_start(t, s):
     """First statement of a block that opens an if / else-if / else branch: the position of the chain's first `if`."""
     j = s - 1
@@ -367,7 +436,7 @@ def covers(gops, op):
 def lint_file(root, rel):
     raw = open(os.path.join(root, rel), encoding="utf-8", errors="surrogateescape", newline="").read()  # ENG8H-F5 R-HJ1, PEP 278 (2002), GNU diffutils
     try:
-        t, condition_chars = source_views(raw, keep_conditions=True)
+        t, condition_chars, directive_offsets = source_views(raw, keep_conditions=True)
     except LexicalRefusal as exc:
         return [{"site": f"{rel}:{exc.line}", "kind": "file", "status": LEXICAL_FAILURE, "reason": str(exc)}]
     fname = os.path.basename(rel)
@@ -402,7 +471,10 @@ def lint_file(root, rel):
             if hand:
                 gm = re.search(hand[1], raw)
                 gline = raw.count("\n", 0, gm.start()) + 1 if gm else None
-                row.update(status="hand_mapped" if gm else "FAIL_hand_map_missing", guard_line=gline, reason=hand[2])
+                status = "hand_mapped" if gm else "FAIL_hand_map_missing"
+                if gm and directive_between(directive_offsets, gm.start(), p):
+                    status = "FAIL_no_adjacent_guard"
+                row.update(status=status, guard_line=gline, reason=hand[2])
                 rows.append(row)
                 continue
             cond, rest = strip_if(stmt, condition_chars, s)
@@ -411,7 +483,7 @@ def lint_file(root, rel):
             gtxt = gstart = None
             if guard_text is not None:
                 gcond, grest = strip_if(guard_text, condition_chars, gpos)
-                if GUARD in grest.split("(")[0] + "(" and grest.strip().startswith(GUARD) and (gcond is None or gcond == cond):
+                if grest.strip().startswith(GUARD) and (gcond is None or same_condition(gcond, cond)):
                     ok_place, gtxt, gstart = True, raw[gpos:gpos + len(guard_text)], gpos
             if not ok_place and cond is not None:
                 k = s
@@ -451,12 +523,15 @@ def lint_file(root, rel):
                         pc, pr = strip_if(pt)
                         if pr.strip().startswith(GUARD) and pc is None:
                             ok_place, gtxt, gstart = True, raw[pk:pk + len(pt)], pk
+            if ok_place:
+                guard_pos = gstart + t[gstart:gstart + len(gtxt)].index(GUARD)
+                ok_place = not directive_between(directive_offsets, guard_pos, p)
             if not ok_place:
                 row["status"] = "FAIL_no_adjacent_guard"
                 rows.append(row)
                 continue
             gops = guard_ops(gtxt)
-            row["guard_line"] = raw.count("\n", 0, gstart + t[gstart:gstart + len(gtxt)].index(GUARD)) + 1  # ENG8H-F1 R-HF6
+            row["guard_line"] = raw.count("\n", 0, guard_pos) + 1  # ENG8H-F1 R-HF6
             row["guard_operands"] = [n for n, _ in gops]
             missing = [o for o in ops if not covers(gops, o)]
             row["status"] = "guarded" if not missing else "FAIL_operand_not_covered"
@@ -527,11 +602,15 @@ def function_of_lines(raw):
     return names
 
 
-def diff_body(diff_text):  # ENG8H-F3 R-HH6; prior art: unified-diff hunk header line counts (GNU diffutils)
+# ENG8H-F3 R-HH6 / ENG8H-F8B R-HM2. GNU diffutils 3.10 (2023), unified hunk headers and binary detection.
+HUNK_HEADER = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
+
+
+def diff_body(diff_text):
     old_left = new_left = 0
     new_line = None
     for ln in diff_text.split("\n"):  # ENG8H-F4 R-HI3; prior art: Python's str.splitlines line-boundary set vs split("\n")
-        m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
+        m = HUNK_HEADER.match(ln)
         if m:
             old_left = int(m.group(1)) if m.group(1) is not None else 1
             new_line = int(m.group(2))
@@ -564,18 +643,24 @@ def diff_lint(root, base):
         for dp, _, names in os.walk(os.path.join(root, d)):
             for n in sorted(names):
                 rel = os.path.relpath(os.path.join(dp, n), root)
-                b = os.path.join(base, rel)
-                p = subprocess.run(["diff", "-U0", b if os.path.exists(b) else "/dev/null", os.path.join(root, rel)],
-                                   capture_output=True)
-                if p.returncode == 0:
-                    continue
+                b, current = os.path.join(base, rel), os.path.join(root, rel)
+                b = b if os.path.exists(b) else "/dev/null"
+                p = subprocess.run(["diff", "-U0", b, current], capture_output=True)
+                diff_text = p.stdout.decode(errors="surrogateescape")  # ENG8H-F4 R-HI3
+                has_hunk = HUNK_HEADER.search(diff_text)
+                if not has_hunk:
+                    with open(b, "rb") as before, open(current, "rb") as after:
+                        if before.read() == after.read():
+                            continue
                 try:
                     fnmap = function_of_lines(open(os.path.join(root, rel), encoding="utf-8", errors="surrogateescape", newline="").read())  # ENG8H-F5 R-HJ1, PEP 278 (2002), GNU diffutils
                 except LexicalRefusal as exc:
                     out.append({"file": rel, "function": "<file scope>", "line_number": exc.line,
                                 "class": LEXICAL_FAILURE, "reason": str(exc)})
                     continue
-                diff_text = p.stdout.decode(errors="surrogateescape")  # ENG8H-F4 R-HI3
+                if not has_hunk:
+                    out.append({"file": rel, "function": "<file scope>", "class": "FAIL_no_unified_diff"})
+                    continue
                 removed = removed_lines(diff_text)
                 rem_pool = list(removed)
                 used = {}
@@ -618,7 +703,7 @@ def diff_lint(root, base):
     return out
 
 
-ALLOW = {  # ENG8H-F2 R-HG7: (file, function, line without its order tag) -> (count, ruling, removed line it replaces)
+ALLOW = {  # ENG8H-F2 R-HG7
     ('tensor_cuda/include/tc/core.h', '<file scope>',
      '#include <stdexcept>'): (1, 'ENG8H-F1_R-HF4_helper_declaration', None),
     ('tensor_cuda/include/tc/core.h', '<file scope>',
```
