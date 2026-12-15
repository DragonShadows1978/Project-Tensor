# ENG8H-REV7 — RED

All four REV6 cases are fixed as ruled. Four new BLOCKING false passes and two MINOR false rejections remain. The simplest false pass needs only two different character constants. The H3 receipts are byte-identical.

## REV6 dispositions

| Item | Result | File:line | F5 → F6 on the original pair |
|---|---|---|---|
| R6-01 | FIXED | scripts/eng8h_gh0_lint.py:133,291,497 | PASS → FAIL, CR byte on LF line 2 in both paths |
| R6-02 | FIXED | scripts/eng8h_gh0_lint.py:133,291,497 | PASS → FAIL, CR byte on LF line 2 in both paths |
| R6-03 | FIXED | scripts/eng8h_gh0_lint.py:133,291,497 | PASS → FAIL, CR byte on LF line 1 in both paths |
| R6-04 | FIXED | scripts/eng8h_gh0_lint.py:133,291,497 | FAIL_no_adjacent_guard → FAIL_lexical_refusal, CR byte on LF line 1 in both paths |

CPU replay of `scope_cr`, `bare_call`, `comment_crlf` and `chain_crlf` in that order. The four pairs match the stored source hashes and both sets of statement, diff and failure rows. See `/tmp/eng8hrev7_scratch/original/R6-0{1,2,3,4}/F6.json:13-28`, `artifacts/eng8h_f6/GHK0_REPRO.json:14-181` and `GHK1_ROWS.json:29-196`. The ruling at `orders/ENG8H_F6_REV6_LINT_LEXER.md:43-61` requires refusal on CRLF, including R6-04.

## New findings by severity

| Severity | ID | File:line | Producing input and result |
|---|---|---|---|
| BLOCKING | R7-01 | scripts/eng8h_gh0_lint.py:145 | `edges1/mode_A` credits a guard for 'A' to a copy for 'B'. |
| BLOCKING | R7-02 | scripts/eng8h_gh0_lint.py:106 | `splice1/continued` opens a raw string inside a continued comment and loses the copy. |
| BLOCKING | R7-03 | scripts/eng8h_gh0_lint.py:135 | `splice1/gnu` misses GCC's backslash-space-LF continuation and loses the copy. |
| BLOCKING | R7-04 | scripts/eng8h_gh0_lint.py:73 | `matrix1/combining` splits an identifier before its final R and loses the copy. |
| MINOR | R7-05 | scripts/eng8h_gh0_lint.py:138 | `edges1/raw_directive` rejects a continued define after a multiline raw string. |
| MINOR | R7-06 | scripts/eng8h_gh0_lint.py:127 | `edges1/bom` rejects a continued define after a UTF-8 byte order mark. |

## Answers

1. **Yes for the four fixtures. No for universal refusal.** On decoded text reaching the lexer, CR forces failure. A continued directive comment can hide an outside splice or an unterminated construct. See `scripts/eng8h_gh0_lint.py:105-142,288-291,489-499,748-751` and R7-02.
2. **Accepted text can disagree with C++ tokenization.** R7-02 through R7-04 expose a raw opener inside comment text or an identifier. The 70 ordinary literal and number controls preserved call offsets and LF positions. Compiler behavior is inferred from language and GNU CPP rules. No compiler was run.
3. **H3 stayed PASS.** All 246 statement rows and 247 diff rows matched, including recorded locations across 10 changed files. LF fixtures did regress. R7-01 through R7-04 changed FAIL to PASS. R7-05 and R7-06 changed PASS to FAIL.
4. **Four blocking false passes and two minor false rejections.** No crash or independent offset or LF numbering error was observed. In R7-02 the copy disappears and the added guard is attributed to file scope.

## Producing inputs and evidence

Paths in the table are under `/tmp/eng8hrev7_scratch/`. Each pair has `{base,new}/tensor_cuda/src/kernels.cu` and `{F5,F6}.json`. Each primary candidate adds one guard. `findings.json` embeds exact candidate text and the line to omit for the base. Judgments about C++ below are reasoning. Verdicts, masks and rows are CPU observations. Line references without a filename refer to `scripts/eng8h_gh0_lint.py`.

**R7-01.** The added guard is on line 2. At mode B the copy runs alone.

```cpp
if (mode == 'A') require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});
if (mode == 'B') cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice);
```

At 144–146 the new character mask replaces both values by spaces. The existing condition comparison at 207 and 333 now sees two identical conditions. See `edges1/mode_A/masked.txt:2-3`, `F5.json:13,88,96` (FAIL_no_adjacent_guard) and `F6.json:13,76-89` (guarded, guard_line 2, guard_statement). Changing only A to B in `mode_B` passes both. The new character masking causes this regression even though the literal boundaries are correct.

**R7-02.** In `splice1/continued` the first two physical lines form one logical directive. The trailing backslash below immediately precedes LF.

```cpp
#define NOTE 1 // \
R"(
void axpy_(NDArray& param, NDArray& upd, size_t bytes) {
require_cuda_storage("axpy_", {{"param", &param}});
cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice);
}
// )"
```

C++ splices before recognizing comments. The apparent raw opener therefore belongs to the comment. At 105–108 the lexer stops at physical LF. At 135–138 it permits that LF but never resumes the comment. At 115–122 and 145 it masks through line 7. F5 reports missing upd at 5. F6 returns PASS with zero statement rows and one guard_statement under <file scope> (`F5.json:85-111`, `F6.json:11,64-70`, `masked.txt:2-7`). F5's function label was also imprecise. The newly lost failure establishes the regression. The following variants show the reach of the same defect.

- `splice1/split` splits the two slashes around a directive splice. F6 again drops site 5. The manually joined `splice1/joined` fails for missing upd on both versions.
- `splice1/outside` begins with the four lines below. After splicing, the first comment consumes the apparent block opener. The second comment is outside the directive. F6 consumes a fictitious block across LF at 109–114, keeps directive state at 138 and exempts the line 3 splice. It hides site 7. F5 reports missing upd there. `joined_outside` fails on both. `matrix1/splice_control` refuses the outside splice in isolation.

```cpp
#define NOTE 1 // \
/*
// */ \
R"(
```

- `edges1/miss_{block,str,char,raw}` places an unclosed block comment, ordinary string, character or raw literal on line 6 inside the falsely masked span. Each gives PASS, no statements and one guard_statement. `matrix1/unclosed` shows the direct refusal gap when a directive splice creates a block opener. Both versions PASS there. Conversely a split closer in `edges1/comment_close` or a split line comment before a quote in `matrix1/split_quote` changes F5 PASS to a spurious F6 refusal. These are variants of the same physical-line processing defect.

**R7-03.** In `splice1/gnu` replace the first line of the continued example with bytes `2f 2f 20 5c 20 0a`. GNU CPP accepts whitespace between backslash and LF with a diagnostic. This example depends on that behavior. It does not require a directive. At 135 F6 checks only the immediately preceding character. It sees space, ends the comment, then treats the line 2 opener as raw. F5 reports missing upd at 5. F6 passes with no statement rows (`F5.json:85-111`, `F6.json:11,64-70`). Both fail on `joined_gnu`. This is a compiler-agreement finding separate from the literal backslash-LF rule.

**R7-04.** In `matrix1/combining` the macro name is q, U+0301 COMBINING ACUTE ACCENT, R. Line 1 defines it with an empty replacement. Line 3 uses that identifier immediately before the ordinary string `"(x"`. The following semicolon, partial guard and copy are code. The last quote on line 6 belongs to a line comment. Python's word class at 73 excludes the combining mark, so 72 recognizes the final R and double quote as a raw opener. The mask extends to the comment's closing sequence. See `F5.json:85-111` (missing upd at 5) and `F6.json:11,64-70` (zero statements, PASS). `matrix1/dollar` uses GNU identifier `z$R` and produces the same result. ASCII `qR` fails for missing upd in both. The identifier interpretation assumes C++ Unicode identifier support or GCC dollar identifiers respectively.

**R7-05 and R7-06.** A raw preprocessing token can span physical lines. In `edges1/raw_directive`, the LF inside the token clears the directive flag at 138–139. The splice after the closing quote on line 2 is then refused. In `edges1/bom`, GCC consumes the leading UTF-8 signature. The lexer sets at_start false for U+FEFF before the first # at 127–129. It refuses the line 1 continuation. Each pair has a correctly guarded copy. See each `F5.json:13,76-89` (guarded at 6 and 5 respectively) and `F6.json:13-26` (both rows say backslash-LF splice outside a preprocessor directive).

## Coverage and receipt checks

- All token alternatives consume text, the fallback covers any character and the event scan covers every consumed span. A CR in a span triggers 132–133 or an earlier refusal already stopped the scan. Both catches produce FAIL-prefixed rows. This reasoning assumes a successful source decode. `main` visits selected source suffixes at 737–740. `diff_lint` skips unchanged files at 489–490. The ruling applies to each path that reads a candidate. `scripts/eng8hf6_gates.py:159-199` distinguishes both paths, unchanged source and changed header.
- `matrix.py:27-30` observed 13 pairs of refusals at LF line 2. Lines 31 onward exercise 30 raw strings, 20 ordinary strings, 15 characters and five numbers. Prefixes are empty, u8, u, U and L. Delimiters include empty, 16 characters, slash, slash-star and a double quote. Cases include escaped quotes and backslashes, opposite quotes, comment openers and digit separators. All 70 retained length, LF indices, copy offset, statement line and guarded status. This is finite coverage.
- `review.py:21-41` compared the full H3 bytes, all recorded diff locations and row text, and F4's parser and tree results. See `artifacts/eng8h_f6/GHK2_TREE.json:3-37,38-340`, `GHK2_DIFF_LOCATIONS.json:3-2051` and both `GH0_LINT_H3.json:46,99-3579` and following diff rows. The ordinary diff rows lack a line_number field. The independent location receipt pairs each GNU addition with its text as generated at `scripts/eng8hf6_gates.py:282-307`. The F4 comparison retains 14 parser and 7 tree verdicts including 6 expected tree failures. Only `t_cr_comment_backward` changes failure rows, from two FAIL_unclassified rows to one CR refusal on line 207 (`artifacts/eng8h_f4/LINT_ROWS_H3.json:446-462`, `GHK2_TREE.json:270-284`).
- `GHK0_REPRO.json:2-13`, `GHK1_ROWS.json:2-28,1001-1006`, `MUTANTS.json:5-10`, `MUTANT_RESULTS.json:11,112,179,275` and `GHK4_SCOPE.json:2-20,33-41` record passing gates. All four mutants were killed. mHK4 still yielded PASS with zero statements. The parity requirement caught it. The scope receipt and the reviewed diff show no rule-table change. These are historical receipts.

## Probe ledger

Each shell body ran from the worktree under `TMPDIR=/tmp/eng8hrev7_scratch/ timeout 120s nice -n 19 bash -c '…'`. Each listed command exited 0. Python 3.12.3 and GNU diffutils 3.10. Lint FAIL is a JSON verdict. The Python probes call main and compare its rows against direct calls to both functions at `review.py:42-52`. For a replay choose fresh output directory arguments.

```sh
git --no-optional-locks -C "$PWD" diff 66c996729 7c2cca0a3 -- scripts/eng8h_gh0_lint.py
git --no-optional-locks show 66c996729:scripts/eng8h_gh0_lint.py > "$TMPDIR/before.py"
sha256sum "$TMPDIR/before.py" scripts/eng8h_gh0_lint.py artifacts/eng8h_f{5,6}/GH0_LINT_H3.json
python3 -B -P "$TMPDIR/review.py" original
python3 -B -P "$TMPDIR/edges.py" edges1
python3 -B -P "$TMPDIR/matrix.py" matrix1
python3 -B -P "$TMPDIR/splices.py" splice1
python3 -B -P "$TMPDIR/package.py"
```

The diff adds the lexer and two catches. Hashes match the scope and H3 receipts. Condensed outputs follow. The JSON pairs preserve the row text.

```text
F5    2865a92b51ce235654ce557fb3cfeff457f99abd92e79503885b5ad7428b547b
F6    8143c875eef80beba2838d6907e01fda56571fd0a40bcdd40033706a6c73ef1b
H3 x2 b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56
receipts 12 31 cases; mutants [('mHK1', 'PASS', 1), ('mHK2', 'PASS', 1), ('mHK3', 'FAIL', 1), ('mHK4', 'PASS', 0)]
H3 PASS 246 247 10 files with additions
F4 14 7 6 FAIL; different rows ['t_cr_comment_backward']
original R6-01..04  PASS PASS PASS FAIL -> FAIL_lexical_refusal x2 each at 2 2 1 1
edges1 mode_A        FAIL_no_adjacent_guard 3 -> guarded 3 PASS
edges1 mode_B        guarded 3 PASS -> guarded 3 PASS
edges1 continued_comment split_opener gnu_space miss_*   FAIL_no_adjacent_guard 5 -> PASS []
edges1 dollar combining  FAIL_no_adjacent_guard 3 -> PASS [] (unchanged files)
edges1 ascii         FAIL_no_adjacent_guard 3 both
edges1 raw_directive bom comment_close  PASS -> FAIL_lexical_refusal x2 at 2 1 1
edges1 splice_leak   FAIL_no_adjacent_guard 6 both, no refusal
edges1 split_block   FAIL_unclassified both, no refusal
matrix1 dollar combining   FAIL_operand_not_covered 5 -> PASS []
matrix1 ascii        FAIL_operand_not_covered 5 both
matrix1 leak unclosed PASS both, no refusal
matrix1 splice_control split_quote PASS -> FAIL_lexical_refusal x2 at 1 2
matrix1 ordinary0..12  FAIL_lexical_refusal x2 each at 2 (F6)
70 literal/number probes preserve length, LF positions, call offset and guarded row
splice1 continued split outside gnu FAIL_operand_not_covered 5 5 7 5 -> PASS []
splice1 joined joined_outside joined_gnu FAIL_operand_not_covered 4 5 4 both
package R7-01..06  BLOCKING x4 MINOR x2
```

## Operand census

Name-only grep in `scripts/` and `tensor_cuda/tests/`, excluding prohibited scripts and support paths. The host test was grepped only. F2–F4 references come from `artifacts/eng8h_f6/OPERAND_CENSUS.txt:18-30` and `artifacts/eng8h_rev6/REPORT.md` under Operand census. Definitions, ordinary string methods, local namesakes and the source replacement strings at gates line 334 are omitted.

| Callee | Call sites |
|---|---|
| strip | scripts/eng8h_gh0_lint.py:289,408 and scripts/eng8hf6_gates.py:195 |
| lint_file | scripts/eng8h_gh0_lint.py:740, scripts/eng8hf5_gates.py:90 and tensor_cuda/tests/test_eng8h_host_guard.py:211 |
| function_of_lines | scripts/eng8h_gh0_lint.py:495 |
| blank_preprocessor | scripts/eng8h_gh0_lint.py:408 |
| diff_lint | scripts/eng8h_gh0_lint.py:741, scripts/eng8hf2_lint_rows.py:72, scripts/eng8hf3_lint_rows.py:92, scripts/eng8hf4_lint_rows.py:91, scripts/eng8hf5_gates.py:66,180 and scripts/eng8hf6_gates.py:235 |

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8H_F6_REV6_LINT_LEXER.md`, `scripts/eng8h_gh0_lint.py` (live, baseline and F6 diff), `scripts/eng8hf6_gates.py`.
- `artifacts/eng8h_rev6/{findings.json,REPORT.md}` and `/tmp/eng8hrev6_scratch/{scope_cr,bare_call,comment_crlf,chain_crlf}/{base,new}/tensor_cuda/src/kernels.cu`.
- `artifacts/eng8h_f6/{GHK0_REPRO.json,GHK1_ROWS.json,GHK2_TREE.json,GHK2_DIFF_LOCATIONS.json,GH0_LINT_H3.json,MUTANTS.json,MUTANT_RESULTS.json,GHK4_SCOPE.json,OPERAND_CENSUS.txt}`, `artifacts/eng8h_f5/GH0_LINT_H3.json` and `artifacts/eng8h_f4/LINT_ROWS_H3.json`.
- Census grep only in `scripts/` and `tensor_cuda/tests/`. Additional name hits in `scripts/{eng8h_launch_census,eng8h_suite,eng8h_mutants,bwdf2_make_mutants,bwdf3_census,eng8hf5_gates}.py` and `tensor_cuda/tests/test_eng8h_host_guard.py`.
- Own scripts, candidate pairs, masks and JSON under `/tmp/eng8hrev7_scratch/` and both `artifacts/eng8h_rev7/{REPORT.md,findings.json}`.

## Outside scope

No separate severity for baseline behavior. No compiler, engine import, GPU, tests, live H3 run or mutant rerun. Execution was limited to small lint fixtures and receipt checks as ordered. No product or lint edits, git writes or deletions. The scratch directory remains for reproduction. The only worktree writes are the two review deliverables.

## Prior art

McKeeman, “Differential Testing for Software” (1998), supplied the paired comparison method used in the probe ledger. ISO C++17 [lex.phases], [lex.comment], [lex.name], [lex.pptoken], [lex.ppnumber], [lex.ccon] and [lex.string] supply token and splice semantics. GNU CPP 14 (2024) supplies the GCC interpretation of whitespace before LF, dollar identifiers and initial UTF-8 signatures. External references unverified — lead to check “McKeeman differential testing 1998”, “C++17 lexical conventions raw string preprocessing token combining mark”, “GCC CPP initial processing whitespace backslash newline UTF-8 BOM” and “GCC dollars in identifiers”. REV6 supplied the original four pairs. The additional fixtures and comparisons are this review's work.

## Deliverable verification

The first inline Python check verified all six source pairs and verdicts, then exited 1 with `AssertionError` at line 24. I had guessed six fenced blocks. The report has three C++ blocks, one shell block and one output block. The follow-up checks opening and closing pairs directly. This was a formatting check after the lint probes.

`python3 -B -P "$TMPDIR/verify.py"` exited 0. All six candidate texts, reconstructed bases, verdict pairs, report rows, four dispositions and five fenced blocks verified.
