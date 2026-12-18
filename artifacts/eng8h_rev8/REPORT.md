# ENG8H-REV8 — RED

All six REV7 cases are fixed as ruled. F7 introduces one direct false pass and makes two more inputs pass through existing gaps. Four R-HL1 refusal gaps remain. The H3 receipts match byte for byte.

## REV7 dispositions

| Item | Result | File:line | CPU evidence |
|---|---|---|---|
| R7-01 | FIXED | scripts/eng8h_gh0_lint.py:212–213,287,414 | `mode_A` fails at 3 with `FAIL_no_adjacent_guard`. In `mode_B`, guard 2 covers copy 3. |
| R7-02 | FIXED | scripts/eng8h_gh0_lint.py:138,145–153,187–194 | `continued`, `split` and `outside` refuse at 1, the four `miss_*` cases at 2 and `unclosed` at 1. |
| R7-03 | FIXED | scripts/eng8h_gh0_lint.py:81,134–136 | `gnu` and `gnu_space` refuse at 1 and 2 respectively. |
| R7-04 | FIXED | scripts/eng8h_gh0_lint.py:196–202,570–576 | Both `combining` and `dollar` pairs refuse at 1. Unchanged files have no diff rows. Changed-base controls confirm both paths. |
| R7-05 | FIXED | scripts/eng8h_gh0_lint.py:152–153,187–188 | `raw_directive` refuses at 2 under R-HL3. |
| R7-06 | FIXED | scripts/eng8h_gh0_lint.py:196–202 | `bom` refuses at 1 and identifies the UTF-8 byte order mark. |

## New findings by severity

| Severity | ID | File:line | Producing input and result |
|---|---|---|---|
| BLOCKING | R8-01 | scripts/eng8h_gh0_lint.py:287,414 | `edges/raw_gap` credits a false raw-string guard to a true ordinary-string copy condition. |
| BLOCKING | R8-02 | scripts/eng8h_gh0_lint.py:138,225,376 | `boundary/macro_split` now passes with zero calls after F7 accepts a split digit separator. |
| BLOCKING | R8-03 | scripts/eng8h_gh0_lint.py:368,573,582 | `boundary/bytes_after` now passes with an unapproved addition and zero diff rows. |
| MAJOR | R8-04 | scripts/eng8h_gh0_lint.py:190–193 | `clauses/s_str` admits a splice between a literal prefix and its quote. |
| MAJOR | R8-05 | scripts/eng8h_gh0_lint.py:145–153,183 | `clauses/intro` treats `##` as a directive introducer and allows a splice. |
| MAJOR | R8-06 | scripts/eng8h_gh0_lint.py:160–163,196 | `clauses/hdr_dollar` mistakes part of a header name for a comment and misses `$` in code. |
| MAJOR | R8-07 | scripts/eng8h_gh0_lint.py:81–82,196 | `boundary/vt_dollar` misses `$` after GNU comment continuation through vertical whitespace. |

## Answers

1. The six named fixes hold. All 16 refusal cases fail in `lint_file`. Of those, 14 original pairs also refuse in `diff_lint`. The two unchanged `edges1` identifier pairs return `[]` there. Changing only their bases produces both refusal rows. R-HL1 does not hold universally. See R8-04–07 and `scripts/eng8hf7_gates.py:169–179`.
2. Yes. R8-01 shows a guard that never executes covering a copy that does. R8-02 loses a joined call name. The ASCII vertical-whitespace control also disagrees with GNU CPP in both versions. Compiler behavior is inferred from language rules.
3. H3 stays PASS with 246 statement rows and 247 diff rows across 10 files with additions. No recorded location changed. See `artifacts/eng8h_f7/GHL2_TREE.json:19–39,1090–1091`. On an in-subset fixture, F6 correctly rejected R8-01 and F7 passes it.
4. One direct false pass, two newly reachable false passes and four refusal gaps. No F7 crash or independent offset or LF-number regression was observed in the probes. No live H3 rerun.

## Reproduction evidence

The case paths above are relative to `/tmp/eng8hrev8_scratch/`. Each has `{base,new}/tensor_cuda/src/kernels.cu` and `{F6,F7}.json`. A successful strip also has a mask. `findings.json` embeds exact candidate bytes and lists the physical LF lines to omit for the base. The probe compares main's JSON with both direct function calls. The F6 decoding error has an exception record instead. PASS and FAIL are lint verdicts. Tokenization and execution semantics below are reasoning, separate from observed Python results.

### REV7 and the R-HL1 matrix

The order at `orders/ENG8H_F7_REV7_LINT_SUBSET.md:47–71,79–89` governs the dispositions. I matched the six pre-fix pairs to `artifacts/eng8h_f7/GHL0_REPRO.json:4,58,95,132,169,214` and all 18 named post-fix pairs to `GHL1_ROWS.json:4–739,2385–2489` by both source hashes, verdict and complete rows. Replays are under `replay/{edges1,splice1,matrix1}/`.

- `edges1/mode_A/F7.json:13,88,96` gives FAIL, FAIL_no_adjacent_guard, guard_statement. `mode_B/F7.json:13,76–89` gives PASS, guard_line 2, guarded, guard_statement.
- `splice1/{continued,split,outside}` and `edges1/miss_{block,str,char,raw}` report a directive containing a line comment. `matrix1/unclosed` reports an unterminated block comment. `splice1/gnu` and `edges1/gnu_space` report backslash-whitespace-LF. See each `F7.json:13–26` and `GHL1_ROWS.json:4–426,521–567`.
- `matrix1/{combining,dollar}` report non-ASCII and dollar respectively. `edges1/{combining,dollar}` have identical base and candidate hashes within each pair (`GHL1_ROWS.json:568–645`). The skip at lint lines 570–571 is unchanged. In `replay/changed/edges1/{combining,dollar}` the base alone gains a comment. Both paths now report LF 1. `edges1/{raw_directive,bom}/F7.json:13–26` contain the specific refusal reasons required by R-HL3.
- Direct controls refused CR, backslash-space-tab-LF and backslash-LF in each of five comment and literal contexts at LF 2. After an allowed directive continuation, 159 disallowed individual byte values, dollar, backslash, five digraphs and nine trigraphs all refused at LF 3. The four direct unclosed forms and extra directive cases are also in `GHL1_ROWS.json:740–2384`. The five acceptance pairs match F6 at `2693–3192`. These finite samples leave the counterexamples below.

### R8-01 — condition equality

```cpp
#define R
void axpy_(NDArray& param, NDArray& upd, size_t bytes, char mode) {
if (R"(x""y)"[0] == '(') require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});
if (R "(x""y)"[0] == '(') cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice);
}
```

Line 3 has one raw token with first character `x`. On line 4 the empty macro R disappears, leaving two ordinary literals that concatenate to `(xy)`. Only the copy executes. The masks distinguish these token sequences. F6 compares the two different masked strings below. F7 removes the separator after R at line 140 and joins characters at 287. The result at 414 is equality even with literal contents preserved. This is a consequence of the specified whitespace removal. The six original outcomes stand.

```text
F6  if(R""[0]=='')         if(R""""[0]=='')
F7  if(R"(x""y)"[0]=='(')  if(R"(x""y)"[0]=='(')
```

See `edges/raw_gap/F6.json:13,88` and `F7.json:13,76–89`. A comment in place of the separator reproduces it in `raw_comment`. Identical `raw_same` and `ordinary_same` pass both. `raw_distinct` now correctly fails. R-HL2's text comparison alone cannot establish equal conditions.

### R8-02 — continued macro

```cpp
#define COPY() cudaMem\
cpy(param.data_ptr(), upd.data_ptr(), 1\
'000, cudaMemcpyDeviceToDevice)
```

Both splices are in a comment-free directive without raw strings. C++ joins the name and the integer `1'000`. The guard at 5 names only param, then line 6 invokes COPY. F6 refused with `unterminated character literal` at 3. F7 tokenizes the joined number at 138,156 but returns a mask built from the physical text at 139,225. The call scan at 375–376 sees no contiguous name. `boundary/macro_split/F6.json:13–26` becomes `F7.json:11,64–70`, PASS, zero statements and guard_statement. Joining only the name (`macro_whole`) gives FAIL_no_adjacent_guard at 1. Joining only the number (`joined_split`) passes both versions. The old split-name omission is in scope only for the newly admitted input. This is a macro-body check under lint line 11.

### R8-03 — changed bytes

`boundary/bytes_after` begins with hex `2f 2f 20 ff 00 0a` in both arms. R-HL1 restricts these byte values outside comments. The candidate adds a complete guard on 3 and `++bytes;` on 5. F6 raised `'utf-8' codec can't decode byte 0xff in position 3: invalid start byte`. F7's surrogateescape reads at 368 and 573 admit the comment. GNU diff's binary handling of NUL leaves no unified hunk for 582. `F7.json:11,64–82` shows PASS, guarded and empty diff_lines. Without NUL, `invalid_after` gives guard_statement and FAIL_unclassified. Without 0xff, `nul_after` passes both. The new reach is the combination. The requirement on every added line is at lint lines 4–5.

### R8-04 through R8-07 — refusal boundaries

- **R8-04.** `clauses/s_str` splits `u8"abc"` immediately before the quote. The prefix is part of the string-literal token. Lines 73–74 consume the prefix separately and bisect_right at 190 skips a splice exactly at the opening quote. `s_char` splits `u8'a'` and `edges/prefix` splits u from 8. All pass. Splicing inside the quoted content in `s_str_inner` and `s_ch_inner` refuses on both paths at 1. See R-HL1 lines 49–53.
- **R8-05.** `clauses/intro` starts with `##`, a space, backslash and LF, then `x`. The first preprocessing token is the single token `##`. It cannot start a directive. The lexer tests a single character at 183 and grants the exception at 150. `hash_join` also passes when the splice itself forms `##`. This malformed directive tests refusal, with no claim it compiles. Separately, `pre_hash` places a splice on a blank physical line before a define. F6 refuses at 1 and F7 accepts because it checks the entire joined line. The primary case does not depend on how that physical-line boundary is interpreted.
- **R8-06.** `clauses/hdr_dollar` starts with `#include <sys//types.h> /*` followed by `// */ int x$y;`. Under GNU CPP the slashes within the header name are path characters. The block comment ends at the second line's `*/`, exposing the dollar. The lint masks two line comments (`F7.mask:1–2`). Removing the redundant path slash in `ctrl_dollar` restores both refusals at 2. `hdr_unicode` and `ctrl_unicode` show the same effect for café. The new failure is the missing byte check under R-HL1 lines 54–56.
- **R8-07.** `boundary/vt_dollar` starts with hex `2f 2f 20 5c 0b 0a`, then `R"(` and `int x$y;`. GNU CPP continues the comment through line 2 with a diagnostic. Lines 81–82 miss vertical tab and the raw scan masks through line 8. `F7.json:11,64–70` shows zero statements and guard_statement. Form feed (`ff_dollar`) reproduces it. Space and tab controls refuse at 1. The new breach is failure to reject the dollar on line 3. R-HL1 does not separately forbid vertical tab in a comment.

Each major case returned PASS on a changed pair, without a refusal from either function. R8-04–06 have guarded and guard_statement at `F7.json:13,66–89`. The lexer already accepted some of these forms in F6. R-HL1 imposes new checks on those forms.

## Receipt and scope checks

The lint hashes agree with `artifacts/eng8h_f7/GHL4_SCOPE.json:3–7`. The reviewed diff changes lexical handling, decoding and condition comparison. No allowlist edits were present. The H3 files have identical bytes, including all statement sites and row text (`GH0_LINT_H3.json:46,99,3579` in F6 and F7). Ordinary diff rows lack a numeric location. I checked the 247 recorded additions against the row texts per file. The F6 location comparison comes from `GHL2_TREE.json:38–1092` via `scripts/eng8hf7_gates.py:238–256`.

The 14 F4 parser replays matched. The seven recorded tree verdicts match F4, including six FAILs. The only failure detail change relative to F4 remains `t_cr_comment_backward`, two FAIL_unclassified rows becoming one CR refusal at 207. See `artifacts/eng8h_f4/LINT_ROWS_H3.json:446–462` and `artifacts/eng8h_f7/GHL2_TREE.json:1093–1388`. Both recorded host lanes passed at 1389 onward. All four registered mutants were killed (`MUTANTS.json:5–8`, `MUTANT_RESULTS.json:43,103,144,202`). mHL2 still failed for an uncovered operand. Its absent lexical refusal killed it. These were receipt checks.

## Operand census

Name-only grep in the two ordered roots, excluding L74 helpers and support. The host test was grepped only. F2–F4 locations are carried from `artifacts/eng8h_f7/OPERAND_CENSUS.txt:20–27` and the REV7 review. Definitions, replacement strings, ordinary string methods and local namesakes are excluded.

| Callee | Callers |
|---|---|
| strip | scripts/eng8h_gh0_lint.py:489, scripts/eng8hf6_gates.py:195 |
| strip_if | scripts/eng8h_gh0_lint.py:408,413,422,438,451 |
| lint_file | scripts/eng8h_gh0_lint.py:821, scripts/eng8hf5_gates.py:90, tensor_cuda/tests/test_eng8h_host_guard.py:211 |
| function_of_lines | scripts/eng8h_gh0_lint.py:573 |
| blank_preprocessor | scripts/eng8h_gh0_lint.py:489 |
| diff_lint | scripts/eng8h_gh0_lint.py:822, scripts/eng8hf2_lint_rows.py:72, scripts/eng8hf3_lint_rows.py:92, scripts/eng8hf4_lint_rows.py:91, scripts/eng8hf5_gates.py:66,180, scripts/eng8hf6_gates.py:235, scripts/eng8hf7_gates.py:301 |

## Probe commands and exits

Shell bodies ran from the worktree under `TMPDIR=/tmp/eng8hrev8_scratch/ timeout 300s nice -n 19 bash -c '…'`. Use fresh output names for replays. The commands below show process exits.

```sh
git --no-optional-locks -C "$PWD" diff 35af5a4ee 72c3a0c6f -- scripts/eng8h_gh0_lint.py  # 0
git --no-optional-locks show 35af5a4ee:scripts/eng8h_gh0_lint.py > "$TMPDIR/before.py"  # 0
sha256sum "$TMPDIR/before.py" scripts/eng8h_gh0_lint.py artifacts/eng8h_f{6,7}/GH0_LINT_H3.json  # 0
for rev in 7c2cca0a3 72c3a0c6f; do git --no-optional-locks show "$rev":scripts/eng8h_gh0_lint.py | sha256sum; done  # 0
python3 -B -P "$TMPDIR/review.py" replay  # 0
python3 -B -P "$TMPDIR/edges.py" edges  # 0
python3 -B -P "$TMPDIR/boundary.py" boundary  # 0
python3 -B -P "$TMPDIR/clauses.py" clauses  # 0
python3 -B -P "$TMPDIR/evidence.py"  # 1, packaging assertion
python3 -B -P "$TMPDIR/evidence2.py"  # 0, corrected base reconstruction
python3 -B -P "$TMPDIR/verify.py"  # 0
```

### Probe ledger and condensed output

```text
35af5a4ee = 7c2cca0a3   8143c875eef80beba2838d6907e01fda56571fd0a40bcdd40033706a6c73ef1b
72c3a0c6f = worktree    5806a3b905167ccf034e7817e75ca57a5ccab87d946e996e123bb8bc40c6d304
H3 F6 = F7              b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56
GHL0,1 6 62
H3 PASS 246 247 10 [True, True]
F4 14 7 6
mHL1 PASS []  mHL2 FAIL FAIL_operand_not_covered@5  mHL3 PASS []  mHL4 PASS guarded@3
replay 44 original pairs + 2 changed bases, literal parity 70
mode_A PASS -> FAIL FAIL_no_adjacent_guard@3 / guard_statement
mode_B PASS -> PASS guarded@3 / guard_statement
raw_gap FAIL FAIL_no_adjacent_guard@4 -> PASS guarded@4 / guard_statement
macro_split FAIL FAIL_lexical_refusal@3 -> PASS [] / guard_statement
bytes_after decode_error -> PASS guarded@4 / []
s_str intro hdr_dollar PASS guarded@5 / guard_statement
vt_dollar PASS [] / guard_statement
15 line controls at LF 2
159 byte and 16 symbol controls at LF 3
```

The first packaging run exited 1 with `AssertionError` at `evidence.py:12`. I specified line 5 instead of guard line 4 for the header case. The assertion stopped before writing findings. The corrected script checked all seven bases. No probe inputs or verdicts changed. The initial directory listing also reported that the two new output directories did not yet exist.

McKeeman (1998) supplies the paired comparison method used in this ledger. ISO C++17 and GNU CPP supply the language rules. REV8 supplies the new fixture pairs and controls. See Prior art.

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8H_F7_REV7_LINT_SUBSET.md`, `scripts/eng8h_gh0_lint.py` (worktree, diff and blobs at 35af5a4ee, 7c2cca0a3 and 72c3a0c6f), `scripts/eng8hf7_gates.py`.
- `artifacts/eng8h_rev7/{findings.json,REPORT.md}`, `artifacts/eng8h_f7/{GHL0_REPRO.json,GHL1_ROWS.json,GHL2_TREE.json,GH0_LINT_H3.json,MUTANTS.json,MUTANT_RESULTS.json,GHL4_SCOPE.json,OPERAND_CENSUS.txt}`, `artifacts/eng8h_f6/GH0_LINT_H3.json`, `artifacts/eng8h_f4/LINT_ROWS_H3.json`.
- `/tmp/eng8hrev7_scratch/{edges1,splice1,matrix1}/*/{base,new}/tensor_cuda/src/kernels.cu` and `/tmp/eng8hrev7_scratch/matrix1/literals/*/tensor_cuda/src/kernels.cu`.
- Census grep only in `scripts/` and `tensor_cuda/tests/` with L74 exclusions. Additional hits in `scripts/{eng8h_launch_census,eng8h_suite,eng8h_mutants,bwdf2_make_mutants,bwdf3_census,eng8hf5_gates,eng8hf6_gates}.py` and `tensor_cuda/tests/test_eng8h_host_guard.py`.
- Own scratch scripts, source pairs, masks and JSON under `/tmp/eng8hrev8_scratch/`, plus `artifacts/eng8h_rev8/{REPORT.md,findings.json}`.

## Outside scope

No severity assigned to unchanged behavior. `edges/else_if` credits a guard skipped when bytes and mode are both true. `boundary/{vt_ascii,ff_ascii}` lose the copy with both versions. The joined-number split-name and NUL-only controls pass both versions. Only the F7 reach changes and new R-HL1 obligations are scored above.

No compiler, engine import, GPU, test, live H3 or mutant run. The order limited execution to CPU lint fixtures and receipt inspection. No git writes or deletes. Only the two requested files were written in the worktree. Scratch remains at `/tmp/eng8hrev8_scratch/` for reproduction, including the unused draft and failed packaging script. No product change or changelog entry.

## Prior art

McKeeman, “Differential Testing for Software” (1998), supplies paired comparison. ISO C++17 [lex.phases], [lex.pptoken], [lex.header], [lex.string], [lex.ccon], [lex.ppnumber] and [cpp] supply the token, splice, macro and directive rules. GNU CPP 14 (2024) supplies the header-name and vertical whitespace interpretations. GNU diffutils 3.10 (2023) supplies binary diff behavior and Python PEP 383 (2009) supplies surrogateescape semantics. REV7 supplied the original inputs. REV8 constructed the additional fixtures and controls. External references unverified — lead to check “McKeeman differential testing 1998”, “C++17 raw string preprocessing token encoding prefix”, “GCC CPP include syntax comments initial processing vertical tab form feed”, “GNU diff binary NUL” and “PEP 383 surrogateescape”.
