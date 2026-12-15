# ENG8H-REV6 — RED

**R5-01 FIXED as ruled** at `scripts/eng8h_gh0_lint.py:202,406`. Both source reads preserve CR. REV5's line 5 now fails in `other_op`. **Three new BLOCKING false passes and one MINOR false rejection** were reproduced on small engine-source diffs. The H3 receipts remain identical.

## New findings by severity

| Severity | ID | File:line | Producing input and change |
|---|---|---|---|
| BLOCKING | R6-01 | scripts/eng8h_gh0_lint.py:406 | `scope_cr` hides a closing brace after `//` and bare CR. F5 accepts `other_op`'s conditional under `axpy_`. |
| BLOCKING | R6-02 | scripts/eng8h_gh0_lint.py:202 | `bare_call` hides a copy after `//` and bare CR. F5 drops the failure for missing `upd`. |
| BLOCKING | R6-03 | scripts/eng8h_gh0_lint.py:202 | `comment_crlf` includes a preceding comment in the raw statement. F5 exempts a tensor copy as `internal_buffer_no_tensor`. |
| MINOR | R6-04 | scripts/eng8h_gh0_lint.py:202 | `chain_crlf` puts the opening brace on the next line. A guarded copy becomes `FAIL_no_adjacent_guard`. |

No MAJOR or NIT finding.

## Answers

1. **Yes, yes, and no other translating read.** The only source reads use `newline=""`. Line counts use LF at `scripts/eng8h_gh0_lint.py:212,216,235,290,309-315,330-333`. GNU `diff -U0` reads the base directly. Python decodes bytes and splits only at LF at `:361-389,398-409`. REV5's second addition changes from `axpy_ / allowed_ENG8H-F1_R-HF2_hoist_condition` to `other_op / FAIL_unclassified`.
2. **LF results are unchanged.** F4 and F5 H3 both PASS with identical 246 statement rows and 247 diff rows, including all reported line numbers. **CRLF can hide a failure.** The copy at site 4 remains visible but its statement starts at 2 and the lint skips the operand check. Even an ordinary CRLF copy at site 3 reports start 2.
3. **Three false passes, one false rejection, no crash observed.** All four changed the complete lint verdict on scratch fixtures. The bare-CR cases rely on C++ treating bare CR as a line ending. The CRLF cases need no bare CR. These are checker results. No engine build or compiler run was performed.

## Evidence and scope

The two-line diff is `89074cda3..f8968f372` restricted to the lint. The baseline copy and live file match `artifacts/eng8h_f5/GHJ4_SCOPE.json:18-28` by SHA-256. The baseline also matches `GHJ0_REPRO.json:3-5` for `7e04bb67e`. The scope receipt records the empty product diff at lines 3–10. No product review was performed.

```text
before fc93639226b1c0465a6752ed4225050594ef1df92e8438df8b199d3e17054cd1
F5     2865a92b51ce235654ce557fb3cfeff457f99abd92e79503885b5ad7428b547b
H3 x2  b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56
```

**R-HJ1, source inspection and CPU fixtures.** The ruling at `orders/ENG8H_F5_REV5_LINT_CR.md:39-42` specifies untranslated reads. The line counts now agree with GNU hunks. The only remaining `open` writes JSON at lint line 661. `strip` preserves the LF count while masking text. The new defects concern which text is visible and where a statement starts. They do not require any other newline conversion.

`artifacts/eng8h_rev5/findings.json:3-9` and `REPORT.md:24-47` give the original two additions. My probe reproduced GNU additions 2 and 5 and compared the complete rows to `GHJ0_REPRO.json:7-38` and `GHJ1_ROWS.json:13-51`. The space, form-feed and CRLF controls match `GHJ1_ROWS.json:53-212`. The separate call at GNU line 3 moves from site 4 to 3, as in `GHJ0_REPRO.json:142-162` and `GHJ1_ROWS.json:235-254`. The registered line-406 revert restores the false pass (`MUTANTS.json:5-15`, `MUTANT_RESULTS.json:17,43-55,83-89`, `scripts/eng8hf5_gates.py:235-248`).

**LF comparison, receipt evidence.** With no CR, the two read modes supply the same text. Independent byte hashes and parsed equality cover both complete `GH0_LINT_H3.json` files, including lines 5, 46, 99 onward and 3579 onward. `GHJ2_TREE.json:13-23,24-457` agrees with F4 `LINT_ROWS_H3.json:5-312,314-696` on all 14 parser and 7 tree verdicts including six expected failures. The F5 harness compares CRLF diff rows at `scripts/eng8hf5_gates.py:130-159`, but its statement controls at 105–109 are LF and embedded CR. The H3 and two pytest results at `GHJ2_TREE.json:3-23,458-501` are prior receipts only. This review ran no tests.

## Producing paths and mechanism

Each case lives at `/tmp/eng8hrev6_scratch/<case>/{base,new}/tensor_cuda/src/kernels.cu`. `findings.json` preserves each complete new source and the LF line numbers to omit for its base. The copy matches H3 `GH0_LINT_H3.json:2752-2765` at `kernels.cu:6159`. The full guard is the H3 addition at 4547–4550. All findings use the actual lint `main` verdict at lines 641–662, including both statement and diff failures. The base and candidate are small text inputs. No stand-in engine was run.

**R6-01.** In `scope_cr` the LF base has the copy in `axpy_`, then `other_op` with a comment and `update();`. Add the following two guards before the copy and the conditional before the update. Here and below `<CR>` is byte 0x0d.

```diff
@@ -1,0 +2,2 @@
+  require_cuda_storage("axpy_", { // inputs<CR> {"param", &param}}); // ENG8H-F1 R-HF1
+  require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});
@@ -5,0 +8 @@
+  if (other.numel() > 0)
```

C++ line-ending treatment is a source-level inference from translation phases and line comments. The direct observation is that the preserved CR at 406 reaches `//[^\n]*` at 64 via 320. It masks the rest of the initializer, including its closing brace. The function close now pops that initializer block at 338–357. At LF line 8 the outer function is still `axpy_` in the map. Lines 409–424 spend its allowance at 560–561. Before, the extra counted line lands on the preceding comment inside `other_op`, so the baseline correctly rejects this addition. See `scope_cr/before.json:15-21,108-110` and `F5.json:15,101-103`. Removing only `// inputs<CR>` makes both reject (`scope_control`). REV5's original arithmetic shift is fixed. This new misattribution comes from a lost brace.

**R6-02.** In `bare_call` add the following before the same existing copy in the LF base.

```diff
@@ -1,0 +2,2 @@
+  require_cuda_storage("axpy_", {{"param", &param}}); // copy<CR>  check_cuda_status(cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice), "axpy_", "cudaMemcpy"); // ENG8H-F1 R-HF1
+  require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});
```

Both versions classify the additions as `tagged_guard_statement` and `guard_statement` at 426–440. Only F5 passes the preserved CR to line 64 from 202–203, masking the first copy before 206–212 enumerate sites. That copy needs `upd` and executes before the complete guard under C++ CR line-ending semantics. The original copy remains covered. See `bare_call/before.json:5-34,126-134` and `F5.json:5-14,69-96`.

**R6-03.** In `comment_crlf` both files use only CRLF. Add just `  require_cuda_storage("axpy_", {{"param", &param}});` before `  // Unlike cudaMemcpy(rec.host, rec.dev, ...), this copies tensors.` followed by the H3 copy. At 84–99 the forward whitespace scan stops at the CR immediately after the guard semicolon. The statement slice starts there, two lines early. Lines 228–231 search the raw slice, including the comment, against the internal-buffer pattern at 58–60. Even with `["param", "upd"]` recorded, that match skips operand coverage. See `comment_crlf/before.json:13-32` and `F5.json:13,68-84`. Both LF versions reject. The same start-offset defect without any comment changes `statement_line` from 3 to 2 while leaving `site` and `guard_line` correct (`ordinary_crlf/{before,F5}.json:68-81`).

**R6-04.** In `chain_crlf` add the full guard before `if (bytes)` with the opening brace alone on line 4 and the copy on line 5. Backward scanning from the brace at 133–138 skips LF and stops at CR before reaching the condition's closing parenthesis. The chain lookup at 278 fails and line 286 rejects the copy. See `chain_crlf/before.json:68-81` and `F5.json:13-24`. Both LF versions pass.

## Probe ledger

All commands ran from the dispatched worktree inside `TMPDIR=/tmp/eng8hrev6_scratch/ timeout 120s nice -n 19 bash -c '…'`. The commands below are the shell bodies. Python 3.12.3 and GNU diffutils 3.10. Exit 0 for each listed command. GNU `diff -U0` on differing fixture pairs returned 1 as expected. A lint FAIL is a JSON verdict, independent of the process exit code.

```sh
git --no-optional-locks -C "$PWD" diff 89074cda3 f8968f372 -- scripts/eng8h_gh0_lint.py
git --no-optional-locks show 89074cda3:scripts/eng8h_gh0_lint.py > "$TMPDIR/before.py"
sha256sum "$TMPDIR/before.py" scripts/eng8h_gh0_lint.py artifacts/eng8h_f{4,5}/GH0_LINT_H3.json
python3 -B -P "$TMPDIR/review.py"
python3 -B -P "$TMPDIR/verdicts.py"
python3 -B -P "$TMPDIR/scope.py"
python3 -B -P "$TMPDIR/check.py" > "$TMPDIR/checked.txt"
```

The diff changes only reads 202 and 406. Hashes appear above. `review.py:17-30,41-74` compares receipts and runs the two lint functions on fixtures. Its first two output lines and the row outcomes follow.

```text
H3 PASS identical 246 statements 247 diff rows
F4 replay matches 14 parser 7 tree 6 expected FAIL
cr, cr_crlf    +2 axpy_ tagged_guard_statement on both
               +5 axpy_ allowed_ENG8H-F1_R-HF2_hoist_condition -> other_op FAIL_unclassified
space, space_crlf, ff   +2 axpy_ tagged_guard_statement and +5 other_op FAIL_unclassified on both
number         GNU +3, site 4 -> 3, FAIL_no_adjacent_guard on both
bare_scope     +4 <file scope> FAIL_unclassified -> axpy_ allowed_ENG8H-F1_R-HF2_hoist_condition
```

`bare_scope` is a secondary case with `// end<CR>}` already in the base. `verdicts.py` and `scope.py` generated full JSON verdicts. `check.py` verified them, including byte-for-byte line-ending controls. Output is site line / statement start / status. The initial `scope_added` probe also fails adjacency on F5. `scope_space` leaves the initializer commented out and is unsuitable as a valid control. The separate `scope_cr` retains a complete adjacent guard and `scope_control` removes the inline comment and bare CR together.

```text
scope_cr FAIL 5/5/guarded other_op/FAIL_unclassified -> PASS 4/4/guarded axpy_/allowed_ENG8H-F1_R-HF2_hoist_condition
scope_control FAIL 4/4/guarded other_op/FAIL_unclassified -> FAIL 4/4/guarded other_op/FAIL_unclassified
bare_call FAIL 3/3/FAIL_operand_not_covered 5/5/guarded -> PASS 4/4/guarded
comment_crlf FAIL 4/4/FAIL_operand_not_covered -> PASS 4/2/internal_buffer_no_tensor
comment_lf FAIL 4/4/FAIL_operand_not_covered -> FAIL 4/4/FAIL_operand_not_covered
ordinary_crlf PASS 3/3/guarded -> PASS 3/2/guarded
ordinary_lf PASS 3/3/guarded -> PASS 3/3/guarded
chain_crlf PASS 5/5/guarded -> FAIL 5/4/FAIL_no_adjacent_guard
chain_lf PASS 5/5/guarded -> PASS 5/5/guarded
scope_added FAIL 4/4/guarded other_op/FAIL_unclassified -> FAIL 3/3/FAIL_no_adjacent_guard axpy_/allowed_ENG8H-F1_R-HF2_hoist_condition
scope_space FAIL 3/3/FAIL_no_adjacent_guard axpy_/allowed_ENG8H-F1_R-HF2_hoist_condition -> FAIL 3/3/FAIL_no_adjacent_guard axpy_/allowed_ENG8H-F1_R-HF2_hoist_condition
```

## Operand census

Grep only in `scripts/` and `tensor_cuda/tests/`, matching the three identifiers. The test file was grepped for names only. The excluded F2–F4 callers come from `artifacts/eng8h_f5/OPERAND_CENSUS.txt:8-10`. No excluded script was opened. Definitions at 201, 318 and 392 are omitted.

| Callee | Call sites |
|---|---|
| `lint_file` | `scripts/eng8h_gh0_lint.py:647`, `scripts/eng8hf5_gates.py:90`, `tensor_cuda/tests/test_eng8h_host_guard.py:211` |
| `function_of_lines` | `scripts/eng8h_gh0_lint.py:406` |
| `diff_lint` | `scripts/eng8h_gh0_lint.py:648`, `scripts/eng8hf2_lint_rows.py:72`, `scripts/eng8hf3_lint_rows.py:92`, `scripts/eng8hf4_lint_rows.py:91`, `scripts/eng8hf5_gates.py:66,180` |

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8H_F5_REV5_LINT_CR.md`, `scripts/eng8h_gh0_lint.py` (live, baseline and F5 diff), `scripts/eng8hf5_gates.py`.
- `artifacts/eng8h_rev5/{findings.json,REPORT.md}` (R5-01), `/tmp/eng8hrev5_scratch/{cr,space,ff}/{base,new}/tensor_cuda/src/kernels.cu`.
- `artifacts/eng8h_f5/{GHJ0_REPRO.json,GHJ1_ROWS.json,GHJ2_TREE.json,GH0_LINT_H3.json,MUTANTS.json,MUTANT_RESULTS.json,GHJ4_SCOPE.json,OPERAND_CENSUS.txt}` and `artifacts/eng8h_f4/{GH0_LINT_H3.json,LINT_ROWS_H3.json}`.
- Census grep only in `scripts/` and `tensor_cuda/tests/`, including `test_eng8h_host_guard.py:211`. Own scratch scripts, fixture pairs, JSON outputs and `checked.txt` under `/tmp/eng8hrev6_scratch/`, plus both verified REV6 deliverables.

## Outside scope

No additional finding. No GPU, engine import, build, compiler, suite, mutation rerun or live H3 rerun. The order limits execution to lint probes on small fixtures. No inference about current engine behavior, speed or promotion. No deletions. The scratch directory remains for reproduction. Worktree writes are `artifacts/eng8h_rev6/REPORT.md` and `artifacts/eng8h_rev6/findings.json` only.

## Prior art

McKeeman, “Differential Testing for Software” (1998), supplied the paired comparison technique. Python PEP 278 (2002) and GNU diffutils 3.10 (2023) supply newline and hunk conventions. C++23 [lex.phases] and [lex.comment] inform the bare-CR interpretation. External references unverified — lead to check “McKeeman differential testing 1998”, “PEP 278 newline”, “GNU diffutils unified format” and “C++23 translation phases carriage return line comment”. REV5 supplied the original pair. The boundary fixtures and comparisons here are my review work.
