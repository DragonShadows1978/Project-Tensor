# ENG8H-REV9 · 2026-12-15 · RED

All seven primary fixtures are FIXED. H3 matches F7. Two literal format or matching requirements fail on other inputs within Q2. Two placement rules are missing from the contract. This is a CPU source review. The two rule violations do not establish unsafe runtime behavior.

## Q1 · Primary fixtures

Every row below changed from PASS at `72c3a0c6f` to FAIL at `6bd02041b`. Both `lint_file` and `diff_lint` independently returned exactly one `FAIL_lexical_refusal` at physical LF 1 for each pair. The SHA-256 values of both inputs and the complete fixed rows matched GHM1. Checker references are in `scripts/eng8h_gh0_lint.py`. Scratch references are under `/tmp/eng8hrev9_scratch/`. GHM1 is `artifacts/eng8h_f8/GHM1_ROWS_A2.json`.

| Item | Result | REV8 pair | Checker line | Reason on both paths | primary.json lines | GHM1 start |
|---|---|---|---|---|---|---|
| R8-01 | FIXED | `edges/raw_gap` | 124 | `literal prefix R` | 38-48 | 4 |
| R8-02 | FIXED | `boundary/macro_split` | 171 | `not preceded by space or tab` | 73-83 | 61 |
| R8-03 | FIXED | `boundary/bytes_after` | 168 | `NUL byte` | 118-128 | 118 |
| R8-04 | FIXED | `clauses/s_str` | 171 | `not preceded by space or tab` | 170-180 | 175 |
| R8-05 | FIXED | `clauses/intro` | 115 | `invalid preprocessor directive` | 222-232 | 232 |
| R8-06 | FIXED | `clauses/hdr_dollar` | 120 | `comment opener in angle-bracket include header` | 274-284 | 289 |
| R8-07 | FIXED | `boundary/vt_dollar` | 168 | `vertical tab byte` | 309-319 | 346 |

The file rows originate at checker lines 436-441 and 656-660. Lines 914-917 compute the verdict. For R8-03 the NUL refusal occurs before the no-hunk fallback. The independent R-HM2 pairs below isolate that fallback.

## New findings by severity

| ID | Severity | Location | Finding |
|---|---|---|---|
| R9-01 | BLOCKING | `scripts/eng8h_gh0_lint.py:220` | R-HM1 misses a physical line starting with ## on a directive continuation. |
| R9-02 | BLOCKING | `scripts/eng8h_gh0_lint.py:333` | R-HM7 trims whitespace at condition boundaries instead of collapsing each run to one space. |
| R9-03 | MAJOR | `docs/ENG8H_GH0_LINT_CONTRACT.md:56` | The same-branch description omits when a directive before the guard prevents recognition. |
| R9-04 | MAJOR | `docs/ENG8H_GH0_LINT_CONTRACT.md:52` | The placement section omits the explicit rejection of guards in launch arguments. |

### R9-01 · BLOCKING

Q2 and Q4. orders/ENG8H_F8B_REV8_FORMAT_RULES.md:52-57 and docs/ENG8H_GH0_LINT_CONTRACT.md:38. LF 5 starts a continued CAT macro. LF 6 begins with blanks then ## y. Lines 173, 219-227 and 263-266 check the hash only at logical line start. Both paths pass with guarded and guard_statement. /tmp/eng8hrev9_scratch/rules.py:54-60 and rules.json:5495-5551. The same physical-line result occurs inside a block comment and a raw string at rules.json:5552-5665. This is the literal byte rule, with no inference of an unsafe expansion.

Producing path · `/tmp/eng8hrev9_scratch/cases/line/continuation/new/tensor_cuda/src/kernels.cu`

### R9-02 · BLOCKING

Q2 and Q4. orders/ENG8H_F8B_A1_CONDITIONS.md:42-46 and docs/ENG8H_GH0_LINT_CONTRACT.md:59-63. LF 2 uses if (  n ) and LF 3 uses if (n). Collapsing runs gives ( n ) and (n). Lines 332-334 split and rejoin only the interior, dropping both edge runs. Lines 348-351 and 486 grant shared credit. /tmp/eng8hrev9_scratch/rules.json:6821-6877 gives guarded at 3 by 2, guard_statement, PASS. Left and right alone also pass at 6707-6820. This is a spacing requirement. Both expressions have the same value.

Producing path · `/tmp/eng8hrev9_scratch/cases/hm7/both/new/tensor_cuda/src/kernels.cu`

### R9-03 · MAJOR

Q4. A guard first under #if ACTIVE at LF 3 with its call at LF 4 gives FAIL_no_adjacent_guard. A prior (void)n; in that branch gives guarded at LF 5 by LF 4. /tmp/eng8hrev9_scratch/rules.json:6385-6490. scripts/eng8h_gh0_lint.py:288-314,319-323,480-487 carry #if into the preceding statement and require a guard prefix. scripts/eng8hf8_gates.py:187-190 includes the extra statement. Neither pair crosses a directive.

Producing path · `/tmp/eng8hrev9_scratch/cases/contract/first/new/tensor_cuda/src/kernels.cu`

### R9-04 · MAJOR

Q4, static evidence. scripts/eng8h_gh0_lint.py:27,456-465 searches an in-scope launch from the first >>> for require_cuda_storage( and emits FAIL_guard_in_argument_list before testing preceding guards. This independent prohibition also appears at checker lines 4-5. Contract lines 52-64 only describe credit and its condition and directive limits. No new launch layout was searched.

Producing path · `scripts/eng8h_gh0_lint.py`

## Q2 · Rule checks

I applied the written physical-byte and whitespace-run requirements literally. The base ruling at lines 56-57 says first non-blank byte of a line. It gives no logical-line exception. The macro case has a space before the backslash, with the two hash characters at the start of the next physical line after indentation. It is ordinary token pasting. A rule limited to directive introducers would have a different scope. Amendment 1 lines 42-46 specify one space per run. Trimming leading or trailing runs is an extra normalization. H3 shows no change and the collapse comparison is active.

| Ruling | Answer | Independent CPU evidence in `rules.json` and source reasoning |
|---|---|---|
| R-HM1 · NUL, VT, FF | Held | Each byte in code, comment, ordinary literal and raw literal at start, middle and end. Raw scan at 96-97,166-168 precedes masking. |
| R-HM1 · nonblank before splice | Held | `joined` at all three positions. Lines 98,169-171 search original text before joining. |
| R-HM1 · leading hash | **No** | Ordinary invalid and unknown names refused at all three positions. R9-01 passes at LF 6. Lines 197-214 consume comment and raw contents, and 173 joins continuations before the test. |
| R-HM1 · angle headers | Held | Both openers in include and include_next at all three positions, plus a continued include. Lines 116-120. |
| R-HM1 · literal prefixes | Held | All nine names under both define and undef at all three positions, plus a continued undef. Lines 105,121-124. |
| R-HM2 | Held | Both old-only NUL pairs, source and header, gave GNU diff exit 1, binary, no hunk. The clean current file reached `FAIL_no_unified_diff` at 661-663. Lines 648-660 compare bytes for any missing hunk and can also fail lexically. See 5759-5862. |
| R-HM3 | Held | Nine barriers including null directive, pragma, define, endif, elif, ifndef, chain, matched condition and hand map all withheld credit. The hand control stayed mapped. See 5863-6384. Checker 226,355-357,475-476,526-530 uses the open interval between positions in either order. |
| R-HM6 | Held | Leading else on either side changed the statement from guarded to `FAIL_no_adjacent_guard`. See 6491-6596 and checker 350,486. For the guard-side pair the diff separately returned `FAIL_unclassified` in both versions, so only the statement establishes the change. |
| R-HM7 | **No** | R9-02. Interior spacing difference rejected, equivalent whitespace runs credited, unequal names and literals rejected. All 18 write cases rejected, including pre/post increment and decrement, assignment, compound shifts and alternative operator tokens. All four comparison controls credited. See 6597-8179 and checker 332-351. |

The 111 ordinary format pairs equal 37 layouts at LF 1, 3 and 5, with final LF omitted at the last position. Both paths matched the exact line and reason in every one (`rules.py:29-53`, `rules.json:1-5494`). I count the start of a continued include or undef as its directive location. Both report LF 5 for a directive whose operand is on LF 6 (`rules.json:5666-5758`, checker 224,249-250). The first-branch issue in R9-03 loses credit. It grants no cross-directive credit. These are finite probes and source inspection within the named rules.

## Q3 · Build H3

**Yes.** Fresh GH0 on `/tmp/eng8hf4_src_H3` against `/tmp/eng8hf1_src_B` produced PASS, 246 statement rows (145 guarded, 92 excluded, 7 internal, 2 hand mapped), 201 launches and 247 diff rows. The complete output, F7 and A2 are byte-identical, SHA-256 `b04652d908af3e95f0ee6a470db94910679b4c4ed24520bfec0200e205d7ed56`. F7 lines 2-6,46,99-3578,3579-5062 and GHM2 lines 19-38,1090-1091 are the reference.

F7 records statement sites and diff functions, classes and text. Ordinary diff rows lack line numbers. I reconstructed those locations with both versions from fresh GNU `diff -U0` output, checked each line against H3, matched its function and stored text to the corresponding F7 row and checked all 247 location/text pairs in 10 files against GHM2 lines 38-1091. See `replay.py:46-69` and `comparison.json:1-16`. No timestamps were compared.

## Q4 · Contract

**No.** Lines 38 and 59-63 need the qualifications in R9-01 and R9-02. Lines 52-57 omit R9-03 and R9-04. For adjacency the masked statement must begin with the exact guard token including the opening parenthesis after supported prefixes. The prefix parser strips a function-like define and optional conditional, with no general removal of directive lines (checker 27,318-335,486). The launch-chain shorthand at contract 53 covers backward traversal over conditional launches or the first statement in a braced branch (checker 360-406,488-525). A separate launch-argument prohibition applies even with a preceding guard. The recorded exclusions, internal buffers and backward GEMM mapping remain scoped as in contract 6-7,82-88.

The directive names and literal prefix sets at checker 101-105 match contract 40-44. The remaining refusal groups trace to checker 68-89,128-138,162-171,182-190,197-250. The file-level diff fallback matches contract 66-68 for changed files visited by the diff pass. Stable queries, macro behavior, aliases and control flow are assumptions at 72-88. I made no runtime or compiler claim.

## Evidence ledger and probe commands

The dispatch is the registration. Only scratch helpers, fixture pairs and receipts, this report and `findings.json` were written. No product change, build, test, engine import, GPU use, git write, deletion or move. Retain `/tmp/eng8hrev9_scratch/` for reproduction. Nothing else needs cleanup.

Each command inherited `TMPDIR=/tmp/eng8hrev9_scratch/` and ran inside `timeout 590s nice -n 19 bash -c '…'` from the dispatched worktree. Python ran with `-B -P`. The helpers create fresh files exclusively. For a repeat, use a fresh subdirectory within scratch as TMPDIR with copies of the two helpers. In the recorded run the following three probe commands each exited **0**. A checker FAIL is a row verdict. GNU diff exited 1 on differing inputs as expected.

```sh
python3 -B -P scripts/eng8h_gh0_lint.py /tmp/eng8hf4_src_H3 /tmp/eng8hf1_src_B "$TMPDIR/H3.json"
python3 -B -P "$TMPDIR/replay.py"
python3 -B -P "$TMPDIR/rules.py"
```

### Outputs in command order

```text
PASS {"guarded": 145, "excluded_by_order": 92, "internal_buffer_no_tensor": 7, "hand_mapped": 2} {"guard_statement": 120, "allowed_ENG8H-F2_R-HG4_deferred_check": 2, "allowed_ENG8H-F3_R-HH2_edge_flag": 8, "allowed_ENG8H-F2_R-HG5_prior_art": 2, "allowed_ENG8H-F2_R-HG5_snapshot": 12, "allowed_ENG8H-F2_R-HG5_restore": 1, "guard_inserted_in_existing_line": 19, "allowed_ENG8H-F2_R-HG1_include": 1, "allowed_ENG8H-F2_R-HG3_R-HG4_helper_prior_art": 2, "allowed_ENG8H-F2_R-HG3_R-HG4_helper_definition": 15, "allowed_ENG8H-F4_R-HI1_deferred_check_include_empty": 8, "allowed_ENG8-H_R-H1_helper_prior_art": 3, "allowed_ENG8-H_R-H1_helper_definition": 3, "allowed_ENG8-H_R-H1_and_ENG8H-F2_helper_definition": 2, "allowed_ENG8H-F1_R-HF4_helper_definition": 1, "tagged_guard_statement": 6, "allowed_ENG8H-F2_R-HG2_R-HG3_deferred_check": 3, "allowed_ENG8-H_declaration_change_listed": 3, "allowed_ENG8H-F1_R-HF2_R-HF3_hoisted_guard": 1, "allowed_ENG8H-F1_R-HF2_R-HF3_hoist_condition": 1, "allowed_ENG8H-F1_R-HF2_R-HF3_dispatch_wrapped_guard": 1, "allowed_ENG8H-F1_R-HF2_hoist_condition": 1, "allowed_ENG8H-F1_R-HF2_dispatch_wrapped_guard": 1, "allowed_ENG8H-F2_R-HG1_prior_art": 2, "allowed_ENG8H-F2_R-HG1_restore": 8, "allowed_ENG8H-F3_R-HH1_rewind": 1, "allowed_ENG8H-F1_R-HF3_hoist_condition": 3, "allowed_ENG8H-F1_R-HF3_hoisted_guard": 1, "allowed_ENG8H-F1_R-HF4_helper_declaration": 4, "allowed_ENG8-H_R-H1_helper_declaration": 1, "allowed_ENG8H-F2_R-HG3_R-HG4_helper_declaration": 11} launch rows 201

checker hashes match before/after
R8-01 edges/raw_gap PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 literal prefix R
R8-02 boundary/macro_split PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 not preceded by space or tab
R8-03 boundary/bytes_after PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 NUL byte
R8-04 clauses/s_str PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 not preceded by space or tab
R8-05 clauses/intro PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 invalid preprocessor directive
R8-06 clauses/hdr_dollar PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 comment opener in angle-bracket include header
R8-07 boundary/vt_dollar PASS FAIL FAIL_lexical_refusal 1 FAIL_lexical_refusal 1 vertical tab byte
H3 PASS 246 247 entire JSON equal
diff locations matched 247 in 10 files

HM1 exact physical line and reason on both paths 111 of 111
hm2/old_binary GNU diff 1 True False
hm2/header_binary GNU diff 1 True False
line/continuation PASS PASS [('guarded', '3')] ['guard_statement']
line/comment PASS PASS [('guarded', '3')] ['guard_statement']
line/raw PASS PASS [('guarded', '3')] ['guard_statement']
line/continued_header FAIL FAIL [('FAIL_lexical_refusal', '5')] ['FAIL_lexical_refusal']
line/continued_prefix PASS FAIL [('FAIL_lexical_refusal', '5')] ['FAIL_lexical_refusal']
hm2/old_binary PASS FAIL [('guarded', '3')] ['FAIL_no_unified_diff']
hm2/header_binary PASS FAIL [('guarded', '3')] ['FAIL_no_unified_diff']
hm3/null PASS FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
hm3/pragma PASS FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
hm3/define PASS FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
hm3/after_endif PASS FAIL [('FAIL_no_adjacent_guard', '6')] ['guard_statement']
hm3/branch PASS FAIL [('FAIL_no_adjacent_guard', '6')] ['guard_statement']
hm3/inside PASS FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
hm3/in_chain FAIL FAIL [('FAIL_no_adjacent_guard', '5')] ['guard_statement']
hm3/with_if FAIL FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
hm3/hand_barrier PASS FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
hm3/hand_control PASS PASS [('hand_mapped', '3')] ['guard_statement']
contract/first FAIL FAIL [('FAIL_no_adjacent_guard', '4')] ['guard_statement']
contract/second PASS PASS [('guarded', '5')] ['guard_statement']
hm6/guard FAIL FAIL [('FAIL_no_adjacent_guard', '4')] ['FAIL_unclassified']
hm6/call PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/interior PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/runs PASS PASS [('guarded', '3')] ['guard_statement']
hm7/left PASS PASS [('guarded', '3')] ['guard_statement']
hm7/right PASS PASS [('guarded', '3')] ['guard_statement']
hm7/both PASS PASS [('guarded', '3')] ['guard_statement']
hm7/different FAIL FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/literal FAIL FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_0 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_1 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_2 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_3 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_4 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_5 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_6 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_7 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_8 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_9 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_10 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_11 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_12 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_13 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_14 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_15 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_16 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_17 PASS FAIL [('FAIL_no_adjacent_guard', '3')] ['guard_statement']
hm7/op_18 PASS PASS [('guarded', '3')] ['guard_statement']
hm7/op_19 PASS PASS [('guarded', '3')] ['guard_statement']
hm7/op_20 PASS PASS [('guarded', '3')] ['guard_statement']
hm7/op_21 PASS PASS [('guarded', '3')] ['guard_statement']
total 161
```

The two Boolean fields after each GNU diff exit denote binary output and a hunk. Each case then shows baseline verdict, fixed verdict, fixed statement status and physical line, and fixed diff classes. Input generator and full paired rows are in `rules.py` and `rules.json`. Source inspection for R9-04 required no additional fixture. No requested probe was skipped. The initial census grep combined incompatible -P and -E options (exit 2, `grep: conflicting matchers specified`). Repeating with -P succeeded (exit 0).

### Round receipts read as evidence

GHM1 recorded 61 passing expectations, including the seven matching primary refusals. The sweep reported 73 FAIL and 6 PASS among 79 (SWEEP lines 2-7). MUTANTS records eight isolated variants (line 661), with eight kills in MUTANT_RESULTS (lines 7,60,96,149,195,248,301,354). GHM4 lines 2-6,42-48 supplied the checker hashes and scope. I checked the prior checker reconstructed from the old side of the read-only diff and the live checker against those pins. The two-path fixture checks and the changed control rows are in `eng8hf8_gates.py:102-110,141-194` and `eng8hf8_a2.py:12,22-65,81-106,126-142,172-210`. I did not execute the author's gates or tests.

### Operand census

Direct checker calls from grep only. Paths below are relative to `scripts/` except the test. The three excluded F2-F4 caller locations come from grep of `artifacts/eng8h_f8/OPERAND_CENSUS_A2.txt:24-26`. Their source files were never opened. The test was grepped only for names and line numbers.

| Function | Call sites |
|---|---|
| strip | eng8h_gh0_lint.py:564, eng8hf6_gates.py:195 |
| strip_if | eng8h_gh0_lint.py:480,485,494,510,523 |
| lint_file | eng8h_gh0_lint.py:906, eng8hf5_gates.py:90, tensor_cuda/tests/test_eng8h_host_guard.py:211 |
| function_of_lines | eng8h_gh0_lint.py:656 |
| blank_preprocessor | eng8h_gh0_lint.py:564 |
| diff_lint | eng8h_gh0_lint.py:907, eng8hf2_lint_rows.py:72, eng8hf3_lint_rows.py:92, eng8hf4_lint_rows.py:91, eng8hf5_gates.py:66,180, eng8hf6_gates.py:235, eng8hf7_gates.py:301 |

A2 uses F7 replay at `eng8hf8_a2.py:108`. The F7 lines 365-366 are mutation strings. The launch census defines its own strip at line 18.

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, supplied AGENTS instructions and REV9 dispatch.
- `orders/ENG8H_F8B_REV8_FORMAT_RULES.md`, `orders/ENG8H_F8B_A1_CONDITIONS.md`, `orders/ENG8H_F8B_A2_MUTANT_ROWS.md`.
- `scripts/eng8h_gh0_lint.py`, `docs/ENG8H_GH0_LINT_CONTRACT.md` and their read-only `72c3a0c6f` to `6bd02041b` diff. The live two-file diff against `6bd02041b` was empty. Also `scripts/eng8hf8_gates.py` and `scripts/eng8hf8_a2.py`.
- `artifacts/eng8h_rev8/findings.json`, `artifacts/eng8h_f7/GH0_LINT_H3.json`, `artifacts/eng8h_f8/{GHM1_ROWS,SWEEP_REV8,GHM2_TREE,GH0_LINT_H3,MUTANTS,MUTANT_RESULTS,GHM4_SCOPE}_A2.json`.
- Grep only in `scripts/` and `tensor_cuda/tests/` with L74 exclusions and the explicit test grep exception. Additional name matches came from `scripts/{eng8h_launch_census,eng5st_copy_deps,bwdf2_make_mutants,bwdf3_census,eng8h_suite,eng8h_mutants,eng8hf5_gates,eng8hf6_gates,eng8hf7_gates}.py` and the F8 operand census above.
- `/tmp/eng8hrev8_scratch/<pair>/{base,new}/tensor_cuda/src/kernels.cu` for precisely the seven Q1 pairs. Own scratch files `{before,replay,rules,write_review}.py`, `{H3,primary,rules,comparison}.json`, `tree-files.txt`, the 161 pairs under `cases/` identified in rules.json, and the two deliverables for verification.
- H3 and B were read as text or diff operands only. The following 39 relative paths occur in both trees.

```text
tensor_cuda/src/apa_sp1_1.cuh
tensor_cuda/src/apa_sp2.cuh
tensor_cuda/src/apa_spo/baseline_dump.cuh
tensor_cuda/src/apa_spo/d1.cuh
tensor_cuda/src/apa_spo/eb2b.cuh
tensor_cuda/src/apa_spo/eb2b_values.cuh
tensor_cuda/src/apa_spo/eb3.cuh
tensor_cuda/src/apa_spo/eb3_tuning.cuh
tensor_cuda/src/apa_spo/eb4.cuh
tensor_cuda/src/apa_spo/eb4_tuning.cuh
tensor_cuda/src/apa_spo/launcher.cuh
tensor_cuda/src/apa_spo/merge.cuh
tensor_cuda/src/apa_spo/packed.cuh
tensor_cuda/src/apa_spo/packed_launcher.cuh
tensor_cuda/src/apa_spo/packed_prefill.cuh
tensor_cuda/src/apa_spo/parallel.cuh
tensor_cuda/src/apa_spo/spq4.cuh
tensor_cuda/src/apa_spo/spq6.cuh
tensor_cuda/src/apa_spo/tensor.cuh
tensor_cuda/src/autograd.cpp
tensor_cuda/src/bindings.cpp
tensor_cuda/src/bwd_selftest.cpp
tensor_cuda/src/conv.cu
tensor_cuda/src/dda.cu
tensor_cuda/src/gemm_apa.cu
tensor_cuda/src/gemm_apa_refine.cuh
tensor_cuda/src/kernels.cu
tensor_cuda/src/matmul.cu
tensor_cuda/src/ops.cpp
tensor_cuda/src/paint_bake.cu
tensor_cuda/src/paint_inpaint.cu
tensor_cuda/src/paint_raster.cu
tensor_cuda/src/terrain.cu
tensor_cuda/src/terrain_objects.cu
tensor_cuda/include/dlpack/dlpack.h
tensor_cuda/include/tc/autograd.h
tensor_cuda/include/tc/bp_op_timing.h
tensor_cuda/include/tc/core.h
tensor_cuda/include/tc/ops.h
```

## Outside the questions

None pursued. Engine behavior, broader language coverage, speed and promotion are outside this review.

## Prior art

Ledger entry for REV9 · McKeeman, *Differential Testing for Software* (1998), supplied the paired comparison method. ISO C++17 [cpp.pre], [expr.ass] and [lex.digraph] supplied directive and operator spellings. GNU diffutils 3.10 (2023) supplied unified hunk locations and binary reporting. REV9 supplied the fixture positions, controls and row comparisons. Literature unverified — lead to check “McKeeman Differential Testing for Software 1998” and “ISO C++17 cpp.pre expr.ass lex.digraph”. No new production algorithm proposed.
