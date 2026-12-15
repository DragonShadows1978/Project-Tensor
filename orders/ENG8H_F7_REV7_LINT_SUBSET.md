# ENG8H-F7: the GH0 lint accepts a declared house-style subset and refuses the rest; conditions keep literal values (lab; Codex seat)

Follows the confirm review `artifacts/eng8h_rev7/REPORT.md` and `findings.json` (Codex seat). R6-01 to R6-04 are
FIXED. The review found four BLOCKING false passes and two MINOR false rejections, R7-01 to R7-06, on constructed
sources.

ID reuse: none. The rulings here are R-HL1 to R-HL4.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits and CPU runs are AUTHORIZED, limited to:
- `scripts/eng8h_gh0_lint.py`, for R-HL1 and R-HL2 only;
- new `scripts/eng8hf7_*.py`;
- everything under `artifacts/eng8h_f7/`;
- scratch only under `/tmp/eng8hf7_*`. Point `TMPDIR` there for every command;
- logs: `logs/eng8hf7_*`.

**Read-only:**
- every other file here;
- every build in `tensor_cuda/build-eng8h/`, and every `/tmp/eng8hf1_*` to `/tmp/eng8hf6_*` path;
- the reviews' scratch `/tmp/eng8hrev5_scratch/`, `/tmp/eng8hrev6_scratch/` and `/tmp/eng8hrev7_scratch/` (you may
  copy their fixtures);
- every other worktree, and the production repository.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**No product change, no build, no GPU.** You run no GPU work of any kind.

## Why

The lint checks engine sources that seats write in house style. Each confirm review has found constructed sources
where the lint's reading differs from a compiler's: REV5 one, REV6 four, REV7 six. Five of REV7's six come from
constructs the engine does not use: a non-ASCII character or `$` in an identifier, a line splice inside a comment or
after trailing whitespace, a raw string inside a continued directive, and a byte order mark. So the lint's contract is
narrowed to a declared subset. Inside it, the lint must read sources as a compiler does. Outside it, the lint refuses.

R7-01 is different. The guard-placement rule compares a guard's `if` condition with the call's, and F6's literal
masking makes `if (mode == 'A')` and `if (mode == 'B')` compare equal.

The lead's census of Build H3's sources (`/tmp/eng8hf4_src_H3`) found none of the subset's refused constructs. Every
non-ASCII byte in the tree is inside a comment or literal. There is no `$`, trigraph, digraph or `\u` escape outside
literals; no backslash before trailing whitespace; and no splice outside a `#` directive. No directive splice comes
with a comment or a raw string. Raw strings appear only outside directives (`tensor_cuda/src/bindings.cpp:1365` and
`:2791`).

## Lead rulings (binding)

- **R-HL1, the subset (R7-02 to R7-06):** the lint refuses, with a file-level `FAIL_lexical_refusal` row naming the
  construct and its LF line, any source that contains:
  - anywhere in the file, comments and literals included:
    - a CR byte (as F6);
    - a backslash followed by one or more spaces or tabs and then LF;
    - a backslash-LF splice inside a comment, a string literal, a character literal or a raw string literal;
    - an unterminated comment or literal (as F6);
  - outside comments and literals:
    - any byte that is not printable ASCII, tab or LF (a leading byte order mark included);
    - `$`;
    - a trigraph (`??` followed by one of `= / ' ( ) ! < > -`) or a digraph (`<%`, `%>`, `<:` not followed by `:`,
      `:>`, `%:`);
    - a backslash anywhere except as the last byte before LF;
  - a backslash-LF splice, unless it is on a preprocessor directive line or its continuation lines, and that logical
    line contains no comment opener (`//` or `/*`) and no raw string literal.

  F6's lexer stays the way it reads every accepted source.
- **R-HL2 (R7-01), conditions keep literal values:** when the guard-placement rule compares a guard's condition with a
  call's condition, it compares a view in which comments are blanked and literal contents are kept, with whitespace
  removed as now. Two conditions match only if that text is identical.
- **R-HL3, rulings by contract:** the refusals of R7-05 (a raw string in a continued directive) and R7-06 (a byte order
  mark) are the ruled outcome under R-HL1, not false rejections. R7-04's identifiers (a combining mark, `$`) are refused
  under R-HL1.
- **R-HL4, scope:** no other change to the lint: no allowlist row, rule, class name or message, besides R-HL1's
  refusal rows and R-HL2's comparison. The product, the tests and every build stay as they are.

## Gates (registered before any after-run)

- **GHL0, reproduce first,** on the lint as committed at `7c2cca0a3`, before any edit: each of REV7's primary
  fixtures (`edges1/mode_A`, `splice1/continued`, `splice1/gnu`, `matrix1/combining`, `edges1/raw_directive`,
  `edges1/bom`) gives the verdict the review recorded.
- **GHL1 (CPU), on the fixed lint:**
  - R7-01: `edges1/mode_A` gives FAIL (the copy is not covered); the control with the same character in both
    conditions (`edges1/mode_B`, or your own if that fixture differs) keeps the copy guarded;
  - R7-02 to R7-04, with the review's named siblings (`splice1/split`, `splice1/outside`, `edges1/miss_block`,
    `edges1/miss_str`, `edges1/miss_char`, `edges1/miss_raw`, `matrix1/unclosed`, `matrix1/dollar`, `edges1/gnu_space`,
    `edges1/combining`, `edges1/dollar`): each gives FAIL with a refusal row;
  - R7-05 and R7-06 (`edges1/raw_directive`, `edges1/bom`): each gives FAIL with a refusal row;
  - one fixture per R-HL1 clause not covered above (a `\u` escape in an identifier, a trigraph, each digraph, a
    backslash not before LF outside literals): each gives a refusal row;
  - acceptance controls, each with no refusal row and the same rows as on `7c2cca0a3`: a continued `#define` with an
    ordinary string literal (the form of `tensor_cuda/src/kernels.cu:744-748`); non-ASCII text inside a comment and
    inside a string literal; a raw string outside a directive; `<::` in a template argument.
- **GHL2 (CPU), no change on the real tree:**
  - the lint on Build H3's tree inputs, as F6 ran it for `artifacts/eng8h_f6/GH0_LINT_H3.json`, gives the same
    verdict and the same statement and diff rows (file, function, class, line text, line number). If any row differs,
    STOP and report it with its source line;
  - F4's lint rows (`artifacts/eng8h_f4/LINT_ROWS_H3.json`) give F4's verdicts;
  - `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded` passes in both lanes
    (`CUDA_VISIBLE_DEVICES=99` and empty), run by node ID with `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`.
- **GHL3, mutants.** `artifacts/eng8h_f7/MUTANTS.json` is written before any mutant runs. Each mutant is a patched copy
  under `/tmp/eng8hf7_mut/`, never the worktree file.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHL1 | the non-ASCII-outside-literals refusal removed | GHL1 `matrix1/combining` |
  | mHL2 | the directive-splice-with-comment refusal removed | GHL1 `splice1/continued` |
  | mHL3 | the backslash-whitespace-LF refusal removed | GHL1 `splice1/gnu` |
  | mHL4 | conditions compared on the masked view again | GHL1 `edges1/mode_A` |

- **GHL4, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`;
  `git diff 7c2cca0a3 -- tensor_cuda` is empty at the end.

**Registered acceptance:** GHL0 to GHL4 pass. Then a diff-only confirm review, whose question is limited to sources
inside the subset.

## Mechanism & scope

- **Measures:** whether the lint refuses every source outside the declared subset, reads every source inside it as a
  compiler does, and matches conditions with their literal values.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F6_REV6_LINT_LEXER.md`
- **Exercises:**
  - the lint on constructed fixtures and on H3's tree inputs;
  - one test ID that runs the lint's statement rule.
- **Does not cover:**
  - the product;
  - preprocessor conditionals (ENG8H-LINT-PP);
  - ENG8H-STALE4 and the registered engine successors;
  - GPU behaviour, speed and promotion.
- **Required evidence:**
  - the lint diff, with sha256 before and after;
  - `GHL0_REPRO.json`, `GHL1_ROWS.json`, `GHL2_TREE.json`, `GH0_LINT_H3.json`, `MUTANTS.json`,
    `MUTANT_RESULTS.json`, `GHL4_SCOPE.json`;
  - the CHANGELOG entry.
- **Operand census:** every caller of `strip`, `strip_if`, `lint_file`, `function_of_lines`, `blank_preprocessor` and
  `diff_lint` in `scripts/` and `tensor_cuda/tests/` (grep only). List them.
- **Baseline isolation:** the lint at `7c2cca0a3` is the reference. Production is read-only.
- **Forbidden configuration:**
  - any change outside R-HL1 and R-HL2;
  - an edit to any test, product file or build;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`;
  - changing a registered expectation after seeing a result.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Nothing in this round uses more than 1 GB;
  if a step would, run it in `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue` and only with
  `MemAvailable` at or above 12 GB.
- **Time:** every command under 10 minutes. The round's ceiling is 4 hours of wall time. At the ceiling, stop and
  report what passed and what did not.
- **Disk:** stop below 25 GB free on `/mnt/ForgeRealm` and below 20 GB on the root disk.
- **GPU:** never call a GPU step, never run `forge-gpu-run` or `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours beyond the two lanes above (`99`, or empty).

## Registration checklist (order-lint)

- **L01:** the instruments are `python3`, GNU `diff` and `pytest`. Run `diff --version` and `python3 -m pytest
  --version` first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 87 and line 88: "the same rows as on `7c2cca0a3`" compares each control's row list (function, class, line
    text) exactly.
  - line 91 and line 92: GHL2's "same verdict and the same statement and diff rows" compares the verdict and each
    row's file, function, class, line text and line number with F6's receipt, never its timestamps.
  - line 66: R-HL2's "match only if that text is identical" compares two condition strings exactly; no clock field.
  - line 75: GHL0's "reproduce" compares each fixture's verdict with the review's recorded verdict; no clock field.
- **L12:** the inherited gate is GHL2: the lint's rows on H3's tree, F6 against F7.
- **L16:** the cheapest pass would refuse only the review's fixtures. The per-clause fixtures, the acceptance controls,
  GHL2 and the four mutants exclude it.
- **L35:** your registrations may fix cases. They may not remove, narrow or reclassify anything a gate covers. If a
  clause cannot hold as written, stop and report RED; do not substitute another mechanism.
- **L38:** no test changes.
- **L41:** each mutant names its expected failing row in `MUTANTS.json`, written before it runs.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts is repaired at most 3 times, each recorded.
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99` or empty, as each lane needs. CUDA_VISIBLE_DEVICES overrides:
  census `grep -rn "CUDA_VISIBLE_DEVICES" scripts/eng8h_gh0_lint.py tensor_cuda/tensor_cuda` before the first run.
  Guard: no run imports a file with a hit. compute-sanitizer is never run.
- **L64:** reads are this worktree and the reviews' scratch fixtures.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py` (run by node ID only, never opened),
  `tensor_cuda/tests/support/`, `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, `scripts/eng8h_probe.py`,
  `scripts/eng8h_special.py`, `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`,
  `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`,
  `artifacts/eng8h_f4/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds hits in
    `scripts/eng8h_gh0_lint.py` and the review fixtures: the CUDA call names the statement rule matches. ENG8H-F5 and
    F6 read the same kinds of files on Codex with no stop.
  - Plain wording: input rules for a text checker.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs: none over 1 GB.
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_f7/REPORT.md`).
- **L186:** n/a (no test outcome changes: GHL2 requires the one test ID to keep passing).
- **All other lessons:** n/a (no build, no product write, no staged commands).

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- **No deletes:** never remove any file outside `/tmp`; list anything that should go in the report. Never kill a
  process you did not start. To set a first attempt aside, rename it inside your writable set and say so.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a line does or why it is correct; a bare order tag where a line would look wrong
  is allowed (`# ENG8H-F7 R-HL1`). Put your CHANGELOG entry (date, order id, what changed, the ruling, commit left
  blank) in the report.
- **Prior Art Directive:** annotate each code site and the report. Known: the C++ standard's translation phases,
  trigraphs, digraphs and universal character names ([lex.phases], [lex.trigraph] removed in C++17,
  [lex.digraph], [lex.charset]); GNU CPP's backslash-whitespace-newline extension; and allowlisted-subset checkers such
  as MISRA C's restricted language subset. Write "no prior art known to me" where none applies.

## Done

Write `artifacts/eng8h_f7/REPORT.md`. Then end with a final message that gives, verbatim:
- GHL0 to GHL4, each PASS or FAIL, with receipt paths;
- the lint diff with sha256 before and after;
- the GHL0 and GHL1 rows and the GHL2 comparison;
- the mutant table;
- the operand census;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
