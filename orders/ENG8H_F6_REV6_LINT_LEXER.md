# ENG8H-F6: the GH0 lint reads comments and literals as a compiler does, and refuses what it cannot read (lab; Codex seat)

Follows the confirm review `artifacts/eng8h_rev6/REPORT.md` and `findings.json` (Codex seat). R5-01 is FIXED. The
review found three BLOCKING false passes and one MINOR false rejection, R6-01 to R6-04. Each one is a source where the
lint's view of comments and line ends differs from a C++ compiler's. F5 made the lint keep CR bytes, but its
`strip()` still treats only LF as a line end.

ID reuse: none. The rulings here are R-HK1 to R-HK3.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits and CPU runs are AUTHORIZED, limited to:
- `scripts/eng8h_gh0_lint.py`, for R-HK1 only;
- new `scripts/eng8hf6_*.py`;
- everything under `artifacts/eng8h_f6/`;
- scratch only under `/tmp/eng8hf6_*`. Point `TMPDIR` there for every command;
- logs: `logs/eng8hf6_*`.

**Read-only:**
- every other file here;
- every build in `tensor_cuda/build-eng8h/`, and every `/tmp/eng8hf1_*` to `/tmp/eng8hf5_*` path;
- the reviews' scratch `/tmp/eng8hrev5_scratch/` and `/tmp/eng8hrev6_scratch/` (you may copy their fixtures);
- every other worktree, and the production repository.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**No product change, no build, no GPU.** You run no GPU work of any kind.

## Why

`strip()` (lint lines 62-65) blanks block comments, then line comments, then string literals, each with a regex over
the whole text. A C++ compiler instead reads the text once from left to right, and a bare CR or CR LF ends a line for
it. So the lint and the compiler can disagree on what is code:
- R6-01 and R6-02: a bare CR after `//` ends the comment for the compiler, but the lint blanks the code after it.
- R6-03: CR LF line ends move a statement's start, so a tensor copy matches an internal-copy exemption.
- R6-04: CR LF line ends break the guard-adjacency rule for a guarded copy.

The same ordering gap also lets a comment opener inside a string literal (`"//"`), or a quote inside a raw string or
character literal, change what the lint treats as code. The engine has no CR byte and no line splice outside `#`
directives. It does have raw string literals (`tensor_cuda/src/bindings.cpp:1365` and `:2791`).

## Lead rulings (binding)

- **R-HK1 (R6-01 to R6-04), one lexer:**
  - `strip()` becomes a single left-to-right pass over the untranslated text. At each position it recognises, by what
    comes first:
    - a line comment `//` to the next LF;
    - a block comment `/* ... */`;
    - an ordinary string literal, with escapes;
    - a character literal, with escapes;
    - a raw string literal `R"delim( ... )delim"`, with or without the `u8`, `u`, `U` or `L` prefix.
  - It blanks the inside of each one with spaces, keeps every LF so that line numbers count LF only, and keeps the
    quote characters, as `strip()` does now.
  - It refuses, with a file-level FAIL row naming the construct and its LF line number:
    - any CR byte;
    - a backslash followed by LF outside a preprocessor directive line or its continuation lines;
    - an unterminated block comment, string literal, character literal or raw string literal.
  - A refusal row makes the lint's verdict FAIL, from both `lint_file` and `diff_lint`'s paths through `main`.
- **R-HK2, R6-04 by contract:** a source with CR LF line ends is refused under R-HK1. That refusal is the ruled outcome
  for R6-04, not a false rejection.
- **R-HK3, scope:** no other change to the lint: no allowlist row, rule, class name or message besides the refusal
  row. The product, the tests and every build stay as they are.

## Gates (registered before any after-run)

- **GHK0, reproduce first,** on the lint as committed at `f8968f372`, before any edit:
  - R6-01 to R6-04, with the review's fixtures: each gives the review's verdict;
  - three lexer controls you construct, each a CUDA copy call on the same line after a literal: (i) after `"//"`;
    (ii) after a raw string containing `"` and `//`; (iii) after the character literal `'"'`. Record what F5 reports
    for the call. A control that F5 already handles correctly is reported, not a STOP.
- **GHK1 (CPU), on the fixed lint:**
  - R6-01, R6-02, R6-03 and R6-04, and REV5's fixture: each verdict is FAIL with a refusal row naming the CR byte and
    its LF line;
  - each of the three lexer controls reports the call with the same statement row and guard status as the same source
    with the literal replaced by spaces of the same length;
  - a comment-splice control (a `//` comment ending in a backslash, then a guard line) gives a refusal row;
  - a `#define` with continuation lines gives no refusal row and the same rows as on `f8968f372`;
  - an unterminated string control and an unterminated block-comment control each give a refusal row.
- **GHK2 (CPU), no change on the real tree:**
  - the lint on Build H3's tree inputs, as F5 ran it for `artifacts/eng8h_f5/GH0_LINT_H3.json`, gives the same
    verdict and the same statement and diff rows (file, function, class, line text, line number). If any row differs,
    STOP and report it with its source line;
  - F4's lint rows (`artifacts/eng8h_f4/LINT_ROWS_H3.json`) give F4's verdicts;
  - `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded` passes in both lanes
    (`CUDA_VISIBLE_DEVICES=99` and empty), run by node ID with `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`.
- **GHK3, mutants.** `artifacts/eng8h_f6/MUTANTS.json` is written before any mutant runs. Each mutant is a patched copy
  under `/tmp/eng8hf6_mut/`, never the worktree file.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHK1 | the CR refusal removed | GHK1 R6-01 row (no refusal row, verdict PASS) |
  | mHK2 | the splice refusal removed | GHK1 comment-splice row |
  | mHK3 | string literals lexed after line comments (F5's order) | GHK1 control (i) |
  | mHK4 | raw string literals lexed as ordinary strings | GHK1 control (ii) |

- **GHK4, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`;
  `git diff f8968f372 -- tensor_cuda` is empty at the end.

**Registered acceptance:** GHK0 to GHK4 pass. Then a diff-only confirm review.

## Mechanism & scope

- **Measures:** whether the lint's view of comments, literals and line ends matches a C++ compiler's on every source it
  accepts, and whether it refuses every source it cannot read that way.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F5_REV5_LINT_CR.md`
- **Exercises:**
  - the lint on constructed fixtures and on H3's tree inputs;
  - one test ID that runs the lint's statement rule.
- **Does not cover:**
  - the product;
  - preprocessor conditionals: the lint reads every `#if` branch (registered as ENG8H-LINT-PP);
  - ENG8H-STALE4 and the registered engine successors;
  - GPU behaviour, speed and promotion.
- **Required evidence:**
  - the lint diff, with sha256 before and after;
  - `GHK0_REPRO.json`, `GHK1_ROWS.json`, `GHK2_TREE.json`, `GH0_LINT_H3.json`, `MUTANTS.json`,
    `MUTANT_RESULTS.json`, `GHK4_SCOPE.json`;
  - the CHANGELOG entry.
- **Operand census:** every caller of `strip`, `lint_file`, `function_of_lines`, `blank_preprocessor` and `diff_lint`
  in `scripts/` and `tensor_cuda/tests/` (grep only). List them.
- **Baseline isolation:** the lint at `f8968f372` is the reference. Production is read-only.
- **Forbidden configuration:**
  - any change outside R-HK1;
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
  - line 73 and line 76: "the same statement row and guard status" and "the same rows as on `f8968f372`" compare each
    fixture's row list (function, class, line text) exactly.
  - line 79 and line 80: GHK2's "same verdict and the same statement and diff rows" compares the verdict and each
    row's file, function, class, line text and line number with F5's receipt, never its timestamps.
- **L12:** the inherited gate is GHK2: the lint's rows on H3's tree, F5 against F6.
- **L16:** the cheapest pass would special-case the review's four fixtures (refuse CR only). The three lexer controls,
  the splice and unterminated controls, mHK3 and mHK4 exclude it.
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
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 5 hits
    in `scripts/eng8h_gh0_lint.py` and some in the review fixtures: the CUDA call names the statement rule matches.
    ENG8H-F5 read the same files on Codex with no stop.
  - Plain wording: a lexer in a text checker.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs: none over 1 GB.
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_f6/REPORT.md`).
- **L186:** n/a (no test outcome changes: GHK2 requires the one test ID to keep passing).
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
  is allowed (`# ENG8H-F6 R-HK1`). Put your CHANGELOG entry (date, order id, what changed, the ruling, commit left
  blank) in the report.
- **Prior Art Directive:** annotate each code site and the report. Known: the C++ standard's translation phases 1 to 3
  and its raw string literals ([lex.phases], [lex.string], C++11), and GNU cpp's line-end handling (CR, LF and CR LF).
  Write "no prior art known to me" where none applies.

## Done

Write `artifacts/eng8h_f6/REPORT.md`. Then end with a final message that gives, verbatim:
- GHK0 to GHK4, each PASS or FAIL, with receipt paths;
- the lint diff with sha256 before and after;
- the GHK0 and GHK1 rows and the GHK2 comparison;
- the mutant table;
- the operand census;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
