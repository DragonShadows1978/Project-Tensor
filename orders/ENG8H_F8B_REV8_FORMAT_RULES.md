# ENG8H-F8B: the GH0 source checker's input-format rules and its written contract (lab; Codex seat; last checker round)

Supersedes `orders/ENG8H_F8_REV8_LINT_GAPS.md` (`0f4a1439d`), whose first run stopped early with no product or
checker edit. That run's `artifacts/eng8h_f8/GHM0_REPRO.json` (GHM0 PASS), `MUTANTS.json` and `REGISTRATION.md`, and
`scripts/eng8hf8_gates.py`, are kept: reuse them, extend them, and record that you did. Do not read the superseded
order.

This round follows the confirm review `artifacts/eng8h_rev8/REPORT.md` and `findings.json` (`f119db80e`), which listed
seven source layouts (R8-01 to R8-07) that the checker reads differently from a C++ compiler.

**The owner's ruling** (2026-12-15): option A, on the condition that the checker's limits are written down and that
any layout that could cause trouble later is resolved. So this is the last round on the checker. Each listed layout
gets an input-format rule, and the checker's contract is written down.

ID reuse: R-HM1 to R-HM5 and GHM0 to GHM4 keep their meaning from the superseded order, restated here.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits and CPU runs are AUTHORIZED, limited to:
- `scripts/eng8h_gh0_lint.py`, for R-HM1 to R-HM3 only;
- the new file `docs/ENG8H_GH0_LINT_CONTRACT.md` (R-HM4);
- new `scripts/eng8hf8_*.py`;
- everything under `artifacts/eng8h_f8/`;
- scratch only under `/tmp/eng8hf8_*`. Point `TMPDIR` there for every command;
- logs: `logs/eng8hf8_*`.

**Read-only:**
- every other file here;
- every build in `tensor_cuda/build-eng8h/`, and every `/tmp/eng8hf1_*` to `/tmp/eng8hf7_*` path;
- the reviews' scratch `/tmp/eng8hrev5_scratch/` to `/tmp/eng8hrev8_scratch/` (you may copy their fixtures);
- every other worktree, and the production repository.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**No product change, no build, no GPU.** You run no GPU work of any kind.

## Why

`scripts/eng8h_gh0_lint.py` is a source checker: it confirms that each CUDA call in the engine sources has its storage
check placed in front of it. The test suite runs it on every test run (`test_source_every_statement_guarded`). The
engine's own refusal at each call site is the runtime behaviour; the checker confirms placement. The checker reads
house-style C++. The review listed source layouts where its reading and a compiler's differ. Each one gets a format
rule: the checker reports the file as not in its input format, which is a FAIL, instead of reading it.

The lead's census of Build H3's sources (`/tmp/eng8hf4_src_H3`) found none of the layouts below: no NUL, VT or FF byte;
no line splice after a non-blank character; no `#` line that is not a directive; no comment opener inside an
`#include <...>` name; no `#define` of a literal prefix. CUDA calls do sit inside `#if` regions
(`tensor_cuda/src/apa_spo/eb3.cuh:130-160`, `tensor_cuda/src/apa_spo/packed_launcher.cuh:63-122`), so the `#if` rule is
about a directive between a check and its call, not about the region.

## Lead rulings (binding)

- **R-HM1, format rules for R8-01 to R8-07.** The checker writes a file-level `FAIL_lexical_refusal` row naming the
  layout and its LF line for any source that contains:
  - a NUL byte, a vertical tab or a form feed, anywhere (R8-03, R8-07);
  - a backslash-LF splice whose preceding byte is not a space or a tab (R8-02, R8-04);
  - a line whose first non-blank byte is `#` and whose next non-blank text is not a directive name or the end of the
    line, for example `##` (R8-05);
  - `//` or `/*` inside the header name of an `#include <...>` (R8-06);
  - a `#define` (or `#undef`) of a string or character literal prefix: `R`, `u8`, `u`, `U`, `L`, `u8R`, `uR`, `UR` or
    `LR` (R8-01).
- **R-HM2, binary diffs (R8-03):** when GNU diff reports a changed file as binary, or gives no unified hunk for a
  file whose bytes differ, the checker writes a FAIL row for that file.
- **R-HM3, no directive between a check and its call (ENG8H-LINT-PP):** a check counts for a call only when no
  preprocessor directive line lies between them. A check in one `#if` branch never counts for a call in another
  branch or after `#endif`.
- **R-HM4, the contract, written down:** `docs/ENG8H_GH0_LINT_CONTRACT.md` states, in plain words:
  - what the checker checks and what it does not (placement and operand coverage of each call's guard, not the runtime
    behaviour);
  - the accepted source subset, every refusal rule with its review item, and that a refusal is a FAIL;
  - the remaining limits, if any, each with why it cannot cause a wrong PASS on house-style code (it needs a layout
    the checker rejects, and which rule rejects it);
  - where the checker runs (`test_source_every_statement_guarded`, and GH0 in each ENG8-H round).
  Keep it under 120 lines.
- **R-HM5, scope:** no other change to the checker: no allowlist row, rule, class name or message besides R-HM1 to R-HM3.
  The product, the tests and every build stay as they are.

## Gates (registered before any after-run)

- **GHM0, reproduce first,** on the checker as committed at `72c3a0c6f`, before any edit: each of REV8's primary fixtures
  (`edges/raw_gap`, `boundary/macro_split`, `boundary/bytes_after`, `clauses/s_str`, `clauses/intro`,
  `clauses/hdr_dollar`, `boundary/vt_dollar`) gives the verdict the review recorded.
- **GHM1 (CPU), on the fixed lint:**
  - every REV8 primary fixture, and the review's named siblings (`edges/raw_comment`, `clauses/s_char`,
    `edges/prefix`, `clauses/hash_join`, `clauses/pre_hash`, `clauses/hdr_unicode`, `boundary/ff_dollar`): each gives
    FAIL, with a refusal row or a FAIL row;
  - one fixture per R-HM1 clause, one binary-diff fixture (R-HM2), and two `#if` fixtures (R-HM3): a guard in an
    `#if` branch with the call after `#else`, and a guard before `#ifdef` with the call inside it. Each gives FAIL;
  - acceptance controls, each with no refusal row and the same rows as on `72c3a0c6f`: a continued `#define` with a
    space before each backslash (the form of `tensor_cuda/src/kernels.cu:744-748`); `#include <sys/types.h>`; a guard
    and its call together inside one `#if` branch; and F7's five acceptance controls.
- **GHM2 (CPU), no change on the real tree:**
  - the checker on Build H3's tree inputs, as F7 ran it for `artifacts/eng8h_f7/GH0_LINT_H3.json`, gives the same
    verdict and the same statement and diff rows (file, function, class, line text, line number). If any row differs,
    STOP and report it with its source line;
  - F4's lint rows (`artifacts/eng8h_f4/LINT_ROWS_H3.json`) give F4's verdicts;
  - `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded` passes in both lanes
    (`CUDA_VISIBLE_DEVICES=99` and empty), run by node ID with `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`.
- **GHM3, mutants.** `artifacts/eng8h_f8/MUTANTS.json` is written before any mutant runs. Each mutant is a patched copy
  under `/tmp/eng8hf8_mut/`, never the worktree file.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHM1 | the NUL, VT and FF refusal removed | GHM1 `boundary/bytes_after` |
  | mHM2 | the splice-after-non-blank refusal removed | GHM1 `boundary/macro_split` |
  | mHM3 | the literal-prefix `#define` refusal removed | GHM1 `edges/raw_gap` |
  | mHM4 | the binary-diff FAIL removed | GHM1 binary-diff fixture |
  | mHM5 | a guard may cover a call across a directive again | GHM1 `#if`/`#else` fixture |

- **GHM4, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`;
  `git diff 72c3a0c6f -- tensor_cuda` is empty at the end.

**Registered acceptance:** GHM0 to GHM4 pass (GHM0 is already PASS from the first run; re-run it once and record both).
Then a diff-only confirm with closed questions: each R8 item, each new rule, and the real tree.

## Mechanism & scope

- **Measures:** whether every known lint gap is refused, whether the real tree's results are unchanged, and whether
  the checker's contract is written down.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F7_REV7_LINT_SUBSET.md`
- **Exercises:**
  - the checker on constructed fixtures and on H3's tree inputs;
  - one test ID that runs the checker's statement rule.
- **Does not cover:**
  - the product;
  - ENG8H-STALE4 and the registered engine successors;
  - GPU behaviour, speed and promotion.
- **Required evidence:**
  - the checker diff, with sha256 before and after;
  - `docs/ENG8H_GH0_LINT_CONTRACT.md`;
  - `GHM0_REPRO.json`, `GHM1_ROWS.json`, `GHM2_TREE.json`, `GH0_LINT_H3.json`, `MUTANTS.json`,
    `MUTANT_RESULTS.json`, `GHM4_SCOPE.json`;
  - the CHANGELOG entry.
- **Operand census:** every caller of `strip`, `strip_if`, `prev_stmt`, `lint_file`, `function_of_lines`,
  `blank_preprocessor` and `diff_lint` in `scripts/` and `tensor_cuda/tests/` (grep only). List them.
- **Baseline isolation:** the checker at `72c3a0c6f` is the reference. Production is read-only.
- **Forbidden configuration:**
  - any change outside R-HM1 to R-HM4;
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
- **L12:** the inherited gate is GHM2: the checker's rows on H3's tree, F7 against F8.
- **L16:** the cheapest pass would refuse only the review's fixtures. The per-clause fixtures, the acceptance
  controls, GHM2 and the five mutants exclude it.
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
    `scripts/eng8h_gh0_lint.py` and the review fixtures: the CUDA call names the statement rule matches. ENG8H-F5 to
    F7 read the same kinds of files on Codex with no stop.
  - Plain wording: input-format rules for a source checker.
  - The first run of the superseded order stopped at the provider's filter after GHM0. This order is reworded. Build
    control-byte fixtures as bytes in Python and write them to files; never print fixture bytes to the terminal;
    summarise fixtures by name and line number in your messages.
  - On a second filter stop (SHIM-DONE exit=69), the lead moves the order to a Claude seat.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs: none over 1 GB.
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_f8/REPORT.md`).
- **L186:** n/a (no test outcome changes: GHM2 requires the one test ID to keep passing).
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
  is allowed (`# ENG8H-F8 R-HM1`). Put your CHANGELOG entry (date, order id, what changed, the ruling, commit left
  blank) in the report.
- **Prior Art Directive:** annotate each code site and the report. Known: the C++ standard's translation phases and
  preprocessing directives ([lex.phases], [cpp.pre], [cpp.include]); GNU diff's binary-file detection; and restricted
  language subsets such as MISRA C. Write "no prior art known to me" where none applies.

## Done

Write `artifacts/eng8h_f8/REPORT.md`. Then end with a final message that gives, verbatim:
- GHM0 to GHM4, each PASS or FAIL, with receipt paths;
- the checker diff with sha256 before and after;
- the contract document's text;
- the GHM0 and GHM1 rows and the GHM2 comparison;
- the mutant table;
- the operand census;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
