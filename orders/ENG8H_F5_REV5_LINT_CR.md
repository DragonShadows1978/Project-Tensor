# ENG8H-F5: the GH0 lint counts source lines by LF only (implementing round, lab; Codex seat)

Follows the confirm review `artifacts/eng8h_rev5/REPORT.md` and `findings.json` (Codex seat, `6fe105042`). That review
found the product change clean and one MINOR item in the lab lint, R5-01.

ID reuse: none. The rulings here are R-HJ1 and R-HJ2.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits and CPU runs are AUTHORIZED, limited to:
- `scripts/eng8h_gh0_lint.py`, for R-HJ1 only;
- new `scripts/eng8hf5_*.py`;
- everything under `artifacts/eng8h_f5/`;
- scratch only under `/tmp/eng8hf5_*`. Point `TMPDIR` there for every command;
- logs: `logs/eng8hf5_*`.

**Read-only:**
- every other file here. The lead's GPU runner is writing `artifacts/eng8h_f4/gpu/` and
  `artifacts/eng8h_f4/suite/gpu_H3/` while you work, and reads `/tmp/eng8hf4_*`;
- every build in `tensor_cuda/build-eng8h/`, and every `/tmp/eng8hf1_*` to `/tmp/eng8hf4_*` path;
- the review's scratch `/tmp/eng8hrev5_scratch/` (you may copy its fixtures);
- every other worktree, and the production repository.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**No product change, no build, no GPU.** You run no GPU work of any kind.

## Why

`scripts/eng8h_gh0_lint.py` checks that every CUDA call in the engine sources has its storage check, and that every
added line in a diff is either a check or an allowlisted line in a named function. Its diff parser counts lines by LF
only (R-HI3), as GNU diff does. Its two source reads do not: `lint_file` (line 202) and `diff_lint`'s
line-to-function map (line 406) open the source with Python's default universal newlines, which also turn a bare CR
into a line break. A bare CR inside an added line then shifts the map, and a change in one function can be matched to
another function's allowlist entry (R5-01, with the review's two-function fixture in
`/tmp/eng8hrev5_scratch/cr/`).

## Lead rulings (binding)

- **R-HJ1 (R5-01):** every source read in the lint whose text feeds a line number reads the file without newline
  translation, so that its line numbers count LF only, the same as GNU diff's hunk numbers and the diff parser. That
  covers line 202 and line 406. Nothing else in the lint changes: no allowlist row, no rule, no message.
- **R-HJ2, scope:** no other file changes. The product, the tests and every build stay as they are at `7e04bb67e`.

## Gates (registered before any after-run)

- **GHJ0, reproduce first,** on the lint as committed at `7e04bb67e`, before any edit: the review's two-function
  bare-CR fixture gives no FAIL row (the false pass). Write `artifacts/eng8h_f5/GHJ0_REPRO.json` with the rows.
- **GHJ1 (CPU), on the fixed lint:**
  - the bare-CR fixture gives a FAIL row naming `other_op` for `  if (other.numel() > 0)`;
  - the review's space and form-feed controls give the same rows as on `7e04bb67e` (each FAILs naming `other_op`);
  - a CRLF control (the same fixture with every line ending in CR LF) maps each added line to the same function as
    the LF fixture;
  - a statement control for line 202: a source with a bare CR before a CUDA call reports that call's line as GNU diff
    numbers it (LF count), and the same source without the CR reports the line it had before the edit.
- **GHJ2 (CPU), no change on the real tree:**
  - the lint on Build H3's tree inputs, exactly as F4 ran it for `GH0_LINT_H3.json`, gives the same verdict and the
    same rows (file, function, class, line text) as `artifacts/eng8h_f4/GH0_LINT_H3.json`;
  - F4's lint rows (`artifacts/eng8h_f4/LINT_ROWS_H3.json`: 14 parser rows, 7 tree rows) give F4's verdicts;
  - `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded` passes in both lanes
    (`CUDA_VISIBLE_DEVICES=99` and empty), run by node ID with `PYTHONPATH=tensor_cuda/build-eng8h/H3/pkg`. It reads
    the lint from this worktree.
- **GHJ3, mutant.** `artifacts/eng8h_f5/MUTANTS.json` is written before the mutant runs.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHJ1 | line 406's read reverts to universal newlines | GHJ1 bare-CR row (no FAIL row) |

  The mutant is a patched copy under `/tmp/eng8hf5_mut/`, never the worktree file.
- **GHJ4, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`;
  `git diff 7e04bb67e -- tensor_cuda` is empty at the end.

**Registered acceptance:** GHJ0 to GHJ4 pass. Then a diff-only confirm review.

## Mechanism & scope

- **Measures:** whether the lint's source line numbers count LF only, and whether its results on the real tree are
  unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F4_REV4_FIXES.md`
- **Exercises:**
  - the lint on constructed fixtures and on H3's tree inputs;
  - one test ID that runs the lint's statement rule.
- **Does not cover:**
  - the product, which REV5 found clean;
  - ENG8H-STALE4 (four superseded F3 test rows), which waits for a later order;
  - ENG-FROZEN-ACCUM, ENG-SAVED-VERSION and ENG-GRADMODE-GLOBAL;
  - GPU behaviour, speed and promotion.
- **Required evidence:**
  - the lint diff, with sha256 before and after;
  - `GHJ0_REPRO.json`, `GHJ1_ROWS.json`, `GHJ2_TREE.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`,
    `GHJ4_SCOPE.json`;
  - the CHANGELOG entry.
- **Operand census:** every caller of `lint_file`, `function_of_lines` and `diff_lint` in `scripts/` and
  `tensor_cuda/tests/` (grep only). List them.
- **Baseline isolation:** the lint at `7e04bb67e` is the reference. Production is read-only.
- **Forbidden configuration:**
  - any change outside R-HJ1;
  - an edit to any test, product file or build;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`;
  - changing a registered expectation after seeing a result.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Nothing in this round uses more than 1 GB;
  if a step would, run it in `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue` and only with
  `MemAvailable` at or above 12 GB.
- **Time:** every command under 10 minutes. The round's ceiling is 3 hours of wall time. At the ceiling, stop and
  report what passed and what did not.
- **Disk:** stop below 25 GB free on `/mnt/ForgeRealm` and below 20 GB on the root disk.
- **GPU:** never call a GPU step, never run `forge-gpu-run` or `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours beyond the two lanes above (`99`, or empty).

## Registration checklist (order-lint)

- **L01:** the instruments are `python3`, GNU `diff` and `pytest`. Run `diff --version` and `python3 -m pytest
  --version` first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 50 and line 51: "the same rows as on `7e04bb67e`" and "the same function" compare each fixture's row list
    (function, class, line text) exactly.
  - line 56 and line 57: GHJ2's "same verdict and the same rows" compares the verdict and each row's file, function,
    class and line text with `GH0_LINT_H3.json`, never its timestamps.
- **L12:** the inherited gate is GHJ2: the lint's rows on H3's tree, F4 against F5.
- **L16:** the cheapest pass would special-case the review's fixture. The CRLF control, the statement control and
  GHJ2's whole-tree comparison exclude it.
- **L35:** your registrations may fix cases. They may not remove, narrow or reclassify anything a gate covers. If a
  clause cannot hold as written, stop and report RED; do not substitute another mechanism.
- **L38:** no test changes.
- **L41:** the mutant names its expected failing row in `MUTANTS.json`, written before it runs.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts is repaired at most 3 times, each recorded.
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99` or empty, as each lane needs. CUDA_VISIBLE_DEVICES overrides:
  census `grep -rn "CUDA_VISIBLE_DEVICES" scripts/eng8h_gh0_lint.py tensor_cuda/tensor_cuda` before the first run.
  Guard: no run imports a file with a hit. compute-sanitizer is never run.
- **L64:** reads are this worktree and the review's scratch fixtures.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py` (run by node ID only, never opened),
  `tensor_cuda/tests/support/`, `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, `scripts/eng8h_probe.py`,
  `scripts/eng8h_special.py`, `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`,
  `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`,
  `artifacts/eng8h_f4/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 5 hits
    in `scripts/eng8h_gh0_lint.py`: the CUDA call names its statement rule matches. The edit is two `open()` calls.
  - Plain wording: a line-counting fix in a text checker.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L76:** the lead writes nothing in the writable set while the seat runs (the GPU runner writes only under
  `artifacts/eng8h_f4/`).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs: none over 1 GB.
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_f5/REPORT.md`).
- **L186:** n/a (no test outcome changes: GHJ2 requires the one test ID to keep passing).
- **All other lessons:** n/a (no build, no product write, no staged commands).

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- **No deletes:** never remove any file outside `/tmp`; list anything that should go in the report. Never kill a
  process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a line does or why it is correct; a bare order tag where a line would look wrong
  is allowed (`# ENG8H-F5 R-HJ1`). Put your CHANGELOG entry (date, order id, what changed, the ruling, commit left
  blank) in the report.
- **Prior Art Directive:** annotate each code site and the report. Known: Python's `open(newline="")` and universal
  newlines (PEP 278, 2002), and GNU diffutils' line counting. Write "no prior art known to me" where none applies.

## Done

Write `artifacts/eng8h_f5/REPORT.md`. Then end with a final message that gives, verbatim:
- GHJ0 to GHJ4, each PASS or FAIL, with receipt paths;
- the lint diff with sha256 before and after;
- the GHJ1 rows and the GHJ2 comparison;
- the mutant table;
- the operand census;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
