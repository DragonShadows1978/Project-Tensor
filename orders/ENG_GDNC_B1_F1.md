# ORDER ENG-GDNC-B1-F1: the launch-count pin and the mutant kill rows, before the card run

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. A fix round of ENG-GDNC-B1 (seat round
`d47487abb`, ledger `2dffc2ed4`). Both items are lead registration faults that the B1 seat found and reported.

## Why

- **S1 was RED on one existing test.** `tensor_cuda/tests/test_eng8h_host_guard.py:219` pins the source's launch
  count at 201. B1's op adds launches, each guarded, so E's count is 216. The lint finds no unguarded statement
  (`artifacts/gdnc_b1/DIAGNOSIS.json`). B1's order did not register this pin as an expected change.
- **Mutant mK2 cannot be killed on its registered row.** mK2 drops the state adjoint at chunk boundaries. Its row is
  G2, 0.8B shape, L = 129, dq. Under the design's backward, dq = (r . T) X^T + (D . dP) K with dP = T U^T. None of
  these terms reads the incoming state adjoint (`artifacts/gdnc_b1/MUTANTS.json`, key `mK2_reasoning`). The other
  gradients do read it.
- **The card run waits for this round,** so the mutant line runs once, under a registration sealed before any
  device result.

## The work (lead rulings)

- **R1, the count pin.** Change the literal `201` at `tensor_cuda/tests/test_eng8h_host_guard.py:219` to E's count,
  and change nothing else in that file.
  - **The value** is the lint's launch count on E's source, as `DIAGNOSIS.json` records it (216).
  - **Independent census first.** Count the launch statements (`<<<`) that the diff from `8a1bc85fe` adds to
    `tensor_cuda/src`, with the command, rc and count. The count must equal E's lint count minus 201.
    - `DIAGNOSIS.json` lists 16 sites under E's `new`, but the count rises by 15. Name the one listed site that is
      not an added launch, and say what it is.
    - If the two numbers disagree, STOP and report. Do not edit the file.
  - **How to edit (a closed file).** The file is on this order's closed list, so never open, print or page it.
    Edit it only with a program that:
    - replaces the exact line `    assert sum(1 for r in rows if r["kind"] == "launch") == 201, len(rows)` with the
      same line ending `== 216, len(rows)`;
    - asserts that the old line occurs exactly once before the change, and that the new line occurs exactly once
      after it;
    - prints only the file's sha256 before and after, the line number, and the count of replaced lines.
    - Receipt: `artifacts/gdnc_b1_f1/R1.json`.
- **R2, the mutant kill rows from CPU doubles.**
  - **The double** of each mutant is the same fault applied to the float64 reference's equations
    (`tensor_cuda/tests/gdnc_reference.py`), in a new script `scripts/gdnc_b1f1_double.py`. Never edit
    `gdnc_reference.py`.
    - Read each mutant's patch in `scripts/gdnc_b1_mutate.py` and mirror it. For each one, record the patch's
      file:line and the reference's file:line that the double changes.
    - Feed the double the registered seeded draws of the row, as `scripts/gdnc_b1_reference.py` makes them.
  - **The ratio** of a gradient or of `out` on a row is the design's error metric between the double and the
    unmutated reference, divided by that tensor's bar: 3e-4 for `out`, 1e-3 for dq, dk and dv, 2e-3 for da and db.
  - **Rule, sealed here:**
    - **mK1, mK3, mK4, mK5 and mK6:** the registered row and tensor stand if their ratio is at least 10.
      Otherwise use the tensor with the largest ratio on the same row, if that ratio is at least 10. Otherwise
      STOP and report.
    - **mK2:** at case (3, 129, 0), take the one of dk, dv, da and db with the largest ratio, if it is at least 10.
      Otherwise do the same at case (3, 257, 0). Otherwise STOP and report.
    - Record every ratio of every mutant on its row, for all six tensors, in `artifacts/gdnc_b1_f1/DOUBLES.json`.
  - **Apply the result:** change the `FAULTS` entries at `scripts/gdnc_b1_gpu_rows.py:11-12` to the chosen rows and
    tensors. Change `scripts/gdnc_b1_gpu_verdict.py` only where it names mK2's tensor or row (about line 181).
    List every changed line (L08) in `artifacts/gdnc_b1_f1/L08.diff`.
  - **Re-stage the M line** in `artifacts/gdnc_b1_f1/GPU_LINES.json`: the same argv as B1's M line, with its output
    path under `/mnt/ForgeRealm/tmp/gdnc_b1/f1/gpu/M`.
    - Dry-run it through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).
    - Re-run the M part of B1's verdict fixtures on constructed returns, one killed and one surviving per mutant,
      each with its terminal label: `artifacts/gdnc_b1_f1/VERDICT_FIXTURES.json`.
- **R3, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  `## Changelog` entry in your report.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):**
  - **Preflight (L01):** `python3 --version`, `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited here at this order's commit.
  - **Census (L118):** every reader of `FAULTS` and of `MUTANTS.json` in `scripts/` and `tests/`, and every reader of
    `eng8h_gh0_lint` in `tensor_cuda/tests`, `tests` and `scripts`. Give each command, rc and hit count.
  - Receipt: `artifacts/gdnc_b1_f1/P0.json`.
- **D1 (CPU), the doubles:** `DOUBLES.json` gives every ratio, and every mutant's chosen row meets its rule. The
  unmutated double against the reference gives a ratio of 0 on all six tensors at every row (a null row).
- **S1 (CPU suite):** per test ID, B against E, each from a fresh git archive, with `CUDA_VISIBLE_DEVICES=99`.
  - **B** is `8a1bc85fe`. **E** is your tip state with R1's edit.
  - **Modules:** B's suite uses module `b21859ae…`, E's uses `bee6aa4c…`, both from B1's builds. The product files
    (`tensor_cuda/src`, `tensor_cuda/include`, `tensor_cuda/tensor_cuda`) must equal B1's `BUILD_E.json` tree maps.
    Record the comparison.
  - **Scope:** `tensor_cuda/tests` and `tests`.
  - **Bar:** 0 differences outside B1's `artifacts/gdnc_b1/EXPECTED_CHANGES.json`. The edited test must pass on E.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from:
  - B1's committed tree;
  - the lead's dispatch logs under `logs/`;
  - the retained scratch under `scratch/gdnc_d1/`;
  - `artifacts/gdnc_d1_f1/G1.json`;
  - the held-back `*.log` files under `artifacts/gdnc_m0/gpu_run1/`, and `artifacts/gdnc_b1/SCRATCH.txt.gz`.

## Mechanism & scope

- **Measures:**
  - whether the launch-count pin follows the new op's added launches exactly;
  - whether each mutant's registered row can see its fault, measured on the float64 reference before any device
    run;
  - whether the CPU suite is unchanged apart from B1's registered additions.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** the reference doubles; S1 from git archives; the re-staged M line's dry run and verdict fixtures.
- **Does not cover:**
  - any device result, which is the lead's card run;
  - any product change: the product files stay as B1 left them;
  - GRM's training route;
  - promotion and install, which wait for the owner.
- **Operand census:** P0's census; the mutant rows above.
- **Baseline isolation:** B and E suites from git archives with B1's module sha256s; the live worktree is never
  imported.
- **Required evidence:** under `artifacts/gdnc_b1_f1/`: `P0.json`, `R1.json`, `DOUBLES.json`, `L08.diff`,
  `GPU_LINES.json`, the dry-run receipt, `VERDICT_FIXTURES.json`, the S1 receipts, `K9.json` and `SHA256SUMS`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - any product change;
  - any change to an assertion other than R1's literal;
  - torch or transformers;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_b1_f1/`:
1. P0 passes. R1 is applied after its census agrees.
2. D1 passes, and the M line is re-staged with its dry run at rc 78 and its fixtures written.
3. S1 passes.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line, or edit `docs/` or `tensor_cuda/CHANGELOG.md`.

**Time limit (a budget, not a rail):** report 2 hours after launch, even if gates are left. Order of work if time is
short: P0, R1, R2 and D1, the M re-stage, S1, K9.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-b1`, at the commit that adds this order; B1's round is `d47487abb`). Edits are AUTHORIZED in:
- `tensor_cuda/tests/test_eng8h_host_guard.py`: R1's one literal, by program, only;
- `scripts/gdnc_b1_gpu_rows.py` and `scripts/gdnc_b1_gpu_verdict.py`: R2's rows only;
- new files `scripts/gdnc_b1f1_*.py`, and the folder `artifacts/gdnc_b1_f1/`;
- exports, suite copies and scratch under `$TMPDIR/f1/`. The lead sets `TMPDIR` to `/mnt/ForgeRealm/tmp/gdnc_b1`,
  B1's folder, so that B1's scripts find their builds and reference cache.
  - Everything else under `$TMPDIR` is B1's and read-only: the builds, the reference cache, the suite trees and
    `gpu/`.
  - Drop each tar once it is unpacked, and drop your own suite copies under `$TMPDIR/f1/` after S1. That is allowed
    there.

**Read-only:**
- everything else here, and every other worktree;
- the production repository's pybind11 copy, if a script of B1's needs it.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tests/test_eng8h_host_guard.py`: R1 edits it by program only;
- `tensor_cuda/tensor_cuda/__init__.py` lines 1630 to 1655, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S1 only;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- any other code file (`*.py`, `*.cpp`, `*.cu`, `*.h`, `*.sh`) in this worktree that `rg -l 'ctyp[e]s|LD_PRE[L]OAD'`
  lists (the brackets keep this order itself off that list). Check each code file before opening it; never read,
  copy or edit one, apart from R1's program edit.
- **Scope of this rule:** it covers what you read into your own context: printing, paging, searching with shown
  matches, or editing a file by hand. Programs you run may read any file in their read set, data and receipts
  included, as long as they never print that file's contents to your context. Hashing a file is allowed.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR/f1/`. No subagents. No
  background waits. No network.
- **No torch and no transformers,** in any file or command. NumPy and the standard library only.
- Every command runs with `timeout` and `nice -n 19`, under 30 minutes.
- **The machine is shared:** one suite at a time. Check that `MemAvailable` is at least 12 GB before each suite.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** at sealing, `/mnt/ForgeRealm/tmp` had 21 GB free.
  - Check `df -h /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each export.
  - Stop exporting below 50 GB free on the NVMe or 5 GB on `/mnt/ForgeRealm/tmp`.
  - Keep `artifacts/gdnc_b1_f1/` under 10 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR/f1/`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Mutation testing (1978) for the doubles; ENG-GDNC-D1
  and D1-F1 (2026) for the equations. No network, so mark outside citations "unverified — lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: R1's census equal to E's count minus 201; every chosen mutant ratio at least 10; the null
  ratio 0; S1 0 differences outside the registered additions; the M dry run rc 78. Each one-sided.
- **L04:** n/a (no builder rungs).
- **L06:** n/a (the fixed numbers are the design's tolerances and the factor 10, sealed here).
- **L08:** every changed line of `gdnc_b1_gpu_rows.py` and `gdnc_b1_gpu_verdict.py` is listed in `L08.diff`; R1's edit
  is recorded by sha256 before and after.
- **L09:** D1 compares float64 arrays by the design's error metric over the whole tensor, no mask; S1 compares the map
  from test ID to outcome from each run's pytest junit XML.
  - clock files: the junit XML masked by key `time`, `timestamp`, `hostname`; logs are not compared.
  - per-run ids: pids and temp paths in junit and logs: excluded; null pair B vs B -> pass, from B1's
    `artifacts/gdnc_b1/S1_NULL.json` (7,702 IDs identical); no new null run.
- **L13:** S1: additions excluded = the files in B1's `EXPECTED_CHANGES.json`; compared set = BASE's members only.
- **L14:** n/a (no gain gate).
- **L16:** the cheapest passes, and what excludes each:
  - a pin set to whatever the lint prints: R1's independent census of added launches must agree first;
  - a double that differs from the device mutant (so a row looks killing on the CPU but is not on the card): each
    double names the patch line it mirrors, and the card's M line still has to kill;
  - a row chosen after a device result: no device result exists before this order's rule picks the rows.
- **L19:** the null double row (ratio 0 on every tensor).
- **L20:** the rows are B1's registered cases, with mK2's fallback case (3, 257, 0) fixed here.
- **L21:** write as if public, as stated.
- **L22:** the 2-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** the draws are B1's registered seeded draws; no exclusion.
- **L25:** D1 compares float64 with float64 on the host; no device result enters it.
- **L30:** n/a (no outside file is bound by hash; modules are bound by their sha256s).
- **L41:** the mutant markers stay B1's; the M line checks them.
- **L44:** every number in the report comes from a receipt line.
- **L47:** the expected values name their receipts: E's lint count in `artifacts/gdnc_b1/DIAGNOSIS.json`; the
  tolerances in `artifacts/gdnc_d1_f1/DESIGN.md` ("Tolerances for the build").
- **L48:** the re-staged M line runs in its dry run exactly as written, from the worktree root, with
  `FORGE_GPU_DRY_RUN=1`; its post-device steps are driven on constructed returns in `VERDICT_FIXTURES.json`, with a
  terminal label per step. The line's exit status is its job's.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a closed code file into your context;
  - any need to run GPU work;
  - R1's census disagreeing with E's count;
  - a mutant with no row or tensor that meets R2's rule.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L59:** "sealed before any device result" is proven by order: the rule is this order's text at its commit (commit
  time from `git log -1 --format=%cI`); `DOUBLES.json` records `date` output written by the same command that writes
  it; no M device run exists before the lead's card run, whose runner records its own start time. The report quotes
  the commit time and the `DOUBLES.json` time.
- **L104:** each ratio is per tensor per case (one tensor of one registered row; no shared objects), N = 1 tensor per
  check; the bar 10 acts on one continuous error ratio, not on a count of events, so no event slack applies.
- **L64:** the reads are this worktree, B1's folder under `$TMPDIR`, and production's pybind11 copy.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the re-staged line writes under `/mnt/ForgeRealm/tmp/gdnc_b1/f1/` only.
- **L74:** filter risk files not opened: as listed in "Do not open", with its scope. A SHIM-DONE exit=69 moves the
  order to a Claude seat, with no retry on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: the M line keeps B1's `--min 120`, `--max 600`, margin 120 and inner timeout 110 s.
  - L79 (run time): the M line's host time is B1's `HOST_PROOF.json` figure (17.8 s), so `--min 120` holds; retry on
    rc 75 (lease busy) only, with the output path suffixed `_r2`.
  - L79 (host proof): the re-staged M line's steps prepared on the CPU up to the device call, appended to
    `VERDICT_FIXTURES.json`.
  - L79 (lease side): n/a beyond B1's `LEASE_SIDE.json` (the argv changes only in its output path); say so in the
    report if that is not true.
- **L163:** scripts the seat writes or edits print paths via `str(path)` (absolute outside the worktree, never
  `Path.relative_to(ROOT)` on an outside path); static root guard: none in this repo; the M verdict fixtures on the
  outside output path `/mnt/ForgeRealm/tmp/gdnc_b1/f1/gpu/M` companion -> seat.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L90:** roles: `test_eng8h_host_guard.py` is a test, edited only by R1; `gdnc_b1_gpu_rows.py` and
  `gdnc_b1_gpu_verdict.py` are harness files, edited only by R2; product files are untouched.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L117:** n/a (no gradient consumer changes; the trained operands stay B1's).
- **L118:** the P0 census.
- **L121:** n/a (no exclusion rests on a ratio; the ratio picks a row).
- **L124:** timing assertions: as B1's P0 recorded; rule re-run 3 per class (a test that fails on one arm only is
  re-run alone up to 3 times on that arm and matches if a re-run passes), lane S1.
- **L125:** the M line keeps `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_b1_f1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard exports and suites; on miss: wait 10 min in 60-second steps, then STOP.
- **L189:** the suites run from clean git archives.
- **L190:** B and E run in the same lane, back to back.
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_B1_F1.md`,
  0 hits.
- **ID reuse:** `gdnc_b1_f1`, `gdnc_b1f1` and `ENG-GDNC-B1-F1` are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- R1's census, with the site that is not an added launch;
- the table of mutant ratios and the chosen rows;
- the re-staged M line with its dry-run rc;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
