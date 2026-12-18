# ENG8-M1: merge check of the ENG8 promotion assembly eng8prom (b966fce66): build P, CPU suites per test ID against registered expectations, GH0 on P, staged GPU lines (Claude seat; no product or test edits)

Follows: the three accepted lab lanes and the assembly built from them.
- **eng8h** `29e7f2b28`: ENG8-H accepted on Build H3 (F4 GPU receipts `e49b3f59d`), review loop closed (REV9 plus
  contract correction). Its base was `ed595ee10`, the merge of ENG8-A's first seat round `9ab44bb16` and NARROW-I1
  `f9e05c2c1`.
- **eng8a** `859a408e7`: ENG8-A accepted and review-clean (rounds F1 to F5 after `9ab44bb16`; Build J).
- **narrowi1** `17c10062c`: NARROW-F3 accepted (rounds F1 to F3 after `f9e05c2c1`; Build U).
- **Assembly** on branch `eng8prom` (this worktree): `8f624e5d3` merges eng8a into eng8h, `3be5de6f7` merges narrowi1,
  both without conflicts; `b966fce66` is ENG8P-S4, which retires the four ENG8H-F3 rows that fail by ruling R-HI1
  (ENG8H-STALE4). Production main `6b5c257a5` is an ancestor of all three lanes and has not moved.

No build of the assembly's engine has been made or tested. Each lane's gates ran on its own tree. This order checks the
merged engine and suite before the promotion is asked for.

ID reuse: ENG8-M1 is the merge check of the ENG8 assembly, not a fix round.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom`
(branch `eng8prom`), limited to: new `scripts/eng8m1_*` files (copies of the ENG8H-F4 tools named below with literals
changed, and one new classifier), `artifacts/eng8m1/` (new), `logs/eng8m1_*`, the build directories the copied build
tool creates for arm P, and scratch under `/tmp/eng8m1s_*`. Point `TMPDIR` at the scratch. Edits, builds and dry runs
there are AUTHORIZED. **No product or test file changes. No GPU.** `/tmp/eng8m1_lead/` belongs to the lead: read-only.

**Read-only:** every other file here, including every lane receipt (`artifacts/eng8h_f4/`, `artifacts/eng8a_f1/` to
`artifacts/eng8a_f5/`, `artifacts/narrowf1/` to `artifacts/narrowf3/`); the production repository (read-only git);
production's installed engine file. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.

## Preflight

- creates: /tmp/eng8m1s_scratch/

## Why

Git merged the three lanes without a conflict, but `kernels.cu`, `ops.cpp`, `bindings.cpp`, `matmul.cu` and
`functional.py` carry changes from more than one lane. ENG8-H placed its guards on the eng8a and narrowi1 code of
`ed595ee10`; eng8a's rounds F1 to F5 and narrowi1's rounds F1 to F3 changed that code afterwards. The guard checker and
the suites show whether the merged engine keeps every lane's accepted outcomes.

## Test-file ownership (lead census, re-checked in M0)

Every test file that differs between `6b5c257a5` and the assembly equals, byte for byte, one lane's final copy:
- **eng8a** (`859a408e7`): `tensor_cuda/tests/test_eng8a_gpu.py`, `tensor_cuda/tests/test_eng8a_stand_in.py`,
  `tensor_cuda/tests/support/eng8_fakert.c`.
- **narrowi1** (`17c10062c`): `tensor_cuda/tests/test_narrow_f1_models.py`, `test_narrow_f1_refusals.py`,
  `test_narrow_f2_models.py`, `test_narrow_f2_refusals.py`, `test_narrow_f2_row0.py`, `test_narrow_f3_counter.py`,
  `test_narrow_f3_models.py`, `test_narrow_f3_refusals.py`, `test_narrow_i1_models.py`, `test_narrow_i1_refusals.py`
  (the last also equals eng8h's copy).
- **eng8h** (`29e7f2b28`): `tensor_cuda/tests/support/eng8h_fakert.c`, `test_bwdf1_zero_extent.py`,
  `test_bwdf2_fixes.py`, `test_eng4_matmul.py`, `test_eng6_operand_contracts.py`, and `test_eng8h_host_guard.py`
  (eng8h's copy minus the four retired IDs).

## Checks

- **M0, premises.**
  - `HEAD` is this order's commit (its parent chain reaches `b966fce66`), `git diff --quiet b966fce66 HEAD --
    ':!orders'` exits 0 (only order files differ), and `git status --porcelain` is empty before you write anything.
    Record both full hashes. Arm P is always the export of `b966fce66`.
  - Re-derive the ownership map above with `git rev-parse <commit>:<path>` for every file in
    `git diff --name-only 6b5c257a5 b966fce66 -- tensor_cuda/tests tc_signal/tests tests`, and confirm it matches.
  - The four retired IDs (`test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x0_2x0_fp32]`,
    `[xent_2x0_2x0_fp16]`, `[xent_2x1_1x0_fp32]` and `test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept`)
    no longer occur in the file.
  - Write `artifacts/eng8m1/M0_PREMISES.json`.
- **M1, products.** Copy `scripts/eng8hf4_build.py` to `scripts/eng8m1_build.py` with only its literals changed (arm
  P, receipts dir `artifacts/eng8m1/build/`, scratch, STOPPED path); list each changed literal in
  `artifacts/eng8m1/COPIED_SCRIPTS.json`. Build arm P from a `git archive` export of `b966fce66` with the CMake
  configuration of Build H3 (`artifacts/eng8h_f4/build/BUILD_H3.json`: same build type, CUDA architecture, compiler
  and pybind11). Write `artifacts/eng8m1/build/BUILD_P.json` with the module sha256 and the engine-source sha256 map,
  and prove the export's engine sources equal `b966fce66` (`git ls-tree` blob hashes against the files of the export).
- **M2, the guard checker on P.** Run
  `python3 -B -P scripts/eng8h_gh0_lint.py <P export root> <Q export root> artifacts/eng8m1/GH0_P.json`, where Q is
  `git archive` of tree `49831aee13c51f314ee59704ea715ae2df95c14b`. That tree is
  `git merge-tree --write-tree 859a408e7 17c10062c`: eng8a and narrowi1 merged without eng8h, so the diff rule judges
  exactly eng8h's changes as they land on the final lane code. Re-derive the tree hash with that command first.
  **Pass:** the verdict is PASS with an empty failure list. Report the statement status counts. (The lead's pre-run
  on the same two trees gave PASS: 246 statement rows, 145 guarded, 92 excluded by order, 7 internal buffers, 2
  hand-mapped, 201 launch statements.)
- **M3, the expectation table, written before P's first suite run.** Write `artifacts/eng8m1/EXPECTED_P.json` from
  records only, for the lanes `99` (`CUDA_VISIBLE_DEVICES=99`), `empty` (`CUDA_VISIBLE_DEVICES` empty) and `gpu`:
  - **E1, retired:** the four IDs of M0 are absent in P.
  - **E2, eng8a files:** every ID of an eng8a-owned file has Build J's outcome: `artifacts/eng8a_f5/suite/cpu99_J`
    for lanes `99` and `empty`, `artifacts/eng8a_f5/suite/gpu_J` for `gpu`. Premise, checked and recorded: for every
    ID of these files present in H3, `cpu99_H3` and `cpuempty_H3` give the same outcome (the lead counted 64 IDs, 45
    passed and 19 skipped in both lanes).
  - **E3, narrowi1 files:** every ID of a narrowi1-owned file is `passed`, or `skipped` with a reason that is one of
    that file's own written skip conditions: its module-level `skipif` on `CUDA_VISIBLE_DEVICES`/`PKG_PARENT`, its
    "copied tree is absent" skips, or a record's `verdict_reason`. List each file's conditions with file:line. A
    narrowi1 file's ID that H3 also ran keeps H3's outcome unless a narrowi1 intended record (E4) lists it.
  - **E4, every other ID:** H3's outcome in the same lane (`artifacts/eng8h_f4/suite/cpu99_H3`, `cpuempty_H3`,
    `gpu_H3`), unless the same ID with an after-outcome is listed in an intended-changes record of a later lane round:
    `artifacts/eng8a_f1/` to `artifacts/eng8a_f5/INTENDED_CHANGES.json`, or `artifacts/narrowf1/` to
    `artifacts/narrowf3/INTENDED_CHANGES.json`. Then the latest such round's after-outcome is expected. List every
    override with its source file and entry. If two lanes list the same ID with different after-outcomes, record the
    conflict; it is an unexpected difference.
  - **Record shapes differ between lanes** (for example `expected_new_outcomes`, `test_ids` with an `expected`
    value, `existing_test_ids_changed` with `before` and `after_*` fields). For each entry, record which field gave the
    after-outcome. An entry whose after-outcome the record does not state goes to the class **R (lead ruling)**: its ID
    has no record expectation, and P's outcome for it is reported for the lead to rule on. It is neither a pass nor a
    stop.
  - **E5:** an ID in a file that no lane owns and that H3 did not run is expected to pass.
  - Collection errors: the same files as H3 (`tensor_cuda/tests/test_selector_accuracy.py`).
- **M4, CPU suites per test ID (the acceptance test).** Copy `scripts/eng8hf4_suite.py` to `scripts/eng8m1_suite.py`
  with only its literals changed (arm P, its export tree, receipts `artifacts/eng8m1/suite/`, scratch). Run the
  series `cpu99_P` and `cpuempty_P` the way H3's `cpu99_H3` and `cpuempty_H3` ran (same budget, same environment
  other than the arm). Then run a new classifier, `scripts/eng8m1_classify.py`, that reads only `EXPECTED_P.json` and
  the series' `outcomes.json`, and writes `artifacts/eng8m1/M4_CPU_CLASSIFY.json`: per lane, the counts, every ID whose
  outcome differs from its expectation, and every ID present on one side only.
  **Pass rule:** both series are complete; every ID outside class R has the outcome of its expectation; the collection
  errors equal H3's. Any other entry is an unexpected difference. Class R IDs are listed with their outcomes. Also report the plain per-ID difference list of `cpu99_H3`
  against `cpu99_P` (the copied `scripts/eng8hf4_compare.py` without `--gate`) for the lead's reading.
- **M5, GPU lines (staged).** Copy `scripts/eng8hf4_gpu_line.py`, `scripts/eng8hf4_gpu_step.py` and
  `scripts/eng8hf4_gpu_verdict.py` to `scripts/eng8m1_gpu_*.py` with the arm changed to P, receipts under
  `artifacts/eng8m1/gpu/`, and line labels `eng8m1-<line>`. Stage:
  - the six suite lines `gpu_P_01` to `gpu_P_06` (as `gpu_H3_01` to `gpu_H3_06`); the registered reading is M4's
    pass rule on the `gpu` lane against `EXPECTED_P.json`;
  - `gh5_P` and `xent_P` (as `gh5_H3` and `xent_H3`), with F4's verdict rules unchanged.
  Each line's step checks the lease (`forge-gpu-lease-check --require-held`) as its first statement and the module
  sha256 against `BUILD_P.json` before any engine import; give the file:line of both. Dry-run each line once to exit
  78 with `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/eng8m1s_scratch/forge.log`. Prove each line's lease-side code on
  the host with CUDA hidden, as F4's `scripts/eng8hf4_lease_side.py` did. Write `artifacts/eng8m1/GPU_LINES.json`.
- **M6:** writes only in the writable set; no GPU; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:** your part passes when M0 to M4 and M6 pass and M5's lines are staged and dry-run clean.
The check passes when the lead's M5 GPU lines pass. **If M2, M4 or M5 shows an unexpected difference, stop and report
it with the IDs: a fix goes to the owning lane's fix round, never into this one.**

## Mechanism & scope

- **Measures:** whether the merged engine of the three accepted lanes keeps eng8h's guard property (M2) and every
  lane's accepted test outcomes (M4, and M5 on the GPU).
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom/docs/ENG8H_GH0_LINT_CONTRACT.md`
- **Exercises:** a build of the assembly's engine; the GH0 checker against the eng8a plus narrowi1 tree; the
  production suite and every lane test file on that build in two CPU lanes; staged GPU suite and guard lines.
- **Does not cover:** the lanes' own gates (judged in their lanes); timing or cost of the merged engine; tests that
  skip in a clean export because their copied lab trees are absent (E3 records each); the production merge and the
  install (the owner's approval, asked after this check).
- **Operand census:** every test ID the default suite collects in lanes `99`, `empty` and `gpu`; the 19 changed test
  files of the ownership map; every engine source in the GH0 scan.
- **Baseline isolation:** references are Build H3's recorded series, Build J's recorded series and the lanes'
  intended records, all committed; arm P is built from a `git archive` export of `b966fce66`.
- **Required evidence:** under `artifacts/eng8m1/`: `M0_PREMISES.json`, `COPIED_SCRIPTS.json`, `build/BUILD_P.json`,
  `GH0_P.json`, `EXPECTED_P.json`, both suite series, `M4_CPU_CLASSIFY.json`, the plain compare, `GPU_LINES.json`
  with the dry-run exits and the lease-side proof, and `INSTRUMENTS.log`.
- **Forbidden configuration:** any product or test edit; an expectation written after P's first suite run; a
  reference other than the named records; the H3 module in arm P; a gate on the working tree.

## Machine rules

At most one CPU-busy job at a time under `nice -n 19`; builds at most `-j4`. The copied build tool runs each step in
its own systemd scope (MemoryMax=12G, OOMPolicy=continue), as in F4. Builds and suite arms (jobs over 1 GB) start only
with `MemAvailable` at or above 12 GB; if it is lower, wait in 60-second steps up to 30 minutes, then STOP. Every
command runs under a `timeout`: a build 60 minutes, a suite series 120, anything else 30. Stop below 25 GB free on
`/mnt/ForgeRealm` or 15 GB on `/tmp`. **Ceiling:** 8 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, cmake, nvcc, `forge-gpu-run` (dry run only, with
  `FORGE_GPU_RUN_LOG` in scratch) and `forge-gpu-lease-check`; versions and one no-op run of each in
  `artifacts/eng8m1/INSTRUMENTS.log` before M1.
- **L09:** clock files none: M4 compares per-test-ID outcomes only (logs, durations and run records never compared);
  M2 compares source statements and diff lines.
- **L16:** the cheapest pass would compare P only with production main, where every lane test file is new and any
  outcome is accepted. Excluded: M3 fixes each lane file's expectation from that lane's own records before the run,
  and E4 holds every other ID to H3. A second cheap pass would run GH0 against production main, where its diff rule
  cannot hold. Excluded: M2's base is the eng8a plus narrowi1 tree, so the diff rule judges exactly eng8h's changes.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening. Public remote: no personal names,
  no raw quotes, home paths as `$HOME/...`.
- **L30:** the hash baselines are recorded in `artifacts/eng8h_f4/build/BUILD_H3.json` (configuration) and in each
  series' `outcomes.json`; P's module sha256 goes into `BUILD_P.json`, which every GPU step checks.
- **L31:** the bars are the lanes' accepted outcomes, unchanged here.
- **L36:** n/a (no timing is measured).
- **L38:** no test changes; the only test change on the branch (ENG8P-S4) is committed before this order.
- **L41:** n/a (no mutants: this is a merge check of accepted lanes).
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` set as its lane says (`99` or empty); nothing sees the
  GPU.
- **L59:** the registration is this order's commit; the start record is the seat's first receipt
  (`M0_PREMISES.json`, with its time).
- **L64:** reads are this worktree, the production repository (read-only git) and the lead's `/tmp/eng8m1_lead/`.
- **L67:** one export (about 0.7 GB), one build tree and two suite series under `/tmp/eng8m1s_*` and the build tool's
  directories, about 8 GB in all as in F4; floors 25 GB on `/mnt/ForgeRealm`, 15 GB on `/tmp`.
- **L74:** the test files with runtime stand-ins and the GPU step tools are run through the tools; this is a Claude
  seat, so the content filter does not apply.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 host proof:** as F4: each line's lease-side code proved on the host with CUDA hidden; multi-device or large
  lines: none (1 GPU, 12 GiB).
- **L79 budget:** every staged line has --min <n> <= --max 540 - margin 40 (suite lines `--min 480`, step timeout
  500 s; `gh5_P` and `xent_P` `--min 180`, timeout 300 s, as F4's `GPU_LINES.json`), and its dry-run budget >= min.
- **L79 (run time):** each line --min <n> >= its run <s> (H3 in T26, `artifacts/eng8h_f4/gpu/*/RESULT.json`:
  `gpu_H3_01` to `_03` ran 216, 217 and 200 s against `--min 480`; `_04` to `_06` under 1 s; `gh5_H3` 29 s and
  `xent_H3` 1.3 s against `--min 180`); retry on 75, 76, 124: the lead moves the attempt's receipts to
  `artifacts/eng8m1/gpu/<line>.attempt<k>/` first.
- **L79 (lease side):** 8 lease-side paths run from the sealed argv with the device nodes absent ->
  `artifacts/eng8m1/LEASE_SIDE.json` (the copied `scripts/eng8hf4_lease_side.py`).
- **L08:** census `grep -c -E 'eng8hf[0-9]|eng8h_f[0-9]|H3|H2|eng8hf4'` over the seven copied tools = 116 hits (build
  4, suite 11, compare 5, gpu_line 52, gpu_step 25, gpu_verdict 12, lease_side 7); the seat lists every changed
  literal by file:line in `COPIED_SCRIPTS.json`. The copies derive the worktree root from `__file__` (`ROOT = ...`
  at build:26, suite:36, compare:14, gpu_line:22, gpu_step:33, gpu_verdict:27, lease_side:18) and stay in this
  worktree, so the root they compute is this worktree. Executables only; the H3 receipts are read in place, never
  copied. Leftover grep: after the copy, `grep -n -E 'eng8h_f4/(gpu|build|suite)/'` over the copies prints only the
  reads of H3's reference series named in M3.
- **L34:** seat Claude Opus 5.5 (Agent subagent); socket cases none (the same suite ran in F4's Claude seat and in
  Codex sandboxes before) -> none. L34 companions: the GPU lines -> lead-run. L34 reuse: the seven F4 tools, unchanged
  apart from literals. L34 loops: n/a (Claude seat).
- **L109:** -P helpers; start and end stdlib-name check over `scripts/eng8m1_*` and `/tmp/eng8m1s_*`; lead
  pre-dispatch scan: no `scripts/eng8m1_*` file exists yet.
- **L128:** n/a (the suite runner runs inside its own export tree; nothing in the worktree is swapped).
- **L46:** n/a (no confinement claim is gated; M6 is checked by the seat's `git status --porcelain -uall` list).
- **L90:** roles: harness 7 copied tools (literals changed only), classifier 1 (new); product 0; test 0.
- **L188:** order-cmd-parse <eng8prom worktree> -> ORDER_CMD_PARSE commands=1 bad=0 (the GH0 checker takes
  positional arguments, NO ARGPARSE; its usage line is in its docstring).
- **L02:** the lanes are the two CPU series (run in M4) and the GPU lines (dry-run in M5); no development operands.
- **L81:** expectations come from recorded runs (H3, J) and the lanes' intended records, never from P's run.
- **L82:** write list as the writable target above; the seat lists new files with `git status --porcelain -uall`.
- **L99 premises (checked by the lead before sealing):** the assembly tree equals the trial merge
  (`94fe1a4d9e1b3bec863e7fc4ee94e06763a1b329` before ENG8P-S4); the ownership map above; Q's tree hash; GH0 PASS on P
  against Q. Lead commands and outputs: `git rev-parse 3be5de6f7^{tree}` -> `94fe1a4d…`; the ownership loop over
  `git diff --name-only 6b5c257a5 <assembly> -- tensor_cuda/tests tc_signal/tests tests` comparing
  `git rev-parse <tip>:<path>` -> 19 files, each equal to exactly the lane listed (the i1 refusals file to two);
  `git merge-tree --write-tree 859a408e7 17c10062c` -> `49831aee…`; `eng8h_gh0_lint.py` on `/tmp/eng8m1_lead/P` and
  `/tmp/eng8m1_lead/Q` -> verdict PASS, failures []; E2's premise: 64 eng8a-file IDs in H3, 0 lane mismatches, 0
  missing in `cpuempty_H3`; the three L167 diffs -> 0 lines each.
- **Class R:** a deferral to the lead's ruling, not a STOP of the round.
- **L103:** arm P's module is built by M1 from a `git archive` export of `b966fce66`; each staged line checks its
  sha256 against `BUILD_P.json` before any engine import.
- **L114:** Claude seat (the copied build tool starts its own scopes, as in F4's Claude seat; the suite series under
  `nice -n 19` with the 12 GB rail). L114 GPU: no RLIMIT_AS; lead scope MemoryMax=12G; peak host bytes 6 GiB per
  suite line, 3 GiB for `gh5_P` and `xent_P` (F4's `GPU_LINES.json`).
- **L118:** n/a (no seal is changed; M3's table is new).
- **L125:** the copied step's lease check is its first statement, as in `scripts/eng8hf4_gpu_step.py`; the seat gives
  the line numbers for the copies.
- **L127:** a Claude seat cannot write report files; the final message is the report and the lead files it.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs `scripts/eng8m1_classify.py`
  on git archive of the lead's commit.
- **L162:** oracle: the lanes' recorded runs and intended records (M3); adaptations: E3's skip conditions for the
  narrowi1 files, whose copied lab trees are absent from a clean export.
- **L164:** floors guard builds and suite series (jobs over 1 GB); on miss: wait in 60-second steps up to 30 min, then
  STOP. The disk floors guard the export and build; on miss: STOP.
- **L167:** sealed lane records read: `BUILD_H3.json`, the H3 and J series, the eight intended-changes files. None is
  changed on this branch after its lane commit: `git diff --name-only 29e7f2b28 b966fce66 -- artifacts/eng8h_f4` and
  the same for `859a408e7`/`artifacts/eng8a_f*` and `17c10062c`/`artifacts/narrowf*` print nothing (the seat records
  the three exits).
- **L170:** n/a (no timing lines).
- **L186:** expectations are exact IDs from observed runs of the owning lanes and their intended records, written
  before P runs.
- **All other lessons:** n/a for a check with no product change.

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes, no subagents, no background waits.
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside `/tmp`.
- **No GPU:** `forge-gpu-run` only with `FORGE_GPU_DRY_RUN=1`.
- RED honesty: a failed check is a result, reported with receipts.
- Lean code: copied tools keep their docstrings' copy line; no new why-comments.
- Prior Art Directive: name any you rely on, or write "no prior art known to me".

## Done

Your final message is the report: M0's premises; M1's products with sha256 and the source proof; M2's verdict and
counts; M3's table summary (counts per rule, every E4 override with its source, every E3 skip condition); M4's raw
classification, the pass-rule result with counts, and the plain compare; M5's lines with dry-run exits and the two
file:line answers; deviations, prior art, and the list of new files.
