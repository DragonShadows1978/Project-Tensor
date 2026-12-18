# ENG8-M1 round 2: the merge check on the assembly after ENG8P-F1 (1c4594080), Build P reused, artifacts/narrowf2 in the suite tree, then the GPU lines staged (Claude seat; no product or test edits)

Amends: `orders/ENG8_MERGE_CHECK_M1.md` (`d25fa594a`, corrected `e01f81df7`). Every check, rule, pass rule, read-only
list, machine rule and Done item of that order holds unchanged, except as stated here.
ID reuse: round 2 of ENG8-M1, not a new fix round.

**Round 1** (receipts `671379b27`, report `artifacts/eng8m1/REPORT_r1_RED.md`): M0 to M3 PASS; GH0 on Build P PASS;
RED at M4. All 6,207 production-suite and eng8h IDs equal H3 in both CPU lanes. The unexpected IDs were in lane test
files:
- `test_narrow_f3_models.py` (60): it read an untracked lab copy and an environment-selected arm;
- three `test_eng8a_stand_in.py::test_gf1_slot_clean[gf1_bwd_*]` rows in lane empty: the child inherited an empty
  `CUDA_VISIBLE_DEVICES`, and the order wrongly took lane empty's expectation from Build J's lane-99 series;
- `test_narrow_i1_models.py::test_g5_model_gpu_fit[D10c, D6b, D6c, D7, D8a, D8c]` (6): the suite runner's tree left out
  the tracked verdicts under `artifacts/narrowf2/gpu/` that `scripts/narrowi1_models.py:329` reads.

**ENG8P-F1** (`1c4594080`, receipts `artifacts/eng8p_f1/`) fixed the first two in the test files only:
- the f3_models arm-G rows skip when Build G's copied tree is absent, and the two U-form substitution rows skip when
  `NARROWF3_PACKAGE_PARENT` is unset;
- the gf1_bwd children pin `CUDA_VISIBLE_DEVICES=99`.
Its checks: a clean export gave 37 passed and 41 skipped; narrowi1's lab layout gave 78/78; on Build P all 170
stand-in IDs equal Build J in both lanes.

The writable target is the base order's, with every new path under the names below. **No product or test edits. No
GPU.**

## Preflight

- creates: /tmp/eng8m1r2_scratch/

## What changes

- **Trees.** The suite tree is a `git archive` export of `1c4594080` (arm `P2`). The engine module is round 1's Build
  P, reused:
  - prove `git diff --quiet b966fce66 1c4594080 -- tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
    tensor_cuda/CMakeLists.txt tc_signal` exits 0;
  - re-check the module sha256 `557187c14bc2bf6dd250cdd7961ff5302d7a64119e71ba91e7d2b73a455b7bf1` in
    `tensor_cuda/build-eng8h/P/pkg` against `artifacts/eng8m1/build/BUILD_P.json`.
  No rebuild.
- **M0:** `HEAD` is this amendment's commit; `git diff --name-only 1c4594080 HEAD` lists only order files;
  `git status --porcelain -uall` lists only held-back files (round 1's per-part suite files in
  `artifacts/eng8m1/HELD_BACK_M1.tsv` and `artifacts/eng8p_f1/edited_stand_in.py.copy` in
  `artifacts/eng8p_f1/HELD_BACK_F1.tsv`, each checked by sha256) and the untracked build tree `tensor_cuda/build-eng8h/`.
- **M1:** reuse as above; no build.
- **M2:** reuse round 1's `artifacts/eng8m1/GH0_P.json`, because the engine sources are unchanged (the `git diff
  --quiet` above). Do not run `git merge-tree` or any other command that writes to the object store. Q's hash is
  `49831aee13c51f314ee59704ea715ae2df95c14b`, as in round 1.
- **Tools.** Copy round 1's `scripts/eng8m1_{suite,compare,classify,gpu_line,gpu_step,gpu_verdict,lease_side}.py` to
  `scripts/eng8m1r2_*.py`. Change only these literals, and list each by file:line in
  `artifacts/eng8m1/r2/COPIED_SCRIPTS.json`:
  - `BASE` becomes `1c4594080`;
  - arm `P2`, with the tree `/tmp/eng8m1r2_tree_P2`;
  - receipts go under `artifacts/eng8m1/r2/`, scratch under `/tmp/eng8m1r2_*`;
  - line labels become `eng8m1r2-<line>`;
  - the module record stays `artifacts/eng8m1/build/BUILD_P.json`;
  - one tree-rule change: `artifacts/narrowf2` is included as well as the directories `TREE_RULE` names. The reason is
    the read at `scripts/narrowi1_models.py:329`; record it in `TREE_P2.json`.
  Round 1's scripts and receipts are read-only.
- **M3: the expectation table is rewritten before P2's first suite run** as `artifacts/eng8m1/r2/EXPECTED_P2.json`,
  with round 1's rules E1 to E5 and class R, and these changes:
  - **E2:** lanes `99` and `empty` both take Build J's `cpu99_J` outcomes, and lane `gpu` takes `gpu_J`. The
    lane-empty premise now rests on ENG8P-F1's F1d (all 170 stand-in IDs equal J in both lanes) and on round 1's
    lane-empty run of `test_eng8a_gpu.py` (equal to J). Cite both receipts.
  - **E3, `test_narrow_f3_models.py`:** every `-G` row is `skipped` with reason `Build G's copied tree is absent`.
    `test_a1_rev2_substitution_fails_on_each_form[gm4_blend_lo_minus_tid-U]` and `[gm5_blend_bound_lo-U]` are
    `skipped` with reason `arm U's sources are not selected (NARROWF3_PACKAGE_PARENT unset)`. Every other `-U` row is
    `passed` (ENG8P-F1's F1b).
  - **E4:** unchanged. The six gpu_fit IDs therefore expect `passed`, as in round 1.
  - Everything else as round 1's table. Report the per-rule counts next to round 1's.
- **M4:** run the series `cpu99_P2` and `cpuempty_P2` with the copied suite tool, with the budget and environment of
  round 1. Make sure the basetemp parent exists before the first part (round 1's attempt 1 lost a run to this).
  Classify with the copied classifier into `artifacts/eng8m1/r2/M4_CPU_CLASSIFY.json`. The pass rule is unchanged.
  Also give the plain per-ID compare of round 1's `cpu99_P` against `cpu99_P2` and of `cpuempty_P` against
  `cpuempty_P2`. **Expected:** only IDs of the two ENG8P-F1 files and the six gpu_fit IDs differ.
- **M5:** as the base order, with the copied GPU tools on arm P2: six suite lines `gpu_P2_01` to `gpu_P2_06`, plus
  `gh5_P2` and `xent_P2`. Every line's `--min`, `--max` and timeout is as F4's. Dry-run each to exit 78 with
  `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/eng8m1r2_scratch/forge.log`. Write the lease-side proof
  (`artifacts/eng8m1/r2/LEASE_SIDE.json`) and `artifacts/eng8m1/r2/GPU_LINES.json`. Stage M5 only if M4 passes.
- **Outputs:** every round-2 receipt goes under `artifacts/eng8m1/r2/` and logs under `logs/eng8m1r2_*`. Round 1's
  files are read-only.

## Mechanism & scope

- **Measures:** as the base order, on the assembly after ENG8P-F1.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom/orders/ENG8_MERGE_CHECK_M1.md`
- **Exercises:** as the base order, with Build P reused (engine sources unchanged) and the P2 suite tree.
- **Does not cover:** as the base order; also round 1's receipts (kept as recorded).
- **Operand census:** as the base order, plus the 101 tracked files under `artifacts/narrowf2/gpu/` now in the tree.
- **Baseline isolation:** before references as in round 1; after is the export of `1c4594080` with Build P's module,
  whose source equality the `git diff --quiet` proves.
- **Required evidence:** the base order's list under `artifacts/eng8m1/r2/`, plus the reuse proof (the `git diff
  --quiet` exit and the re-checked sha256) and the two round-1-to-round-2 compares.
- **Forbidden configuration:** as the base order; also any write under `artifacts/eng8m1/` outside `r2/`; any
  command that writes to the git object store.

## Registration checklist (order-lint)

- **L09:** as the base order. Answer form: clock files none: M4 compares per-test-ID outcomes only.
- **L16:** as the base order. A further cheap pass would reuse Build P for a tree whose engine differs. Excluded: the
  `git diff --quiet` over the engine paths and the sha256 re-check.
- **L34:** seat Claude Sonnet 5.5 (Agent subagent); socket cases none -> none. L34 companions: the GPU lines ->
  lead-run. L34 reuse: round 1's tools, literals changed only. L34 loops: n/a (Claude seat).
- **L08:** census `grep -c -E 'eng8m1|BASE|_P\b|"P"'` over the seven copied tools, counted by the seat before the copy
  and listed by file:line in `COPIED_SCRIPTS.json`. Executables only; round 1's receipts are read in place. Leftover
  grep: `grep -n 'artifacts/eng8m1/' scripts/eng8m1r2_*` prints only `artifacts/eng8m1/r2/` paths and the reused
  `artifacts/eng8m1/build/BUILD_P.json`.
- **L59:** the registration is this order's commit; the start record is the seat's `artifacts/eng8m1/r2/M0_PREMISES.json`.
- **L79 budget:** every staged line has --min <n> <= --max 540 - margin 40, as round 1's base order states; its
  dry-run budget >= min.
- **L79 (run time):** each line --min <n> >= its run <s>, as the base order (H3 in T26: 216, 217 and 200 s against
  480; 29 s and 1.3 s against 180); retry on 75, 76, 124: the lead moves the attempt's receipts to
  `artifacts/eng8m1/r2/gpu/<line>.attempt<k>/` first.
- **L79 (host proof):** 8 steps x their call sites prepared on the host with CUDA hidden, as F4's host proof
  (suite lines: collection and the module check; `gh5_P2` and `xent_P2`: their row tables built without a device) ->
  `artifacts/eng8m1/r2/HOST_PROOF.json`; multi-device or large lines: none (1 GPU, 12 GiB).
- **L79 (lease side):** 8 lease-side paths run from the sealed argv with the device nodes absent ->
  `artifacts/eng8m1/r2/LEASE_SIDE.json`.
- **L99 premises (lead-checked before sealing):** `git diff --quiet b966fce66 1c4594080` over the engine paths exits
  0; the only test files that differ are `test_eng8a_stand_in.py` and `test_narrow_f3_models.py`; `git ls-files
  artifacts/narrowf2/gpu` = 101 files (488 KB); `artifacts/narrowf2` is 13 MB with 589 tracked files; Build P's module
  in `tensor_cuda/build-eng8h/P/pkg` hashes to `557187c1…`.
- **L114:** Claude seat (no build; the suite series under `nice -n 19` with the 12 GB rail). L114 GPU: no RLIMIT_AS;
  lead scope MemoryMax=12G; peak host bytes 6 GiB per suite line, 3 GiB for `gh5_P2` and `xent_P2`.
- **L118:** n/a (round 1's table is kept; round 2's is new and written before its run).
- **L127:** a Claude seat cannot write report files; the final message is the report.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs `scripts/eng8m1r2_classify.py`
  on git archive of the lead's commit.
- **L162:** oracle as round 1; adaptations: ENG8P-F1's skip reasons (E3) and the gf1 child's pinned lane (E2).
- **L167:** as the base order; also ENG8P-F1's receipts (`artifacts/eng8p_f1/`) are read in place at `1c4594080`.
- **L188:** n/a (no `python3 <script>` line is sealed here beyond the base order's GH0 line, which round 2 does not
  run).
- **All other lessons:** as answered in the base order, unchanged.

## Rules

As the base order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order
is immutable.
- NO git writes, including object-store writes.
- No subagents, no background waits.
- No deletes outside `/tmp`.
- No GPU (`forge-gpu-run` dry run only).
- RED honesty.
- Ceiling: 5 hours.

## Done

The base order's Done items for round 2, plus the reuse proof and the round-1-to-round-2 compares.
