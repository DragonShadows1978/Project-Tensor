# ENG8P-F1: two lane test files that break in a clean export, fixed on the assembly (Claude seat; test files only)

Follows: ENG8-M1 round 1 (orders `d25fa594a`/`e01f81df7`), RED at M4 with receipts under `artifacts/eng8m1/`
(`M4_CPU_CLASSIFY.json`, `M4_PLAIN_COMPARE_cpu{99,empty}_H3_vs_P.json`). Every production-suite and eng8h ID matched
H3. The unexpected IDs are all in lane test files. Two groups come from tests that depend on lab state a clean export
does not have:
- `tensor_cuda/tests/test_narrow_f3_models.py` (60 IDs in both lanes). Arm G reads the untracked lab copy
  `tensor_cuda/build-narrowf2/G/src_root/tensor_cuda` (FileNotFoundError; the module fixture `rows` loads both arms,
  so every site row errors). Arm U's sources come from `NARROWF3_PACKAGE_PARENT`. Unset, it falls back to the tip,
  which carries the winning int64 counter form (R-L3), so the U-form substitution target (the unsigned form) occurs 0
  times. In narrowi1's own run with both lab inputs present (`artifacts/narrowf3/l3/A1_F3_MODELS.xml`), the file
  passed 78 of 78.
- `tensor_cuda/tests/test_eng8a_stand_in.py::test_gf1_slot_clean[gf1_bwd_driver_version|gf1_bwd_getdevice|gf1_bwd_report_alloc]`
  (lane `empty` only). The child the test starts inherits the parent's `CUDA_VISIBLE_DEVICES`. When it is empty,
  `tensor_cuda/src/bwd_selftest.cpp:153-154` reports "no device" before any runtime call, so the stand-in's injected
  failures are never reached. The product behaviour is correct, and the test depends on the parent's lane.

The third group (`test_narrow_i1_models.py::test_g5_model_gpu_fit`, 6 IDs) is a harness gap: the model reads tracked
verdicts under `artifacts/narrowf2/gpu/` that the suite runner's reduced tree leaves out. ENG8-M1 round 2 carries
that folder. No test change here.

ID reuse: none. ENG8P-F1 is the first fix round on the assembly.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom`,
limited to two files, `tensor_cuda/tests/test_narrow_f3_models.py` and `tensor_cuda/tests/test_eng8a_stand_in.py`,
plus scratch under `/tmp/eng8pf1_*`. Edits and CPU runs there are AUTHORIZED. Every other file is read-only, including
the narrowi1 worktree `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1` (its
lab trees are read in R1's check) and ENG8-M1's build of arm P (`tensor_cuda/build-eng8h/P/`). No product change, no
build, no GPU, no git writes, no subagents, no deletes outside `/tmp`.

## Rulings (binding)

- **R1, `test_narrow_f3_models.py`:**
  - A row parametrized with arm `G` skips, with the reason `Build G's copied tree is absent`, when
    `<repo root>/tensor_cuda/build-narrowf2/G/src_root/tensor_cuda/src/kernels.cu` does not exist. The sibling files
    use the same form.
  - `test_a1_rev2_substitution_fails_on_each_form[<name>-U]` skips, with the reason
    `arm U's sources are not selected (NARROWF3_PACKAGE_PARENT unset)`, when that variable is unset.
  - The module fixture reads an arm's sources only when a row of that arm runs, so an absent arm never errors another
    arm's rows.
  - Nothing else changes: no row, assertion, parameter list, test name or record call. Every other U-arm row keeps
    running on the tree it runs on today.
- **R2, `test_eng8a_stand_in.py`:** the child process of the three `gf1_bwd_*` rows of `test_gf1_slot_clean` gets
  `CUDA_VISIBLE_DEVICES` set to one fixed non-empty value, so its outcome no longer depends on the parent's lane. The
  stand-in serves every runtime call. Make the narrowest change: if the launcher that sets the child's environment
  (around line 561) serves other rows, limit the setting to these three rows, or show in R2's check that no other row's
  outcome changes in either lane. Nothing else changes.
- **Lean code:** no why-comments. A bare tag (`# ENG8P-F1`) is allowed where a line would otherwise look wrong.

## Checks

Write every output to `/tmp/eng8pf1_checks/`.
- **F1a, diff scope:** `git diff --stat` lists only the two files. An `ast` comparison of each file's top-level
  `test_*` functions and fixtures before (`git show HEAD:<file>`) and after lists exactly which ones changed.
- **F1b, R1 in a clean export.** Run the edited `test_narrow_f3_models.py` in a `git archive` export of `HEAD` with
  your edited file copied in (`/tmp/eng8pf1_clean/`), with `NARROWF3_PACKAGE_PARENT` unset. **Expected:**
  - every `-G` row skips with R1's reason;
  - the two `test_a1_rev2_substitution_fails_on_each_form[*-U]` rows skip with R1's reason;
  - every other `-U` row passes.
  A failure or error is a result: report it with its message. Do not change a row to make it pass.
- **F1c, R1 in the lab layout.** In a second export (`/tmp/eng8pf1_lab/`), copy narrowi1's
  `tensor_cuda/build-narrowf2/G/src_root/` into the same relative path, and set
  `NARROWF3_PACKAGE_PARENT=<narrowi1 worktree>/tensor_cuda/build-narrowf3/U/src_root/tensor_cuda`. **Expected:** the
  78 IDs of `artifacts/narrowf3/l3/A1_F3_MODELS.xml` all pass, and no other ID is collected.
- **F1d, R2 in both lanes.** Run `test_eng8a_stand_in.py` on ENG8-M1's arm P package (`tensor_cuda/build-eng8h/P/pkg`,
  module sha256 `557187c1…`, checked first) the way `scripts/eng8m1_suite.py` runs it (its tree and environment
  conventions), once with `CUDA_VISIBLE_DEVICES=99` and once with it empty. **Expected:** in both lanes, every ID of
  the file has its outcome in `artifacts/eng8a_f5/suite/cpu99_J/outcomes.json`.
- **F1e:** `python3 -m py_compile` exits 0 on both files.

## Mechanism & scope

- **Measures:** that the two files pass or skip on their own written conditions in a clean export, and keep their
  lane outcomes where their inputs exist.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom/orders/ENG8_MERGE_CHECK_M1.md`
- **Exercises:** the two edited test files: a clean export (F1b), narrowi1's lab layout (F1c), and both CPU lanes on
  arm P (F1d).
- **Does not cover:** the rest of the suite (ENG8-M1 round 2 re-runs it); the GPU lane; `test_narrow_i1_models.py`
  (harness gap, carried in M1 round 2).
- **Operand census:** the 60 f3_models IDs and the 3 gf1 IDs named above; the whole of each edited file in F1b to F1d.
- **Baseline isolation:** before is `HEAD`'s copy of each file; references are `A1_F3_MODELS.xml` and Build J's
  `cpu99_J` series.
- **Required evidence:** F1a to F1e outputs in the final message.
- **Forbidden configuration:** any product edit; any change to a row's assertion or parameters; a skip that fires
  when its input is present.

## Registration checklist (order-lint)

- **L09:** clock files none: F1b to F1d compare per-ID outcomes only.
- **L16:** the cheapest pass would skip every row of the two files. Excluded: F1b requires the non-substitution U rows
  to pass, F1c requires all 78 lab rows to pass, and F1d requires every gf1 row to keep J's outcome in both lanes.
- **L38:** test changes: R1 adds skips for absent lab inputs (same form as the sibling narrow files); R2 pins the
  child's `CUDA_VISIBLE_DEVICES`. No assertion changes. Old expectation: J (lane 99) and narrowi1's A1 run; both are
  kept where their inputs exist.
- **L74:** `test_eng8a_stand_in.py` builds runtime stand-ins; this is a Claude seat.
- **L82:** write list: the two named files and `/tmp/eng8pf1_*`.
- **L99 premises (lead-checked before sealing):** narrowi1's G copy exists at
  `tensor_cuda/build-narrowf2/G/src_root/tensor_cuda/src/kernels.cu` in its worktree; its U copy's `kernels.cu` holds
  the unsigned form 4 times; at the assembly the form occurs 0 times and the int64 form 4 times; ENG8-M1's P package
  exists with module `557187c1…`.
- **L127:** a Claude seat cannot write report files; the final message is the report.
- **All other lessons:** n/a (no product change, no build, no GPU, no timing).

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
NO git writes, no subagents, no background waits, no deletes outside `/tmp`. RED honesty: a failed check is a result.
Prior Art Directive: write "no prior art known to me" if none applies.

## Done

Your final message is the report: F1a's diff stat, full diff and changed-function list; F1b, F1c and F1d per-ID
results with counts and every skip reason; F1e; deviations; prior art; and a changelog entry.
