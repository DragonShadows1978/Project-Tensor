# CARRY-PROM-S1: build the promotion module and re-stage the GPU lines (Codex seat)

## Why

CARRY-PROM is reviewed clean: REV1 (Gemini) and, after the F1 fix round `e839cea10`, REV2 (Claude), with receipts
`b4f3336fc`. Its next step is the lead's GPU run of the staged lines (`artifacts/carry_prom/GPU_LINES.json`, plan
`480e4179`). Two things block it:
- **The plan is stale:** its `source` map pins `tensor_cuda/tensor_cuda/apa_packed.py` and `apa_sp2.py` at round 1's
  hashes. F1 changed both, so 2 of its 13 source pins no longer match the tree.
- **No module exists** built from this branch's sources. The branch carries CARRY-I1's kernel reset and production's
  ENG10 native changes, so neither CARRY-I1's E module (`f839953f`) nor production's (`faafc5fc`) matches it.

## The work (lead rulings)

- **R-B1, the build:** build one engine module from a `git archive` of this branch's tip (the commit that adds this
  order), with default settings. Use exactly CARRY-I1's recipe (`artifacts/carry_i1/BUILD_E.json`, `commands`):
  - `cmake -S <source>/tensor_cuda -B <build> -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89`
    `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DFETCHCONTENT_SOURCE_DIR_PYBIND11=/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`
    `-DFETCHCONTENT_FULLY_DISCONNECTED=ON`;
  - then `cmake --build <build> -j 4`;
  - no extra flags: no mutants, no test hooks, no `APA_P1_GPU`.
  - Source, build and module go under `$TMPDIR/build/`. Record the source tree's sha256, the command lines with exit codes
    and the module's sha256 in `artifacts/carry_prom_s1/BUILD.json`.
  - A CPU import check runs with `CUDA_VISIBLE_DEVICES=99`: the module imports, and `ApaDecodeSession` and the packed SP
    entries are present.
- **R-B2, re-stage:** re-stage `artifacts/carry_prom/GPU_LINES.json` in place with the same lines, order, budgets and
  helpers, with only two changes:
  - every `source` pin taken from the current tree;
  - the module requirement set to R-B1's sha256, which the lead installs into the run's candidate export.
  - Record old and new plan sha256 and each changed field in `artifacts/carry_prom_s1/RESTAGE.json`. Round 1's plan stays
    in git at `4b687ad7a`.
- **R-B3, dry runs:** every line dry-runs through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` to rc 78. The wrong-engine
  refusal fixtures refuse a module whose sha256 differs from R-B1's.

## Gates (registered here, before any after-run)

- **K0:** the stale-pin census. List every `source`, `helpers` and module pin in the plan, old and new, and which changed.
  Only the two Python pins and the module pin may change.
- **K1:** R-B1's build exits 0 at each step, and the import check passes.
- **K2:** the CARRY-PROM CPU tests (`test_carry_prom_f1.py`, `test_carry_prom_default.py`, `test_carry_i1_dispatch.py`,
  `test_carry_i1_rule.py`, `test_apa_p1d_policy.py`) pass with the R-B1 module installed in a clean export of the tip.
- **K3:** 14 of 14 dry runs exit 78. Each wrong-engine fixture refuses before any lease.
- **K4:** write and scope audit. `git status --porcelain --ignored` lists only the writable set and the pre-existing
  `logs/` files.

## Mechanism & scope

- **Measures:** whether the promotion's GPU lines can run as staged on a module built from the branch, with every pin
  matching the tree.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/orders/CARRY_PROM_DEFAULT.md`
- **Exercises:** the build, the CPU tests on the new module, and the re-staged plan's dry runs.
- **Does not cover:** GPU results (lead-run); any source change; production install.
- **Operand census:** K0.
- **Baseline isolation:** the source is this branch's tip. Only the build and the plan are new.
- **Required evidence:** under `artifacts/carry_prom_s1/`: `BUILD.json`, `RESTAGE.json`, and the K0 to K4 receipts.
- **Forbidden configuration:**
  - GPU work by the seat;
  - any source, test or doc edit;
  - changing a line, budget, order or helper of the plan beyond R-B2;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/carry_prom_s1/`:
1. K0 to K3 pass.
2. K4 passes.

**Stop then.** Write the report and end. Run nothing on the GPU. Never edit this order, another order, a source, test
or doc file, or any receipt outside `artifacts/carry_prom_s1/` and the re-staged `artifacts/carry_prom/GPU_LINES.json`
with its dry-run receipts.

**Time limit (a budget, not a rail):** stop 2 hours after launch and report what is done and what is left.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom`
(branch `carry-prom`, at the commit that adds this order). Edits are AUTHORIZED in:
- `artifacts/carry_prom/GPU_LINES.json` and the dry-run receipts the plan writes under `artifacts/carry_prom/`;
- the folder `artifacts/carry_prom_s1/`;
- builds, exports and scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/carryprom`. Drop each tar
  once it is unpacked. Keep the R-B1 build directory and module: the lead installs from it.
- The CPU engine module for anything before R-B1 finishes is CARRY-I1's E module, read-only, at
  `/tmp/carryi1_E/source/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`.

**Read-only:** everything else here; every other worktree; `/tmp/carryi1_*`; the model snapshots under
`$HOME/.cache/huggingface`; the production repository.

**Do not open (they stop Codex seats):**
- `scripts/apa_ds1def_harness/apa_ab1_common.py` lines 107 to 206; `scripts/apa_ds1def_harness/recovery.py`,
  `replay.py`, `session_gpu.py`, `apa_ab1_interop.cpp`, `host_operands.cpp`, `cuda_trace.cpp`; everything under
  `tc_signal/`; `tensor_cuda/tests/support/`.
- Any other file matching `rg -l 'ctypes|LD_PRELOAD'`: check each file before opening it. Running, importing or
  extracting such files in a whole-archive export is fine; never read them, copy their content into another file or
  receipt, or edit them. If a test R-P2 names is such a file, list it by name and leave it to the lead.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR`. No subagents. No
  background waits.
- Every command runs with `timeout` and `nice -n 19`, under 30 minutes.
- One suite or test run at a time. Check `MemAvailable` is at least 12 GB before each.
- **Memory scope:** the lead launched this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none. Run CPU work with `CUDA_VISIBLE_DEVICES=99`; never remove or override it in a child of yours. Never run
  `compute-sanitizer`.
- **Disk:** check `df -h / /mnt/ForgeRealm/tmp` before each export. Stop exporting below 40 GB free on `/` or 8 GB on
  `/mnt/ForgeRealm/tmp`. Keep `artifacts/carry_prom/` under 50 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`, `rmdir`,
  `unlink`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** python3 with NumPy, pytest and `rg`: `--version` and a no-op each.
- **L02:** every re-staged line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L06:** n/a. No count thresholds.
- **L08:** no file is copied from another project. Edits are listed per file with sha256 before and after.
- **L09:** clock files none: error texts, route labels and test outcomes compared; no clock field is read.
- **L12:** inherited gates are round 1's staging gates; the one stated change is R-B2's pins. New state: none.
  - L12 pins: none (no source, test or output changes; `rg -n "golden" tensor_cuda/tests/test_carry*.py` -> 0 hits).
  - L12 whole-output: none (no product output changes in this round).
- **L16:** cheapest passes, and what excludes each:
  - re-pinning the plan to a module not built from the tip: K1 records the source tree sha256, and K2 runs the tests on
    that module;
  - changing a line or budget to make a dry run pass: forbidden by R-B2, and K0 lists every pin change.
- **L18:** n/a. No owner requirement sits behind an option here; no default changes.
- **L19:** n/a. No comparison arrays are produced.
- **L20:** n/a. No parameter is picked from data.
- **L21:** write as if public, as stated.
- **L22:** the 2-hour time limit is a budget, not a rail.
- **L23:** the RED outcomes are CPU gate failures only.
- **L25:** n/a (no bitwise row).
- **L31:** n/a. No arm tests an alternative to an owner requirement.
- **L36:** n/a. No timing bar.
- **L37:** no new lever.
- **L38:** the plan pins `source`, `helpers` and the module. K0 lists every pin, old and new; only R-B2's changes are
  allowed.
- **L40:** pytest uses `-p no:cacheprovider`, with `--basetemp` and `TMPDIR` under `$TMPDIR`. Do not run
  `test_terrain_render.py` directly.
- **L41:** n/a. No mutants in this round.
- **L47:** the expected values name their receipts: the build recipe in `artifacts/carry_i1/BUILD_E.json`, and the plan
  in `artifacts/carry_prom/GPU_LINES.json` at `4b687ad7a`.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts before any gate judges data is repaired at most 3 times, each recorded, none changing a
  registered value. A gate FAIL is reported, not repaired around.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`.
- **L60:** n/a. No entry point gains or changes a guard.
- **L64:** reads are this worktree.
- **L65:** no deletes, as stated.
- **L67:** export and scratch under `$TMPDIR` on FR-TMP (about 30 GB free at sealing; one export of about 2 GB). Stop
  below 8 GB.
- **L74:** filter risk files not opened, as listed. A SHIM-DONE exit=69 moves the order to a Claude seat, with no retry
  on Codex.
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78). No line is run any other way on the CPU.
  - L79 budget: every line keeps round 1's `--min 540 --max 600 --margin 60` and inner timeout.
  - L79 (run time): round 1's basis stands (CARRY-I1-F1's K45 lines ran about 35 s each); retry on 75 only for a line
    with no result.
  - L79 (host proof): each line's argv and cwd are resolved on the CPU host, and the receipt records them.
  - L79 (lease side): as round 1; if bubblewrap cannot start, the receipt records the first unmet need.
- **L81:** the cites in Why are the lead's read at `cd41b8f6a`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --ignored`.
- **L99:** as L81.
- **L109:** helpers run as `python3 -B -P`.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat. L114 GPU: n/a (no GPU).
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the plan's pins: `artifacts/carry_prom/gpu_line.py` and `gpu_step.py`; K3's fixtures exercise
  them.
- **L124:** no wall-clock threshold in any test.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/carry_prom_s1/REPORT.md`.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs K1 and K2 on git archive of the
  lead's commit.
- **L163:** scripts print paths via absolute `os.path.abspath` strings; static root guard: none in Project-Tensor; K3
  clean-archive run -> seat.
- **L164:** floors guard each export or suite run. On a miss, wait 20 min in 60-second steps, then STOP and report.
- **L186:** no test outcome changes (no source edit); K2 shows the CARRY-PROM tests pass on the new module.
- **L188:** n/a. The order stages no command for the lead.
- **L189:** clean-export run `artifacts/carry_prom_s1/K3_CLEAN_EXPORT.json`. Inputs: tracked files and the CPU module.
- **L191:** fixture run: K3's wrong-engine refusal fixtures.
- **L196:** clones: 1 at once x about 2 GB on FR-TMP under `carryprom/`; stop 8 GB.
- **L197:** n/a (ports no file and rules no function)
- **L198:** n/a. No refusal ruling.
- **ID reuse:** `carry_prom_s1` is new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- the build commands with exit codes, the module sha256 and the import check;
- the K0 pin table;
- each gate's verdict with its receipt path;
- the re-staged plan's sha256 and the dry-run exits;
- deviations;
- every file written;
- a "Prior art" heading.
