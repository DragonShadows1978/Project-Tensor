# CARRY-PROM: make partition carry the packed SP default (Codex seat)

## Why

CARRY-AB2's sealed decision (`artifacts/carry_ab2/DECISION.json` on branch `carry-ab`, commit `fb7e4a75e`) is valid
and recommends **C, partition carry**. C cleared:
- every speed cell (C/A upper95 at most 1.0458 against the 1.05 bar);
- CARRY-AB-F1's quality cells (KL ratio 1.234, 1.185, 1.015 and 0.996 against 1.5);
- long identity: its selections do not depend on how a prompt is split (PX1-SP-CARRY).

Today the packed SP default is "split". With `TC_APA_SP_CARRY` unset, packed prefill uses the whole-row running maximum
and packed decode the 2,048-key partition (`tensor_cuda/tensor_cuda/apa_packed.py:509-541` at this branch's base).

This branch (`carry-prom`) is CARRY-I1-F1's tip `475f88fb5` merged with production main `0b9486150` (lead merge
`ee7b1b529`, clean). It carries CARRY-I1's selector and kernel reset, which the A/B measured.

**Lead ruling (R-P0):** the shipped default becomes partition. Only the default changes:
- `TC_APA_SP_CARRY` unset or empty selects partition in both phases;
- the explicit values `partition`, `split` and `row` keep their current meaning (`split` reproduces the
  pre-promotion output);
- dense storage keeps its current rule and its refusal of `row` and `partition` (`apa_packed.py:99-101`);
- no kernel, margin, table or signature changes.

## The work (lead rulings)

- **R-P1, the default:** in `packed_attention`, an unset or empty `TC_APA_SP_CARRY` is `partition`. Any other value is
  handled exactly as now. The route label then reads `spq_packed_prefill_tq4_partition` for prefill by default.
- **R-P2, pinned outputs:** census every test, fixture and receipt-reading test that depends on the packed default's
  prefill rule at a visible length above 2,048. At 2,048 or less, partition and row are identical (CARRY-S0 self-check:
  0 changes). Use the L12 grep below and an observed run.
  - **A test that pins today's default** at S > 2,048 either sets `TC_APA_SP_CARRY=split` explicitly, when it tests the
    old rule on purpose, or takes the partition expectation from `tensor_cuda/tests/carry_i1_reference.py`. Choose by
    what the test is for, and list each with file:line, before and after.
  - **No assertion is weakened,** and no tolerance changes.
- **R-P3, tests of the default:**
  - the unset default routes partition in prefill and decode, with route labels;
  - the default equals explicit `partition` bit for bit on the CPU doubles and reference;
  - explicit `split` reproduces the pre-promotion route and labels;
  - dense storage with the selector unset still runs its current rule.
- **R-P4, docs:** update the carry text in `docs/APA.md`, the packed SP section that names the carry rules
  (`docs/APA.md:126-127` at least). State the new default, the explicit values and dense storage's rule. Put the
  CHANGELOG entry in the report.
- **R-P5, GPU lines for the lead** (staged, not run): a dry-run plan `artifacts/carry_prom/GPU_LINES.json`, one
  `forge-gpu-run` line per item, each dry-run to rc 78:
  - the CARRY-I1 identity witnesses (`K45` cases at visible lengths 2047 to 8192) under the new default;
  - the packed APA GPU tests in `tensor_cuda/tests/` that touch packed prefill or decode, at default settings;
  - the existing suites' GPU runs the last engine round used (ENG10's lines: terrain parent, signal2, signal3, dlpack),
    for parity.

## Gates (registered here, before any after-run)

- **K0 (census):** R-P2's census, with its grep quoted as run and its hit count, and each test's fate.
- **K1 (CPU):** R-P3's tests pass. Every test under `tensor_cuda/tests/` that the census names passes on the CPU in the
  worktree and from a clean whole-archive export of your tip.
- **K2 (mutants):** each with a marker line `CARRYPROM_MUTANT_LINE <id>` (L41).
  - mP1: the default left at split. The R-P3 default rows fail.
  - mP2: explicit `split` mapped to partition. The split row fails.
  - mP3: the default applied to dense storage. The dense row fails.
- **K3 (existing suite):** the existing core and signal suites run from a clean whole-archive export. Their IDs are
  unchanged against production main's set. Every outcome difference is one R-P2 lists, or none.
- **K4 (staging):** every R-P5 line is dry-run to rc 78, with the plan's sha256 recorded.
- **K5:** write and scope audit. `git status --porcelain --ignored` lists only the writable set.

## Mechanism & scope

- **Measures:** whether the packed SP default is partition carry with every other behaviour unchanged, and whether every
  test that pinned the old default was moved to an explicit value or a partition reference.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/docs/APA.md`
- **Exercises:** the default-route tests, the census-named tests, the existing suites from a clean export, the staged GPU
  lines' dry runs.
- **Does not cover:**
  - GPU results (lead-run, later, in a GPU window);
  - any consumer change (no project calls packed SP today);
  - dense storage's carry rule;
  - kernels, margins and tables;
  - the merge into production (owner's approval, after a cross-family review and the GPU lines).
- **Operand census:** K0.
- **Baseline isolation:** CARRY-I1-F1's engine with the default flip only. The CARRY-AB arms were measured at
  `475f88fb5`; this branch adds production's ENG10 changes, which K3 checks for parity.
- **Required evidence:** under `artifacts/carry_prom/`: K0 to K5 receipts, the census table, the staged plan with its
  dry runs, and the before/after list of changed tests.
- **Forbidden configuration:**
  - GPU work by the seat;
  - kernel or binding edits;
  - changing a margin, table, tolerance or assertion strength;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/carry_prom/`:
1. K0 to K3 pass.
2. Every R-P5 line is staged and its dry run exits 78.
3. K5 passes.

**Stop then.** Write the report and end. Run nothing on the GPU. Never edit this order, another order, any receipt
outside `artifacts/carry_prom/`, a `CHANGELOG.md`, or engine sources other than `tensor_cuda/tensor_cuda/apa_packed.py`.

**Time limit (a budget, not a rail):** stop 3 hours after launch and report what is done and what is left. Order of
work if time is short: R-P1 with R-P3 and K2, then R-P2 with K0 and K1, then K3, then R-P5 with K4, then R-P4.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom`
(branch `carry-prom`, at the commit that adds this order). Edits are AUTHORIZED in:
- `tensor_cuda/tensor_cuda/apa_packed.py` (R-P1 only);
- tests under `tensor_cuda/tests/` that R-P2 names, and new tests `tensor_cuda/tests/test_carry_prom_*.py`;
- `docs/APA.md` (R-P4 only);
- the folder `artifacts/carry_prom/`;
- exports, suite copies and scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/carryprom`. Drop each
  tar once it is unpacked.
- builds: none. The engine module for CPU runs is CARRY-I1's E module, read-only, at
  `/tmp/carryi1_E/source/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (sha256
  `f839953f84cc505a394ca8c8e2b12e3a06ba817ad820edc4283a7851fb73739d`). R-P1 is Python-only, so no rebuild is needed.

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

- **L01:** python3 with NumPy, pytest, `rg` and `forge-gpu-run` (`--status` with `FORGE_GPU_RUN_LOG` in scratch).
- **L02:** every staged line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** no file is copied from another project. Edits are listed per file with sha256 before and after.
- **L09:** clock files none: routes, labels, output bits and test outcomes compared; no clock field is read.
  line 19: "split reproduces" is compared as the route label and output bits of the pre-promotion path.
  line 29: "identical" is compared bit for bit between partition and row at visible lengths <= 2,048.
  line 38: "reproduces the pre-promotion route and labels" is compared as an exact route-label and output-bit match.
- **L06:** n/a. The only fixed numbers are memory and disk floors and the 2,048-key partition, which is the kernel's own
  constant.
- **L31:** the A/B tested carry conventions against the owner's requirement that APA's selection not depend on how a
  prompt is split (register PX1-SP-CARRY). Its sealed decision, C, keeps that requirement, and this round ships it.
- **L12:** inherited gates are the existing suites and CARRY-I1's tests; the one stated change is the default. New
  state: none (the three explicit values exist).
  - L12 pins: the default's prefill route and outputs above 2,048 -> the seat runs
    `rg -n "spq_packed_prefill_tq4_row|TC_APA_SP_CARRY|packed_attention\(|carry=" tensor_cuda/tests/` and lists each hit
    as changed (explicit split, or the partition reference) or untouched (S <= 2,048, or not on the default path).
  - L12 whole-output: the seat also lists every golden-file or whole-output comparison of packed SP prefill in
    `tensor_cuda/tests/` (`rg -n "sha256|golden|digest" tensor_cuda/tests/test_apa*.py tensor_cuda/tests/test_carry*.py`),
    with each one's fate.
- **L16:** cheapest passes, and what excludes each:
  - flipping the default in a test fixture only: R-P3's default rows call the public entry with the variable unset;
  - flipping every explicit value to partition: mP2;
  - relaxing an old test's tolerance to absorb the change: forbidden by R-P2, and K0 lists each test's fate;
  - changing dense storage too: mP3.
- **L18:** the owner's requirement (APA's selection must not depend on how a prompt is split) ships as the default. The
  explicit `split` value reproduces earlier receipts and is not the default.
- **L19:** the default-route rows check nonempty, finite outputs and a nonconstant mask before comparing bits.
- **L20:** n/a. No parameter is picked from data.
- **L21:** write as if public, as stated.
- **L22:** the 3-hour time limit is a budget, not a rail.
- **L23:** the RED outcomes are CPU gate failures only.
- **L25:** bitwise rows: default against explicit partition on the CPU doubles and reference. No tolerance.
- **L36:** n/a. No timing bar in this round.
- **L37:** no new lever. The default changes inside the existing selector; no new variable.
- **L38:** no plan from an earlier round is re-used. Tests that read CARRY-AB or CARRY-I1 receipts are left unchanged
  and listed.
- **L40:** pytest uses `-p no:cacheprovider`, with `--basetemp` and `TMPDIR` under `$TMPDIR`. Do not run
  `test_terrain_render.py` directly.
- **L41:** markers as in K2.
- **L47:** the expected values name their receipts: CARRY-AB2 `DECISION.json` (fb7e4a75e), CARRY-AB-F1 `DECISION.json`
  (f521e13ee), CARRY-S0's self-check (the 0 changes at S <= 2,048) in `artifacts/carry_s0/` on branch carry-s0.
- **L48:** every staged line is run by its dry-run gate exactly as written.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts before any gate judges data is repaired at most 3 times, each recorded, none changing a
  registered value. A gate FAIL is reported, not repaired around.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`.
- **L60:** n/a. No product entry point gains a guard.
- **L64:** reads are this worktree and the model snapshots.
- **L65:** no deletes, as stated.
- **L67:** export and scratch under `$TMPDIR` on FR-TMP (about 13 GB free at sealing; one export of about 2 GB). Stop
  below 8 GB.
- **L74:** filter risk files not opened, as listed. A SHIM-DONE exit=69 moves the order to a Claude seat after the
  Claude reset, with no retry on Codex.
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78). No line is run any other way on the CPU.
  - L79 budget: every staged line has --min <= --max - margin, with its basis from the source line's last receipt.
  - L79 (run time): each line's --min covers its source line's last observed run time (ENG10 and CARRY-I1-F1 receipts);
    retry on 75 only for a line with no result.
  - L79 (host proof): each staged line's argv and cwd are resolved on the CPU host, and the receipt records them.
  - L79 (lease side): each line runs from its sealed argv with the device hidden; if bubblewrap cannot start, the
    receipt records the first unmet need.
- **L81:** the cites in Why are the lead's read at `ee7b1b529`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --ignored`.
- **L99:** as L81.
- **L103:** staged lines refuse, before any lease, an engine module whose sha256 differs from the one the lead installs
  for the GPU run; the seat records the CPU module's sha256.
- **L104:** n/a. No ratio bar.
- **L105:** n/a. No comparison against a non-reference baseline.
- **L109:** helpers run as `python3 -B -P`.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat. L114 GPU: no RLIMIT_AS;
  lead scope MemoryMax=24G; peak host bytes recorded per staged line.
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the default: K0 lists every caller of `packed_attention` and every reader of
  `TC_APA_SP_CARRY` (`rg -n "packed_attention|TC_APA_SP_CARRY" tensor_cuda scripts`).
- **L124:** no wall-clock threshold in any test.
- **L125:** each staged step keeps `forge-gpu-lease-check --require-held` as its first statement.
- **L126:** n/a. No live run writes to the roots the suites read.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/carry_prom/REPORT.md`.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs K1 and K2 on git archive of the
  lead's commit.
- **L163:** scripts print paths via absolute `os.path.abspath` strings; static root guard: none in Project-Tensor; K3
  clean-archive run -> seat.
- **L164:** floors guard each export or suite run. On a miss, wait 20 min in 60-second steps, then STOP and report.
- **L170:** n/a (no timing lines).
- **L175:** proceed rule. The lead-run cases are the staged GPU lines. A finding that only moves a case to the lead is
  recorded, with its id and a static witness, in `artifacts/carry_prom/LEAD_RUN_ADDED.json`, and the seat continues.
- **L183:** n/a (no relative timing).
- **L186:** existing test outcomes change only where R-P2 lists them. K3 shows it.
- **L188:** n/a. The order stages no command for the lead beyond R-P5's lines.
- **L189:** clean-export run `artifacts/carry_prom/K3_CLEAN_EXPORT.json`. Inputs: none beyond tracked files and the CPU
  module. Skip-when-absent: none expected; any you add is listed by file:line.
- **L190:** the existing suites' reference is production main's test-ID set at `0b9486150`.
- **L191:** fixture run `artifacts/carry_prom/VERDICT_FIXTURES.json` (each mutant row and each default row); name check
  for the staged plan.
- **L196:** clones: 1 at once x about 2 GB on FR-TMP under `carryprom/`; stop 8 GB.
- **L197:** n/a. **L198:** n/a.
- **L199:** smoke plan: n/a for this round (no GPU run by the seat). The lead's GPU run of R-P5 starts with the identity
  witnesses, the first-of-kind lines, before the parity suites.
- **ID reuse:** `carry_prom`, `carryprom` and `CARRYPROM_*` are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- the R-P1 change (file:line, before and after);
- the census table (test, line, fate, why) with the grep and its hit count;
- each gate's verdict with its receipt path;
- the mutant table;
- the staged plan's sha256, its lines and the dry-run exits;
- the docs change;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
