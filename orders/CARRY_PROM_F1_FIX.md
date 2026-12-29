# CARRY-PROM-F1: fix CARRY-PROM-REV1's two minor findings and its nit (Codex seat)

## Why

CARRY-PROM-REV1, a blind Gemini review against production (`artifacts/carry_prom_rev1/findings.json`, receipts
`cd41b8f6a`), found 0 blocking, 0 major, 2 minor and 1 nit:
- **F01 (minor), `tensor_cuda/tensor_cuda/apa_packed.py:130-145`:** `packed_ineligible_reason` calls `_check_dense_carry()`
  before it returns its reason. So with `TC_APA_SP_CARRY` set to `partition` or `row`, an explicit `storage="packed"`
  request on ineligible keys raises the dense-carry error instead of its ineligibility reason, and a query function has a
  side effect.
- **F02 (minor), `tensor_cuda/tensor_cuda/apa_sp2.py:126`:** `apa_selective_attention_sp` checks the dense carry before
  `_dense_sp` checks `TC_APA_SP == "1"`. With the switch off and the selector set, a dense call gets the carry error
  instead of the switch refusal, the reverse of the packed path's order.
- **F03 (nit), `tensor_cuda/src/apa_spo/packed_prefill.cuh:1-7`:** the header comment still says the carry is the whole-row
  running maximum.

## The work (lead rulings)

- **R-F1:** `packed_ineligible_reason` only reports. It never checks the carry and never raises for it. The dense-carry
  check runs where dense storage is actually chosen: an explicit `storage="dense"`, or the fallback to dense in
  `quantize_sp2_keys` (and any other caller that turns an ineligibility reason into dense storage). It runs before any
  device work.
  - An explicit packed request on ineligible keys raises its ineligibility error with the selector set or unset.
  - Census every caller of `packed_ineligible_reason` and `_check_dense_carry` (`rg -n "packed_ineligible_reason|_check_dense_carry" tensor_cuda`),
    and list each with its fate.
- **R-F2:** in `apa_selective_attention_sp`, the dense path checks `TC_APA_SP == "1"` first, with the engine's existing
  refusal text, and only then the dense carry. Packed keys keep their current order.
- **R-F3:** the header comment in `packed_prefill.cuh` states that prefill takes the row or partition carry chosen by the
  caller, or goes, under the lean-code rule. A comment-only edit: no code, signature or build change.
- **Tests (new file `tensor_cuda/tests/test_carry_prom_f1.py`):**
  - F01: `packed_ineligible_reason` returns the same reason with the selector unset, `partition` and `row`, and raises
    nothing; an explicit packed request on ineligible keys raises its ineligibility error in each case; the dense
    fallback with `partition` or `row` still raises the dense-carry error.
  - F02: with `TC_APA_SP` unset and the selector set, a dense call raises the switch refusal; with the switch on, it raises
    the dense-carry error, as before.

## Gates (registered here, before any after-run)

- **K0:** the R-F1 census, with its grep quoted as run and its hit count, each caller with its fate.
- **K1 (CPU):** the new tests pass; `test_carry_prom_default.py`, `test_carry_i1_dispatch.py`, `test_carry_i1_rule.py` and
  `test_apa_p1d_policy.py` still pass, in the worktree and from a clean whole-archive export of your tip.
- **K2 (mutants):** each with a marker line `CARRYPROMF1_MUTANT_LINE <id>` (L41).
  - mF1: the carry check put back into `packed_ineligible_reason`. The F01 rows fail.
  - mF2: the dense carry check moved back ahead of the switch check. The F02 row fails.
  - mF3: the dense fallback without its carry check. The dense-fallback row fails.
- **K3:** the existing core and signal suites from a clean whole-archive export have IDs unchanged against round 1's K3
  (`artifacts/carry_prom/K3_CLEAN_EXPORT.json`), and 0 outcome differences apart from the new tests.
- **K4:** write and scope audit. `git status --porcelain --ignored` lists only the writable set and the pre-existing
  `logs/` files.

## Mechanism & scope

- **Measures:** whether the two error-order defects are fixed without changing any route, output or default, and the
  stale comment is corrected.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/orders/CARRY_PROM_DEFAULT.md`
- **Exercises:** the new rows, the carry and APA policy tests, the existing suites from a clean export.
- **Does not cover:** GPU results (lead-run later, with round 1's staged lines); routes, outputs or defaults (unchanged).
- **Operand census:** K0.
- **Baseline isolation:** round 1's tip `4b687ad7a` plus its review receipts `cd41b8f6a`; this round changes only error
  order and one comment.
- **Required evidence:** under `artifacts/carry_prom_f1/`: K0 to K4 receipts and the census table.
- **Forbidden configuration:**
  - GPU work by the seat;
  - code changes outside `apa_packed.py`, `apa_sp2.py` and the comment in `packed_prefill.cuh`;
  - changing a route, output, default, margin, table, tolerance or assertion strength;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/carry_prom_f1/`:
1. K0 to K3 pass.
2. K4 passes.

**Stop then.** Write the report and end. Run nothing on the GPU. Never edit this order, another order, any receipt
outside `artifacts/carry_prom_f1/`, or a `CHANGELOG.md`.

**Time limit (a budget, not a rail):** stop 2 hours after launch and report what is done and what is left.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom`
(branch `carry-prom`, at the commit that adds this order). Edits are AUTHORIZED in:
- `tensor_cuda/tensor_cuda/apa_packed.py` and `tensor_cuda/tensor_cuda/apa_sp2.py` (R-F1, R-F2);
- the header comment of `tensor_cuda/src/apa_spo/packed_prefill.cuh` (R-F3, comment lines only);
- the new test `tensor_cuda/tests/test_carry_prom_f1.py`;
- the folder `artifacts/carry_prom_f1/`;
- exports, suite copies and scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/carryprom`. Drop each
  tar once it is unpacked.
- builds: none. The CPU engine module is CARRY-I1's E module, read-only, at
  `/tmp/carryi1_E/source/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (sha256
  `f839953f84cc505a394ca8c8e2b12e3a06ba817ad820edc4283a7851fb73739d`).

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
- **L02:** n/a. No GPU lines are staged in this round; round 1's staged lines stand.
- **L05:** n/a. No attribution claim.
- **L06:** n/a. No count thresholds.
- **L08:** no file is copied from another project. Edits are listed per file with sha256 before and after.
- **L09:** clock files none: error texts, route labels and test outcomes compared; no clock field is read.
- **L12:** inherited gates are round 1's tests and the existing suites; the stated changes are R-F1 to R-F3. New state:
  none.
  - L12 pins: the error raised by an explicit packed request on ineligible keys with the selector set, and by a dense call
    with the switch off and the selector set -> the seat runs
    `rg -n "TC_APA_SP_CARRY must be|experimental entry requires TC_APA_SP|ineligib" tensor_cuda/tests/` and lists each hit
    as changed (its new expected error, defined by R-F1 or R-F2) or untouched (why).
  - L12 whole-output: none (`rg -n "golden" tensor_cuda/tests/test_carry*.py` -> the seat quotes the hit count; no
    whole-output comparison covers error text).
- **L16:** cheapest passes, and what excludes each:
  - removing the dense-carry check everywhere: mF3 and the dense-fallback row;
  - catching the carry error inside `packed_ineligible_reason`: the F01 rows require no raise and an unchanged reason;
  - reordering only for packed keys: the F02 row uses dense keys.
- **L18:** n/a. No owner requirement sits behind an option here; no default changes.
- **L19:** the rows check the exact error type and text of each refusal.
- **L20:** n/a. No parameter is picked from data.
- **L21:** write as if public, as stated.
- **L22:** the 2-hour time limit is a budget, not a rail.
- **L23:** the RED outcomes are CPU gate failures only.
- **L25:** n/a (no bitwise row).
- **L31:** n/a. No arm tests an alternative to an owner requirement.
- **L36:** n/a. No timing bar.
- **L37:** no new lever.
- **L38:** n/a. No plan pins the edited files; round 1's staged GPU plan pins none of them by hash.
- **L40:** pytest uses `-p no:cacheprovider`, with `--basetemp` and `TMPDIR` under `$TMPDIR`. Do not run
  `test_terrain_render.py` directly.
- **L41:** markers as in K2.
- **L47:** the expected values name their receipts: the findings in `artifacts/carry_prom_rev1/findings.json`, the suite
  IDs in `artifacts/carry_prom/K3_CLEAN_EXPORT.json`.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts before any gate judges data is repaired at most 3 times, each recorded, none changing a
  registered value. A gate FAIL is reported, not repaired around.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`.
- **L60:** the two entry points whose refusal order changes (`quantize_sp2_keys` storage choice, `apa_selective_attention_sp`
  dense path) keep every existing refusal; K0 lists each refusal with its baseline behaviour and its order before and
  after. No new refusal is added.
- **L64:** reads are this worktree.
- **L65:** no deletes, as stated.
- **L67:** export and scratch under `$TMPDIR` on FR-TMP (about 30 GB free at sealing; one export of about 2 GB). Stop
  below 8 GB.
- **L74:** filter risk files not opened, as listed. A SHIM-DONE exit=69 moves the order to a Claude seat, with no retry
  on Codex.
- **L75:** no file is moved or renamed.
- **L79:** n/a (no forge-gpu-run lines are staged or run in this round).
- **L81:** the cites in Why are the lead's read at `cd41b8f6a`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --ignored`.
- **L99:** as L81.
- **L109:** helpers run as `python3 -B -P`.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat. L114 GPU: n/a (no GPU).
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the moved check: K0's census of `packed_ineligible_reason` and `_check_dense_carry`.
- **L124:** no wall-clock threshold in any test.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/carry_prom_f1/REPORT.md`.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs K1 and K2 on git archive of the
  lead's commit.
- **L163:** scripts print paths via absolute `os.path.abspath` strings; static root guard: none in Project-Tensor; K3
  clean-archive run -> seat.
- **L164:** floors guard each export or suite run. On a miss, wait 20 min in 60-second steps, then STOP and report.
- **L186:** existing test outcomes do not change; K3 shows it.
- **L188:** n/a. The order stages no command for the lead.
- **L189:** clean-export run `artifacts/carry_prom_f1/K3_CLEAN_EXPORT.json`. Inputs: tracked files and the CPU module.
- **L191:** fixture run: the mutant rows of K2.
- **L196:** clones: 1 at once x about 2 GB on FR-TMP under `carryprom/`; stop 8 GB.
- **L197:** ports: none; ruled functions: packed_ineligible_reason and _check_dense_carry: grep `rg -n "packed_ineligible_reason|_check_dense_carry" tensor_cuda` -> 8 hits (lead, at cd41b8f6a); callers apa_sp2.py:92 (storage choice), apa_sp2.py:127 (dense path), apa_packed.py:118 and :144, kept by K0's census with each caller's fate; else the K2 mutants and the F01/F02 rows.
- **L198:** the refusal rulings are R-F1 and R-F2; each refusal keeps its existing text.
- **ID reuse:** `carry_prom_f1` and `CARRYPROMF1_*` are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each change (file:line, before and after);
- the census table with the grep and its hit count;
- each gate's verdict with its receipt path;
- the mutant table;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
