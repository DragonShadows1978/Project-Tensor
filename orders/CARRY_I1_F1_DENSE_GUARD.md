# CARRY-I1-F1: refuse the carry selector on the cached dense route, then re-stage the GPU lines (Claude seat)

Follows: CARRY_I1_ARMS.md
ID reuse: the CARRY-I1 round and its fix rounds share the round's ID by design

**Dispatched 2026-12-26** on branch `carry-i1`, worktree `tensor_fork_apa_wt_carryi1`, at the commit of this order or
later. Round 1 (Codex, receipts `e62ecccde`, report `artifacts/carry_i1/REPORT.md`) implemented R-C1 to R-C3 and is RED
on one item only.

## Why

R-C1 says that on the dense storage route, a set selector value other than `split` is refused with `ValueError` before
any native call. Round 1 guarded the fresh dense routes in `apa_packed.py` (storage selection and the fallback). But a
dense key tensor passed straight to the public entry, `apa_selective_attention_sp` at
`tensor_cuda/tensor_cuda/apa_sp2.py:109`, goes to `_dense_sp` (`:129`) and the native `apa_selective_attention_sp_epsilon`
(`:147`) with no check. Six K2 rows fail on that path: `test_dispatch[dense-{row,partition,invalid}-{1,3}]` in
`tensor_cuda/tests/test_carry_i1_dispatch.py`. The order had left `apa_sp2.py` out of the writable set. That was a lead
registration fault; round 1 rightly left the file alone and reported it.

Round 1's K9 list also named a `scratch/` folder this worktree never had, and missed the lead's shim logs
`logs/carry_i1_r1.log` and `logs/carry_i1_r2.log`. That was also a lead fault.

## The work (lead rulings)

- **R-F1, the guard:** in `apa_selective_attention_sp`, on the dense key path only (after the `PackedSpKeys` branch
  returns and before the packed-margin check at `:127` and the `_dense_sp` call), call round 1's `_check_dense_carry`
  from `apa_packed.py`. Import it with the other names at `:121-122`.
  - With the selector unset, empty or `split`, nothing changes: same calls, same arguments, same route records.
  - With `row`, `partition` or any other value, the call refuses with `ValueError` before any native call.
  - `_dense_sp`, the packed branch, `quantize_sp2_keys` and every other function stay as they are. No other product
    file changes.
- **R-F2, K9's pre-existing list:** the ignored entries present before round 1's seat are `logs/carry_i1_r1.log` and
  `logs/carry_i1_r2.log`. This round's lead log `logs/carry_i1_f1.log` does not exist (an Agent seat writes no shim
  log). There is no `scratch/`.
- **Unchanged:** R-C1 to R-C6 and every round 1 gate, test file and receipt. Round 1's receipts are evidence and are not
  edited.

## Gates (registered here, before any after-run)

- **K0:** census, receipt `artifacts/carry_i1_f1/K0.json`. Cover every public entry in `tensor_cuda/tensor_cuda/` that
  can reach a dense SP native (`apa_selective_attention_sp_epsilon` and the other dense SP entries in `_C`) with a
  dense key tensor. Use `grep -rn "_dense_sp\|apa_selective_attention_sp" tensor_cuda/tensor_cuda` and list every hit.
  For each entry, give the guard that covers it, or the R-C5 clause that leaves it out of scope (the raw natives, D1,
  the session and the EB entries).
- **K1:** E's engine module is unchanged. This round edits Python only, so round 1's `BUILD_E.json` module sha256
  (`f839953f…`) still holds. Confirm it on the built module and record it.
- **K2 (CPU, dispatch):** the whole `tensor_cuda/tests/test_carry_i1_dispatch.py` from a git archive of the tip with E's
  module: all 26 IDs pass, the six dense IDs included. Receipt `artifacts/carry_i1_f1/K2.json`, one outcome per ID.
- **K3 (CPU, rule oracle):** `tensor_cuda/tests/test_carry_i1_rule.py` from the same archive: 18 of 18 pass, as in
  round 1. Receipt `artifacts/carry_i1_f1/K3.json`.
- **K6 (CPU suite, E side):** round 1's K6 scope and rule, re-run on E from a git archive of the tip. Compare per test
  ID with round 1's B receipts (`artifacts/carry_i1/K6_B_r1_core.json` and `K6_B_r1_signal.json`; B is unchanged).
  - Zero differences in existing IDs.
  - The 44 registered new IDs all pass. Round 1's `EXPECTED_CHANGES.json` stands; any new ID you add goes in
    `artifacts/carry_i1_f1/EXPECTED_CHANGES.json` before the first E run.
  - Receipts `artifacts/carry_i1_f1/K6.json` and `K6_CLEAN_EXPORT.json`.
- **K8 (CPU mutant):** mS3, below.
- **K9:** write and scope audit. `git status --porcelain --ignored` lists only this round's writable set, round 1's
  committed files, and the two pre-existing logs named in R-F2.
- **GPU re-stage:** see "GPU lines".

## Mutants

The mutant prints `CARRYI1F1_MUTANT_LINE mS3` on stderr when its mutated line runs (L41). It lives only in a copy of
`apa_sp2.py` under scratch, never in the committed file.

| Mutant | Killing assertion |
|---|---|
| mS3: the R-F1 guard call removed | K2 `test_dispatch[dense-row-1]` fails |

Round 1's mutants stand as killed or staged in round 1's receipts. Do not re-run them.

## GPU lines

Round 1 staged 21 lines (`artifacts/carry_i1/GPU_LINES.json`) over an E export that predates R-F1. Re-stage all 21 as a
round F1 plan over a new E export of your tip:
- the same line names with the suffix `_f1`, the same parts, rows, budgets and bars;
- the K7 line that covers `test_carry_i1_dispatch.py` (round 1's `K7_05`) now expects the six dense IDs to pass;
- a verdict command for the F1 plan.

Round 1's plan and receipts stay as they are.

- **Where the new export goes:** under `/mnt/ForgeRealm/tmp/carryi1f1/`. Make no copy under a fixed `/tmp` path except
  the line scratch the staging writes for dry runs, and keep no tar once it is unpacked.
- Round 1's scripts pin their scratch root at `/mnt/ForgeRealm/tmp/carryi1` and refuse to reuse an existing folder.
  Give them the F1 root by a parameter or environment variable. Never write into round 1's scratch.
- Each line is dry-run through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` to rc 78. Host proof, lease side, name
  check and verdict fixtures are done as round 1 did them, into `artifacts/carry_i1_f1/`.

## Mechanism & scope

- **Measures:** whether the cached dense route refuses a set carry selector before any native call while the
  selector-unset default stays today's, and whether the round's GPU lines are staged over the fixed tree.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryi1/orders/CARRY_I1_ARMS.md`
- **Exercises:** the dispatch rows on the recording double; the rule rows; the CPU suite from a clean archive against
  round 1's B receipts; a mutant copy under scratch; staged GPU lines dry-run on the CPU.
- **Does not cover:**
  - quality and speed (CARRY-AB);
  - GPU results (lead-run);
  - the raw natives, D1, the session and the EB entries (R-C5);
  - any default change;
  - promotion.
- **Operand census:** the K0 entry census.
- **Baseline isolation:** B is round 1's B, with its receipts. E is round 1's E engine module plus this round's Python
  edit, from a git archive of the tip. The live worktree is never the tested tree.
- **Required evidence:** under `artifacts/carry_i1_f1/`:
  - K0, K1, K2, K3, K6, K8 and K9 receipts;
  - the mutant row;
  - the F1 `GPU_LINES.json` with its dry-run receipts;
  - `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - editing or weakening any existing assertion, round 1's tests included;
  - changing a default;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/carry_i1_f1/`:
1. K0, K1, K2 (26/26), K3 (18/18) and K6 pass, and mS3 is killed.
2. All 21 F1 lines are staged, and each dry run exits 78.
3. `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json` are written.
4. K9 passes.

**Stop then.** Write the report and end. Never edit:
- round 1's receipts or tests;
- any product file other than `apa_sp2.py`;
- fixtures or goldens;
- this order;
- `tensor_cuda/CHANGELOG.md` or anything under `docs/`.

**Time limit (a budget, not a rail):** stop 2 hours after launch and report what is done and what is left. Order of work
if time is short: K0, R-F1, K1, K2, K3, mS3, K6, then the GPU re-stage.

## Where to work

**Seat:** Claude `opus56-high` (Agent seat). The Codex allowance is paused for new jobs today.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryi1`
(branch `carry-i1`). Edits are AUTHORIZED in:
- `tensor_cuda/tensor_cuda/apa_sp2.py`: R-F1 only;
- `scripts/carry_i1_*.py`: the F1 scratch root, export, plan, staging and verdict only, with every changed line listed
  (L08);
- new `scripts/carry_i1f1_*.py`;
- `artifacts/carry_i1_f1/`;
- scratch, the mutant copy and the F1 export under `/mnt/ForgeRealm/tmp/carryi1f1/`. Point `TMPDIR` there.
- new line scratch that the staging writes for dry runs under `/tmp/carryi1f1_*`;
- builds: none expected. If the E module must be rebuilt, build under `/tmp/carryi1f1_E` and record why under
  Deviations.

**Read-only:** everything else here, including round 1's builds under `/tmp/carryi1_*` (use them, never write into
them); every other worktree; the SPQ3 captures; the production repository.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under scratch. No subagents. No background
  waits. Every command runs under 30 minutes, with `timeout` and `nice -n 19`.
- **The machine is loaded** (load about 40 on 12 CPUs at sealing). Run one suite at a time.
  - Any job over 1 GB runs inside `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue`.
  - Start such a job only with `MemAvailable` at least 12 GB.
- **GPU:** none.
  - CPU work runs with `CUDA_VISIBLE_DEVICES=99`, except where a test sets the variable itself.
  - Never run `compute-sanitizer`.
- **Disk:** stop below 40 GB free on `/`, or below 10 GB free on `/mnt/ForgeRealm/tmp`.
- **No deletes:** use `delete-me` only, except under `/tmp` and `/mnt/ForgeRealm/tmp`. Never kill a process you did not
  start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- Before quoting any count in your report, print it from the command that produced it.
- **Your final message is the report.** The lead files it at `artifacts/carry_i1_f1/REPORT.md`.
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** python3 with NumPy, pytest and `forge-gpu-run` (`--status` with `FORGE_GPU_RUN_LOG` in scratch): `--version`
  or the status call, and a no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies: the mutant copy of `apa_sp2.py` is copied byte for byte, then its changed line is listed with sha256
  before and after. Edits to `scripts/carry_i1_*.py` list every changed line.
- **L09:** clock files none: K2, K3 and K6 compare outcomes per test ID.
- **L16:** cheapest passes, and what excludes each:
  - a guard placed after the native call: K2's recording double records every native call, and the dense rows require
    none;
  - a guard that also fires with the selector unset: K2's dense unset rows and K6;
  - a guard on fresh storage only: the K2 dense rows pass a dense key tensor straight to the entry;
  - staging that reuses round 1's export: the name check and the `_f1` plan pin the new export.
- **L19:** K2 and K3 receipts record the observed outcome and message per ID, not only a pass flag.
- **L20:** n/a. No parameter is picked from data.
- **L21:** write as if public, as stated.
- **L25:** n/a. No bitwise row in this round's CPU gates; the staged K4 and K5 rows keep round 1's rules.
- **L30:** n/a. No hash-match baseline clause.
- **L36:** n/a. No timing.
- **L40:** pytest uses `-p no:cacheprovider`, with `--basetemp` and `TMPDIR` under `/mnt/ForgeRealm/tmp/carryi1f1/`. Do
  not run `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L44:** K2, K3 and K6 verdicts are recomputed by a validator from the per-ID records in the same receipt.
- **L46:** n/a. No `/tmp` confinement fix.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written: same script, same argv, a plain
  subprocess from the stated cwd.
- **L55:** the instances are the six failing K2 IDs in round 1's `K2.json`, each with its observed native call
  (`dense_epsilon`). K0 re-shows them at your start commit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run into a fresh path and continue. (b) An
  exception in your own scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99` except where a test sets it. Round 1's census
  (`artifacts/carry_i1/L58_CENSUS.txt`) stands; K0 re-runs it as written there.
- **L64:** the suites may import and run any file. The seat may read every file it edits.
- **L65:** no deletes, as stated.
- **L67:** scratch and the export under `/mnt/ForgeRealm/tmp/carryi1f1/`: one E export of about 2 GB (19 GB free there
  and 61 GB free on `/` at sealing). Receipts stay under 20 MB. Stop lines as under Rules.
- **L74:** n/a for this seat (Claude).
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78). No line is run any other way on the CPU.
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (K4, K5 and mutant rows) or --min 480 <=
    --max 540 - margin 60 (K7 suite parts), and its dry-run budget 540 >= min.
  - L79 (run time): round 1's basis stands (row lines under 120 s, K7 parts sized to fit); retry on 75: only a line
    with no `RESULT.json` under `artifacts/carry_i1_f1/gpu/<line>/`.
  - L79 (host proof): every staged step prepared on the CPU build at its real operand shapes as far as the host allows
    -> `artifacts/carry_i1_f1/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as round 1's
    `LEASE_SIDE.json`) -> `artifacts/carry_i1_f1/LEASE_SIDE.json`; if bubblewrap cannot start, the receipt records that
    as the first unmet need (L48).
- **L81:** source records: round 1's K2 receipt records each failing ID's native call and route.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --ignored`.
- **L99:** the cites are the lead's read at `e62ecccde`; K0 re-locates them.
- **L102:** the product edit is R-F1 in `apa_sp2.py` only. K6 shows nothing else moved.
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from round 1's `BUILD_<arm>.json`.
- **L109:** helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** Claude seat. Jobs over 1 GB run in their own `systemd-run --user --scope -p MemoryMax=12G` scope. L114 GPU:
  no RLIMIT_AS; the lead runs the lines through `forge-gpu-run`; peak host bytes per line are recorded in each
  `RESULT.json` (round 1 expected under 4 GB).
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of `apa_selective_attention_sp` come from the K0 census. With the selector unset they must pass
  unchanged (K6).
- **L124:** round 1's census (`artifacts/carry_i1/L124_CENSUS.txt`) and rule stand: an ID in that census that differs
  between B and E re-runs alone up to 3 times, and matches when a re-run agrees.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before
  it imports the engine or any CUDA library, as round 1's `scripts/carry_i1_gpu_step.py:1-2` does.
- **L127:** Agent seat: the final message is the report; the lead files it.
- **L128:** n/a (no arm-swapping runner beyond round 1's interleaved lines, which stand).
- **L160:** the seat lists new files with `git status --porcelain -uall`. The lead re-runs K2 on a git archive of the
  lead's commit.
- **L163:** scripts the seat writes or edits print paths via absolute `os.path.abspath` strings (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; K2 clean-archive run companion -> seat.
- **L164:** floors guard each job over 1 GB. On a miss, wait 20 min in 60-second steps, then STOP and report.
- **L170:** n/a. No timing lines.
- **L175:** proceed rule: the lead-run cases are the 21 GPU lines. A finding that only moves a case to the lead is
  recorded with its id and a static witness in `artifacts/carry_i1_f1/LEAD_RUN_ADDED.json`, and the seat continues. It
  stops only for a CPU gate FAIL that 3 repairs do not fix, a floor miss, or the time limit.
- **L178:** the Required product edit is R-F1. K2 and K6 run on the archive that holds it.
- **L183:** n/a. No arm-against-reference time comparison.
- **L186:** the only test outcome changes against round 1's E are the six dense K2 IDs, from failed to passed.
- **L188:** n/a. The order stages no command for the lead; the seat stages the lines and the F1 verdict.
- **L189:** clean-export run `artifacts/carry_i1_f1/K6_CLEAN_EXPORT.json`: the two carry test files run from a git
  archive of the tip as well as in the worktree. Inputs: the SPQ3 capture folder (read-only) for K3's capture rows.
  Built: round 1's E module. Skip-when-absent: K3's capture rows only, listed by file:line.
- **L190:** round 1's same-lease interleaving of B and E in K4 and K5 stands.
- **L191:** fixture run `artifacts/carry_i1_f1/VERDICT_FIXTURES.json` (round 1's row shapes plus an F1 row).
  - Name check `artifacts/carry_i1_f1/NAME_CHECK.txt`: every script and path in the F1 `GPU_LINES.json` exists in the
    F1 export.
  - Import test `tensor_cuda/tests/test_carry_i1_dispatch.py::test_line_scripts_import` covers any new
    `scripts/carry_i1f1_*.py` without an edit to that file; if it does not, list the uncovered scripts in the report.
- **L196:** clones: 1 at once x 2 GB on `/mnt/ForgeRealm/tmp` (FR-TMP, under `carryi1f1/`); free at dispatch 19 GB,
  stop 10 GB; cleared after the lead's F1 GPU lines (no tar kept after unpack; the export stays for the lines).
- **L197:** ports: none. Ruled function, found by the command printed here and re-run by K0 as written:
  `apa_selective_attention_sp`: `grep -rn "def apa_selective_attention_sp" tensor_cuda/tensor_cuda`. Callers are kept
  working by keeping its signature and return shape.

## Done

Your final message gives:
- what changed (file:line) per ruling;
- each gate's verdict with its receipt path, and the mutant row;
- the K0 census;
- the staged GPU lines, the F1 plan sha256 and the dry-run exits;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
