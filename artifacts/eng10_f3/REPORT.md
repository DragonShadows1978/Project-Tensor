# ENG10-F3 report (implementation seat, Claude `opus56-high`)

K0, K1, K2, K4, K5 and K6 PASS, K3 is recorded, and all five mutants are killed in both files. The eight F3 GPU lines are staged and each dry run exits 78 with budget 600. I did no GPU work and changed no engine source. The work took about 20 minutes of the 2 hours.

**Read before the GPU block:**
1. **A late but in-bound line can still be rejected.** The checks read one printed decimal, and the bound is applied to that printed value, as R-H1 states.
   - A first line that is truly 0.45 to 0.50 s late prints `5.5` and fails.
   - A later line can fail from about 0.35 s of true lateness, and always fails from 0.55 s.
   - F2's failing run had a first line printed 0.4 s late, so an F3 line can still go red this way under similar load.
2. **K3 did not reproduce F2's lateness.** All 40 lines printed exactly on time at load 39.7 to 43.8. The cause of the 0.4 s in F2's GPU run is still unexplained.
3. **The changed checks have not yet passed on a real GPU exit.** On the CPU, `test_fix5_findings.py` skips as a module, and the three `test_dlpack.py` cases fail for lack of a device, as they did in F2.
4. **`forge-gpu-run --status` read `state: halted`,** window end `2026-12-27T05:00:00+00:00`, at about 09:23 EST (`A/L01.json`).

Receipts are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/` (`A/` below). Other relative paths are from that worktree.

## Per requirement

**R-H1: PASS** (`A/K1.json`, 42 rows, 21 per file)
- The new `_check_diag_lines` is at `tc_signal/tests/test_fix5_findings.py:270` (called at `:300`) and `tensor_cuda/tests/test_dlpack.py:1300` (called at `:1327`).
- **Due times:** the first line is due at 5.0 s, and each later line at twice the printed value before it.
- **Limits:** the early allowance is 0.05 s, then 0.15 s. The late limit is due plus 0.5 s, unchanged. The arithmetic is decimal, so values exactly on a limit are exact.
- **Line count:** it must equal the number of due times before the callback ends. The 0.1 s cases still assert no line. Every other assertion is kept.
- **How the rows run:** each feeds a sequence through the whole check (`_census`, or the `test_dlpack.py` test function) with only the child process replaced.
- **Row verdicts:** the K1 validator recomputes them with separate integer arithmetic.
- All the order's rows are present. I added rows exactly on the limits and more missing-line and extra-line rows.

**R-H2: PASS, no parameter moved** (`A/K2.json`)

These are the lengths of all nine cases (six in `test_fix5_findings.py`, three in `test_dlpack.py`):

| Callback | Due times it can reach | Next due | Lines |
|---|---|---|---|
| 0.1 s | none | 5.0 | 0 |
| 5.5 s | 5.0 (line before 5.5) | 10.0 to 11.0 | 1 |
| 12.0 s | 5.0, 10.0 to 11.0 (line before 11.5) | 20.0 to 23.0 | 2 |

## Gates

| Gate | Verdict | Receipt |
|---|---|---|
| K0 census | PASS | `A/K0.json`, `A/L124_CENSUS.txt` |
| K1 checker rows | PASS, 42 of 42 | `A/K1.json` |
| K2 line counts | PASS | `A/K2.json` |
| K3 lateness | RECORDED, no bar | `A/K3.json` |
| K4 CPU suite | PASS | `A/K4.json`, `A/K4_CLEAN_EXPORT.json` |
| K5 staging | PASS | `A/K5.json` |
| K6 write and scope audit | PASS | `A/K6.json` |

**K0** (start commit `3ad1dacc2`)
- Every cite was found at its stated line.
- Readers: `_census` 6 hits, `_DIAG_RE` 5 hits, and the `test_dlpack.py` test name in 5 files. There are no other readers.
- Production main `0e3fecfe0` carries both old checks unchanged, at `:248` and `:1276`.
- L124: 24 and 51 lines. The `CUDA_VISIBLE_DEVICES` lines are listed in the receipt.

**K3**
- The route is `tc_signal`'s no-device census script with a 12.0 s callback, run 20 times from the F3 export at niceness 19.
- All 40 lines printed with lateness 0.0 s, so there is no finding of 0.5 s or more.
- Resolution is the printed decimal. I measured no CPU route for the core module, because its script allocates on the device.

**K4** (registered before the first after-run, `A/EXPECTED_CHANGES.json`)
- The core-side changed files, plus the unchanged `test_eng1.py` and `test_eng10f1_tools.py`, have 235 IDs: 145 passed and 90 failed. F2 had 96 passed and 90 failed.
- The only differences are the 49 registered new IDs.
- `test_dlpack.py`: 257 IDs with no differences. `test_fix5_findings.py`: module skip in both rounds.
- The worktree and the clean export agree on every ID.

## Mutants (`A/MUTANTS.json`, `A/mutants/`)

The unmodified copies pass all 42 rows. Each mutant printed its marker, and only rows of the mutated file failed.

| Mutant | Killing rows (same in `fix5` and `dlpack`) | `fix5` | `dlpack` |
|---|---|---|---|
| mH1 fixed instants | `f2_r2` `[5.4, 10.9]` fails | KILLED | KILLED |
| mH2 no lower bound | `early_first` `[4.8]` passes | KILLED | KILLED |
| mH3 no upper bound | `first_due_plus_0.6` and `second_due_plus_0.6` pass | KILLED | KILLED |
| mH4 previous line plus first delay | `below_twice_first` `[5.4, 10.4]` passes | KILLED | KILLED |
| mH5 no line count | `missing_second` and `extra_third` pass | KILLED | KILLED |

## GPU lines for the lead

- **Plan:** `A/GPU_LINES.json`, sha256 `051cd2f0b956b256bece9963ef4512be124715075bf9e9b29b254cf978d466e6`.
- **Budgets:** `--min 540 --max 600 --margin 60`, inner `timeout` 520 s, `nice -n 19`.
- **Run each, in this order:** `python3 -B -P scripts/eng10_gpu_line.py run <name>`

| Line | Dry-run exit |
|---|---|
| `f3_g7_B_terrain_parent` | 78 |
| `f3_g7_E_terrain_parent` | 78 |
| `f3_E_signal2_r1` | 78 |
| `f3_E_signal2_r2` | 78 |
| `f3_E_signal3_r1` | 78 |
| `f3_E_signal3_r2` | 78 |
| `f3_E_dlpack_r1` | 78 |
| `f3_E_dlpack_r2` | 78 |

- **Verdict:** `python3 -B -P scripts/eng10_gpu_verdict.py f3`
- **Do not edit any `scripts/eng10*.py` or listed test file before the run.** The plan pins their hashes, and the preflight refuses on drift.
- **Export:** `/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3` must stay until the lines are done. No tar was kept.
- **Staging evidence, all PASS:** `A/HOST_PROOF.json`, `A/LEASE_SIDE.json` (8 of 8 refuse without a lease), `A/NAME_CHECK.txt`, `A/VERDICT_FIXTURES.json`.
- **Fixtures:** 86 F3 cases. All 80 replayed F2 cases match F2's record.
- **F2 re-check:** the edited verdict script, run on F2's real receipts with writing disabled, gives F2's recorded verdict.
- No case was moved to the lead, so there is no `LEAD_RUN_ADDED.json`.

## Deviations

1. **One own-script repair (K0).** My first census matched `_census(` inside longer names such as `test_norm_census(`, so it failed its count of 6. The order's literal grep has the same problem and returns 16 lines at the start commit. I matched the whole name and re-ran. The first attempt is in `A/superseded/k0_attempt_1/`.
2. **Smoke run before the export.** I ran the new rows once in the worktree after registration. The gate receipts come from the export.
3. **`test_fix5_findings.py` had no F2 CPU receipt.** I ran it from F2's export as the reference.
4. **F2 fixture replay** uses F2's recorded preflights, because a live F2 preflight now refuses the changed scripts.
5. **`check_cpu`** now also accepts `TMPDIR` under `/mnt/ForgeRealm/tmp/eng10f3`.
6. **`scripts/eng10f2_stage.py` was not edited.** The F3 staging is in new files.

## Files written

- **Edited tests:** `tc_signal/tests/test_fix5_findings.py`, `tensor_cuda/tests/test_dlpack.py`, `tensor_cuda/tests/test_eng10_verdict_import.py`, `tensor_cuda/tests/test_eng10f2_tools.py`
- **Edited scripts:** `scripts/eng10_common.py`, `scripts/eng10_gpu_line.py`, `scripts/eng10_gpu_verdict.py`, `scripts/eng10_suite.py`
- **New, untracked, needed in the commit:** `scripts/eng10f3_exit_lines.py`, `scripts/eng10f3_k0.py`, `scripts/eng10f3_mutants.py`, `scripts/eng10f3_stage.py`, `tensor_cuda/tests/test_eng10f3_diag.py`
- **Receipts:** everything under `A/`. The `*.json` files there are git-ignored, so add them explicitly. The full list from `git status --ignored` is in `A/K6.json`, which was written after that listing and so is not in it.
- **Scratch:** `/mnt/ForgeRealm/tmp/eng10f3/` and eight `/tmp/eng10_run/dry_f3_*` folders.

## CHANGELOG entries

**tc_signal (tests)**
> 2026-12-26, ENG10-F3. The exit-wait diagnostic check in `test_fix5_findings.py` tests the documented schedule: first line due at 5.0 s, each later line due at twice the printed time of the line before it, each less than 0.5 s after its due time, and as many lines as due times before the callback ends. It replaces the fixed instants 5.0 and 10.0 s. Ruling: the documented schedule is the specification and the engine does not change. No case length moved. Commit: (lead fills in).

**tensor_cuda (tests and ENG10 tooling)**
> 2026-12-26, ENG10-F3. The same schedule check in `test_dlpack.py` for the admitted-release exit test. New `test_eng10f3_diag.py` feeds accepted and rejected line sequences to both checks and shows that each case's line count is fixed under the 0.5 s bound. F3 suite export on the shared NVMe scratch, eight staged GPU lines (540 to 600 s budgets, 520 s inner timeout) and the `f3` verdict. The F2 plan is superseded. Commit: (lead fills in).

## Prior art

All citations are from memory, unverified. Lead to check with the search terms given.
- **Tolerance windows on a timed event sequence:** Alur and Dill, "A theory of timed automata", 1994. I took the idea of accepting a sequence by per-event time windows. The specific windows come from the order. Cited at both code sites.
- **Print rounding as an interval, and doubling due-time ranges (K2):** Moore, "Interval Analysis", 1966. Cited at the code sites.
- **The doubling schedule itself:** the engine's own (FIX3 V3-01), whose source comment already points to the kernel's repeated stall warnings. Search: "RCU CPU stall warning repeated".
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978. Reached-line markers are from ENG9-B.
- **Export, staging, fixtures, lease-side checks:** the ENG9-B, ENG9-M1, ENG10, F1 and F2 patterns, reused.
