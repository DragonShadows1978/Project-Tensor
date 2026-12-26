# ENG10-F4 report (implementation seat, Claude `opus56-high`)

K0 to K6 PASS, and every mutant is killed (mI1 and mI2 in both files). The eight F4 GPU lines are staged, and each dry run exits 78 with budget 600. I did no GPU work and changed no engine source. The work took about 25 minutes of the 2 hours.

**Read before the GPU block:**
1. **The changed checks have not yet passed on a real GPU exit.** On the CPU, `test_fix5_findings.py` skips as a module. `test_dlpack.py` gives 42 passed, 76 failed and 139 skipped, the same per test ID as F3. K1 and K2 run the helper and the count rule with the child process replaced.
2. **`forge-gpu-run --status` read `state: halted`** at 13:23 EST, with window end `2026-12-27T05:00:00+00:00` (`A/L01.json`).
3. **Do not edit any `scripts/eng10*.py` or listed test file before the run.** The plan pins their hashes, and the preflight refuses on drift.

Receipts are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f4/` (`A/` below). Other relative paths are from that worktree.

## Per ruling

**R-I1: PASS** (`A/K1.json`, 58 rows: 16 new, plus F3's 42)
- The comparison is now `d < Decimal(repr(callback_s))`, at `tc_signal/tests/test_fix5_findings.py:277` and `tensor_cuda/tests/test_dlpack.py:1307`. Nothing else in the helper changed.
- All five registered rows give their registered outcome in both files:
  - `['5.4']` at 10.8, `['5.2']` at 10.4 and `['5.0']` at 10.0 pass.
  - `['5.4', '10.8']` at 10.8 and `['5.2', '10.4']` at 10.4 fail with `2 diagnostic lines, 1 due before …`.
- I added three rows per file: `[]` at 5.0 passes, `['5.0']` at 5.0 fails, and `['5.0', '10.0']` at 10.0 fails.
- F3's 42 rows give their recorded observations again.

**R-I2: PASS** (`A/K2.json`, 26 rows)
- The rule is one function per file, `_diag_count`, at `test_fix5_findings.py:282` and `test_dlpack.py:1312`.
- **Before the run:** it sets `want`, which is passed as `LINES` (`:290` and `:1321`).
- **Branch choice:** `want == 0` at `test_fix5_findings.py:305` and `want > 0` at `test_dlpack.py:1334`.
- **After the run:** the same `want` is asserted against `shutdown_diagnostics` (`test_dlpack.py:1336`).
- The rule's count, the `LINES` value, the branch and the helper's count agree at every length, in both files:

| Callback (s) | 0.1 | 4.99 | 5.0 | 5.01 | 5.5 | 9.99 | 10.0 | 10.01 | 12.0 | 19.99 | 20.0 | 20.01 | 45.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Count | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 2 | 3 | 4 |

- The no-line branch is taken only where the count is 0. For `dlpack`, each row also shows that this count is the only `shutdown_diagnostics` value from 0 to 5 that the test accepts.

**R-I3: PASS** (`A/K3.json`, 15 rows)
- `e6_snapshot` (`tensor_cuda/tests/test_eng1.py:866`) finds the first link from `outer` down to `target` and records it. It does not walk past it. The key is the link's path relative to `target`, for example `../..` for a linked `artifacts`. A `target` that is itself a link keeps its old key `.`.
- New rows: `test_e6_snapshot_linked_path` (`:981`, four rows: linked `artifacts` or linked `eng1`, live or dangling) and `test_e6_snapshot_regular_subpath` (`:1006`).
- Reads are recorded through CPython audit events. The linked rows record no read in the outside tree. A direct snapshot of that tree does record reads, so the detector works.
- The five existing E6 tests, F2's K3 rows included (10 IDs), pass with unchanged IDs.

## Gates

| Gate | Verdict | Receipt |
|---|---|---|
| K0 census | PASS | `A/K0.json`, `A/L124_CENSUS.txt` |
| K1 helper rows | PASS, 58 of 58 | `A/K1.json` |
| K2 rule rows | PASS, 26 of 26 | `A/K2.json` |
| K3 snapshot rows | PASS, 15 of 15 | `A/K3.json` |
| K4 CPU suite | PASS | `A/K4.json`, `A/K4_CLEAN_EXPORT.json` |
| K5 staging | PASS | `A/K5.json` |
| K6 write and scope audit | PASS | `A/K6.json` |

**K4** (`A/EXPECTED_CHANGES.json`, registered before the first after-run)
- The core group has 287 IDs: 197 passed and 90 failed. F3 had 235: 145 passed and 90 failed.
- The only differences are the 52 registered new IDs.
- `test_dlpack.py` has 257 IDs and no difference. `test_fix5_findings.py` skips as a module, as in F3.
- The worktree and the clean export agree on every ID, with no new skip.

## K0 censuses (start commit `0776cfd59`)

- Every cite was found at its stated line. All three REV3 findings reproduced there.
- **Hits per ruled command:**
  - `grep -rn "_check_diag_lines" tc_signal/tests tensor_cuda/tests scripts`: 5
  - `grep -rnw "_census" tc_signal/tests`: 6
  - `grep -rn "e6_snapshot\|_e6_files" tensor_cuda/tests scripts tests`: 31
- K0 added `--exclude=eng10f4_k0.py --exclude-dir=__pycache__` to each command. Run as written on the final tree, they return 13, 6 and 45, because the new files match too.
- `want` has 9 uses in the ruled functions. F3's suite group files contain none of the searched names (the two helpers, `LINES`, `e6_snapshot`, `_e6_files`).
- No reader outside the writable set needed a change. Signatures and return shapes are unchanged.
- **L124:** 24, 51 and 2 timing lines (`fix5`, `dlpack`, `eng1`).
- **`CUDA_VISIBLE_DEVICES`:** 3 lines, at `test_fix5_findings.py:330` and `test_dlpack.py:1743` and `:1747`.

## Mutants (`A/MUTANTS.json`, `A/mutants/`)

The unmodified copies pass all 56 selected rows. Each mutant printed its marker. No mI1 or mI2 mutant failed a row of the other file.

| Mutant | File | Registered killing rows | Also failed | Verdict |
|---|---|---|---|---|
| mI1 float comparison | `fix5` | `test_helper_boundary[fix5-one_at_10.8]` | `one_at_10.4`, `two_at_10.4`, `two_at_10.8` | KILLED |
| mI1 float comparison | `dlpack` | `test_helper_boundary[dlpack-one_at_10.8]` | `one_at_10.4`, `two_at_10.4`, `two_at_10.8` | KILLED |
| mI2 old count before the run | `fix5` | `test_one_count_rule[fix5-5.0]`, `[fix5-10.0]`, `[fix5-45.0]` | `20.01` | KILLED |
| mI2 old count before the run | `dlpack` | `test_one_count_rule[dlpack-5.0]`, `[dlpack-10.0]`, `[dlpack-45.0]` | `20.01` | KILLED |
| mI3 components not checked | `eng1` | `test_e6_snapshot_linked_path[artifacts-outside_dir]` | the other three linked rows | KILLED |

mI3's message is `E6 read the outside tree [[['os.scandir', 'eng1/sub'], ['open', 'eng1/sub/outside.bin']], …`.

## GPU lines for the lead

- **Plan:** `A/GPU_LINES.json`, sha256 `b31c612305cdb9b58eb97614395422e4e1679fee1f1d4d7af7689746e8e428e5`. The lines equal F3's after renaming.
- **Budgets:** `--min 540 --max 600 --margin 60`, inner `timeout` 520 s, `nice -n 19`.
- **Run each, in this order:** `python3 -B -P scripts/eng10_gpu_line.py run <name>`

| Line | Dry-run exit |
|---|---|
| `f4_g7_B_terrain_parent` | 78 |
| `f4_g7_E_terrain_parent` | 78 |
| `f4_E_signal2_r1` | 78 |
| `f4_E_signal2_r2` | 78 |
| `f4_E_signal3_r1` | 78 |
| `f4_E_signal3_r2` | 78 |
| `f4_E_dlpack_r1` | 78 |
| `f4_E_dlpack_r2` | 78 |

- **Verdict:** `python3 -B -P scripts/eng10_gpu_verdict.py f4`
- **Export:** `/mnt/ForgeRealm/tmp/eng10f4/suite_E_f4` must stay until the lines are done. No tar was kept. It is the archive of `0776cfd59` plus the 12 changed files listed in `A/SUITE_EXPORT_E.json`.
- **Staging evidence, all PASS:** `A/HOST_PROOF.json`, `A/LEASE_SIDE.json` (8 of 8 refuse without a lease), `A/NAME_CHECK.txt`, `A/VERDICT_FIXTURES.json`.
- **Fixtures:** 89 F4 cases as expected. All 80 replayed F3 cases match F3's record.
- **F3 re-check:** the edited verdict script, run on F3's real receipts with writing disabled, returns rc 0 and agrees with F3's recorded verdict.
- No case was moved to the lead, so there is no `LEAD_RUN_ADDED.json`.

## Deviations

1. **K3 failed on the first attempt, from an error in my receipt validator.**
   - I had wrongly expected a dangling `eng1` link to be missing from the `ordered` list. The existing walk records it there. All K3 tests had passed.
   - I corrected the validator, exported again and re-ran K1 to K5 and the mutants in full.
   - The first attempt, including its FAIL receipt and its plan (`721dc66b…`), is in `A/superseded/attempt_1/`.
2. **K0 stopped once before doing anything.** The shared `TMPDIR` check did not yet know the F4 folder. K0 now has its own check.
3. **Smoke run before the export.** I ran the new rows in the worktree after registration. The first try had a wrong `PYTHONPATH` and a wrong `-k` filter, so I ran it again. The gate receipts come from the export.
4. **I ran the `f4` verdict once with no receipts.** It correctly returned `INCOMPLETE_OR_RED`, but wrote a `GPU_CHECK_*.json`. That file and the K6 receipt from before it are in `A/superseded/no_receipt_verdict/`. K6 was then re-run.
5. **I removed the first export** (`/mnt/ForgeRealm/tmp/eng10f4/suite_E_f4`, exempt scratch) before making the current one.
6. **`test_eng10f2_tools.py` is outside the writable set.** The `f4` verdict rows reuse its tests from the new file `test_eng10f4_rows.py`.
7. **`test_eng10f3_diag.py` and `eng10f3_stage.py` needed no edit.**

## Files written

- **Edited tests:** `tc_signal/tests/test_fix5_findings.py`, `tensor_cuda/tests/test_dlpack.py`, `tensor_cuda/tests/test_eng1.py`, `tensor_cuda/tests/test_eng10_verdict_import.py`
- **Edited scripts:** `scripts/eng10_common.py`, `scripts/eng10_gpu_line.py`, `scripts/eng10_gpu_verdict.py`, `scripts/eng10_suite.py`
- **New, untracked, needed in the commit:** `scripts/eng10f4_k0.py`, `scripts/eng10f4_mutants.py`, `scripts/eng10f4_stage.py`, `tensor_cuda/tests/test_eng10f4_rows.py`
- **Receipts:** everything under `A/`. The `*.json` files there are git-ignored, so add them explicitly. The full list of 83 files from `git status --ignored` is in `A/K6.json`, which was written after that listing and so is not in it.
- **Scratch:** `/mnt/ForgeRealm/tmp/eng10f4/` (2.3 GB) and 16 `/tmp/eng10_run/dry_f4_*` folders, 8 of them from the first attempt.

## CHANGELOG entries

**tc_signal (tests)**
> 2026-12-26, ENG10-F4. The exit-wait diagnostic check in `test_fix5_findings.py` compares due times with the callback length in decimal. One rule, `_diag_count`, gives the expected line count for the held script and for the choice of the no-line branch: the nominal due times (5.0 s, then doubling, no cap) strictly before the callback length. Ruling: ENG10-F4 R-I1 and R-I2, from ENG10-REV3 F1 and F2. No case length moved. Commit: (lead fills in).

**tensor_cuda (tests and ENG10 tooling)**
> 2026-12-26, ENG10-F4. The same decimal comparison and count rule in `test_dlpack.py`, where the rule also gives the expected `shutdown_diagnostics`. `e6_snapshot` in `test_eng1.py` records the first symbolic link on the path from the outer root to the target and does not walk past it. New `test_eng10f4_rows.py` holds the boundary, count-rule and `f4` verdict rows. F4 suite export, eight staged GPU lines and the `f4` verdict; the F3 plan is superseded. Ruling: ENG10-F4 R-I1 to R-I3, from ENG10-REV3 F1 to F3. Commit: (lead fills in).

## Prior art

All citations are from memory, unverified. Lead to check with the search terms given.
- **Exact decimal comparison and count:** Cowlishaw, "Decimal Floating-Point: Algorism for Computers", 2003, the arithmetic behind Python's `decimal`. I took the use of decimal values for decimal literals. Cited at both `_diag_count` sites. The doubling schedule is the engine's own (FIX3 V3-01).
- **Refusing links on every path component:** `openat2(2)` with `RESOLVE_NO_SYMLINKS`, Linux 5.6, 2020. I took the per-component rule. The lexical check and recording the link as a row are this round's. Cited at the code site. Search: "openat2 RESOLVE_NO_SYMLINKS".
- **Recording reads through audit events:** PEP 578, "Python Runtime Audit Hooks", 2019. Cited at the code site.
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978. Reached-line markers are from ENG9-B.
- **Tolerance windows in the helper (unchanged):** Alur and Dill, 1994, and Moore, 1966, as cited in F3.
- **Export, staging, fixtures, lease-side checks:** the ENG9-B, ENG9-M1, ENG10 and F1 to F3 patterns, reused.
