# CARRY-I1-F1: GREEN on every CPU gate; 21 GPU lines staged, not run

The cached dense route now refuses a set carry selector before any native call. K2 passes 26 of 26, K3 passes 18 of 18, K6 shows zero differences in existing IDs, and mS3 is killed. All 21 F1 lines dry-run to exit 78. No GPU work was done: K4, K5, K7 and the device mutants (mC4's separation included) are still unmeasured.

Worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryi1`. Receipts are under `artifacts/carry_i1_f1/` there. Start commit is `be8a4a8df`. The run took about 17 minutes (14:44 to 15:01).

## What changed

| Ruling | Change |
|---|---|
| R-F1 | `tensor_cuda/tensor_cuda/apa_sp2.py:122` imports `_check_dense_carry`. Line 127 calls it after the `PackedSpKeys` return, before the packed-margin check and `_dense_sp`. One line was replaced by two; nothing else in the product changed. |
| R-F2 | K9 uses `logs/carry_i1_r1.log` and `logs/carry_i1_r2.log` as the only pre-existing entries. |
| Re-stage | `CARRY_I1_ROUND=f1` selects the F1 scratch root, receipts folder, line names and plan. It is written into every sealed command through `env`. |

With the variable unset, the scripts still generate round 1's line definitions exactly, compared against its `GPU_LINES.json`.

`apa_sp2.py` sha256 is now `003928ccfb9dcfb8932af7e6f4fbcf154645b43a81cd4e53a8c88e783ae4319a`.

## Gates

| Gate | Verdict | Evidence |
|---|---|---|
| K0 | PASS | `K0.json`. The six failures were re-shown at the start commit, each reaching `dense_epsilon`. |
| K1 | PASS | `K1.json`. The module is `f839953f…` in both the build and the export. Against `BUILD_E.json`, only `apa_sp2.py` differs. |
| K2 | PASS, 26/26 | `K2.json`, outcome and message per ID. The six dense refusal rows recorded no native call and named the variable. The six dense unset, empty and `split` rows still call `dense_epsilon` with today's arguments. |
| K3 | PASS, 18/18, no skips | `K3.json` |
| K6 | PASS | `K6.json`. 3,510 existing IDs, 0 differences, 0 lost, and all 44 new IDs passed. No L124 retry was needed. |
| K6 clean export | PASS, 44/44 | `K6_CLEAN_EXPORT.json`. The worktree run gave the same 44 outcomes. |
| K8 | PASS | `K8.json` |
| K9 | PASS | `K9.json`. Nothing outside the writable set. |
| L44, L186 | PASS | `VALIDATION.json`. Verdicts were recomputed from the per-ID records. Against round 1's E, exactly the six dense IDs moved, from failed to passed. |

K6 counts, core plus signal:

| Outcome | B | E (F1) |
|---|---:|---:|
| Passed | 1,213 | 1,257 |
| Failed | 2,077 | 2,077 |
| Skipped | 219 | 219 |
| Collection errors | 1 | 1 |

The 2,077 failures and the collection error are the same in both arms, so they pre-date this change.

### Mutant

| Mutant | Killing assertion | Result |
|---|---|---|
| mS3: guard call removed | K2 `test_dispatch[dense-row-1]` | KILLED. Marker `CARRYI1F1_MUTANT_LINE mS3` printed once; "selector refusal must precede native calls"; recorded call `dense_epsilon`. |

- The mutant's dense unset, empty and `split` rows (L = 1) still passed, and the unmutated row passes in K2.
- The mutated copy is `/mnt/ForgeRealm/tmp/carryi1f1/mS3/tensor_cuda/tensor_cuda/apa_sp2.py`. Line 127 is its only changed line (sha256 `003928cc…` to `e8b6af87…`).

### K0 census

`grep -rn "_dense_sp\|apa_selective_attention_sp" tensor_cuda/tensor_cuda` gives 9 hits:
- **`apa_sp2.py`:** `:109`, `:129`, `:136`, `:147`
- **`__init__.py`:** `:1606`, `:1607`, `:1663`, `:1831`, `:1845`

The L197 `grep` for the definition gives 1 hit, `apa_sp2.py:109`. Line numbers are at the start commit.

| Entry | Dense native reached | Cover |
|---|---|---|
| `apa_selective_attention_sp` | `apa_selective_attention_sp_epsilon` | R-F1 |
| `_dense_sp` | same | Private; its only caller is the entry above |
| `quantize_sp2_keys` | none (builds dense keys) | Round 1's storage checks |
| Raw `_C` natives (`bindings.cpp:2453, 2470, 2476, 2491, 2497`) | themselves | Out of scope, R-C5 |
| `_C.apa_selective_attention_sp_d1`, `_C.apa_spo2_dump` | `_spo2.run` | Out of scope, R-C5 (D1, dump) |
| `_C.apa_selective_attention_sp_d1_packed`, `ApaDecodeSession`, EB2b, EB3, EB4 | none (packed keys) | Out of scope, R-C5 |

The L58 `grep`, run as written, gives 720 lines against round 1's 464. Round 1's list had been filtered by its file screen. The one line absent now is in `tests/`, which the command as written does not search.

## GPU lines

**F1 plan sha256:** `c3a8889e5019bc5cba2edf8d28424f06133ee889f31f27d424429e9522d78d12` (`GPU_LINES.json`)

| Lines | Count | min / max | Inner timeout | Dry exit |
|---|---:|---|---:|---:|
| `K45_{2047,2048,2049,2050,4096,4097,8192,witness}_f1` | 8 | 180 / 540 | 115 s | 78 each |
| `K8_{mB1,mC1,mC2,mC3,mC4}_f1` | 5 | 180 / 540 | 115 s | 78 each |
| `K7_01_f1` to `K7_08_f1` | 8 | 480 / 540 | 450 s | 78 each |

- **Same as round 1:** K9's audit confirmed that cases, files, builds, budgets and module pins equal round 1's on all 21 lines.
- **New in the plan:** it pins both exports. E is `/mnt/ForgeRealm/tmp/carryi1f1/suite_E_f1`; B is round 1's `suite_B_r1`. `K7_05_f1` lists the six dense IDs as required passes.
- **Lead commands:** each line's `lead` field runs it. The verdict for all lines is `timeout 90s nice -n 19 env CARRY_I1_ROUND=f1 python3 -B -P scripts/carry_i1_gpu_verdict.py all`.
- **`VERDICT_FIXTURES.json`:** PASS. All 21 lines accept the pass fixture and reject fail, missing and wrong-sha256. `K7_05_f1` also rejects the new row with the dense IDs failed.
- **`NAME_CHECK.txt`:** 67 paths found in the F1 export.
- **`HOST_PROOF.json`:** PASS, 228 operand cases prepared.
- **`LEASE_SIDE.json`:** all 21 steps were reached with no device nodes. The 13 K45 and K8 lines stopped at `cudaMalloc failed: no CUDA-capable device is detected`, as expected. All 8 K7 lines matched B against E, and the six dense IDs passed in `K7_05_f1`.
- **Lease check (L125):** `scripts/carry_i1_gpu_step.py:1-2`, unchanged.

**Before running the lines:** keep `/tmp/carryi1_{B,E,H,M}`, `/mnt/ForgeRealm/tmp/carryi1/suite_B_r1` and `/mnt/ForgeRealm/tmp/carryi1f1/suite_E_f1` in place. `*.json` is git-ignored, so the receipts need a forced add.

## Deviations and notes

- **Export:** git writes are forbidden, so E is a git archive of `be8a4a8df` plus 15 sha-checked files from the worktree, 7 of which differ from the commit. Round 1 used the same method.
- **Round 1's plan no longer preflights.** It pins the shas of scripts this order had me edit. Its files are untouched, and the F1 plan replaces it.
- **Script edits:** some went into `carry_i1_host.py` and `carry_i1_suite.py`, which I read as staging and export. They include the K6 per-ID record that L44 needs, and read-only binds over round 1's scratch in the lease-side runs. Every changed line in all six scripts is in `EDITED_FILES.json`.
- **Import test:** `test_line_scripts_import` does not cover `scripts/carry_i1f1_evidence.py`. That script is also outside the export and the plan's pins; no line uses it.
- **Error precedence:** a dense call with a set selector and `TC_APA_SP` not `1` now raises `ValueError` where it used to raise `RuntimeError`. Both refuse, and this follows from the ordered placement.
- **Lease side** ran in three batches to stay under the command limit, then merged.
- No rebuild, no floor miss (20 checks), no repairs, no git writes and no worktree deletes. Nothing was written into round 1's scratch or builds.

**Left in scratch:** `/mnt/ForgeRealm/tmp/carryi1f1/`, 1.4 GB, no tar kept. Nothing was made under `/tmp/carryi1f1_*`.

## Files written (50, from `git status --porcelain -uall --ignored`)

- **Modified (7):** `tensor_cuda/tensor_cuda/apa_sp2.py`, `scripts/carry_i1_{build,gpu_line,gpu_step,gpu_verdict,host,suite}.py`
- **New script (1):** `scripts/carry_i1f1_evidence.py`
- **New in `artifacts/carry_i1_f1/` (42):**
  - `K0.json`, `K1.json`, `K2.json`, `K3.json`, `K6.json`, `K8.json`, `K9.json`
  - `K6_CLEAN_EXPORT.json`, `K6_E_f1_core.json`, `K6_E_f1_signal.json`
  - `TREE_E_f1.json`, `VALIDATION.json`, `EDITED_FILES.json`
  - `GPU_LINES.json`, `DRY_RUNS.json`, `VERDICT_FIXTURES.json`, `HOST_PROOF.json`, `LEASE_SIDE.json`
  - `NAME_CHECK.txt`, `L01.txt`, `FLOORS.jsonl`
  - `gpu_dry/<line>.json` for each of the 21 lines

There is no F1 `EXPECTED_CHANGES.json` or `LEAD_RUN_ADDED.json`: no test ID was added and no case moved to the lead.

## CHANGELOG entry

> **2026-12-26, CARRY-I1-F1.** `apa_selective_attention_sp` refuses `TC_APA_SP_CARRY` values other than unset, empty or `split` with `ValueError` when `kq` is a dense tensor, before any native call. Requirement: R-C1 of CARRY-I1 (a carry arm must never run dense silently), ruling R-F1. The selector-unset dense and packed routes are unchanged. The raw natives, D1, the session and the EB entries are out of scope (R-C5). Commit: to be filled in by the lead.

## Prior art

- **The guard (R-F1):** no prior art known to me beyond ordinary precondition checking. It reuses round 1's `_check_dense_carry`, and only the call site is new. It has no code-site comment, under the lean-code rule.
- **Mutation testing (1978) and recording test doubles (xUnit Test Patterns, 2007):** used for mS3 and K2. Cited in `scripts/carry_i1f1_evidence.py`. Unverified — lead to check: "mutation analysis program testing 1978", "xUnit Test Patterns test spy".
- **SHA-256 pinning (FIPS 180-4, 2015) and bubblewrap (2016):** used for the export and module pins and the lease-side runs. Unverified — lead to check.
- **Project-Tensor CARRY-I1 round 1, ENG9-M1 and ENG9-B (2026):** the archive, staging, verdict and lease-side patterns. The F1 round switch, the export pins in the plan and the per-ID message records are this round's additions.
- **BLASST (arXiv 2512.12087), Flash-Decoding (2023) and Thinking Machines Lab (2025):** round 1's citations for the carry arms stand unchanged.
