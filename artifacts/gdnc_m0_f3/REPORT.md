# ENG-GDNC-M0-F3: CPU gates PASS, line G staged, no GPU work run

R1, R2 and R3 are done. The mutant reproduces F01, and it is gone on E4. The device pool check and the bitwise row still need the lead's run of line G.

Order commit `ccad5ba46`; my changes are uncommitted. Worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`. Receipts are under `artifacts/gdnc_m0_f3/` there.

## Gates

| Gate | Verdict | Result | Receipt |
|---|---|---|---|
| P0 | PASS | Every tool and its no-op ran with rc 0. All cited lines were found. Census: 57 hits, plus 7 for `memory_check` in `kernels.cu` (1 definition, 6 calls). `test_gdnc_m0_memory_stats.py` is the only test reading these messages, and it matches the prefix. | `P0.json` |
| K1 | PASS | E4 is `ef8f53f99ebe524c521e81652e737ef2deddb4e340a52ce759c71bbb67cfa214`. The three trees differ from E3's only in `tensor_cuda/src/kernels.cu`. | `BUILD_E4.json`, `K1.json` |
| D0 | PASS | 855 functions compared, 0 SASS differences (see below). | `SASS.json` |
| T1 | PASS | 17 passed; 1 skipped, the GPU test. | `T1.json` |
| M | PASS | The mutant fails all 13 injection rows, and the marker shows in all 13. | `MUTANT.json`, `BUILD_MU.json` |
| S1 | PASS | 7,730 E3 test IDs, 0 differences, no retries. The 16 extra IDs are all in the new test file. | `S1.json`, `S1_E3.json`, `S1_E4.json` |
| G | STAGED | Dry run rc 78. | `GPU_LINE.json`, `DRY_RUN.json` |
| K9 | PASS | 32 paths written, 0 unexpected. | `K9.json` |

- **M:** all 13 rows leave the slot stale, and the later upload then fails in all 13. For example, a failed `cudaMemGetInfo` makes the next upload raise `CUDA error at from_host: invalid argument`.
- **S1:** pytest exits 1 on both arms, because with the GPU hidden 2,449 tests fail and 1,477 error on each. S1 shows the outcomes are unchanged, not that the suite is green.

| S1 outcome | E3 | E4 |
|---|---:|---:|
| passed | 2,539 | 2,554 |
| failed | 2,449 | 2,449 |
| error | 1,477 | 1,477 |
| skipped | 1,265 | 1,266 |

## What changed

- **R1:** `memory_check` is removed. All six call sites in `memory_stats()`, `reset_memory_high()` and their shared helper now use `check_cuda_status` (`tensor_cuda/src/kernels.cu:248-279`).
- **Message text:** the prefix is the same. The rest now reads `memory_stats: cudaMemGetInfo failed: <error name>: <text>`.
- **R2:** the open note is replaced by the Programming Guide 4.3.4.3 citation. I took the section number from the review and did not check it myself (no network).
- **R3, CPU rows:** 13 injection rows, one per CUDA call (8 in `memory_stats`, 5 in `reset_memory_high`). Two control rows check that each function makes exactly that many calls.
- **R3, GPU test:** it does what the order asks and a little more. As ordered, a reset that did nothing could still pass, because high equals current right after one allocation. So the test also frees a second 64 MiB block before the first reset, and resets again after the release.
- **Check of the GPU test:** on a host pool model it passes, and it fails with flat counters, an ignored used-reset or an ignored reserved-reset (`POOL_DOUBLE.json`). That is not a device result.

## SASS comparison

- **Rule used:** sha256 of each function's whole text, unmasked. Every function on each side has a partner, and no function text contains a compiler id.
- **Names had to be normalized for pairing.** nvcc puts a per-file id in static function names, and it changed even for files this round did not touch, such as `conv.cu` and `dda.cu`. I removed that id from the names only.
- **Two earlier RED receipts are kept:** `SASS_r1.json` and `SASS_r2.json`. My name patterns missed some id forms, so functions went unpaired. Both already showed 0 text differences among the paired functions.

## Line G

```
forge-gpu-run --min 120 --max 600 --margin 120 --label gdnc_m0f3-G -- timeout 110s nice -n 19 python3 -B -P scripts/gdnc_m0f3_line.py step /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_m0f3/gpu/G
```

Run these from the worktree root:
- **Lead:** `TMPDIR=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_m0f3 timeout 1300s nice -n 19 python3 -B -P scripts/gdnc_m0f3_line.py run`
- **Verdict:** `TMPDIR=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_m0f3 timeout 90s nice -n 19 python3 -B -P scripts/gdnc_m0f3_line.py verdict`

- **Host proof:** 2.89 s, 48 tests collected, minimum 120 s (`HOST_PROOF.json`).
- **Lease-side replay:** the sealed inner command took 4.51 s with no device nodes present (`LEASE_SIDE.json`).
- **Verdict fixture:** accepts the good return and rejects 7 altered ones (`VERDICT_FIXTURE.json`).
- **Before running it:** keep `suite_E4g` and `gdnc_m0f3_E4` in the scratch folder. Do not edit the sealed scripts or tests; the line refuses if a hash changes.

## Deviations

1. **D0 names:** the pairing described above.
2. **Line G compares six arrays,** not five: the output and the five gradients.
3. **Device nodes hidden:** test and proof runs used `bwrap` with an empty `/dev`, on top of `CUDA_VISIBLE_DEVICES=99`.
4. **Suite copies binned, not deleted:** `suite_E3`, `suite_E4` and one SASS text dump went to `/mnt/ForgeRealm/DELETE_ME` with `delete-me`. The tars were dropped after unpacking.
5. **Extra receipts:** `POOL_DOUBLE.json` and `K1.json`. `K1.json` came from an inline command that used the build script's functions.
6. **Script copies:** `L08.diff` lists every changed line in the build and suite scripts. The line, checks and double scripts are new.

**Not covered:** device behaviour of the readout, and the chunked op's bytes on E4.

## Files written

From `git status --porcelain -uall --ignored`:
- **Modified:** `tensor_cuda/src/kernels.cu`
- **New test:** `tensor_cuda/tests/test_gdnc_m0f3_slot.py`
- **New scripts:** `scripts/gdnc_m0f3_build.py`, `scripts/gdnc_m0f3_checks.py`, `scripts/gdnc_m0f3_double.py`, `scripts/gdnc_m0f3_line.py`, `scripts/gdnc_m0f3_suite.py`
- **In `artifacts/gdnc_m0_f3/`** (2.6 MB; the `.json` files are git-ignored, so they need a forced add):
  - `BUILD_E4.json`, `BUILD_MU.json`, `DRY_RUN.json`, `FLOORS.jsonl`, `GPU_LINE.json`, `HOST_PROOF.json`
  - `K1.json`, `K9.json`, `L08.diff`, `LEASE_SIDE.json`, `MUTANT.json`, `P0.json`, `POOL_DOUBLE.json`
  - `S1.json`, `S1_E3.json`, `S1_E4.json`, `SASS.json`, `SASS_r1.json`, `SASS_r2.json`, `SHA256SUMS`
  - `T1.json`, `TREE_E3.json`, `TREE_E4.json`, `TREE_E4g.json`, `TREE_MU.json`, `VERDICT_FIXTURE.json`

Scratch left in place: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_m0f3` (520 MB).

## Changelog

> **2026-12-31, ENG-GDNC-M0-F3.** `tc.memory_stats()` and `tc.reset_memory_high()` check every CUDA call through `check_cuda_status`; `memory_check` is removed. Requirement: ENG8-A R-A2 (build the report, consume the thread's error slot, then throw), applied after review ENG-GDNC-M0-REV1 F01. The messages keep the prefix `<function>: <CUDA call>` and now continue with `failed: <error name>: <text>`. The counters' citation is the CUDA Programming Guide, section 4.3.4.3 (REV1 F02). New tests in `tests/test_gdnc_m0f3_slot.py`: a failure injected into each of the 13 CUDA calls, and a device check of the pool counters around 64 MiB allocations. Device code is unchanged from module `93e3d27c` (855 functions, 0 SASS differences). Commit: (lead fills in).

## Prior art

- **R1:** the CUDA Runtime error model (`cudaGetLastError` returns and clears the thread's last error) and this engine's ENG8-A R-A2 rule, both reused as they stand. Nothing here is mine.
- **Counters and reset:** NVIDIA CUDA Programming Guide, section 4.3.4.3 "Resource Usage Statistics", cited through REV1.
- **Injection rows:** the ENG8-A stand-in `eng8_fakert.c` and `LD_PRELOAD` interposition. LFI (Marinescu and Candea, 2009) is unverified — lead to check; search "library-level fault injection LFI Marinescu Candea". Mine: one row per CUDA call, with the call count as a completeness check.
- **Mutant and pool-model faults:** mutation testing (DeMillo, Lipton and Sayward, 1978), unverified — lead to check by title. The pool model is local.
- **SASS comparison:** NVIDIA `cuobjdump` and SHA-256 (FIPS 180-4, 2015). No prior art known to me for pairing names by removing nvcc's per-file id.
- **Build, suite and staging scripts:** adapted from ENG-GDNC-B1-F3 and CARRY-I1 (2026, this repo).