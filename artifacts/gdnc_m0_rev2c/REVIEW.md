# ENG-GDNC-M0-REV2C (filed by the lead, verbatim from the Codex seat's final message; run 20261231T171848Z-145910, gpt-6.3-astra high, shim rc 0)

Cross-family confirm of the Claude-authored readout fix, product diff `ccad5ba46..e91761d3c` (kernels.cu).

---

# ENG-GDNC-M0-REV2C — Review report

**PASS. R1 and R2 confirmed. No new defects found in the reviewed diff.**

| Severity | Findings |
|---|---:|
| BLOCKING | 0 |
| MINOR | 0 |
| NIT | 0 |

Reviewed `ccad5ba46..e91761d3c` for `tensor_cuda/src/kernels.cu` only. Evidence consists of source inspection and existing receipt verdicts. No builds, tests or GPU operations were performed.

## 1. R1 — Error-slot handling

**PASS. REV1 F01 closed.**

The previous `memory_check` helper at `ccad5ba46:250–253` threw without consuming the CUDA last-error slot. The diff removes that helper and routes all six CUDA call sites through the existing `check_cuda_status`.

Line numbers below refer to the fixed source, `tensor_cuda/src/kernels.cu`.

| Line | CUDA call | Executions per successful invocation |
|---|---|---|
| 251 | `cudaDeviceSynchronize` | Once in each function |
| 254 | `cudaGetDevice` | Once in each function |
| 255 | `cudaDeviceGetDefaultMemPool` | Once in each function |
| 262 | `cudaMemGetInfo` | Once in `memory_stats` |
| 264, 266–269 | `cudaMemPoolGetAttribute` | Four in `memory_stats` |
| 276–277 | `cudaMemPoolSetAttribute` | Two in `reset_memory_high` |

That accounts for eight checked operations in `memory_stats()` and five in `reset_memory_high()`.

**Failure path.** `check_cuda_status` at lines 167–174 performs the required sequence:

1. Builds the exception from the returned CUDA status, lines 169–171.
2. Consumes the thread's last-error slot with `cudaGetLastError()`, line 172.
3. Throws the constructed exception, line 173.

**Success path.** Line 168 returns immediately when the status is zero. No successful readout call invokes the consuming operation. An unrelated earlier error is therefore left available to the existing `cuda_check_last` at lines 154–160.

**Message prefixes.** Preserved throughout.

- Lines 260 and 274 pass the public function's `__func__` into `synchronized_pool`.
- Lines 251, 254 and 255 propagate that name unchanged.
- Lines 262 and 277 use the public function's `__func__` directly.
- Line 264 explicitly supplies `"memory_stats"` inside the lambda.
- Lines 170–171 retain `<function>: <CUDA call>` and append the failure details.

The REV1 producing path at `artifacts/gdnc_m0_rev1/REVIEW.md:28–33` is closed. A failed default-pool lookup now consumes its recorded error before returning control through the exception.

I found no remaining unchecked CUDA operation in either function or their shared helper, and no explicit success-path consumption.

## 2. R2 — Citation

**PASS. REV1 F02 closed.**

`tensor_cuda/src/kernels.cu:248–249` replaces the open verification note with the NVIDIA CUDA Programming Guide, section 4.3.4.3, “Resource Usage Statistics.”

The citation replacement is comment-only. It changes no executable statement. The citation matches the ruling in `artifacts/gdnc_m0_rev1/REVIEW.md:44–50`.

## 3. Diff isolation and receipts

**PASS.**

The requested diff contains two hunks. Both are confined to the readout, covering its citation, removal of `memory_check`, and substitution of `check_cuda_status`.

The synchronization order, device selection, pool selection, output fields, four attribute reads, reset attributes and zero operand are unchanged. Neither existing error-handling helper changes.

The grep census found `synchronized_pool` defined at line 250 and called at lines 260 and 274. The six changed status-check sites are confined to those two public functions and their shared helper.

### Receipt evidence

All paths below are relative to `artifacts/gdnc_m0_f3/`.

| Receipt | Recorded result | Evidence |
|---|---|---|
| `MUTANT.json` | PASS. 13 marked rows, 13 stale slots, 13 later failures, 13 killed rows | 515–518, 564 |
| `SASS.json` | PASS. 855 functions compared, zero only in E3, zero only in E4, zero different | 2, 44–47 |
| `S1.json` | PASS. 7,730 baseline IDs, 7,746 after, 16 additions, zero unexpected additions, zero differences | 2–4, 22–23, 26 |

The mutant's failed rows divide into eight for `memory_stats` and five for `reset_memory_high` (`MUTANT.json:518` onward). That agrees with the source-level operation counts above. Its overall recorded outcomes are four passed, thirteen failed and one skipped (`MUTANT.json:65–68`).

All 16 additional suite IDs belong to the new test file, accounting for the entire suite-size increase (`S1.json:4–21`).

The mutant is the registered R1-reverted build. The receipt establishes failure of the reverted behavior. I did not independently execute the historical build or recompute the SASS and suite comparisons.

## 4. New defects

**None found within the requested product diff.**

I found no changed success-path reading, incorrect attribute destination, altered reset operand, new memory-unsafety path, missing error-slot consumption or unintended success-path consumption.

The existing possibility of a partially completed reset if the second attribute update fails remains unchanged, as recorded in `artifacts/gdnc_m0_rev1/REVIEW.md:72`. It is outside the defect being corrected.

## Command ledger

Every shell command used the following prefix.

```sh
CUDA_VISIBLE_DEVICES=99 timeout 120s nice -n 19
```

| Command or inline-program operation | Exit code |
|---|---:|
| `cat /mnt/ForgeRealm/HOUSE_RULES.md` | 0 |
| `cat -n orders/ENG_GDNC_M0_REV2C.md orders/ENG_GDNC_M0_F3.md` | 0 |
| `cat -n artifacts/gdnc_m0_rev1/REVIEW.md` | 0 |
| `rg -l 'ctyp[e]s\|LD_PRE[L]OAD' tensor_cuda/src/kernels.cu`¹ | 1 |
| `git --no-optional-locks diff ccad5ba46 e91761d3c -- tensor_cuda/src/kernels.cu` | 0 |
| `awk 'NR>=154 && NR<=175 \|\| NR>=247 && NR<=291 {print NR,$0}' tensor_cuda/src/kernels.cu`¹ | 0 |
| `python3 -IB -` — screened source census using `rg --files-without-match` and two batches of `rg -Hno` | 0 |
| `python3 -IB -` — initial filtered receipt reader | 1 |
| `python3 -IB -` — corrected filtered receipt reader | 0 |
| `python3 -IB -` — receipt counts and mutant breakdown by function | 0 |
| `python3 -IB -` — receipt collection counts and added-ID attribution | 0 |
| `rg -n -o '\b(check_cuda_status\|memory_stats\|reset_memory_high\|synchronized_pool)\s*\(' tensor_cuda/src/kernels.cu`¹ | 0 |
| `python3 -IB -c` — read `S1.json` differences count | 0 |

¹ Vertical bars are escaped for Markdown table rendering. The screening command's exit code 1 means no prohibited pattern matched.

The source census admitted 1,318 files after screening. Its three internal `rg` commands each returned 0.

The initial receipt reader encountered `KeyError: 'diff_from_tip'` when interpreting a nested field as a top-level collection. The corrected reader checked collection membership before access and completed successfully. This was a reviewer-side parsing error.

## Files read

**Direct reading**

- `/mnt/ForgeRealm/HOUSE_RULES.md`
- `orders/ENG_GDNC_M0_REV2C.md`
- `orders/ENG_GDNC_M0_F3.md`
- `artifacts/gdnc_m0_rev1/REVIEW.md`
- `tensor_cuda/src/kernels.cu` — requested diff and selected source lines.

**Program-filtered receipt reading**

- `artifacts/gdnc_m0_f3/MUTANT.json`
- `artifacts/gdnc_m0_f3/SASS.json`
- `artifacts/gdnc_m0_f3/S1.json`

**Grep-only census**

Screened source files in the worktree, excluding the closed test, support directory, logs and artifacts. Symbol matches occurred in `tensor_cuda/src/kernels.cu`, `tensor_cuda/include/tc/core.h`, `tensor_cuda/src/apa_spo/{packed_launcher,packed_prefill}.cuh`, `tensor_cuda/tests/test_gdnc_m0_memory_stats.py` and matching scripts under `scripts/`. Only matching identifiers, locations and counts were returned by the census.

No closed source, prohibited report, dispatch log or commit message was opened. No files were written or deleted. No scratch remains.

## Prior art

- **CUDA Runtime API, NVIDIA, Error Handling.** Returned CUDA status and the consuming behavior of `cudaGetLastError`. Existing engine application documented at `tensor_cuda/src/kernels.cu:161–174`.
- **Project-Tensor ENG8-A R-A2, 2026.** Existing build-consume-throw rule, identified in `artifacts/gdnc_m0_rev1/REVIEW.md:23–26`. The reviewed fix reuses this rule.
- **NVIDIA CUDA Programming Guide, section 4.3.4.3, “Resource Usage Statistics.”** Existing counter and watermark-reset citation at `tensor_cuda/src/kernels.cu:248–249`. External edition and publication year unverified — lead to check. Search terms `CUDA Programming Guide 4.3.4.3 Resource Usage Statistics`.

No new algorithm or optimization is proposed.

## Changelog

2026-12-31 — ENG-GDNC-M0-REV2C — Read-only cross-family confirmation of `e91761d3c` against `ccad5ba46`. REV1 F01 and F02 confirmed closed within the requested product diff. Zero new findings.

**Scope boundary:** This review does not certify the closed test implementation, GPU execution, chunked training operation, installation or merge.
