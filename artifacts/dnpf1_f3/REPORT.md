<!-- Final report of ENG-DNPF1-F3 run 20261230T105254Z-641348 (codex gpt-6.3-astra, effort high), filed verbatim by the lead from logs/eng_dnpf1_f3_r1.log lines 5492-5599. Lead after-check: artifacts/dnpf1/FLOORS.jsonl restored from the seat's preserved copy (sha256 a4317f80, equal to HEAD). -->

# ENG-DNPF1-F3 — RED on K9

All four product fixes are implemented. **P0, K1, T1 and S1 passed.** All three GPU lines are staged with successful dry runs. No GPU work was performed.

K9 failed because the inherited archive helper appended four rows to a read-only legacy receipt. I corrected the helper's output routing and preserved the original receipt in scratch. The unauthorized append remains visible.

## Gate results

All receipt paths below are under `artifacts/dnpf1_f3/`.

| Gate | Verdict | Evidence |
|---|---|---|
| P0 | PASS | `P0.json` — preflight, relocated references, filtered caller census and timing census |
| K1 | PASS | `K1.json`, `BUILD_Ep.json` — clean archive build, source maps and module pins |
| T1 | PASS | `T1.json` — 43 tests passed on E′, 24 step messages matched B exactly |
| S1 null | PASS | `S1_NULL.json` — 7,655 BASE IDs, zero differences |
| S1 | PASS | `S1.json` — 7,655 BASE IDs, zero differences, no retries |
| G1 | STAGED | `gpu_dry/G1.json` — 78 rows, dry-run rc 78 |
| G2 | STAGED | `gpu_dry/G2.json` — 14 rows, dry-run rc 78 |
| G3 | STAGED | `gpu_dry/G3.json` — 60 refusals, dry-run rc 78 |
| K9 | **RED** | `K9.json`, `SCOPE.json` — legacy floor receipt modified |

S1 was an outcome comparison. Both BASE runs recorded 2,465 passes, 2,448 failures, 1,477 errors and 1,265 skips. E′ added one passing prefill test. All BASE outcomes matched. See `S1_B.json` and `S1_Ep.json`.

## Build module SHA-256

| Build | SHA-256 |
|---|---|
| B | `6304c605eafd8225e26709ce22ad0081f4af661b24b66dffd865c1a0e35278b6` |
| E | `b972de1c9ae9128e5554aefe895d4736ae6dfc8e853538e3f3c2536db0d4955e` |
| E′ | `3c422928b9ba02cf8435955b0f3f0cfd558e7e508d7cdb2b269be7cdb068816b` |

B and E were independently re-hashed against their registered receipts. E′ differs from E in exactly the three authorized product source files. Evidence is in `K1.json`.

## Fixes and verification boundaries

- **R1** — Both entries compare device type and index across all eight inputs before allocation. The refusal names the operation and disagreeing operands. Mixed-device execution remains for confirm review.
- **R2** — All seven shape conditions and 22 integer extent checks have exact-message tests. Twelve additional limit cases passed. The two bias operands retain their existing element-count contract.
- **R3** — The one-line wrapper docstring includes operand and result shapes. Both citation placeholders were replaced.
- **R4** — The registered child callback replaces the lock while retaining the cache. T1 verified acquisition from another thread and identical float64 bits across 2,017 probabilities, with 2,017 cache hits and 2,017 misses. No real fork was performed.

The arithmetic remains unchanged. GPU bitwise equivalence is **not yet established**.

## GPU handoff

`GPU_LINES.json` contains the sealed commands, lead invocations, verdict commands and retry rule. Each line uses a 300-second inner timeout with `--min 360 --max 600`.

| Line | CPU preparation | Peak host bytes |
|---|---|---:|
| G1 | PASS | 413,278,208 |
| G2 | PASS | 205,414,400 |
| G3 | PASS | 256,380,928 |

`HOST_PROOF.json` and `LEASE_SIDE.json` record the sealed inner commands executed through the host branch with absent device nodes. `CHECKS.json` confirms inherited row identity and argv agreement. `VERDICT_FIXTURES.json` records 15 comparator fixture checks.

`L08_COPY.json` records successful byte-for-byte copies before editing. `L08_LINES.json` lists every changed line and verifies reconstruction.

## Deviations and residuals

**K9 scope failure.** `scripts/dnpf1_build.py` binds its default floor-log directory when imported. Its archive helper consequently appended four export checks to `artifacts/dnpf1/FLOORS.jsonl`. Each row matches a new archive receipt.

The F3 wrapper now redirects that function. I verified that subsequent checks leave the legacy receipt unchanged. I did not rewrite the read-only file.

The original is preserved at `$TMPDIR/FLOORS.pre-F3.jsonl`, with SHA-256 `a4317f80359c7f38b1ab8878cf91498f3b0f2f877ae06cba0257c61f02b9572b`. See `SCOPE.json` and `CHECKS.json`.

**Message compatibility.** The P0 census found five historical ENG8-H harnesses expecting the old single-operand `mixed:7` host-storage message. R1 explicitly requires both operand names for differing device types. That mixed-type diagnostic therefore changes. Existing harnesses were untouched.

The initial timing census included the parent directory. I repeated it over the exact requested test directories and recorded the corrected 21 rows in `P0.json`.

## Files written

The complete observed inventory of 42 worktree files is in `WRITE_LIST.txt`, including ignored receipts and the legacy append. `SHA256SUMS` verified successfully.

Product and test files:

- `tensor_cuda/src/kernels.cu`
- `tensor_cuda/tensor_cuda/__init__.py`
- `tensor_cuda/tensor_cuda/quant.py`
- `tensor_cuda/tests/test_dnpf1f3_refusals.py`

New scripts under `scripts/`:

- `dnpf1f3_build.py`
- `dnpf1f3_suite.py`
- `dnpf1f3_t1.py`
- `dnpf1f3_proof.py`
- `dnpf1f3_gpu_line.py`
- `dnpf1f3_gpu_rows.py`
- `dnpf1f3_gpu_step.py`
- `dnpf1f3_gpu_verdict.py`

All new receipts and the ledger are under `artifacts/dnpf1_f3/`. The retained scratch inventory is recorded in `K9.json`, including the E′ build, suite result maps, proof outputs, T1 logs, execution helpers and preserved original floor log. Archive tars and disposable suite copies were dropped.

No git writes, existing assertion edits, promotion or installation.

## Changelog

**2026-12-30 — ENG-DNPF1-F3 — commit pending lead integration.** Applied REV1 rulings for device agreement before gated-delta allocation, operand-specific prefill diagnostics, documented prefill shapes, verified citations and child-process lock replacement with inherited memo contents. Added CPU regression coverage and staged bitwise GPU comparisons against the registered builds.

## Prior art

- Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, arXiv 2412.06464, ICLR 2025. Existing recurrence retained unchanged.
- Project-Tensor `fused_sdpa_noncausal`, `check_int_extent` and `bcast_shape_text` (2026). Reused device-comparison and diagnostic conventions for these entries.
- Python standard library `functools.lru_cache`, `threading.RLock` and `os.register_at_fork` (Python 3.7, 2018 for the hook). Applied the child callback to replace only the memo lock.
- Project-Tensor ENG-DNPF1 and ENG6 (2026). Reused archive isolation, overflow witnesses, probability grid, JUnit comparisons, GPU rows and byte-comparison machinery. Added the E/E′ comparison and exact refusal checks.

**Final disposition — RED on K9. GPU verdicts remain pending the lead's runs.**

