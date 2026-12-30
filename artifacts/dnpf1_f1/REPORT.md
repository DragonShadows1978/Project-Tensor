<!-- Final report of ENG-DNPF1-F1 run 20261230T081046Z-308525 (codex gpt-6.3-astra, effort high), filed verbatim by the lead from logs/eng_dnpf1_f1_r1.log lines 4133-4247. -->

# ENG-DNPF1-F1 — PASS

All registered CPU gates passed. P4F, S2_3A and S2_3B are staged for the lead runner. No GPU work, product changes, git writes or deletions occurred.

**Run 1 remains unchanged.** P4 and S2_3 retain their RED verdicts. P5 remains staged unchanged. The original evidence is `artifacts/dnpf1/gpu_run1/GPU_RUN1.md` at `8163be01f`.

## Gate results

All receipt paths below are relative to `artifacts/dnpf1_f1/`.

| Gate | Verdict | Receipt |
|---|---|---|
| F0 | PASS | `F0.json` |
| F1 | PASS — 61 constructed checks matched | `VERDICT_FIXTURES.json` |
| F2 | PASS — all three CPU boundaries | `HOST_PROOF.json`, `LEASE_SIDE.json` |
| F3 | PASS — all three dry runs returned 78 | `DRY_RUNS.json`, `gpu_dry/` |
| K9 | PASS — writable set only, excluding dispatch logs | `K9.json`, `WRITE_LIST.txt` |

The four GPU scripts were copied and verified with `cmp` before editing. `L08_LINES.json` records every changed line and the added proof companion. All entries in `SHA256SUMS` verified successfully.

## Staged GPU lines

The sealed commands, lead commands and verdict commands are in `GPU_LINES.json`.

| Line | CPU seconds | 3 × CPU seconds | Peak host bytes | Dry rc |
|---|---:|---:|---:|---:|
| P4F | 7.765 | 23.294 | 452,284,416 | 78 |
| S2_3A | 3.058 | 9.175 | 408,793,088 | 78 |
| S2_3B | 2.897 | 8.691 | 408,686,592 | 78 |

Each line has a 300-second inner timeout, `--min 360`, `--max 600` and a confirmed dry-run budget of 600 seconds.

Evidence: `HOST_PROOF.json:5-12,99-106,212-219`, `GPU_LINES.json:42-44,97-99,152-154`, and the individual `gpu_dry/*.json` receipts.

P4F prepares all 74 registered cases. Its verdict uses the fresh draws, float64 normwise errors, exact zero-reference rule, paired device-null design, per-output pooled floor and absolute ceiling. F1 exercised both output targets at both shape endpoints and both registered fixture lengths.

S2_3A and S2_3B preserve the original file order and B/E comparison rule. Concatenating their targets reproduces S2_3 for each arm.

## F0 hashes

Every before/after comparison was equal. The module hashes also match K1.

| Module | SHA-256 before = after |
|---|---|
| B | `6304c605eafd8225e26709ce22ad0081f4af661b24b66dffd865c1a0e35278b6` |
| E | `b972de1c9ae9128e5554aefe895d4736ae6dfc8e853538e3f3c2536db0d4955e` |
| M | `8960594fccd26116f3c1144680bdf184dc770b9bb03c5578b669f4833d1c60f3` |

| Original file | SHA-256 before = after |
|---|---|
| `scripts/dnpf1_build.py` | `982270c92535e977fa4761bca3b069f90b54066594611a95f9b5e4cba5ab8121` |
| `scripts/dnpf1_gpu_line.py` | `82b7c91595f3bc491336377a03e9a700dd98ec6ad2184c21e582ca799d915117` |
| `scripts/dnpf1_gpu_rows.py` | `1caf5f77f1005a2d8e6d63d4128bcbaf4efeb72fc68dba7314502245a1a339dc` |
| `scripts/dnpf1_gpu_step.py` | `12c011381855019310e440e193efd89020279a706804070ea25ff2378ec38d34` |
| `scripts/dnpf1_gpu_verdict.py` | `f2138d3adaad60ee404ad6ee14c6e301453db924862e423ce2af8c09948cf74e` |
| `scripts/dnpf1_mutate.py` | `cff0797e1cc35770c42f9d30fa40f9daea0f3387613c9cb5f50cb8fa54444774` |
| `scripts/dnpf1_proof.py` | `037a21659fa9303dd125969847ddb95f5cbc0d9ba2fa12d3b9f54bb9cf25c9dc` |
| `scripts/dnpf1_quant.py` | `65a100cc4b42094eb88560add7867498609139e86dd545517985b6940462a456` |
| `scripts/dnpf1_suite.py` | `af3c2b9b7d6717b76b7154b0ecfc104b69376265200416b6a4aacc1628abb61d` |
| `artifacts/dnpf1/GPU_LINES.json` | `5cd56c4d901b1ceb60eacce76d5092ce3a45cb463aa0292e51a7fc05b55adf8a` |

Evidence: `F0.json:70-104,152-166`.

## Deviations and residuals

- The risk filter excluded both on-disk order files. I used the supplied immutable dispatch text and permitted source locations.
- The CPU proof loaded the pinned native extensions directly and prepared pytest arguments without importing the restricted package wrapper. The live lead path retains the original source checks, package wrapper and suite runner. No suite collection or execution occurred on this seat.
- The existing suite helper retains its individual worker timeout. The newly sealed line timeout is 300 seconds.
- The registered null false-failure statistic is necessarily zero for finite values because its floor includes twice the observed maximum. It provides no independent estimate of held-out false failures.
- The initial empty-input `rg` no-op returned the expected no-match rc 1. A matching-input no-op returned rc 0. Both are recorded in F0.

**Not claimed fixed:** device accuracy, the original suite timeout under live load, or timing performance. Those require the lead's device runs.

## Files written

The observed worktree inventory contains 19 files.

```text
scripts/dnpf1f1_gpu_line.py
scripts/dnpf1f1_gpu_rows.py
scripts/dnpf1f1_gpu_step.py
scripts/dnpf1f1_gpu_verdict.py
scripts/dnpf1f1_proof.py
artifacts/dnpf1_f1/DRY_RUNS.json
artifacts/dnpf1_f1/F0.json
artifacts/dnpf1_f1/GPU_LINES.json
artifacts/dnpf1_f1/HOST_PROOF.json
artifacts/dnpf1_f1/K9.json
artifacts/dnpf1_f1/L08_LINES.json
artifacts/dnpf1_f1/LEASE_SIDE.json
artifacts/dnpf1_f1/LEDGER.md
artifacts/dnpf1_f1/SHA256SUMS
artifacts/dnpf1_f1/VERDICT_FIXTURES.json
artifacts/dnpf1_f1/WRITE_LIST.txt
artifacts/dnpf1_f1/gpu_dry/P4F.json
artifacts/dnpf1_f1/gpu_dry/S2_3A.json
artifacts/dnpf1_f1/gpu_dry/S2_3B.json
```

The 145 retained scratch files under `$TMPDIR` are individually enumerated in `K9.json`, covering `before.json`, `cmp.txt`, `fixtures/` and `proof/`. Nothing was deleted or moved to DELETE_ME.

## Changelog

**2026-12-30 — ENG-DNPF1-F1 — commit pending lead integration.** Registered P4F with fresh synthetic draws, defined normwise accuracy, exact zero-reference handling and a paired device null under R1. Split S2_3 into two ordered five-file lines under R2. Added isolated staging, verdict fixtures and CPU proof receipts. Preserved product files, original scripts, run 1 evidence and P5 registration.

## Prior art

- Higham, *Accuracy and Stability of Numerical Algorithms* (2002) — standard normwise relative forward error using the infinity norm. The zero rule, paired batch null and pooled acceptance floor follow this order's R1 ruling. **Unverified — lead to check.** Search terms `Higham 2002 normwise relative forward error infinity norm`.
- Project-Tensor ENG-DNPF1 and CARRY-I1 (2026) — existing recurrence evaluators, command sealing, isolated workers, suite comparisons and constructed verdict tests. This round adds the registered accuracy and suite changes.
- FIPS 180-4 (2015) — SHA-256 receipt integrity. Python `difflib.SequenceMatcher`, Ratcliff–Obershelp family (1988) — changed-line alignment. **Unverified — lead to check.** Search terms `FIPS 180-4 SHA-256` and `difflib SequenceMatcher Ratcliff Obershelp 1988`.

No other prior art known to me for the order-specific null and acceptance rulings.

**Stopped at the registered CPU completion boundary.**

