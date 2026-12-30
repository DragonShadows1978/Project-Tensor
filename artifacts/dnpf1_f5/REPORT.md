<!-- Final report of ENG-DNPF1-F5 run 20261230T121705Z-833589 (codex gpt-6.2-sol, effort xhigh), filed verbatim by the lead from logs/eng_dnpf1_f5_r1.log lines 4233-4258. -->

# ENG-DNPF1-F5 — PASS

F0–F3 and K9 passed. G5 is staged for the lead. GPU identity remains unmeasured.

| Gate | Verdict | Evidence |
|---|---|---|
| F0 | PASS | Both archived module hashes matched their receipts. Tool no-ops and relocated references are recorded in [F0.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/F0.json). |
| F1 | PASS | All 15 fixtures returned their expected verdict, including one-bit differences and a PASS result paired with exit `124`. [VERDICT_FIXTURES.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/VERDICT_FIXTURES.json) |
| F2 | PASS on rerun | Both builds prepared all 32 rows with matching input byte digests. The host run took 19.47 s and had a peak RSS bound of 917,237,760 bytes. [HOST_PROOF.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/HOST_PROOF.json) · [LEASE_SIDE.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/LEASE_SIDE.json) |
| F3 | PASS | G5 dry-run exit `78`, with a 600 s budget. [DRY_RUNS.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/DRY_RUNS.json) |
| K9 | PASS | All 16 worktree writes were authorized. Every checksum verified. [K9.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/K9.json) · [SHA256SUMS](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/SHA256SUMS) |

The sealed G5 line and its lead wrapper are in [GPU_LINES.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/GPU_LINES.json). The line uses `--min 360 --max 600` and a `300s` inner timeout. It stages batches 3 and 10 on both model layouts at lengths 1, 33, 207, and 512, with zero and nonzero state.

The first F2 attempt returned `RuntimeError: slice: a must be a CUDA tensor (got host storage)`. The corrected CPU branch materializes step operands from the reference draws, following F4. The amendment preserves the original seal and links the failed receipts. The ledger also records the corrected shell-quoting error and the early receipt-display broken pipe. The initial HEAD probe differed from the HEAD recorded in F0. [GPU_LINES_AMENDMENT.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/GPU_LINES_AMENDMENT.json) · [LEDGER.md](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/LEDGER.md)

[WRITE_LIST.txt](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/WRITE_LIST.txt) enumerates every worktree file written. K9 enumerates all 22 retained scratch files. All four script copies passed `cmp` before editing, and [L08_LINES.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f5/L08_LINES.json) lists every added and removed line.

## Changelog

**2026-12-30 · ENG-DNPF1-F5 · commit pending lead integration.** Stage G5 for batch 3 and 10 on both layouts. Check E″ prefill against chained E″ steps and E prefill, with exact input-byte preservation. Record the CPU gates and lease dry run.

## Prior art

Project-Tensor ENG-DNPF1 and F4 (2026) supply the draws, byte comparisons, chained-step checks, and lease staging. F5 adds the registered batch and layout matrix and the one-bit fixtures. The existing recurrence comes from Yang, Kautz, and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, arXiv 2412.06464, ICLR 2025. NIST FIPS 180-4 (2015) supplies SHA-256 for the pins and byte receipts.

