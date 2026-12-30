<!-- Final report of ENG-DNPF1-F2 run 2 (20261230T104356Z-624909, codex gpt-6.2-sol, effort xhigh), filed verbatim by the lead from logs/eng_dnpf1_f2_r2.log lines 4931-4954. Run 1 (20261230T104135Z-617052) stopped at F0 under L56 on a lead wording fault, fixed by amendment 1 (ef30be8a5). -->

**ENG-DNPF1-F2 passed F0 through F3 and K9.** P5_1F is staged on build E with a 300 s worker timeout, a 330 s inner timeout, and lease settings `--min 420 --max 600 --margin 120`. The sealed dry run returned **78** with a **600 s** budget. GPU timing remains pending the lead’s run. [GPU_LINES.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/GPU_LINES.json:9)

| Gate | Verdict | Evidence |
|---|---|---|
| F0 | PASS | Python and Git preflight passed. All 16 allowlisted files and the build E binary matched their before-work SHA-256 values. [F0.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/F0.json) |
| F1 | PASS | Returns below and at both bars passed. Each single-bar violation returned RED. A result marked PASS with line exit 124 also returned RED. [VERDICT_FIXTURES.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/VERDICT_FIXTURES.json) |
| F2 | PASS | The sealed inner argv reached the native CPU boundary for lengths 207, 512, and 1,517 with NVIDIA device nodes absent. [HOST_PROOF.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/HOST_PROOF.json) · [LEASE_SIDE.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/LEASE_SIDE.json) |
| F3 | PASS | `forge-gpu-run` returned 78 and reported a 600 s budget for the sealed argv. [DRY_RUNS.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/DRY_RUNS.json:29) |
| K9 | PASS | Final `git status` contained the authorized output files and the lead’s dispatch logs. [K9.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/K9.json) |

**Execution details.** I applied the registered speed bars to the 4B length-207 row, the corresponding anchor in the original verdict code, and required valid timing samples across all three lengths. For earlier receipts excluded by Amendment 1, F0 checked path existence and verified the full build E digest against both allowlisted manifests. The first F0 closing command failed on a path type. The first K9 evaluation returned RED because its checker compared final dispatch logs to the entire initial inventory. Both checks passed on rerun. [LEDGER.md](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/LEDGER.md)

**F0 hashes.** The receipt records both SHA-256 values for each allowlisted path. Build E’s before and after values both equal `b972de1c9ae9128e5554aefe895d4736ae6dfc8e853538e3f3c2536db0d4955e`. [F0.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/F0.json)

**Files written.** The three scripts are `dnpf1f2_gpu_line.py`, `dnpf1f2_gpu_step.py`, and `dnpf1f2_gpu_verdict.py`. The write list names every worktree and scratch file. All three pre-edit `cmp` checks passed, and every checksum entry verified. [WRITE_LIST.txt](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/WRITE_LIST.txt) · [L08_LINES.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/L08_LINES.json) · [SHA256SUMS](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f2/SHA256SUMS)

## Changelog

2026-12-30 · ENG-DNPF1-F2 · Staged the 4B P5_1F timing line on build E with the R1 worker and lease budgets. Completed the registered CPU gates. Working-tree changes are uncommitted.

## Prior art

ENG-DNPF1 and ENG-DNPF1-F1 (2026) supply the timing rows, sealed argv, receipt checks, and native CPU preparation. No prior art known to me for the F2 re-staging budget.

