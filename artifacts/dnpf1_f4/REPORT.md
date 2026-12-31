<!-- Final report of ENG-DNPF1-F4 run 20261230T113644Z-764325 (codex gpt-6.2-sol, effort xhigh), filed verbatim by the lead from logs/eng_dnpf1_f4_r1.log lines 5040-5086. -->

# ENG-DNPF1-F4 — PASS

P0, K1, T1, S1 and K9 passed. G1–G4 are staged for the lead. Each dry run returned `78`.

Both gated-delta entry points now compare device indices only among CUDA operands. An index mismatch still raises the F3 diagnostic before allocation. Valid mixed host/CUDA calls reach the existing host-storage refusal. The archive build verifies that the product diff is confined to `check_gated_delta_devices`. [kernels.cu](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/tensor_cuda/src/kernels.cu:9764)

All receipt paths below are under `artifacts/dnpf1_f4/`.

| Gate | Verdict | Receipt and result |
|---|---|---|
| P0 | PASS | `P0.json` records the preflight, relocated references and five exact-message readers. |
| K1 | PASS | `K1.json` and `BUILD_Epp.json` record the order-tip archive, `kernels.cu` overlay, module pin and three source tree maps. |
| T1 | PASS | `T1.json` records 43 passing tests from the unchanged F3 file. All 24 step-refusal strings matched B exactly. |
| S1 | PASS | `S1.json` and `S1_NULL.json` record zero differences across 7,655 BASE IDs in both E″/B and B/B. The comparison excluded 44 added IDs. Each pytest run exited `1` with a complete outcome map containing the same BASE failures and errors. |
| G1 | STAGED, rc `78` | `gpu_dry/G1.json` covers E″/E bitwise comparison on 78 P1 rows. |
| G2 | STAGED, rc `78` | `gpu_dry/G2.json` covers E″/B step bitwise comparison on 14 P2 rows. |
| G3 | STAGED, rc `78` | `gpu_dry/G3.json` covers 60 prefill refusal rows on E″. |
| G4 | STAGED, rc `78` | `gpu_dry/G4.json` covers 16 mixed-storage calls on E″. The step oracle is B’s exact string. The prefill oracle is the exact host-storage string naming the operand. |
| K9 | PASS | `K9.json` records 38 in-scope worktree files. The preflight and final SHA-256 of the legacy `artifacts/dnpf1/FLOORS.jsonl` match. `SHA256SUMS` verified. |

`GPU_LINES.json` contains the sealed commands. `HOST_PROOF.json` and `LEASE_SIDE.json` record successful CPU preparation with device nodes absent. GPU bitwise parity and mixed-storage behavior remain pending the lead’s runs. The mixed-index branch was verified by source review.

## Build module SHA-256

| Build | SHA-256 |
|---|---|
| B | `6304c605eafd8225e26709ce22ad0081f4af661b24b66dffd865c1a0e35278b6` |
| E | `b972de1c9ae9128e5554aefe895d4736ae6dfc8e853538e3f3c2536db0d4955e` |
| E′ | `3c422928b9ba02cf8435955b0f3f0cfd558e7e508d7cdb2b269be7cdb068816b` |
| E″ | `fc0970e9afbc125995c63dffe99b6bfb8f82625bb079d9e9a53181d95dfca9e1` |

## Deviations and files written

The first preflight invocation preceded creation of its scratch script and returned `2`. The initial timing scan included the `tensor_cuda` parent. A full retry hit the pristine-status assertion because `P0.json` already existed. I reran the timing census over the two registered directories and retained the original receipt in scratch. The product edit preceded the script copies. All eight copies passed `cmp` before their first edits, and `L08_LINES.json` records and reconstructs every changed line. [Ledger](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f4/LEDGER.md)

`WRITE_LIST.txt` lists every worktree write. `K9.json` lists the retained scratch paths for the E″ build, suite evidence, host proof, T1 logs and execution helpers. The temporary archive tars and suite copies were dropped. [Write list](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f4/WRITE_LIST.txt) · [K9](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1/artifacts/dnpf1_f4/K9.json)

## Changelog

**2026-12-30 · ENG-DNPF1-F4 · commit pending lead integration.** Limit both gated-delta entry points’ device agreement check to CUDA indices. Preserve the ENG8-H host-storage diagnostic and the F3 CUDA index-mismatch diagnostic. Route F4 receipts to the F4 artifact directory or dispatch scratch.

## Prior art

- Project-Tensor ENG8-H and ENG-DNPF1-F3 (2026) supply the storage guard and device-mismatch diagnostic. F4 uses the first CUDA operand as the index comparison anchor.
- Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, arXiv 2412.06464, ICLR 2025, supply the existing recurrence.
- Project-Tensor ENG-DNPF1 and F3 (2026) supply archive isolation, JUnit outcome comparison, bitwise checks and lease staging. F4 adds the exact mixed-storage matrix. F3’s Python `difflib` line matching supplies the basis for the script change receipt.

