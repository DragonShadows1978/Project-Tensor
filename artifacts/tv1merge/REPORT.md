# TV1-M1 merge check

**Seat PASS. Integration check awaits the lead’s GPU comparison.** The comparison used production `d92d6108` before and the trial merge `eb93c20a5` after. Both arms ran from checked Git archives with the same products and no patch.

## M1 · Products

| Product | SHA-256 |
| --- | --- |
| Packed TensorCUDA from the installation worktree | `e6b35ed3ef8e9887beabf351f152ac8e0a52048d2a9c99e1103656c213b4a285` |
| tc_signal from the installation worktree | `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e` |
| Non-packed TensorCUDA from the `d92d6108` archive | `17526b8eca45d3a0979cd9a18b8af4d3a0004b2324d35979e91145f205616140` |
| pybind11 compile-only header tree | `a44dc75ec9544a23b4db8dd619fb7c0787881878a5a8d13fe849a66ea66a1b73` |

The non-packed build used Release, CUDA architecture 89, CUDA 12.6.85, pybind11 2.12 and `TC_APA_PACKED=OFF`. TV1 verified each archive’s tracked modes and blobs and installed the declared products after those checks. [Manifest](PRODUCTS.json) · [Build](BUILD_NONPACKED.log) · [Before archive](EXPORT_BEFORE.json) · [After archive](EXPORT_AFTER.json) · [Tools](INSTRUMENTS.log)

## M2 · CPU suite

**PASS.** The TV1 comparator matched 18,859 phases across 6,386 before IDs and 6,336 after IDs. It recorded zero unexpected differences, collection changes, missing evidence, and rewrite failures. Exactly the 50 registered moves left the production suite. Twenty-nine had passed in the before arm. Every other baseline pass still passed. [Comparison](CPU_COMPARE.json) · [Coverage check](CPU_BAR.json) · [Registered intended list hash](INTENDED_SHA256.txt)

The before arm had 3,346 passing IDs and the after arm had 3,345. Both pytest executions exited 1, and TV1’s phase-level comparison exited 0. All 154 ENG6 IDs matched across 462 phases. The same ENG6 assertion failed in both arms:

```text
test_g1_admitted_unchanged[fused_sdpa_noncausal-f3_Lq_intmax_heavy]
AssertionError: ('fused_sdpa_noncausal-f3_Lq_intmax_heavy', 'message', 'CUDA error at fused_sdpa_noncausal[qtile]: no CUDA-capable device is detected', 'CUDA error at fused_sdpa_noncausal: no CUDA-capable device is detected')
```

[Before outcomes](CPU_BEFORE.json) · [After outcomes](CPU_AFTER.json) · [Before default inventory](DEFAULT_BEFORE.json) · [After default inventory](DEFAULT_AFTER.json) · [Lab collection](LAB_COLLECT.json)

## M3 · ENG6 reads from the archive

**PASS with TV1’s Python audit.** The isolated ENG6 run passed all 154 tests. The runner, probe parent and 152 row subprocesses yielded 154 audited Python processes. The audit recorded no undeclared reads in the checkout. It observed 16 tracked paths, the declared packed module and 11 absent Python or pytest bytecode-cache probes. Other recorded paths include interpreter and runtime files, `/dev/null`, the export identity sidecar, pytest’s scratch directory and absent temporary-file probe, and the generated ENG6 row receipt. The recorded compiler command reads tracked `tensor_cuda/tests/support/cudart_count.c` and builds the preload into authorized scratch by namespace bind. [Verdict and path inventory](M3_TRACE_VERDICT.json) · [Raw Python events](M3_PROCESS_READS.jsonl) · [TV1 audit receipt](M3_AUDIT.json)

The sandbox returned `PTRACE_TRACEME: Operation not permitted`. The Python audit covers opens and extension-import paths reported by the interpreters. The compiler invocation and preload path are recorded. Native file syscalls remain untraced.

## M4 · GPU suite staging

**STAGED.** Each of the 23 commands ran once through the real `forge-gpu-run` in dry-run mode and returned exit 78. Eleven lines cover each arm and one line collects the registered lab moves. The lead commands and comparison command are recorded alongside the exact wrapper arguments and dry-run output. [Commands and exits](GPU_LINES.json) · [Plan](GPU_PLAN.json) · [Test-file census](OPERAND_CENSUS.tsv)

All 23 host launch paths completed. The host comparison passed with 714 before IDs, 664 after IDs, 2,140 phases and zero unexpected differences. The unleased step refused before producing a result. A replay used the host outcomes and clearly labelled synthetic wrapper markers in scratch to exercise TV1’s receipt verification. [Host proof](GPU_HOST_PROOF.json) · [Host comparison](GPU_HOST_COMPARE.json) · [Receipt replay](GPU_HOST_COMPARE_REPLAY.json) · [Lease refusal](GPU_LEASE_REFUSAL.log)

Ten modules per arm skipped collection with CUDA hidden: `tc_signal/tests/test_fix1_findings.py` through `test_fix8_findings.py`, `test_lstm.py` and `test_norms.py`. GPU collection and outcomes are pending.

## M5 · Scope

**PASS.** The freeze checks cover the referenced commits, export trees and products. The writable paths used were `artifacts/tv1merge/`, `scripts/tv1merge_gpu.py`, `tensor_cuda/build-tv1merge/` and scratch under `/tmp/tv1merge_*`. No product or test file edits, Git writes, GPU work, or deletions were performed. Scratch and the build tree remain on disk. [Scope](SCOPE.json) · [New files](FILES_WRITTEN.tsv.gz) · [Git status](STATUS.txt.gz)

## Deviations

- The order says 35 files. The actual full diff has 707 paths, including 642 under `artifacts/tv1r2/`. Its raw Git diff matches the TV1-only delta from `7a21f68e` to `f5d665bb1` byte for byte. The census lists all 41 changed test modules and the ENG6 test. Five historical lab files have no registered suite shard. [Trial delta](TRIAL_DELTA.tsv) · [Census](OPERAND_CENSUS.tsv)
- TV1’s F3 GPU CLI hardcodes its baseline, product manifest, export paths, and full inventory. The one adapter supplies the registered M1 inputs and restricts the two root inventories to the selected shards. It uses TV1's archive checks, suite driver, shard receipt checks and comparator.
- The first ledger entry lost identifiers to shell expansion. The corrected identifiers are in the ledger. The first Python audit classification counted test IDs as row subprocesses and included two receipt-processing interpreters. The final classification reconciles row keys and process starts and records the scratch probes separately. The first receipt is retained. [Ledger](LEDGER.md) · [Initial audit classification](M3_TRACE.json)

## Prior art

McKeeman’s differential testing (1998) and Bazel’s test sandboxing (2015) supply the paired-comparison and isolated-input methods already used by TV1. CPython’s PEP 578 (2019) supplies the Python read hooks. Project-Tensor TV1 F3 and ENG5-S (2026) supply the staged shard and lease procedure. TV1-M1 applies those mechanisms to the new commit pair and shared products, and extends the Python audit to ENG6’s child interpreters. Literature dates unverified — lead to check McKeeman differential testing, Bazel test sandboxing, PEP 578 and FIPS 180-2 SHA-256.
