# ENG7-M1 merge check

**Seat PASS. The integration check awaits the lead’s M4 GPU run.** The registered CPU comparison passed for production `ed346be0` and the trial merge `d81c461d0`. All 12 new ENG7 tests passed. The Python read audit found zero unexpected reads. All 22 GPU lines returned 78 in dry run and completed their host launch paths with CUDA hidden.

## M1 · Products

| Product | Before SHA-256 | After SHA-256 |
| --- | --- | --- |
| Packed engine | `e6b35ed3ef8e9887beabf351f152ac8e0a52048d2a9c99e1103656c213b4a285` | `9ce52c347966da348b7c965dd5c424d8561b670045226cd6d3f1b4628b258406` |
| Non-packed engine | `17526b8eca45d3a0979cd9a18b8af4d3a0004b2324d35979e91145f205616140` | `861640bdfed2793b0bca39d90ae84907dbc503ada919b3b9a251a7c509aabf3e` |
| tc_signal | `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e` | Same |
| pybind11 headers | `a44dc75ec9544a23b4db8dd619fb7c0787881878a5a8d13fe849a66ea66a1b73` | Same |

All three Git source comparisons exited 0. The pairs were `d92d6108 → ed346be0` for the installed engine, `28ec3acba → d81c461d0` for the judged engine, and `ed346be0 → d81c461d0` for tc_signal excluding its tests. [Products](PRODUCTS.json) · [Source equality](SOURCE_EQUALITY.log) · [TV1 before hash recheck](BEFORE_PRODUCTS.log)

Both after builds used one `d81c461d0` archive export. The packed recipe matches the installed build’s Release, sm_89, GNU 13.3.0, NVCC 12.6.85, and local pybind11 2.12.0 settings. The non-packed recipe used TV1’s CUDA 12.6 compiler path and `TC_APA_PACKED=OFF`. TV1 verified tracked blobs and modes and copied the declared products to the two pinned exports with a null patch. The CPU receipts confirm each arm’s engine import path. [Archive provenance](BUILD_SOURCE.log) · [Packed build](BUILD_PACKED.log) · [Non-packed build](BUILD_NONPACKED.log) · [Before export](EXPORT_BEFORE.json) · [After export](EXPORT_AFTER.json)

## M2 · CPU suite

**Registered rule PASS.** TV1’s raw verdict was `passed: false` with exit 1. Its only findings were the 36 after-only setup, call and teardown rows for the 12 ENG7 IDs. All entries had `before: null`, every new phase passed, and every other error list was empty. TV1 compared 18,745 phase keys across 6,336 before IDs and 6,348 after IDs. The default inventories held 6,770 and 6,782 IDs. [Raw verdict](CPU_COMPARE.json) · [Registered rule](CPU_BAR.json) · [Intended-list hash](INTENDED_SHA256.txt)

Both full CPU arms exited 1 with CUDA hidden. Passing calls rose from 3,345 to 3,357. The ENG6 assertion previously recorded by TV1-M1 appeared identically in both arms.

```text
test_g1_admitted_unchanged[fused_sdpa_noncausal-f3_Lq_intmax_heavy]
AssertionError: ('fused_sdpa_noncausal-f3_Lq_intmax_heavy', 'message', 'CUDA error at fused_sdpa_noncausal[qtile]: no CUDA-capable device is detected', 'CUDA error at fused_sdpa_noncausal: no CUDA-capable device is detected')
```

[Before CPU](CPU_BEFORE.json) · [After CPU](CPU_AFTER.json) · [Before default inventory](DEFAULT_BEFORE.json) · [After default inventory](DEFAULT_AFTER.json) · [Registered lab collection](LAB_COLLECT.json)

## M3 · Clean-checkout reads

**PASS at Python-hook coverage.** The isolated run exited 0 with 12 passing IDs. TV1 recorded 139 node/path read attempts. Reconciliation with the Python process trace covered 328 distinct paths, including 14 tracked paths, with zero unexpected reads. The full flagged-path list includes the declared packed module, ten absent checkout bytecode probes, Python runtime and startup paths, `/dev/null`, the export identity sidecar and pytest temporary-directory probes. [TV1 audit](M3_AUDIT.json) · [Raw Python trace](M3_PROCESS_READS.jsonl) · [Flagged paths and verdict](M3_TRACE_VERDICT.json)

The test created `blend.cc`, invoked `c++` to create `blend.so` in pytest scratch, and loaded the generated library from there. The Python trace captures the compiler command and the library load. The lead owns any native compiler or linker syscall trace. [Witness paths, hashes and compiler arguments](M3_TRACE_VERDICT.json)

## M4 · Staged GPU lines

**STAGED, 22 of 22 exit 78.** The census contains 23 test modules and one support file. Ten TV1 shard pairs cover the shared modules. The after-only line runs ENG7, and the lab line supplies TV1’s registered lab collection. The support file is covered through its two importing test modules on shards 19 and 22. [Census](OPERAND_CENSUS.tsv) · [Pinned plan](GPU_PLAN.json) · [Exact commands and exits](GPU_COMMANDS.tsv) · [Wrapper receipts](GPU_LINES.json)

The staged entry point calls `forge-gpu-lease-check --require-held` at `scripts/eng7merge_gpu.py:71`. It checks the pinned TV1 adapter at line 31. Line 41 delegates adapter, products manifest, intended-list and tool SHA-256 validation to `scripts/tv1merge_gpu.py:37–43`. Those checks precede the engine import. An unleased invocation exited 1 before creating a result. [Lease refusal](GPU_LEASE_REFUSAL.log)

All 22 host launch paths exited 0. The host comparison covered 510 before IDs, 522 after IDs and 1,564 phase keys. Its raw verdict contained only the 36 permitted ENG7 rows, and the registered rule passed with 12 of 12 ENG7 IDs passing. Ten tc_signal modules skipped collection per arm with CUDA hidden. They were `test_fix1_findings.py` through `test_fix8_findings.py`, `test_lstm.py` and `test_norms.py`. The lead’s device run will measure their GPU collection and outcomes. [Host proof](GPU_HOST_PROOF.json) · [Host raw verdict](GPU_HOST_COMPARE.json) · [Host rule](GPU_HOST_BAR.json)

## M5 · Scope and new files

**PASS.** The registered HEAD and production main stayed pinned. The tracked worktree diff was empty and the untracked Git status stayed within the authorized paths. Both exports and product hashes passed final rechecks. CUDA stayed hidden throughout the seat’s commands. The two archive exports, scratch and build trees are retained. The seat made zero Git writes, product or test edits, GPU runs, and deletions. [Scope](SCOPE.json) · [Worktree status](STATUS_FINAL.txt.gz) · [Artifact files](NEW_ARTIFACTS.txt) · [Full file inventory](FILES_WRITTEN.tsv.gz)

## Deviations

- Both commits already track the same TV1 suite driver. The export API’s tracked-driver path was used for both arms with the real arm’s product lookup. Each export receipt records a null patch and independent product hashes.
- The first M3 classification counted already-redacted home paths twice and flagged Debian’s Pygments paths. Reconciliation merged the duplicate event paths and identified the runtime paths from the original audit. The initial classification is retained. [First classification](M3_TRACE_INITIAL.json) · [Ledger](LEDGER.md)
- The GPU adapter supplies the paths and registered rule that TV1-M1’s fixed-path CLI cannot take as arguments. The first selected pair uses suffix 01 for TV1’s before-default inventory hook. The plan records the source shard names.

## Prior art

TV1-M1, TV1 F3 and ENG5-S (Project-Tensor, 2026) supply the Git archive, paired pytest receipts, shard bindings and GPU lease checks. ENG7-M1 applies those tools to the new commit pair and the order’s ENG7 exception. TV1-M1 cites McKeeman’s differential testing (1998) and Bazel’s sandboxed tests (2015). CPython PEP 578 (2019) supplies the Python audit events. SHA-256 follows NIST FIPS 180-2 (2002). Publication details unverified — lead to check McKeeman differential testing, Bazel sandboxed tests, PEP 578 and FIPS 180-2 SHA-256.
