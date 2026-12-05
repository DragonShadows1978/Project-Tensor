# DS1PORT-M1 round 2

**CPU acceptance PASS. GPU lines staged and host-verified. DS1 GPU evidence and r14 timing do not carry under the registered M4 rule.** TV1 compared production `2ae7d04ff` and promotion tree `49f53e558` with zero CPU differences. The SASS comparison found 15 differing EB3/EB4 functions. The full integration check awaits the lead's leased GPU comparison. [CPU verdict](CPU_COMPARE.json) · [GPU lines](GPU_COMMANDS.tsv) · [M4 result](SASS_RESULT.json)

## M1 products and reuse

| Product | Production SHA-256 | Promotion SHA-256 |
| --- | --- | --- |
| Packed engine | `69328dd5fb83eefd750ee36cffdc360a6b68728ab2f8f8730613efb2fac246a7` | `4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21` |
| Non-packed engine | `861640bdfed2793b0bca39d90ae84907dbc503ada919b3b9a251a7c509aabf3e` | `feefab74d637f71f6e4315fae38511c0d7b0b93433b1993367df751dc1fec127` |
| tc_signal | `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e` | Same |
| pybind11 headers | `a44dc75ec9544a23b4db8dd619fb7c0787881878a5d13fe849a66ea66a1b73` | Same |

All four source-equality commands exited 0. The engine and test paths agree between trial merge `4917185ca` and promotion `49f53e558`. Both reused build products match their round 1 manifest. The two engine-source reuse proofs from install `15e9d77af` and ENG7-M1 `d81c461d0` to production `2ae7d04ff` also exited 0. The production-to-promotion test-tree comparison returned 0. The production packed module matched the installed worktree's copy. [Products](PRODUCTS.json) · [Source-equality exits](SOURCE_EQUALITY.json) · [Reuse proof](REUSE_PROOF.json)

The product diff contains the registered seven files. Five source hashes match judged P. Both hashes for each auto-merged file are below. The three sealed DS1 records match their disk and committed bytes at `6bc3efc72` and their promotion blobs. The judged P module matched `2c385512c593314e81f5393b7f6cbe53b6d2e98a412c1d7d262ede0cd6ff2229`. Both round 1 builds exited 0 from the same trial-merge archive. [Sealed evidence](SOURCE_EQUALITY.json) · [Build source](../BUILD_SOURCE.log) · [Packed build](../BUILD_PACKED.log) · [Non-packed build](../BUILD_NONPACKED.log)

| File | Promotion SHA-256 | Judged P SHA-256 |
| --- | --- | --- |
| `tensor_cuda/src/bindings.cpp` | `8ab260983f06e5ad3feb05edb9e85ac54484322efddbeb708653744b42683663` | `f35cb96bc8c32939bda99a902bb1b77e4ff5ba997f4d346c45e1af09f9ecfb3b` |
| `tensor_cuda/tensor_cuda/__init__.py` | `dfc92989060935567861926293f967451a4aee54fff80f443cc5c7c3c0178e66` | `d3960af11be33a35229139b884175183082f3eb46b744bdd0060b082dafb2759` |

## M2 CPU comparison

TV1's raw verdict was `passed: true`, exit 0, with all nine error lists empty. It compared 6,348 IDs per arm and 18,745 phase keys. Each scoped suite exited 1, with 3,357 passing calls, 2,140 failing calls and 552 skipped calls per arm. The comparison is of paired outcomes with CUDA hidden. [Raw verdict](CPU_COMPARE.json) · [Registered rule](CPU_BAR.json) · [Before suite](CPU_BEFORE.json) · [After suite](CPU_AFTER.json)

Both root inventories contained 6,782 IDs, including all 15 IDs of the production APA P1F1 module. Both separately recorded 93 collection errors. The promotion archive excludes the staging copy that caused round 1's P1F1 mismatch. The two archives each contain 109 pytest-named Python files outside the three production test roots. The registered lab collection returned 51 IDs with exit 0. Both exports have a null patch and contain the intended list with the registered SHA-256. [Before export](EXPORT_BEFORE.json) · [After export](EXPORT_AFTER.json) · [Before default](DEFAULT_BEFORE.json) · [After default](DEFAULT_AFTER.json) · [Outside-root inventory](TEST_NAMED_OUTSIDE_PRODUCTION_ROOTS.json) · [Lab collection](LAB_COLLECT.json) · [Intended list hash](INTENDED_SHA256.txt)

## M3 GPU staging and host proof

The census covers 26 paths from the base test diff and 90 name matches in eight files from the sealed DS1 entries. The union has 32 paths, with two support files covered through their consumers. The selected pairs are `01, 02, 03, 09, 10, 15, 16, 17, 18, 19, 20, 21, 22, 25, 36`. Each arm covers 48 modules in those full shards. The TV1 lab line supplies its registered lab and default inventory. [Shard plan](GPU_PLAN.json) · [Changed paths](M3_BASE_TEST_DIFF.txt) · [Name matches](M3_CALLERS.tsv) · [Shard census](M3_OPERAND_CENSUS.tsv)

The real `forge-gpu-run` returned 78 for each of the 31 exact commands. The adapter checks the lease at `scripts/ds1merge_r2_gpu.py:36`. Its ENG7 adapter hash check is at `:23`, the TV1 adapter check is at `scripts/eng7merge_gpu.py:31`, and the products, adapter, intended-list and tool hashes are checked at `scripts/tv1merge_gpu.py:37–43` before importing an engine. The unleased invocation exited 1 with `forge-gpu-lease-check: FORGE_GPU_LEASE is not set`, before creating a device result. [Exact commands and exits](GPU_COMMANDS.tsv) · [Wrapper stdout and stderr](GPU_LINES.json) · [Lease refusal](GPU_LEASE_REFUSAL.log)

All 31 host launches exited 0. The TV1 host verdict has nine empty error lists across 963 IDs per arm and 2,789 phase keys. Ten tc_signal modules skipped collection with CUDA hidden in both arms. They are `test_fix1_findings.py` through `test_fix8_findings.py`, `test_lstm.py` and `test_norms.py`. The GPU comparison uses the same empty-error-list rule with the leased device receipts. [Host proof](GPU_HOST_PROOF.json) · [Host comparison](GPU_HOST_COMPARE.json) · [Collection skips](GPU_CUDA_HIDDEN_SKIP_MODULES.tsv) · [Host receipt archive](GPU_HOST_RECEIPTS.tar.gz)

## M4 SASS and the call path

| Function family | Equal | Differing |
| --- | ---: | ---: |
| EB3 | 28 | 9 |
| EB4 | 3 | 6 |
| Packed launcher | 16 | 0 |
| Total | 47 | 15 |

The function sets match at 62 on each side. The independently dumped judged-P null pair had zero differences. The comparison canonicalized 12 internal-linkage path-hash occurrences and excluded one fatbin header on each side. It rewrote zero build IDs and zero module-relative offsets. The 15 differences retain shared-memory operands and instruction encodings. [Registration and normalization counts](SASS_NORMALIZATION.md) · [Per-function SASS](SASS_FUNCTIONS.tsv) · [Instruction diffs](SASS_FUNCTION_DIFFS.txt.gz)

The call-path census has two shared main-side storage cleanup hunks at `tensor_cuda/src/kernels.cu:567` and `:620`, zero DS1-only main-side hunks, and zero auto-merged pairs within 20 lines. Nearest common-base distances are 57 lines in `bindings.cpp` and 266 in `__init__.py`. M4(a) fails the all-functions-equal condition for carrying DS1's GPU results and r14 timing. The runtime effect of the SASS changes remains unmeasured. [Call-path census](M4_CALL_PATH.md) · [Proximity receipt](M4_AUTOMERGE_PROXIMITY.tsv)

## Scope and deviations

- M2's first lab-only invocation left out the registered `--import-mode=importlib`. Its duplicate `lab_test_test_apa_sp4g` module caused `import file mismatch:`, three missing lab IDs and one incomplete-collection entry. The rerun restored the registered lab setting. Both full CPU arms and root inventories were retained as run. [Initial lab receipt](INITIAL_LAB_TOOL_SLIP/LAB_COLLECT.log) · [Initial comparator verdict](INITIAL_LAB_TOOL_SLIP/CPU_COMPARE.json)
- Both archives already track TV1's driver. The exporter used TV1's tracked-driver API for both, binding the products to each actual arm. The GPU adapter supplies the paths the fixed-path ENG7-M1 and TV1-M1 tools require. The first two host archive commands returned tar exit 2. The final archive contains 95 checked host files, and wrapper stdout and stderr are in the dry-run receipts. [Ledger](LEDGER.md)
- M5 verified the unchanged tracked worktree, pinned commits, round 1 receipt reuse hashes, both exports and product hashes, and disk and cgroup guards. This run made zero product or test edits, git writes, GPU workload runs or deletions. The archive exports, raw SASS dumps and scratch remain in `/tmp/ds1merge_r2_*`. [Scope](SCOPE.json) · [New files](NEW_ARTIFACTS.txt)

## Prior art

Project-Tensor TV1 and ENG7-M1 (2026) supply checked archive exports, paired per-ID outcomes and GPU shard staging. NVIDIA CUDA Binary Utilities 12.6 (2024) supplies the SASS disassembler. This round binds those tools to the registered promotion tree and applies its specified normalization and static hunk census. ENG7-M1 cites McKeeman (1998) differential testing and Bazel (2015) sandboxed tests. Publication details unverified — lead to check McKeeman differential testing and Bazel sandboxed tests.

This check produced receipts. A product changelog entry is unnecessary.
