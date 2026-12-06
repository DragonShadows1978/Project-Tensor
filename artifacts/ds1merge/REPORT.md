# DS1PORT-M1 merge check

**RED at M2. The registered CPU rule failed and the run stopped before M3 and M4.** TV1 recorded zero per-test phase differences across 6,348 IDs per arm and 18,745 compared phase keys. Its root inventory check returned 29 `missing_default` rows across 15 distinct IDs and one `missing_evidence` row. All 15 IDs belong to `tensor_cuda/tests/test_apa_p1f1_cpu.py`. [Raw TV1 verdict](CPU_COMPARE.json) · [Registered rule](CPU_BAR.json)

## M1 · Products and provenance

| Product | Before SHA-256 | After SHA-256 |
| --- | --- | --- |
| Packed engine | `69328dd5fb83eefd750ee36cffdc360a6b68728ab2f8f8730613efb2fac246a7` | `4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21` |
| Non-packed engine | `861640bdfed2793b0bca39d90ae84907dbc503ada919b3b9a251a7c509aabf3e` | `feefab74d637f71f6e4315fae38511c0d7b0b93433b1993367df751dc1fec127` |
| tc_signal | `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e` | Same |
| pybind11 headers | `a44dc75ec9544a23b4db8dd619fb7c0787881878a5a8d13fe849a66ea66a1b73` | Same |

The installed production packed module matched the install worktree copy by SHA-256. Both engine source comparisons to production `2ae7d04ff` exited 0, from the install commit `15e9d77af` and the ENG7-M1 trial merge `d81c461d0`. The production-to-trial-merge test-tree diff exited 0. Both after builds exited 0 using one `4917185ca` archive extraction. The packed build used the install cache settings, Release with sm_89, GNU 13.3.0, NVCC 12.6.85 and local pybind11 2.12.0. The non-packed build used the ENG7-M1 TV1 recipe. [Products](PRODUCTS.json) · [Source and seal checks](SOURCE_EQUALITY.json) · [Archive](BUILD_SOURCE.log) · [Packed build](BUILD_PACKED.log) · [Non-packed build](BUILD_NONPACKED.log)

The product diff contained the seven registered files. The four DS1 headers under `tensor_cuda/src/apa_spo/` and `tensor_cuda/include/tc/ops.h` matched the judged P digests. The three sealed DS1 records matched their committed copies at `6bc3efc72`, and the judged P module matched its recorded digest `2c385512c593314e81f5393b7f6cbe53b6d2e98a412c1d7d262ede0cd6ff2229`. [Source and seal checks](SOURCE_EQUALITY.json)

| Auto-merged file | Trial merge SHA-256 | Judged P SHA-256 |
| --- | --- | --- |
| `tensor_cuda/src/bindings.cpp` | `8ab260983f06e5ad3feb05edb9e85ac54484322efddbeb708653744b42683663` | `f35cb96bc8c32939bda99a902bb1b77e4ff5ba997f4d346c45e1af09f9ecfb3b` |
| `tensor_cuda/tensor_cuda/__init__.py` | `dfc92989060935567861926293f967451a4aee54fff80f443cc5c7c3c0178e66` | `d3960af11be33a35229139b884175183082f3eb46b744bdd0060b082dafb2759` |

## M2 · CPU comparison

Both scoped production suites exited 1 with identical call counts of 3,357 passed, 2,140 failed and 552 skipped. The separate root inventories each reported 6,782 collected IDs, including 15 IDs under the production module in the before arm and 15 IDs under the r9 payload copy in the after arm. Both exports were validated by TV1 from the pinned commits with a null patch, and each suite imported its own declared engine. The registered intended-list digest matched both exports and the ENG7-M1 receipt. The registered lab collection contained 51 IDs and exited 0. [Before export](EXPORT_BEFORE.json) · [After export](EXPORT_AFTER.json) · [Intended hash](INTENDED_SHA256.txt) · [Before suite](CPU_BEFORE.json) · [After suite](CPU_AFTER.json) · [Before default](DEFAULT_BEFORE.json) · [After default](DEFAULT_AFTER.json) · [Lab collection](LAB_COLLECT.json)

Pytest’s after-root collection error was

```text
import file mismatch:
imported module 'test_apa_p1f1_cpu' has this __file__ attribute:
  /tmp/ds1merge_after/artifacts/apa_ds1port_impl/r9_staging/payload/tensor_cuda/tests/test_apa_p1f1_cpu.py
which is not the same as the test file we want to collect:
  /tmp/ds1merge_after/tensor_cuda/tests/test_apa_p1f1_cpu.py
HINT: remove __pycache__ / .pyc files and/or use a unique basename for your test file modules
```

Git shows the staged payload path was added in the after archive and the production test blob hash is identical in both commits. The registered rewrite `test_r9_non_packed_module_raises_clear_error_before_allocating` passed all three phases in both scoped suites. TV1 flagged missing evidence because the after-root inventory lacked that production ID. [Inventory difference and raw error](M2_INVENTORY_DIFFERENCE.json)

| Comparator error list | Rows |
| --- | ---: |
| `unexpected` | 0 |
| `missing_lab_ids` | 0 |
| `retired_present` | 0 |
| `default_lab_ids` | 0 |
| `missing_default` | 29 |
| `missing_evidence` | 1 |
| `rewrite_failures` | 0 |
| `rewrites_not_collected` | 0 |
| `collection_changes` | 0 |

The raw verdict was `passed: false`, with comparator exit 1. The registered rule requires every error list to be empty. [Verdict](CPU_COMPARE.json) · [Rule and counts](CPU_BAR.json)

## M3 and M4 · Stopped at M2

The M2 stop rail left the GPU shard census, staging, dry-run and lease-side checks, the SASS comparison and the main-side call-path census pending. Carryover of DS1’s GPU results and r14 timing remains unassessed. [Ledger](LEDGER.md)

## M5 · Scope

The worktree stayed on the registered order commit and production stayed on `2ae7d04ff`. Scope verification covered the tracked diff, Git status, final product hashes and the file inventory. All seat writes were in the authorized artifact directory, build trees or scratch. CUDA stayed hidden. There were zero Git writes, product or test edits, GPU runs or deletions. [Scope](SCOPE.json) · [New artifacts](NEW_ARTIFACTS.txt) · [Full generated-file inventory](FILES_WRITTEN.tsv.gz) · [Git status](STATUS_FINAL.txt.gz)

## Deviations

Both archives already track the same TV1 suite driver. As in ENG7-M1, the export used TV1’s tracked-driver API branch for both, with product lookup by the actual arm. This verified the archived driver bytes without copying a replacement driver into production’s export. The M2 outcome was retained under the registered rule. [Ledger](LEDGER.md)

## Prior art

Project-Tensor TV1 and ENG7-M1 (2026) supply the archive, product fingerprint, isolated pytest and per-ID comparison procedures. This run applies their tools to the DS1PORT-M1 commit pair. ENG7-M1 cites McKeeman’s differential testing (1998) and Bazel’s sandboxed tests (2015). Publication details unverified — lead to check McKeeman differential testing and Bazel sandboxed tests. For a new algorithm, no prior art known to me.

No product changelog entry is needed because this check added evidence only.
