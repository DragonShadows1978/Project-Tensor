# APA-DS1PORT-I1 Amendment 4

**CPU and staging acceptance passed.** The P workspace accepts the incoming K suffix, and both pitched model arms also pass V through the engine writer. All four new CPU refusal cases passed with zero intercepted CUDA calls and unchanged backing bytes, codes, scales and binding state. G0 read-back verified ten exports. All 375 staged commands, including the original 90 model lines, ran once through the real dry-run wrapper and exited 78. Device bitwise identity, enqueue recovery, MD6 kills, measured copy bytes and speed await hardware execution.

The immutable registration is `c5a2693c1bd5834e749d187c5b605ece66ce4240`. The start record is `SHIM-RUN 20261201T155546Z-577983`. Build B is `7a21f68e`. The prior blocked Python call now binds on the imported P module and reaches native operand checking with real CPU tensors. The recorded host refusal is `RuntimeError: packed K requires rank4 CUDA fp32/bf16`. [Row dispatch and all 90 affected lines](A4_ROW_ROUTE.json) · [CPU gate record](A4_CPU.json) · [Ledger](LEDGER.md)

## Implementation and device rules

| Ruling | Code and evidence |
|---|---|
| C1, C3 and A4.1 | `tensor_cuda/tensor_cuda/__init__.py:1748` requires K rows shaped [B, KVH, n, D]. The dtype and device checks precede the pitched descriptor tests. S in the existing call is the requested final length. With committed length start, the suffix has n = S − start. The capacity check at line 1779 covers the backing, workspace and optional V destination. The raw overload at `tensor_cuda/src/bindings.cpp:3050` reaches native validation at `tensor_cuda/src/apa_spo/packed_launcher.cuh:186`. The earlier prepared-row overload retains A2’s operand-first checks. |
| C2 and C7 | `__init__.py:1788` checks the bound source and revision. On transition, `packed_launcher.cuh:245` copies the bound compact prefill at zero. Lines 249–251 enqueue the incoming K and optional V at start and prepare the newly visible K from the backing. Line 257 checks the pack launch. Lines 259–261 restore the caller device and publish storage revisions. Python updates generation, S and the binding after native return at `__init__.py:1797`. The existing external-writer contract requires a revision mark for a foreign pointer write. The staged append case performs such a write, marks it and requires the exact-K refusal. |
| C4 and A1.2 | Pitched prepare guards the K device at `packed_launcher.cuh:135` and restores at line 140. Pitched append guards K, V, prepare and pack at line 236 and restores at line 259. EB3 guards Q at `eb3.cuh:989` and restores at line 1146. EB4 does the same at `eb4.cuh:747` and line 853. The guarded paths inherit main’s legacy stream and serialized-producer contract. The two-device line compares matched and mismatched current devices, including the new K/V row overload after a result and a refusal. |
| C5, C6 | The K address in `tensor_cuda/src/apa_spo/packed.cuh:120` uses the physical pitch. PF2’s norm and score handling is preserved. `packed_launcher.cuh:21` and line 55 supply the logical-length and storage checks. Native append validates grid bounds before guard selection. The PF2 finite, nonfinite, overflow and poisoned-suffix checks are staged. |
| C8 | Only strict pitched entries gained row handling. The compact workspace, EB2b and governor retain the baseline interfaces. Strict public decode starts at `__init__.py:1872` and line 1895. Native EB3/EB4 dispatch starts at `bindings.cpp:3120` and line 3144. |
| A4.2 | `scripts/apa_ds1port_harness/apa_ab1_arms.py:300` selects the model flow. The pitched call at line 336 receives the post-RoPE K row, V backing and new V row. SP-tk8 derives its quantized V from the same staged V operand. Compact B still writes the original bytes, slices the compact prefix, appends and decodes. The logit and copy workers record successful row writes outside the timed blocks. |

The refreshed hunk inventory accounts for all 49 DS1 hunks, with 16 applied, 24 adapted and nine retained from main. It links the baseline’s 182 invocations and 24 other references to P. The strict-entry inventory contains 69 sites across pitched entries. The append-specific grep includes native declarations, Python callers, forwarded aliases and probes with source line numbers. The three named consumer roots returned zero hits. Of 152 current copied binding records, 148 concrete calls bound on P and four variadic observers forward arguments. All 142 historical records are accounted for. [Hunk map](HUNK_MAP_FINAL.json) · [Caller accounting](CALLERS_FINAL.json) · [Append grep](APPEND_CALLERS_R5.txt) · [Binding census](BINDING_A1.json) · [Screened copy diffs and oracles](COPY_DEPS.public.json)

## Builds and G0

The full seven-file B-to-P patch SHA-256 is `dc15e006ac4c5c9582f4e2f38e66e1aa31539f01e04936610d4b0d5871bd6530`. Each of eight fresh candidate exports used the registration HEAD plus `A4_HEAD.patch` (`8b6ad6e864c0efc05039df89a485511bfdc5202e1d401cd9b2296858a6ea7c4d`). P’s interop and tc_signal modules were also rebuilt. B and B_hooks used their original independently pinned baseline modules. Each of ten source maps has 48 entries. G0 checked B against its Git blobs, P against the candidate, the hooks twins and each independent one-edit mutant against its expected source bytes. The full patch replayed from B with fuzz zero. [Product patch](PORT.patch) · [Registration-HEAD delta](A4_HEAD.patch) · [Source and auxiliary hashes](G0_SOURCES.json)

| Export | Disposition | Module SHA-256 |
|---|---|---|
| [B](BUILD_B.json) | Retained baseline | `91c4e84347ce6044b43d83279f6fed8db6372b14e46536fb151167d331a38ca6` |
| [B_hooks](BUILD_B_hooks.json) | Retained baseline | `ef869b789eb0b8e0c20286fa8b1c44f91ff4a8185d8fe5b5b29e7bc4f8fe303f` |
| [P](BUILD_P.json) | Rebuilt from export | `7a1a62694bad553c76f48699490aa1b7c37256fc9ea332b50d4d2890c1d24207` |
| [P_hooks](BUILD_P_hooks.json) | Rebuilt from export | `7eb7f8865fd9ecae5bd93dc0afc64aab1f7aed5bf4da6af2bc5f20bbf6a1e1de` |
| [MD1](BUILD_MD1.json) | Rebuilt from export | `6603289697423bf0a678b70e77d66bec7b0bc2fbd75482d7ada984c30eb02568` |
| [MD2](BUILD_MD2.json) | Rebuilt from export | `edd7c0a575c0248897ebcd54e9c322a7bdccb0046e5ecade492e596fd43dbc0f` |
| [MD3](BUILD_MD3.json) | Rebuilt from export | `517374ea94a8790a19a3f2945e6e3e8ae3c82d0d28fc0c3b3c44703fc63fd75d` |
| [MD4](BUILD_MD4.json) | Rebuilt from export | `dde83d49eec05134894d5c3a2e98be937ab41f1e79e41d63108d644f9baef03f` |
| [MD5](BUILD_MD5.json) | Rebuilt from export | `22742d7301ac1eb4e251a6f696fbdfc4094754010bdb3877aaf2a05ff8dcc867` |
| [MD6](BUILD_MD6.json) | Rebuilt from export | `ade24d992d1d992bc4b6cd15fdbdd0c471efdee3f6ce2f18b1e7fe809e10e72a` |

## CPU gates

| Gate | Observed result |
|---|---|
| G3 scalar and operand order | All 18 scalar cases passed. All 36 strict versus compact host probes matched with zero intercepted CUDA calls. |
| A4 row refusals | Shape and dtype each gave `ValueError: packed append geometry/dtype/range mismatch`. A real, empty, CUDA-tagged BF16 engine tensor against CPU backing gave `ValueError: packed device mismatch`. Its construction used zero CUDA calls. Four incoming rows for capacity three gave `ValueError: apa_ds1: S exceeds capacity`. All four public calls preserved bytes and revisions with zero intercepted calls. Nonempty CPU rows against CUDA backing are also staged. |
| G7 | All 17 compact catalogue rows matched B with zero intercepted calls. The synchronization control counted three. The targeted ENG5-S suite exited 0 with four CPU passes and eleven skips. The full suite supplied ENG3-F3 with 13 passes and one skip, and ENG3 host with 254 passes and 45 inherited CUDA-parameter failures per export. |
| G8 CPU | Exactly 6,232 IDs and 13 collection skips matched. Both pytest runs exited 1 with 3,167 passes, 2,222 call failures, 15 setup errors and 828 skipped IDs. Fifteen bodies could not execute because setup failed. The per-phase comparator accounted for 109 local renderings and found zero remaining differences, including outcome, collection, skip, xfail and errors. P was rerun on its fresh export and compared to the retained B record. |
| A3 refusal mask | The two historical B captures and fresh B/P normalized identically. Four process addresses in each workspace TypeError and zero in the tuple refusal. Exception types and all remaining message characters compare exactly. |

[New refusal cases and raw host counters](HOST_P.json) · [Scalar results](G3_SCALAR.json) · [ENG5-S targeted](G7_STATUS_P.json) · [Raw B phases](G8_NATIVE_B.json) · [Raw P phases](G8_NATIVE_P.json) · [G8 phase comparator](G8_CPU_COMPARISON.json) · [Mask evidence](A3_MASK.json)

## Device staging and limits

**MD6 is built and staged. Observed kills are zero.** Its single edit at `scripts/apa_ds1port_build.py:16` changes the native K destination from start to start − 1. The new case at `scripts/apa_ds1port_harness/append_rows.py:29` starts at 60 and appends 3, 1, 3 and 1 rows to capacity 68. It compares all visible K and V bytes and the packed codes and scales after each append with an independent B compact replay, checks the unused suffix, and exercises external revision refusal. MD6 must produce a K mismatch. Each of the 25 G4 mutant lines separately requires a full-width teacher-forced logit mismatch. Exit 1 qualifies only with the recorded mismatch and passing non-mutant prerequisites. The staged recovery probe captures the new first native write enqueue and retries the same workspace.

The 375-line seal includes all 348 round-4 commands with identical argv, plus the new non-mutant append line and 26 MD6 lines. The original 90 model lines comprise five logit cells, twenty windows, five copy cells and sixty timing blocks. Every line has one wrapper stdout record, empty stderr and exit 78. No live job directory was created. The 245 suite shards carry 7,013 IDs with historical device-only collection still to be confirmed on hardware. The packed-off control, hardware address and failure witnesses, grouped variation checks, suite write isolation, model parity, copy counts, timing and owner speed bar remain unverified. The two-device witness requires two lease-visible devices. Lead-commit archive reproduction and blind review are pending.

The manifest SHA-256 is `2d3139ab8b136b7bdb0e022484b55870f0a75a588c16aea27de01e7da007fa43`. Read-back matched the manifest, sources, modules, CPU receipts, staged scripts and input digest. [Sealed manifest](STAGED_MANIFEST.json) · [Wrapper stdout, stderr and exits](DRY_RUNS.json) · [One-record-per-line journal](DRY_RUNS.jsonl)

## Disposition and deviations

All builds and suite runs used exported sources. The run used empty CUDA visibility and the registered 14 GiB memory scope. The prior seven candidate build trees are retained under `tensor_cuda/build-ds1port/round3/`. The current canonical paths hold the fresh exports. Prior seal and dry-run files are retained under `round4/`. No Git writes, GPU runs or DELETE_ME moves occurred. The round used zero gate repairs. The unscreened copy map and raw machine-specific files stay local for screening. The inventory includes ignored files and local build and scratch paths in addition to the porcelain snapshot. [File dispositions](FILES_R5.tsv.gz) · [Git status](L160_STATUS_R5.txt.gz) · [Disk-floor records](DISK_R5.jsonl)

All 14 floor checks were ready. Minimum free space sampled was 25,664,581,632 bytes on ForgeRealm and 53,079,531,520 bytes on /tmp.

## Prior art

Project-Tensor DS1 and main’s row-cache writer (2026) supply the relationship between physical capacity, committed length and a suffix write. NVIDIA CUDA Runtime 12.6 (2024) supplies pitched device-to-device copying. The port integrates these with main’s exact-source binding, checked device guard, PF2 prepare and checked enqueue. PyTorch storage version counters (Paszke et al., 2019), BLAS leading dimensions (Dongarra et al., 1988/1990), NumPy strides (Harris et al., 2020) and the separation of logical and physical KV in PagedAttention (Kwon et al., 2023) are related precedents. This implementation uses a contiguous capacity allocation.

Boundary-value analysis (Myers, 1979), single-site mutation testing (DeMillo, Lipton and Sayward, 1978), IEEE 754 full-width integer views (1985/2008), PEP 362 signature inspection (2006), and the paired bootstrap (Efron and Tibshirani, 1993) supply the test techniques. The registered contribution is the K/V suffix trajectory, MD6’s shifted destination, and the independent compact and model comparisons. External bibliographic details are unverified — lead to check the named authors, systems and years.

## CHANGELOG

2026-12-01, APA-DS1PORT-I1 A4, registration `c5a2693c1`. Extended pitched append to validate and enqueue incoming K and optional V suffixes on the operand device, then prepare and pack K before publishing the prefix and revisions. Routed SP and SP-tk8 decode through that entry. Added CPU refusal cases, a staged bitwise append comparison and MD6 append and logit comparisons. Implementation commit pending lead review.

## Every staged line and its observed exit

The linked wrapper receipts above contain the literal argv and output. The live column gives the registered expected exit. All observed exits below are dry runs.

| Line | Observed dry exit | Expected live exit |
|---|---:|---:|
| compact | 78 | 0 |
| identity | 78 | 0 |
| distinct | 78 | 0 |
| prefix | 78 | 0 |
| tickets | 78 | 0 |
| status | 78 | 0 |
| recovery | 78 | 0 |
| device-restore | 78 | 0 |
| append-rows | 78 | 0 |
| logit-cell-q17-2048 | 78 | 0 |
| copy-q17-2048 | 78 | 0 |
| speed-q17-2048-01 | 78 | 0 |
| speed-q17-2048-02 | 78 | 0 |
| speed-q17-2048-03 | 78 | 0 |
| speed-q17-2048-04 | 78 | 0 |
| speed-q17-2048-05 | 78 | 0 |
| speed-q17-2048-06 | 78 | 0 |
| speed-q17-2048-07 | 78 | 0 |
| speed-q17-2048-08 | 78 | 0 |
| speed-q17-2048-09 | 78 | 0 |
| speed-q17-2048-10 | 78 | 0 |
| speed-q17-2048-11 | 78 | 0 |
| speed-q17-2048-12 | 78 | 0 |
| logit-cell-q17-8192 | 78 | 0 |
| copy-q17-8192 | 78 | 0 |
| speed-q17-8192-01 | 78 | 0 |
| speed-q17-8192-02 | 78 | 0 |
| speed-q17-8192-03 | 78 | 0 |
| speed-q17-8192-04 | 78 | 0 |
| speed-q17-8192-05 | 78 | 0 |
| speed-q17-8192-06 | 78 | 0 |
| speed-q17-8192-07 | 78 | 0 |
| speed-q17-8192-08 | 78 | 0 |
| speed-q17-8192-09 | 78 | 0 |
| speed-q17-8192-10 | 78 | 0 |
| speed-q17-8192-11 | 78 | 0 |
| speed-q17-8192-12 | 78 | 0 |
| logit-cell-q17-32768 | 78 | 0 |
| copy-q17-32768 | 78 | 0 |
| speed-q17-32768-01 | 78 | 0 |
| speed-q17-32768-02 | 78 | 0 |
| speed-q17-32768-03 | 78 | 0 |
| speed-q17-32768-04 | 78 | 0 |
| speed-q17-32768-05 | 78 | 0 |
| speed-q17-32768-06 | 78 | 0 |
| speed-q17-32768-07 | 78 | 0 |
| speed-q17-32768-08 | 78 | 0 |
| speed-q17-32768-09 | 78 | 0 |
| speed-q17-32768-10 | 78 | 0 |
| speed-q17-32768-11 | 78 | 0 |
| speed-q17-32768-12 | 78 | 0 |
| logit-window-q17-0 | 78 | 0 |
| logit-window-q17-4 | 78 | 0 |
| logit-window-q17-8 | 78 | 0 |
| logit-window-q17-12 | 78 | 0 |
| logit-window-q17-16 | 78 | 0 |
| logit-window-q17-20 | 78 | 0 |
| logit-window-q17-24 | 78 | 0 |
| logit-window-q17-28 | 78 | 0 |
| logit-window-q17-32 | 78 | 0 |
| logit-window-q17-35 | 78 | 0 |
| logit-cell-q4-2048 | 78 | 0 |
| copy-q4-2048 | 78 | 0 |
| speed-q4-2048-01 | 78 | 0 |
| speed-q4-2048-02 | 78 | 0 |
| speed-q4-2048-03 | 78 | 0 |
| speed-q4-2048-04 | 78 | 0 |
| speed-q4-2048-05 | 78 | 0 |
| speed-q4-2048-06 | 78 | 0 |
| speed-q4-2048-07 | 78 | 0 |
| speed-q4-2048-08 | 78 | 0 |
| speed-q4-2048-09 | 78 | 0 |
| speed-q4-2048-10 | 78 | 0 |
| speed-q4-2048-11 | 78 | 0 |
| speed-q4-2048-12 | 78 | 0 |
| logit-cell-q4-8192 | 78 | 0 |
| copy-q4-8192 | 78 | 0 |
| speed-q4-8192-01 | 78 | 0 |
| speed-q4-8192-02 | 78 | 0 |
| speed-q4-8192-03 | 78 | 0 |
| speed-q4-8192-04 | 78 | 0 |
| speed-q4-8192-05 | 78 | 0 |
| speed-q4-8192-06 | 78 | 0 |
| speed-q4-8192-07 | 78 | 0 |
| speed-q4-8192-08 | 78 | 0 |
| speed-q4-8192-09 | 78 | 0 |
| speed-q4-8192-10 | 78 | 0 |
| speed-q4-8192-11 | 78 | 0 |
| speed-q4-8192-12 | 78 | 0 |
| logit-window-q4-0 | 78 | 0 |
| logit-window-q4-4 | 78 | 0 |
| logit-window-q4-8 | 78 | 0 |
| logit-window-q4-12 | 78 | 0 |
| logit-window-q4-16 | 78 | 0 |
| logit-window-q4-20 | 78 | 0 |
| logit-window-q4-24 | 78 | 0 |
| logit-window-q4-28 | 78 | 0 |
| logit-window-q4-32 | 78 | 0 |
| logit-window-q4-35 | 78 | 0 |
| suite-000-01 | 78 | 0 |
| suite-001-01 | 78 | 0 |
| suite-002-01 | 78 | 0 |
| suite-003-01 | 78 | 0 |
| suite-004-01 | 78 | 0 |
| suite-005-01 | 78 | 0 |
| suite-005-02 | 78 | 0 |
| suite-006-01 | 78 | 0 |
| suite-006-02 | 78 | 0 |
| suite-007-01 | 78 | 0 |
| suite-008-01 | 78 | 0 |
| suite-009-01 | 78 | 0 |
| suite-009-02 | 78 | 0 |
| suite-009-03 | 78 | 0 |
| suite-010-01 | 78 | 0 |
| suite-011-01 | 78 | 0 |
| suite-011-02 | 78 | 0 |
| suite-012-01 | 78 | 0 |
| suite-012-02 | 78 | 0 |
| suite-012-03 | 78 | 0 |
| suite-013-01 | 78 | 0 |
| suite-013-02 | 78 | 0 |
| suite-014-01 | 78 | 0 |
| suite-015-01 | 78 | 0 |
| suite-016-01 | 78 | 0 |
| suite-017-01 | 78 | 0 |
| suite-018-01 | 78 | 0 |
| suite-018-02 | 78 | 0 |
| suite-019-01 | 78 | 0 |
| suite-019-02 | 78 | 0 |
| suite-020-01 | 78 | 0 |
| suite-021-01 | 78 | 0 |
| suite-021-02 | 78 | 0 |
| suite-021-03 | 78 | 0 |
| suite-022-01 | 78 | 0 |
| suite-022-02 | 78 | 0 |
| suite-022-03 | 78 | 0 |
| suite-022-04 | 78 | 0 |
| suite-023-01 | 78 | 0 |
| suite-023-02 | 78 | 0 |
| suite-024-01 | 78 | 0 |
| suite-025-01 | 78 | 0 |
| suite-026-01 | 78 | 0 |
| suite-027-01 | 78 | 0 |
| suite-027-02 | 78 | 0 |
| suite-028-01 | 78 | 0 |
| suite-028-02 | 78 | 0 |
| suite-028-03 | 78 | 0 |
| suite-028-04 | 78 | 0 |
| suite-028-05 | 78 | 0 |
| suite-028-06 | 78 | 0 |
| suite-028-07 | 78 | 0 |
| suite-029-01 | 78 | 0 |
| suite-030-01 | 78 | 0 |
| suite-030-02 | 78 | 0 |
| suite-031-01 | 78 | 0 |
| suite-031-02 | 78 | 0 |
| suite-031-03 | 78 | 0 |
| suite-032-01 | 78 | 0 |
| suite-032-02 | 78 | 0 |
| suite-032-03 | 78 | 0 |
| suite-033-01 | 78 | 0 |
| suite-033-02 | 78 | 0 |
| suite-033-03 | 78 | 0 |
| suite-034-01 | 78 | 0 |
| suite-034-02 | 78 | 0 |
| suite-035-01 | 78 | 0 |
| suite-035-02 | 78 | 0 |
| suite-036-01 | 78 | 0 |
| suite-036-02 | 78 | 0 |
| suite-036-03 | 78 | 0 |
| suite-036-04 | 78 | 0 |
| suite-036-05 | 78 | 0 |
| suite-037-01 | 78 | 0 |
| suite-038-01 | 78 | 0 |
| suite-038-02 | 78 | 0 |
| suite-038-03 | 78 | 0 |
| suite-038-04 | 78 | 0 |
| suite-038-05 | 78 | 0 |
| suite-038-06 | 78 | 0 |
| suite-039-01 | 78 | 0 |
| suite-039-02 | 78 | 0 |
| suite-040-01 | 78 | 0 |
| suite-041-01 | 78 | 0 |
| suite-042-01 | 78 | 0 |
| suite-043-01 | 78 | 0 |
| suite-044-01 | 78 | 0 |
| suite-045-01 | 78 | 0 |
| suite-046-01 | 78 | 0 |
| suite-047-01 | 78 | 0 |
| suite-048-01 | 78 | 0 |
| suite-048-02 | 78 | 0 |
| suite-049-01 | 78 | 0 |
| suite-050-01 | 78 | 0 |
| suite-051-01 | 78 | 0 |
| suite-052-01 | 78 | 0 |
| suite-053-01 | 78 | 0 |
| suite-054-01 | 78 | 0 |
| suite-055-01 | 78 | 0 |
| suite-056-01 | 78 | 0 |
| suite-057-01 | 78 | 0 |
| suite-058-01 | 78 | 0 |
| suite-059-01 | 78 | 0 |
| suite-059-02 | 78 | 0 |
| suite-060-01 | 78 | 0 |
| suite-061-01 | 78 | 0 |
| suite-062-01 | 78 | 0 |
| suite-062-02 | 78 | 0 |
| suite-063-01 | 78 | 0 |
| suite-063-02 | 78 | 0 |
| suite-064-01 | 78 | 0 |
| suite-065-01 | 78 | 0 |
| suite-066-01 | 78 | 0 |
| suite-067-01 | 78 | 0 |
| suite-068-01 | 78 | 0 |
| suite-069-01 | 78 | 0 |
| suite-070-01 | 78 | 0 |
| suite-071-01 | 78 | 0 |
| suite-072-01 | 78 | 0 |
| suite-073-01 | 78 | 0 |
| suite-074-01 | 78 | 0 |
| suite-074-02 | 78 | 0 |
| suite-075-01 | 78 | 0 |
| suite-076-01 | 78 | 0 |
| suite-077-01 | 78 | 0 |
| suite-077-02 | 78 | 0 |
| suite-078-01 | 78 | 0 |
| suite-079-01 | 78 | 0 |
| suite-080-01 | 78 | 0 |
| suite-081-01 | 78 | 0 |
| suite-082-01 | 78 | 0 |
| suite-083-01 | 78 | 0 |
| suite-083-02 | 78 | 0 |
| suite-084-01 | 78 | 0 |
| suite-084-02 | 78 | 0 |
| suite-084-03 | 78 | 0 |
| suite-084-04 | 78 | 0 |
| suite-084-05 | 78 | 0 |
| suite-084-06 | 78 | 0 |
| suite-084-07 | 78 | 0 |
| suite-084-08 | 78 | 0 |
| suite-084-09 | 78 | 0 |
| suite-084-10 | 78 | 0 |
| suite-084-11 | 78 | 0 |
| suite-084-12 | 78 | 0 |
| suite-084-13 | 78 | 0 |
| suite-084-14 | 78 | 0 |
| suite-084-15 | 78 | 0 |
| suite-084-16 | 78 | 0 |
| suite-084-17 | 78 | 0 |
| suite-084-18 | 78 | 0 |
| suite-084-19 | 78 | 0 |
| suite-084-20 | 78 | 0 |
| suite-084-21 | 78 | 0 |
| suite-084-22 | 78 | 0 |
| suite-084-23 | 78 | 0 |
| suite-084-24 | 78 | 0 |
| suite-084-25 | 78 | 0 |
| suite-084-26 | 78 | 0 |
| suite-084-27 | 78 | 0 |
| suite-084-28 | 78 | 0 |
| suite-084-29 | 78 | 0 |
| suite-084-30 | 78 | 0 |
| suite-084-31 | 78 | 0 |
| suite-084-32 | 78 | 0 |
| suite-084-33 | 78 | 0 |
| suite-084-34 | 78 | 0 |
| suite-084-35 | 78 | 0 |
| suite-084-36 | 78 | 0 |
| suite-085-01 | 78 | 0 |
| suite-085-02 | 78 | 0 |
| suite-086-01 | 78 | 0 |
| suite-086-02 | 78 | 0 |
| suite-087-01 | 78 | 0 |
| suite-088-01 | 78 | 0 |
| suite-089-01 | 78 | 0 |
| suite-090-01 | 78 | 0 |
| suite-091-01 | 78 | 0 |
| suite-091-02 | 78 | 0 |
| suite-091-03 | 78 | 0 |
| suite-091-04 | 78 | 0 |
| suite-091-05 | 78 | 0 |
| suite-091-06 | 78 | 0 |
| suite-091-07 | 78 | 0 |
| suite-092-01 | 78 | 0 |
| suite-092-02 | 78 | 0 |
| suite-092-03 | 78 | 0 |
| suite-092-04 | 78 | 0 |
| suite-093-01 | 78 | 0 |
| suite-093-02 | 78 | 0 |
| suite-093-03 | 78 | 0 |
| suite-093-04 | 78 | 0 |
| suite-093-05 | 78 | 0 |
| suite-093-06 | 78 | 0 |
| suite-093-07 | 78 | 0 |
| suite-093-08 | 78 | 0 |
| suite-093-09 | 78 | 0 |
| suite-093-10 | 78 | 0 |
| suite-094-01 | 78 | 0 |
| suite-095-01 | 78 | 0 |
| suite-095-02 | 78 | 0 |
| suite-095-03 | 78 | 0 |
| suite-095-04 | 78 | 0 |
| suite-095-05 | 78 | 0 |
| suite-095-06 | 78 | 0 |
| suite-095-07 | 78 | 0 |
| suite-095-08 | 78 | 0 |
| suite-096-01 | 78 | 0 |
| suite-096-02 | 78 | 0 |
| suite-096-03 | 78 | 0 |
| suite-096-04 | 78 | 0 |
| suite-096-05 | 78 | 0 |
| suite-096-06 | 78 | 0 |
| suite-097-01 | 78 | 0 |
| suite-098-01 | 78 | 0 |
| suite-099-01 | 78 | 0 |
| suite-100-01 | 78 | 0 |
| suite-101-01 | 78 | 0 |
| suite-101-02 | 78 | 0 |
| suite-101-03 | 78 | 0 |
| suite-101-04 | 78 | 0 |
| suite-101-05 | 78 | 0 |
| suite-101-06 | 78 | 0 |
| suite-101-07 | 78 | 0 |
| suite-101-08 | 78 | 0 |
| suite-101-09 | 78 | 0 |
| suite-101-10 | 78 | 0 |
| suite-101-11 | 78 | 0 |
| suite-102-01 | 78 | 0 |
| suite-103-01 | 78 | 0 |
| suite-104-01 | 78 | 0 |
| suite-105-01 | 78 | 0 |
| suite-106-01 | 78 | 0 |
| suite-107-01 | 78 | 0 |
| suite-108-01 | 78 | 0 |
| suite-109-01 | 78 | 0 |
| suite-110-01 | 78 | 0 |
| suite-111-01 | 78 | 0 |
| suite-112-01 | 78 | 0 |
| suite-113-01 | 78 | 0 |
| suite-114-01 | 78 | 0 |
| suite-115-01 | 78 | 0 |
| suite-116-01 | 78 | 0 |
| suite-116-02 | 78 | 0 |
| suite-117-01 | 78 | 0 |
| MD6 | 78 | 1 |
| MD1 | 78 | 1 |
| MD2 | 78 | 1 |
| MD3 | 78 | 1 |
| MD4 | 78 | 1 |
| MD5 | 78 | 1 |
| MD6-logit-cell-q17-2048 | 78 | 1 |
| MD6-logit-cell-q17-8192 | 78 | 1 |
| MD6-logit-cell-q17-32768 | 78 | 1 |
| MD6-logit-window-q17-0 | 78 | 1 |
| MD6-logit-window-q17-4 | 78 | 1 |
| MD6-logit-window-q17-8 | 78 | 1 |
| MD6-logit-window-q17-12 | 78 | 1 |
| MD6-logit-window-q17-16 | 78 | 1 |
| MD6-logit-window-q17-20 | 78 | 1 |
| MD6-logit-window-q17-24 | 78 | 1 |
| MD6-logit-window-q17-28 | 78 | 1 |
| MD6-logit-window-q17-32 | 78 | 1 |
| MD6-logit-window-q17-35 | 78 | 1 |
| MD6-logit-cell-q4-2048 | 78 | 1 |
| MD6-logit-cell-q4-8192 | 78 | 1 |
| MD6-logit-window-q4-0 | 78 | 1 |
| MD6-logit-window-q4-4 | 78 | 1 |
| MD6-logit-window-q4-8 | 78 | 1 |
| MD6-logit-window-q4-12 | 78 | 1 |
| MD6-logit-window-q4-16 | 78 | 1 |
| MD6-logit-window-q4-20 | 78 | 1 |
| MD6-logit-window-q4-24 | 78 | 1 |
| MD6-logit-window-q4-28 | 78 | 1 |
| MD6-logit-window-q4-32 | 78 | 1 |
| MD6-logit-window-q4-35 | 78 | 1 |
