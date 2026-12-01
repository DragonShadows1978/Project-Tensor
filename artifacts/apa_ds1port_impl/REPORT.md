# APA-DS1PORT-I1 Amendment 3

**RED on C7. The G0 source cross-check, manifest seal and all 348 wrapper dry runs completed.** Build P rejected the model's incoming BF16 row at Python dispatch. The 90 model lines depending on that call are blocked for live use. Zero GPU commands reached a device. [Row dispatch](A3_ROW_DISPATCH.json) · [Sealed commands](STAGED_MANIFEST.json) · [Verbatim wrapper output and exits](DRY_RUNS.json)

Registration `af0f1b4e133e32f425ed0297bfce1484ac3cfec1`, start `SHIM-RUN 20261201T154022Z-556987`. Build B is production `7a21f68e`. Build P is the retained R3 export with product patch SHA-256 `d11dadb85802d041b61e8d680fc2df0651c28be560618654c25618b07bfe143b`. This round used the previously built modules and carried forward R3's G3/G7/G8 CPU receipts. [Product patch](PORT.patch) · [Ledger](LEDGER.md)

## C7 model row and decision needed

The copied SP and SP-tk8 decode arms now stage the incoming post-RoPE K into a distinct engine tensor and pass it as `rows` to `self.w.append_pitched`. The backing tensor, source K bytes, prefix position and registered cells are preserved in the call. Compact Build B, compact prefill and the variantB predecessor retain the original K copy and append. The changed branches are at `scripts/apa_ds1port_harness/apa_ab1_arms.py:300` and `:335`. [Adaptation diff and oracle](COPY_DEPS.public.json)

The exported method at `tensor_cuda/tensor_cuda/__init__.py:1748` takes `(self, k, *, S, k_row_stride=None, valid_rows)`. Its native pack entry accepts a compact prefill operand, validates shape `[B,H,start,D]`, then copies that operand at offset zero. The new suffix is already expected to reside in backing K when prepare reads it. On a fresh CPU interpreter the proposed call raised exactly:

```text
TypeError: ApaSpq1Workspace.append_pitched() got an unexpected keyword argument 'rows'
```

The binder accounted for all 142 historical rows. Of the current sites, 142 bound, four forward variadic observer arguments, and one refused. The seal flags five logit cells, twenty windows, five copy cells and sixty speed blocks. All 90 retain their registered expected live exit of zero. The step driver stops those live jobs before loading a model. A lead decision on a new-row operand inside the pitched engine entry is pending. Extending that contract requires matching candidate exports and refreshed receipts. [Binding census](BINDING_A1.json) · [Row-route evidence](A3_ROW_ROUTE.json)

## Refusal oracle

The two original B processes produced different raw workspace `TypeError` messages. Each contains four object addresses. Freshly collected CPU B then P produced the same masked record as both historical processes. The tuple refusal contains zero addresses and matched literally. In `scripts/apa_ds1port_compare.py:5`, the comparator replaces each `0x[0-9a-fA-F]+` in refusal message fields with `<address>` on each side. Negative controls rejected a changed type and one added space. The route metadata and output-string controls retained literal hex text. The raw messages are preserved. [Mask evidence](A3_MASK.json) · [Original B process 1](COMPACT_B_HOST_1.json) · [Original B process 2](COMPACT_B_HOST_2.json)

## Seal and disk

The seal covered 48 source files per export, all nine native modules and the four B/P interop and signal modules. Every B source matched its pinned Git blob. Every P source matched the candidate, both hooks twins matched their respective sources, the complete product patch reproduced all seven differing files from B at fuzz zero, and each mutant differed from P at exactly its registered replacement. Read-back verification matched the stored sources, receipt hashes, input digest and scripts. Manifest SHA-256 is `85ed3e37c0b99a93ddaf6e3fa03166c0ff6e931c0beb3ad32c4cef9a57bc9838`. [Source cross-check](G0_SOURCES.json) · [Manifest digest](STAGED_MANIFEST.sha256)

The seven recorded floor checks all found both volumes above 20,000,000,000 bytes. The lowest samples were 36,004,634,624 bytes on ForgeRealm and 56,831,275,008 bytes on /tmp. No waits or reclaims were needed. The gate ran with CUDA visibility empty in the 15,032,385,536-byte memory scope. [Disk samples](DISK_R4.jsonl)

## Rulings and device selection

Locations are relative to the worktree root. Device behaviors below describe the implemented path. Hardware execution is outstanding for all four entries and their wrappers.

| Ruling | Implementation and evidence boundary |
|---|---|
| C1 and C3 | `tensor_cuda/src/apa_spo/eb3.cuh:932`, `eb4.cuh:737`, `packed_launcher.cuh:120` and `:175` retain the operand checks and validate the logical descriptor before launch. The raw append checks the prepared operands before the pitched TQ4 restriction. The prepare boundary checks capacity before computing the work span. At native boundaries `require_valid_rows` compares rows with logical S. The host interposer and scalar evidence are recorded below. |
| C2 | `packed_launcher.cuh:139` and `:213` check the prepare and pack enqueue results. The workspace publishes generation and visible S after native return in `tensor_cuda/tensor_cuda/__init__.py:1783`. Failed-status prefix preservation still needs a device witness. |
| C4, prepare | `packed_launcher.cuh:135` selects the K operand device under CheckedDeviceGuard and `:140` restores the caller. Operand refusals precede that selection. |
| C4, append | `packed_launcher.cuh:208` guards prefill write and packing on K's device and `:216` restores. |
| C4, EB3 | `eb3.cuh:989` selects Q's device under main's submission lock and `:1146` restores. |
| C4, EB4 | `eb4.cuh:747` selects Q's device under main's submission lock and `:853` restores. Hooks at `tensor_cuda/src/bindings.cpp:3015` dispatch through those guarded paths. The current-device mismatch witness requires two visible CUDA devices. |
| C5 | `tensor_cuda/src/apa_spo/packed.cuh:120` addresses the visible K row by head pitch. Lines 123–124 retain the PF2 accumulation order and canonical NaN norm. The finite, nonfinite, overflow and poisoned-suffix witnesses await execution. |
| C6 | `packed_launcher.cuh:21` and `:55` check prefix and descriptor arithmetic. EB3/4 have separate head strides for the applicable operands and preserve main's ticket, arena and launch checks. CPU scalar findings cover the named helper inputs only. |
| C7 | `__init__.py:1748` checks the previous bound source and retains the physical backing object. `packed_launcher.cuh:209` copies a compact prefill once on transition. Line 214 marks the engine append. `__init__.py:1786` publishes visible S and binds the revision. The compact no-op remains on its previous path. The compiled append has no operand for an incoming model K row. See the A3.3 dispatch receipt below. |
| C8 | New native declarations start at `tensor_cuda/include/tc/ops.h:317`. Raw bindings start at `bindings.cpp:3046`, `:3049`, `:3112` and `:3136`. Public decode wrappers start at `__init__.py:1858` and `:1881`. The compact governor, EB2b, raw dump and partition defaults retain their existing interfaces. G1 numerical compatibility remains unscored. |

All 49 design hunks are accounted for. Sixteen applied at the operative lines, 24 were adapted for main, and nine retain main's implementation, including the compact EB2b Python wrapper. The final call-site inventory links the 182 baseline invocations and 24 references in the original census to the candidate source and identifies 60 strict call, definition or forwarding sites. [Hunk dispositions](HUNK_MAP_FINAL.json) · [Caller accounting](CALLERS_FINAL.json)

## Export receipts

| Export | Source files hashed | Native module SHA-256 | Source map and compile commands |
|---|---:|---|---|
| B | 48 | `91c4e84347ce6044b43d83279f6fed8db6372b14e46536fb151167d331a38ca6` | [Build receipt](BUILD_B.json) |
| P | 48 | `e0d2000cba10ccdfde08b4e48449316d1dd2b9e0ebc142a71d0e224e8d4531b2` | [Build receipt](BUILD_P.json) |
| B_hooks | 48 | `ef869b789eb0b8e0c20286fa8b1c44f91ff4a8185d8fe5b5b29e7bc4f8fe303f` | [Build receipt](BUILD_B_hooks.json) |
| P_hooks | 48 | `560ad524877ed442479079fc89c177ad36b237d9f7d85495813297ef61dddd5f` | [Build receipt](BUILD_P_hooks.json) |
| MD1 | 48 | `621abbb7a916cea0478ab6b46dc5ebd481c3cf4120b2164c0d5c7eb69d672b04` | [Build receipt](BUILD_MD1.json) |
| MD2 | 48 | `c6a25c5a4d133523b444c1f1fbe57ca6749e84cb107d7b73ae067ce0e3bc47af` | [Build receipt](BUILD_MD2.json) |
| MD3 | 48 | `81d7b6cdf1d3f8d6e51d7dd77ff7079a515e3a7bafbed1a5365b1c09f359f5aa` | [Build receipt](BUILD_MD3.json) |
| MD4 | 48 | `ce1c4a4713397be4b33da3707ba0270dd135081519793c934ca7db6956e5414b` | [Build receipt](BUILD_MD4.json) |
| MD5 | 48 | `b98c806d3edb32edabd458b9a3436e82b41c6349ec7c9cb01feb78d3caf3d83a` | [Build receipt](BUILD_MD5.json) |

## Gate results

| Gate | Observed result |
|---|---|
| G0 | Nine export/source/module matches, five exact mutant edits, seven-file patch replay at fuzz zero, sealed manifest, 348/348 wrapper exits 78. Live-readiness is RED at the C7 binding. |
| G1 | The historical B/B and fresh CPU B/P dump refusals pass the A3 comparator. Device compact parity and the packed-off control remain unscored. |
| G2 | Five mutants compiled. Zero address-path kills observed. Compact/compact and compact/pitched device identity unscored. |
| G3 CPU | 18 of 18 scalar cases passed on extracted export helpers, including checked arithmetic. In the no-device operand lane, 36 paired strict/compact probes returned the expected type/message with zero intercepted CUDA calls. |
| G3 device | Unscored. Capacity walk, refusal order on valid CUDA operands, cross-device restoration and PF2 edge cases require hardware receipts. |
| G4, G5, G6 | Unscored. Zero of 25 teacher-forced logit records, five copy cells and sixty timing blocks executed. There is no measured speed ratio, owner-bar result or byte-census result. |
| G7 CPU | All 17 compact host catalogue entries recorded zero calls. The positive counter control observed three. Both exports' frozen ENG5-S test recorded four CPU passes and eleven device skips. ENG3-F3 recorded 13 passes and one skip. ENG3-host recorded 254 passes and 45 failures on both exports, all 45 from CUDA-parametrized IDs. |
| G7 device | Unscored. The inherited nine status sites and new pitched recovery line are staged. |
| G8 CPU | Paired parity on 6,232 collected IDs and 13 collection skips. Each export recorded 3,167 passes, 2,222 call failures, 15 setup errors and 828 skipped IDs. Both pytest processes exited 1. No per-ID outcome, phase, skip, xfail or error difference remains after the explicitly listed rendering differences. The 15 setup errors prevented their test bodies from running. |
| G8 device | Unscored. The sealed file-based shard list uses historical GPU IDs for modules skipped on the CPU. Its 7,013 IDs require confirmation by live collection. |

The 96 divergent failure renderings and 13 module-skip path renderings are accounted for by export paths, pytest temporary paths, and Python function addresses. Both raw phase streams are retained. This accounting applies to G8 diagnostics only. [Raw B](G8_NATIVE_B.json) · [Raw P](G8_NATIVE_P.json) · [Phase comparator](G8_CPU_COMPARISON.json) · [Outcome counts](G8_PAIR.json) · [Scalar checks](G3_SCALAR.json) · [Host B](HOST_B.json) · [Host P](HOST_P.json)

## Device staging and boundaries

The 346 R3 commands are retained. The added `recovery` command stages a real legacy-stream pack enqueue during capture on a blocking stream. It checks the error at the pack site, the committed prefix, binding and visible bytes, then retries the same workspace and compares EB3/EB4 against compact results. Its input K is preloaded. The added `device-restore` command requires two lease-visible devices and checks all four native entries. Both commands dry-ran. Device behavior is unscored. [Recovery witness](../../scripts/apa_ds1port_harness/recovery.py) · [Staged entry](../../scripts/apa_ds1port_step.py)

G8's 245 registered shards include 7,013 IDs. IDs for modules skipped during CPU collection come from the historical GPU census and require live collection confirmation. The R3 grouped variation check, compact packed-off witness, suite-write isolation, address-mutant kills, per-entry device reach and whole-model speed remain unverified. The five mutants require passing non-mutant lines, including the model and two-device lines.

## File disposition and deviations

The R4 files and their commit-for-review or scratch disposition are listed in the [R4 file inventory](FILES_R4.tsv). The [R4 Git status](L160_STATUS_R4.txt.gz) contains the full porcelain snapshot. The retained R3 build trees, temporary outputs and earlier failed attempts are covered by the [R3 inventory](FILE_INVENTORY.tsv.gz). Raw unscreened copy maps remain local. No Git writes or GPU executions occurred. Temporary patch verification used only /tmp. No file was moved to DELETE_ME. R4 recorded zero gate-repair retries. The pre-seal binding refusal is retained in the ledger. R3's earlier two G8 harness repairs and data remain in its receipts.

## Prior art

DS1 (Project-Tensor, 2026) supplies the concrete row-pitch mechanism. BLAS leading dimensions (Dongarra and colleagues, 1988/1990) and NumPy strides (Harris and colleagues, 2020) supply the logical/physical addressing distinction. PagedAttention (Kwon and colleagues, 2023) is related prior art for separating visible KV length and storage capacity. This integration uses a fixed contiguous capacity buffer. P1/P1-S3 and PF2 (2026) supply the device guard, ticket discipline and nonfinite arithmetic. PyTorch storage version counters (Paszke and colleagues, 2019) precede the exact-source revision check. The contribution here is their integration into separate pitched entry points.

The harness takes exact integer views from IEEE 754 (1985/2008), single-site mutation testing from DeMillo, Lipton and Sayward (1978), signature inspection from PEP 362 (2006) and the paired bootstrap from Efron and Tibshirani (1993). The block resampling unit, seed, one-sided bound and thresholds come from the registration. External bibliographic details are unverified — lead to check the author, system and year terms above.

The A3 mask uses Python object repr and the 2026 registration's address-token rule. Recovery uses the implicit legacy-stream dependency in NVIDIA's CUDA C Programming Guide 12.6 (2024). The port-specific work is the staged retry, prefix verification and compact comparison. Disk polling and its thresholds come from A3.1. External citations are unverified — lead to check “CUDA stream capture implicit legacy stream”, “Python default object repr address”, and the author/year terms above.

## CHANGELOG

2026-12-01, APA-DS1PORT-I1 A3, registration `af0f1b4e1`. Sealed the nine-export source checks and staged commands, restricted compact refusal normalization to address tokens, and staged recovery and two-device witnesses. The model harness now supplies incoming K to the pitched append. The retained P entry rejects the new operand. Implementation commit pending lead review.

## Each staged line and its observed exit

The complete argv, stdout and stderr for each row are in [DRY_RUNS.json](DRY_RUNS.json). All entries used `FORGE_GPU_DRY_RUN=1`. “Live” is the registered expected exit.

| Line | Observed dry exit | Live | Dependency |
|---|---:|---:|---|
| compact | 78 | 0 |  |
| identity | 78 | 0 |  |
| distinct | 78 | 0 |  |
| prefix | 78 | 0 |  |
| tickets | 78 | 0 |  |
| status | 78 | 0 |  |
| recovery | 78 | 0 |  |
| device-restore | 78 | 0 | Two devices |
| logit-cell-q17-2048 | 78 | 0 | C7 binding |
| copy-q17-2048 | 78 | 0 | C7 binding |
| speed-q17-2048-01 | 78 | 0 | C7 binding |
| speed-q17-2048-02 | 78 | 0 | C7 binding |
| speed-q17-2048-03 | 78 | 0 | C7 binding |
| speed-q17-2048-04 | 78 | 0 | C7 binding |
| speed-q17-2048-05 | 78 | 0 | C7 binding |
| speed-q17-2048-06 | 78 | 0 | C7 binding |
| speed-q17-2048-07 | 78 | 0 | C7 binding |
| speed-q17-2048-08 | 78 | 0 | C7 binding |
| speed-q17-2048-09 | 78 | 0 | C7 binding |
| speed-q17-2048-10 | 78 | 0 | C7 binding |
| speed-q17-2048-11 | 78 | 0 | C7 binding |
| speed-q17-2048-12 | 78 | 0 | C7 binding |
| logit-cell-q17-8192 | 78 | 0 | C7 binding |
| copy-q17-8192 | 78 | 0 | C7 binding |
| speed-q17-8192-01 | 78 | 0 | C7 binding |
| speed-q17-8192-02 | 78 | 0 | C7 binding |
| speed-q17-8192-03 | 78 | 0 | C7 binding |
| speed-q17-8192-04 | 78 | 0 | C7 binding |
| speed-q17-8192-05 | 78 | 0 | C7 binding |
| speed-q17-8192-06 | 78 | 0 | C7 binding |
| speed-q17-8192-07 | 78 | 0 | C7 binding |
| speed-q17-8192-08 | 78 | 0 | C7 binding |
| speed-q17-8192-09 | 78 | 0 | C7 binding |
| speed-q17-8192-10 | 78 | 0 | C7 binding |
| speed-q17-8192-11 | 78 | 0 | C7 binding |
| speed-q17-8192-12 | 78 | 0 | C7 binding |
| logit-cell-q17-32768 | 78 | 0 | C7 binding |
| copy-q17-32768 | 78 | 0 | C7 binding |
| speed-q17-32768-01 | 78 | 0 | C7 binding |
| speed-q17-32768-02 | 78 | 0 | C7 binding |
| speed-q17-32768-03 | 78 | 0 | C7 binding |
| speed-q17-32768-04 | 78 | 0 | C7 binding |
| speed-q17-32768-05 | 78 | 0 | C7 binding |
| speed-q17-32768-06 | 78 | 0 | C7 binding |
| speed-q17-32768-07 | 78 | 0 | C7 binding |
| speed-q17-32768-08 | 78 | 0 | C7 binding |
| speed-q17-32768-09 | 78 | 0 | C7 binding |
| speed-q17-32768-10 | 78 | 0 | C7 binding |
| speed-q17-32768-11 | 78 | 0 | C7 binding |
| speed-q17-32768-12 | 78 | 0 | C7 binding |
| logit-window-q17-0 | 78 | 0 | C7 binding |
| logit-window-q17-4 | 78 | 0 | C7 binding |
| logit-window-q17-8 | 78 | 0 | C7 binding |
| logit-window-q17-12 | 78 | 0 | C7 binding |
| logit-window-q17-16 | 78 | 0 | C7 binding |
| logit-window-q17-20 | 78 | 0 | C7 binding |
| logit-window-q17-24 | 78 | 0 | C7 binding |
| logit-window-q17-28 | 78 | 0 | C7 binding |
| logit-window-q17-32 | 78 | 0 | C7 binding |
| logit-window-q17-35 | 78 | 0 | C7 binding |
| logit-cell-q4-2048 | 78 | 0 | C7 binding |
| copy-q4-2048 | 78 | 0 | C7 binding |
| speed-q4-2048-01 | 78 | 0 | C7 binding |
| speed-q4-2048-02 | 78 | 0 | C7 binding |
| speed-q4-2048-03 | 78 | 0 | C7 binding |
| speed-q4-2048-04 | 78 | 0 | C7 binding |
| speed-q4-2048-05 | 78 | 0 | C7 binding |
| speed-q4-2048-06 | 78 | 0 | C7 binding |
| speed-q4-2048-07 | 78 | 0 | C7 binding |
| speed-q4-2048-08 | 78 | 0 | C7 binding |
| speed-q4-2048-09 | 78 | 0 | C7 binding |
| speed-q4-2048-10 | 78 | 0 | C7 binding |
| speed-q4-2048-11 | 78 | 0 | C7 binding |
| speed-q4-2048-12 | 78 | 0 | C7 binding |
| logit-cell-q4-8192 | 78 | 0 | C7 binding |
| copy-q4-8192 | 78 | 0 | C7 binding |
| speed-q4-8192-01 | 78 | 0 | C7 binding |
| speed-q4-8192-02 | 78 | 0 | C7 binding |
| speed-q4-8192-03 | 78 | 0 | C7 binding |
| speed-q4-8192-04 | 78 | 0 | C7 binding |
| speed-q4-8192-05 | 78 | 0 | C7 binding |
| speed-q4-8192-06 | 78 | 0 | C7 binding |
| speed-q4-8192-07 | 78 | 0 | C7 binding |
| speed-q4-8192-08 | 78 | 0 | C7 binding |
| speed-q4-8192-09 | 78 | 0 | C7 binding |
| speed-q4-8192-10 | 78 | 0 | C7 binding |
| speed-q4-8192-11 | 78 | 0 | C7 binding |
| speed-q4-8192-12 | 78 | 0 | C7 binding |
| logit-window-q4-0 | 78 | 0 | C7 binding |
| logit-window-q4-4 | 78 | 0 | C7 binding |
| logit-window-q4-8 | 78 | 0 | C7 binding |
| logit-window-q4-12 | 78 | 0 | C7 binding |
| logit-window-q4-16 | 78 | 0 | C7 binding |
| logit-window-q4-20 | 78 | 0 | C7 binding |
| logit-window-q4-24 | 78 | 0 | C7 binding |
| logit-window-q4-28 | 78 | 0 | C7 binding |
| logit-window-q4-32 | 78 | 0 | C7 binding |
| logit-window-q4-35 | 78 | 0 | C7 binding |
| suite-000-01 | 78 | 0 |  |
| suite-001-01 | 78 | 0 |  |
| suite-002-01 | 78 | 0 |  |
| suite-003-01 | 78 | 0 |  |
| suite-004-01 | 78 | 0 |  |
| suite-005-01 | 78 | 0 |  |
| suite-005-02 | 78 | 0 |  |
| suite-006-01 | 78 | 0 |  |
| suite-006-02 | 78 | 0 |  |
| suite-007-01 | 78 | 0 |  |
| suite-008-01 | 78 | 0 |  |
| suite-009-01 | 78 | 0 |  |
| suite-009-02 | 78 | 0 |  |
| suite-009-03 | 78 | 0 |  |
| suite-010-01 | 78 | 0 |  |
| suite-011-01 | 78 | 0 |  |
| suite-011-02 | 78 | 0 |  |
| suite-012-01 | 78 | 0 |  |
| suite-012-02 | 78 | 0 |  |
| suite-012-03 | 78 | 0 |  |
| suite-013-01 | 78 | 0 |  |
| suite-013-02 | 78 | 0 |  |
| suite-014-01 | 78 | 0 |  |
| suite-015-01 | 78 | 0 |  |
| suite-016-01 | 78 | 0 |  |
| suite-017-01 | 78 | 0 |  |
| suite-018-01 | 78 | 0 |  |
| suite-018-02 | 78 | 0 |  |
| suite-019-01 | 78 | 0 |  |
| suite-019-02 | 78 | 0 |  |
| suite-020-01 | 78 | 0 |  |
| suite-021-01 | 78 | 0 |  |
| suite-021-02 | 78 | 0 |  |
| suite-021-03 | 78 | 0 |  |
| suite-022-01 | 78 | 0 |  |
| suite-022-02 | 78 | 0 |  |
| suite-022-03 | 78 | 0 |  |
| suite-022-04 | 78 | 0 |  |
| suite-023-01 | 78 | 0 |  |
| suite-023-02 | 78 | 0 |  |
| suite-024-01 | 78 | 0 |  |
| suite-025-01 | 78 | 0 |  |
| suite-026-01 | 78 | 0 |  |
| suite-027-01 | 78 | 0 |  |
| suite-027-02 | 78 | 0 |  |
| suite-028-01 | 78 | 0 |  |
| suite-028-02 | 78 | 0 |  |
| suite-028-03 | 78 | 0 |  |
| suite-028-04 | 78 | 0 |  |
| suite-028-05 | 78 | 0 |  |
| suite-028-06 | 78 | 0 |  |
| suite-028-07 | 78 | 0 |  |
| suite-029-01 | 78 | 0 |  |
| suite-030-01 | 78 | 0 |  |
| suite-030-02 | 78 | 0 |  |
| suite-031-01 | 78 | 0 |  |
| suite-031-02 | 78 | 0 |  |
| suite-031-03 | 78 | 0 |  |
| suite-032-01 | 78 | 0 |  |
| suite-032-02 | 78 | 0 |  |
| suite-032-03 | 78 | 0 |  |
| suite-033-01 | 78 | 0 |  |
| suite-033-02 | 78 | 0 |  |
| suite-033-03 | 78 | 0 |  |
| suite-034-01 | 78 | 0 |  |
| suite-034-02 | 78 | 0 |  |
| suite-035-01 | 78 | 0 |  |
| suite-035-02 | 78 | 0 |  |
| suite-036-01 | 78 | 0 |  |
| suite-036-02 | 78 | 0 |  |
| suite-036-03 | 78 | 0 |  |
| suite-036-04 | 78 | 0 |  |
| suite-036-05 | 78 | 0 |  |
| suite-037-01 | 78 | 0 |  |
| suite-038-01 | 78 | 0 |  |
| suite-038-02 | 78 | 0 |  |
| suite-038-03 | 78 | 0 |  |
| suite-038-04 | 78 | 0 |  |
| suite-038-05 | 78 | 0 |  |
| suite-038-06 | 78 | 0 |  |
| suite-039-01 | 78 | 0 |  |
| suite-039-02 | 78 | 0 |  |
| suite-040-01 | 78 | 0 |  |
| suite-041-01 | 78 | 0 |  |
| suite-042-01 | 78 | 0 |  |
| suite-043-01 | 78 | 0 |  |
| suite-044-01 | 78 | 0 |  |
| suite-045-01 | 78 | 0 |  |
| suite-046-01 | 78 | 0 |  |
| suite-047-01 | 78 | 0 |  |
| suite-048-01 | 78 | 0 |  |
| suite-048-02 | 78 | 0 |  |
| suite-049-01 | 78 | 0 |  |
| suite-050-01 | 78 | 0 |  |
| suite-051-01 | 78 | 0 |  |
| suite-052-01 | 78 | 0 |  |
| suite-053-01 | 78 | 0 |  |
| suite-054-01 | 78 | 0 |  |
| suite-055-01 | 78 | 0 |  |
| suite-056-01 | 78 | 0 |  |
| suite-057-01 | 78 | 0 |  |
| suite-058-01 | 78 | 0 |  |
| suite-059-01 | 78 | 0 |  |
| suite-059-02 | 78 | 0 |  |
| suite-060-01 | 78 | 0 |  |
| suite-061-01 | 78 | 0 |  |
| suite-062-01 | 78 | 0 |  |
| suite-062-02 | 78 | 0 |  |
| suite-063-01 | 78 | 0 |  |
| suite-063-02 | 78 | 0 |  |
| suite-064-01 | 78 | 0 |  |
| suite-065-01 | 78 | 0 |  |
| suite-066-01 | 78 | 0 |  |
| suite-067-01 | 78 | 0 |  |
| suite-068-01 | 78 | 0 |  |
| suite-069-01 | 78 | 0 |  |
| suite-070-01 | 78 | 0 |  |
| suite-071-01 | 78 | 0 |  |
| suite-072-01 | 78 | 0 |  |
| suite-073-01 | 78 | 0 |  |
| suite-074-01 | 78 | 0 |  |
| suite-074-02 | 78 | 0 |  |
| suite-075-01 | 78 | 0 |  |
| suite-076-01 | 78 | 0 |  |
| suite-077-01 | 78 | 0 |  |
| suite-077-02 | 78 | 0 |  |
| suite-078-01 | 78 | 0 |  |
| suite-079-01 | 78 | 0 |  |
| suite-080-01 | 78 | 0 |  |
| suite-081-01 | 78 | 0 |  |
| suite-082-01 | 78 | 0 |  |
| suite-083-01 | 78 | 0 |  |
| suite-083-02 | 78 | 0 |  |
| suite-084-01 | 78 | 0 |  |
| suite-084-02 | 78 | 0 |  |
| suite-084-03 | 78 | 0 |  |
| suite-084-04 | 78 | 0 |  |
| suite-084-05 | 78 | 0 |  |
| suite-084-06 | 78 | 0 |  |
| suite-084-07 | 78 | 0 |  |
| suite-084-08 | 78 | 0 |  |
| suite-084-09 | 78 | 0 |  |
| suite-084-10 | 78 | 0 |  |
| suite-084-11 | 78 | 0 |  |
| suite-084-12 | 78 | 0 |  |
| suite-084-13 | 78 | 0 |  |
| suite-084-14 | 78 | 0 |  |
| suite-084-15 | 78 | 0 |  |
| suite-084-16 | 78 | 0 |  |
| suite-084-17 | 78 | 0 |  |
| suite-084-18 | 78 | 0 |  |
| suite-084-19 | 78 | 0 |  |
| suite-084-20 | 78 | 0 |  |
| suite-084-21 | 78 | 0 |  |
| suite-084-22 | 78 | 0 |  |
| suite-084-23 | 78 | 0 |  |
| suite-084-24 | 78 | 0 |  |
| suite-084-25 | 78 | 0 |  |
| suite-084-26 | 78 | 0 |  |
| suite-084-27 | 78 | 0 |  |
| suite-084-28 | 78 | 0 |  |
| suite-084-29 | 78 | 0 |  |
| suite-084-30 | 78 | 0 |  |
| suite-084-31 | 78 | 0 |  |
| suite-084-32 | 78 | 0 |  |
| suite-084-33 | 78 | 0 |  |
| suite-084-34 | 78 | 0 |  |
| suite-084-35 | 78 | 0 |  |
| suite-084-36 | 78 | 0 |  |
| suite-085-01 | 78 | 0 |  |
| suite-085-02 | 78 | 0 |  |
| suite-086-01 | 78 | 0 |  |
| suite-086-02 | 78 | 0 |  |
| suite-087-01 | 78 | 0 |  |
| suite-088-01 | 78 | 0 |  |
| suite-089-01 | 78 | 0 |  |
| suite-090-01 | 78 | 0 |  |
| suite-091-01 | 78 | 0 |  |
| suite-091-02 | 78 | 0 |  |
| suite-091-03 | 78 | 0 |  |
| suite-091-04 | 78 | 0 |  |
| suite-091-05 | 78 | 0 |  |
| suite-091-06 | 78 | 0 |  |
| suite-091-07 | 78 | 0 |  |
| suite-092-01 | 78 | 0 |  |
| suite-092-02 | 78 | 0 |  |
| suite-092-03 | 78 | 0 |  |
| suite-092-04 | 78 | 0 |  |
| suite-093-01 | 78 | 0 |  |
| suite-093-02 | 78 | 0 |  |
| suite-093-03 | 78 | 0 |  |
| suite-093-04 | 78 | 0 |  |
| suite-093-05 | 78 | 0 |  |
| suite-093-06 | 78 | 0 |  |
| suite-093-07 | 78 | 0 |  |
| suite-093-08 | 78 | 0 |  |
| suite-093-09 | 78 | 0 |  |
| suite-093-10 | 78 | 0 |  |
| suite-094-01 | 78 | 0 |  |
| suite-095-01 | 78 | 0 |  |
| suite-095-02 | 78 | 0 |  |
| suite-095-03 | 78 | 0 |  |
| suite-095-04 | 78 | 0 |  |
| suite-095-05 | 78 | 0 |  |
| suite-095-06 | 78 | 0 |  |
| suite-095-07 | 78 | 0 |  |
| suite-095-08 | 78 | 0 |  |
| suite-096-01 | 78 | 0 |  |
| suite-096-02 | 78 | 0 |  |
| suite-096-03 | 78 | 0 |  |
| suite-096-04 | 78 | 0 |  |
| suite-096-05 | 78 | 0 |  |
| suite-096-06 | 78 | 0 |  |
| suite-097-01 | 78 | 0 |  |
| suite-098-01 | 78 | 0 |  |
| suite-099-01 | 78 | 0 |  |
| suite-100-01 | 78 | 0 |  |
| suite-101-01 | 78 | 0 |  |
| suite-101-02 | 78 | 0 |  |
| suite-101-03 | 78 | 0 |  |
| suite-101-04 | 78 | 0 |  |
| suite-101-05 | 78 | 0 |  |
| suite-101-06 | 78 | 0 |  |
| suite-101-07 | 78 | 0 |  |
| suite-101-08 | 78 | 0 |  |
| suite-101-09 | 78 | 0 |  |
| suite-101-10 | 78 | 0 |  |
| suite-101-11 | 78 | 0 |  |
| suite-102-01 | 78 | 0 |  |
| suite-103-01 | 78 | 0 |  |
| suite-104-01 | 78 | 0 |  |
| suite-105-01 | 78 | 0 |  |
| suite-106-01 | 78 | 0 |  |
| suite-107-01 | 78 | 0 |  |
| suite-108-01 | 78 | 0 |  |
| suite-109-01 | 78 | 0 |  |
| suite-110-01 | 78 | 0 |  |
| suite-111-01 | 78 | 0 |  |
| suite-112-01 | 78 | 0 |  |
| suite-113-01 | 78 | 0 |  |
| suite-114-01 | 78 | 0 |  |
| suite-115-01 | 78 | 0 |  |
| suite-116-01 | 78 | 0 |  |
| suite-116-02 | 78 | 0 |  |
| suite-117-01 | 78 | 0 |  |
| MD1 | 78 | 1 | All non-mutants |
| MD2 | 78 | 1 | All non-mutants |
| MD3 | 78 | 1 | All non-mutants |
| MD4 | 78 | 1 | All non-mutants |
| MD5 | 78 | 1 | All non-mutants |
