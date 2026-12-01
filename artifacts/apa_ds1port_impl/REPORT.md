# APA-DS1PORT-I1 Amendment 2

**RED. The port built on all nine registered exports. The CPU suite produced matched per-ID results. G0 stopped before the manifest seal and before the first dry run.** ForgeRealm had 40,622,387,200 bytes free at the stop, below the build driver's 40 GiB guard. A subsequent sample recorded 39,928,578,048 bytes, below 40 decimal GB as well. At that sample /tmp had 63,820,165,120 bytes free. The nine retained export/build trees occupy about 11 GiB and the retained /tmp scratch about 730 MiB. The seat ran with GPU visibility empty throughout. There are zero device results.

Registration `fd6b6e3a28b30313356718e2117948519f25c128`, start `SHIM-RUN 20261201T125221Z-129559`. Build B is main `7a21f68e`. The row-pitch source is DS1 `60f5815d7`. Build P uses the amendment's export with the seven-file patch applied at fuzz zero. The patch adds 370 lines and removes 56. SHA-256 is `d11dadb85802d041b61e8d680fc2df0651c28be560618654c25618b07bfe143b`. The preceding round's report remains available at the registration commit at this same report path. [Product patch](PORT.patch) · [Ledger](LEDGER.md)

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
| C7 | `__init__.py:1748` checks the previous bound source and retains the physical backing object. `packed_launcher.cuh:209` copies a compact prefill once on transition. Line 214 marks the engine append. `__init__.py:1786` publishes visible S and binds the revision. The compact no-op remains on its previous path. External revision and model-writer limitations are listed below. |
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

The two hooks twins and five single-site MD builds linked. B and P have independently built tc_signal and interop modules. G0 also requires an independent final source-map comparison, a sealed manifest and the recorded wrapper exits. Those items are outstanding.

## Harness and oracles

Eighteen executable copies have source, initial copy and adapted hashes. The copy map records file diffs, 62 call adaptations and six expectation groups. Every one of the 142 historical census rows has a disposition. The final receipt binds 143 concrete calls against the imported P module and records four variadic observers that forward intercepted argument lists. Signature binding establishes accepted argument shapes at the Python/pybind boundary. It does not execute a CUDA kernel. [Copy and oracle map](COPY_DEPS.json) · [Build P binding](BINDING_A1.json)

The compact controls supply explicit row carry for G2, omit unsupported `valid_rows`, and pass both registered raw dump forms to B. In two independent B host processes the workspace form produced `TypeError`, and the tuple with CPU operands produced main's CUDA-operand refusal. The full workspace diagnostic includes Python object addresses and differed between B processes. Exact full-message equality across processes therefore already fails on this B–B witness. No substitution of P output or relaxation of the G1 test was made. Device compact expectations still require B captures before their corresponding P calls. [B capture 1](COMPACT_B_HOST_1.json) · [B capture 2](COMPACT_B_HOST_2.json)

The pitched prepare case with capacity 2560, start 2560 and S 2561 expects `S exceeds capacity`. The raw append with invalid prepared shape and dtype expects `packed TQ preparation shape`. The dtype-only probe obtains correct prepared rows first. These expectations come from A2.2. Their device results are outstanding.

## Gate results

| Gate | Observed result |
|---|---|
| G0 | Partial. Nine builds linked. Zero of 346 draft commands dry-ran. The seal and final source-map cross-check were not reached. |
| G1 | Partial host compact oracles. Literal TypeError diagnostic differs across B processes. Packed-disabled witness and device controls remain unscored. |
| G2 | Five mutants compiled. Zero address-path kills observed. Compact/compact and compact/pitched device identity unscored. |
| G3 CPU | 18 of 18 scalar cases passed on extracted export helpers, including checked arithmetic. In the no-device operand lane, 36 paired strict/compact probes returned the expected type/message with zero intercepted CUDA calls. |
| G3 device | Unscored. Capacity walk, refusal order on valid CUDA operands, cross-device restoration and PF2 edge cases require hardware receipts. |
| G4, G5, G6 | Unscored. Zero of 25 teacher-forced logit records, five copy cells and sixty timing blocks executed. There is no measured speed ratio, owner-bar result or byte-census result. |
| G7 CPU | All 17 compact host catalogue entries recorded zero calls. The positive counter control observed three. Both exports' frozen ENG5-S test recorded four CPU passes and eleven device skips. ENG3-F3 recorded 13 passes and one skip. ENG3-host recorded 254 passes and 45 failures on both exports, all 45 from CUDA-parametrized IDs. |
| G7 device | Unscored. The nine inherited device status sites and the pitched failure seam lack hardware receipts. |
| G8 CPU | Paired parity on 6,232 collected IDs and 13 collection skips. Each export recorded 3,167 passes, 2,222 call failures, 15 setup errors and 828 skipped IDs. Both pytest processes exited 1. No per-ID outcome, phase, skip, xfail or error difference remains after the explicitly listed rendering differences. The 15 setup errors prevented their test bodies from running. |
| G8 device | Unscored. The draft file-based shard list uses historical GPU IDs for modules skipped on the CPU. Its 7,013 IDs require confirmation by live collection. |

The 96 divergent failure renderings and 13 module-skip path renderings are accounted for by export paths, pytest temporary paths, and Python function addresses. Both raw phase streams are retained. This accounting applies to G8 diagnostics only. [Raw B](G8_NATIVE_B.json) · [Raw P](G8_NATIVE_P.json) · [Phase comparator](G8_CPU_COMPARISON.json) · [Outcome counts](G8_PAIR.json) · [Scalar checks](G3_SCALAR.json) · [Host B](HOST_B.json) · [Host P](HOST_P.json)

## Staged-line disposition

The command inventory records each exact draft command and a null dry-run exit for each line. The registered expectation for a dry run is 78. There are six compact/identity/distinct/prefix/tickets/status commands, five mutants, five logit cells, twenty windows, five copy commands, sixty speed blocks and 245 prospective suite shards. The draft entry point depends on the final manifest, which does not exist. These commands are **not ready for lead execution**. [All 346 commands, expected live exits and shard membership](STAGING_AT_STOP.json)

## Deviations and remaining evidence

- The build driver uses 40 GiB for the order's 40 GB free-space stop. The volume subsequently fell below both thresholds. The stop preceded final G0 verification. No files were moved or deleted and there were no Git writes.
- Two G8 harness repairs were used. Initial nested isolation interfered with /dev/null and changed the CUDA runtime's no-device error. The final CPU traces came from the original process/device namespace, a scoped read guard and each export's own production pytest configuration. Earlier attempts and their logs are retained as diagnostic scratch. The production runner excludes the standalone selector-accuracy program from pytest collection.
- G8 establishes comparative behavior in this no-GPU environment. Inherited failures include device-required cases and export-external test fixtures. The CPU comparison separately retains every setup failure, collection skip and raw error. The targeted G7 status run from the earlier nested environment is diagnostic scratch. The four CPU status passes reported above come from the final native-environment suites.
- The C7 implementation rejects a marked external change to a bound K storage by the existing exact-K revision check. The copied model writes a new row through a torch alias before engine append. The native append marks the backing revision on success. There is no device evidence that distinguishes a write to the uncommitted suffix from an external write to the committed prefix, or that verifies correct recovery after a failed enqueue. C7 end-to-end remains open.
- Static runner work exists for compact replay, address mutants, capacity, tickets, status, logits, copy counting, timing and suite shards. Missing evidence also includes actual per-entry reach, the packed-off control, per-field nondegeneracy/sentinel auditing, and the dual-device mismatch witness. The grouped comparator's variation check does not yet establish the registered condition for each individual real field. The prefix draft records a single-device mismatch witness as unscored. It has no sealed two-device companion line. The suite draft has yet to demonstrate isolation of its file writes. The scoring implementation has no measured blocks.
- The literal compact error and the unfinished runner should be considered in any continuation. This round produced no acceptance or promotion decision.

## File disposition

The verified inventory contains 319,028 paths. Its initial compression timed out. The partial stream is retained under host/ and classified as scratch. The compressed L160 receipt contains 62,821 records from `git --no-optional-locks status --porcelain -uall`, including generated files below the nine exports. The separate inventory includes ignored receipts, logs, build products and temporary files, with a disposition per path. Product changes, scripts, the host validator source, primary gate evidence and the report are handoff candidates. Generated exports, compiled binaries, native raw traces with local paths, historical attempts and temporary files remain local for audit and public screening. [Git file list](L160_STATUS.txt.gz) · [Disposition inventory](FILE_INVENTORY.tsv.gz)

## Prior art

DS1 (Project-Tensor, 2026) supplies the concrete row-pitch mechanism. BLAS leading dimensions (Dongarra and colleagues, 1988/1990) and NumPy strides (Harris and colleagues, 2020) supply the logical/physical addressing distinction. PagedAttention (Kwon and colleagues, 2023) is related prior art for separating visible KV length and storage capacity. This integration uses a fixed contiguous capacity buffer. P1/P1-S3 and PF2 (2026) supply the device guard, ticket discipline and nonfinite arithmetic. PyTorch storage version counters (Paszke and colleagues, 2019) precede the exact-source revision check. The contribution here is their integration into separate pitched entry points.

The harness takes exact integer views from IEEE 754 (1985/2008), single-site mutation testing from DeMillo, Lipton and Sayward (1978), signature inspection from PEP 362 (2006) and the paired bootstrap from Efron and Tibshirani (1993). The block resampling unit, seed, one-sided bound and thresholds come from the registration. External bibliographic details are unverified — lead to check the author, system and year terms above.

## CHANGELOG

Added opt-in capacity-backed TQ4 prepare, append, EB3 and EB4 decode entries, including the hooks path. The candidate carries independent head pitches for K, V, VI and VS and binds a workspace to its backing K, revision and visible prefix. CPU parity, host refusal and build receipts accompany the seven-file product patch. GPU identity, zero-copy behavior and latency remain unscored.
