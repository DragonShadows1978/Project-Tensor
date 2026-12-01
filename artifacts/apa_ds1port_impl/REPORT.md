# APA-DS1PORT-I1

**RED: SCOPE MISMATCH.** The path-only copies registered in W2 cannot reach two required positive paths on the C8 API. The mechanism check stopped the round before product edits, builds and gates under house rules §3. A separate C4 decision is needed for prepare and append.

## Source receipts

Start record `SHIM-RUN 20261201T123344Z-54387`. Order `7b74225b4`, baseline `7a21f68e`, DS1 `60f5815d7`. All four registration hashes matched. The seven explicitly listed product paths matched Build B byte for byte. PREFLIGHT.json contains all eleven hashes and the full commit IDs.

| Pinned caller | Required path and observed signature-binding result |
|---|---|
| A7 IDENTITY_COPY.py:39 | Calls compact workspace append with S and k_row_stride. B __init__.py:1706 accepts only k. C8 preserves this entry. Python inspect.Signature.bind returned `TypeError: got an unexpected keyword argument 'S'`. |
| A7 COVERAGE.py:32 | Calls EB2b with diagnostics and profile and expects tensors at lines 65–68. B __init__.py:1771 requires both delta and carry. Signature binding returned `TypeError: missing a required keyword-only argument: 'delta'`. |
| A7 IDENTITY_COPY.py:38,49,54 | Compact append binds a temporary K slice. Decode receives a newly created slice. B ops.cpp:287 constructs a fresh Tensor, __init__.py:1739 checks its identity, and apa_packed.py:216–229 requires the exact source object. Retaining the final append operand would let the compact reference execute. |
| A5 DS1_GPU_RUNNER.py:254–266 and AB-1 apa_ab1_jobs.py:316 | The copied speed entry activates the copy census and synchronizes inside the token loop. G5/G6 call for a separate instrumented replay and a whole-block timing driver with synchronization outside the timed token loop. |

These are source and signature-binding receipts. The diagnostic strings above came from inspect.Signature.bind on the pinned signatures. GPU operations were never invoked. The immutable W2 instruction at orders/APA_DS1PORT_I1_IMPLEMENT.md:74 permits path rebinding. The first three witnesses require changes to API selection, keyword arguments or operand lifetime. An adapter that changes these calls also needs to be recorded as such. The lead can authorize these harness edits in an amendment with the corrected calls and expected outcomes before any gate.

## C4 per-entry evidence on B

| Compact entry | Current device differs from operand device |
|---|---|
| packed_prepare | bindings.cpp:3030 forwards directly. packed_launcher.cuh:56–58 allocates then launches on the current device. kernels.cu:188–194 allocates on the current device. There is no explicit mismatch refusal or switch and restore. |
| packed_append | bindings.cpp:3032 forwards directly. packed_launcher.cuh:12 compares operand devices to one another. Lines 84 and 88 launch on the current device and line 90 checks launch status. A zero-length append can return at line 77. There is no explicit mismatch refusal or switch and restore. |
| EB3 | eb3.cuh:965–966 locks submission and selects the operand device. Line 1123 restores the caller device. |
| EB4 | eb4.cuh:724–725 locks submission and selects the operand device. Line 831 restores the caller device. |
| Hooks _p1_test_run | bindings.cpp:3007–3008 delegates to the corresponding guarded EB3 or EB4 entry. |

The prepare/append source trace does not establish any particular outcome for a cross-device launch. The C4 alternatives given in the order do not describe either compact launcher. The lead decision needed is whether their new pitched counterparts switch and restore or refuse the mismatch.

## Implementation, gates and staging

| Item | Disposition |
|---|---|
| C1–C8 | No implementation, no product patch, no new callers. |
| Hunk map | 0 applied, 0 adapted. All 49 remain at baseline. The design map classifies 22 as applicable, 19 conflicting and 8 already present. |
| G0 | Unscored. Zero exports built, zero module hashes, zero mutants built, no frozen manifest. |
| G3 and G7 host lanes | Unscored. Zero engine tests. |
| G8 CPU | Unscored. Zero per-ID suite pairs. |
| G1–G8 device lanes | Unstaged. Zero dry runs and no exit-78 receipts. This covers compact, identity, distinct, MD1–MD5, prefix, tickets, status, five logit cells, twenty windows, five copy lines, sixty speed blocks and suite shards. |

No claim of identity, zero-copy behavior, status parity or speed follows from the preflight.

## Deviations and file disposition

An initial directory listing tried the A7b spelling apa_ds1_a7b. The pinned source is artifacts/apa_ds1_a7/b/CAPACITY.py. A similarly unsuccessful lookup for scripts/apa_triton was resolved at the DS1 root under apa_triton. No gate used either path.

- Commit candidates in artifacts/apa_ds1port_impl/ are REPORT.md, LEDGER.md, PREFLIGHT.json and INSTRUMENTS.log.
- Scratch retained at /tmp/ds1port_impl_scratch/ds1.diff is the pinned DS1 source delta used for inspection. The existing shim owns logs/apa_ds1port_impl_r1.log.
- No product, build, staged-line or CHANGELOG file was written. The CHANGELOG disposition is no product change for this order.

The final `git --no-optional-locks status --porcelain -uall` output was

```text
?? artifacts/apa_ds1port_impl/LEDGER.md
?? artifacts/apa_ds1port_impl/REPORT.md
```

The ignored-file listing separately verified INSTRUMENTS.log and PREFLIGHT.json.

## Prior art

The source inspection traces Project-Tensor DS1, P1 exact-K and P1-S3 device guards (2026). P1 cites PyTorch tensor version counters (Paszke et al., 2019). No new algorithm, optimization or statistical estimator was introduced.
