# APA-DS1PORT-I1 Amendment 1

**RED: SCOPE MISMATCH.** G2's copied compact controls cannot call the C8 entries. G3's copied dump covers an API absent on B, and its raw append fixture requires a diagnostic that conflicts with C1 on the registered operands. House rules §3 stops implementation at this point. The G0–G8 verdict is unscored.

Registration `d2304d40d4fc`, start `SHIM-RUN 20261201T124336Z-89658`. B is `7a21f68e`. DS1 is `60f5815d7`. The four registration hashes and seven enumerated product sources matched round one's pins. Initial free space was 85 GiB on ForgeRealm and 62 GiB on /tmp.

## Mechanism evidence

| Registered path | Receipt | Consequence |
|---|---|---|
| G2 distinct, compact EB3 and EB4 | A6 `GPU.py:108,116` passes `wc.packed` and `valid_rows=S` to the compact controls. Binding each call to B's Python declarations at `tensor_cuda/tensor_cuda/__init__.py:1785,1801` returned `TypeError: got an unexpected keyword argument 'valid_rows'`. | A1 permits routing pitched cases to strict entries. Routing either compact control there loses the registered compact reference. Removing this keyword from a compact EB3/4 call requires another adaptation kind. |
| G3 dump, both branches | A7 `COVERAGE.py:30`. With `old=True`, the tuple plus metadata returned the same unexpected-keyword error. With `old=False`, the argument count binds, but the fourth operand is a workspace. Main assigns the raw alias at `__init__.py:1746`. Its native binding takes `py::tuple packed` at `bindings.cpp:3033,3041`. Applying Python's tuple conversion to a constructor-free instance of the actual source-extracted class returned `TypeError: 'ApaSpq1Workspace' object is not iterable`. DS1's workspace-aware alias is at its `__init__.py:1417,1428`. | The compact dump has no workspace overload on B. A tuple-only positive test can exercise the main dump, but cannot establish that the copied workspace case ran. |
| G3 raw append dtype | A7b `b/CAPACITY.py:73–74` supplies fp32 K, `start=0`, `tq=True`, logical S equal to physical capacity (2560), and `w.rotation` in the rotated-keys slot. Its actual shape follows from `quant.py:75–76` and workspace initialization. The fixture supplies `[8,128,128]`. Main requires `[1,8,2560,128]`. B accepts the K dtype at `packed_launcher.cuh:9` and throws `packed TQ preparation shape` at line 82. A7b asserts the substring `pitched append requires TQ4 bf16 D128`. | Even a correctly bound strict append must preserve B's earlier shape refusal on this multiply invalid input. Changing the assertion, substituting a prepared-row tensor, or reordering these checks needs a ruling. |
| G3 raw prepare boundary | A7b `b/CAPACITY.py:72` uses physical capacity 2560, start 2560, and requested S 2561. B's compact projection has zero new rows and throws `prepare geometry/rotation` at `packed_launcher.cuh:49–51`. The descriptor asserts `S exceeds capacity`. | The lead should specify whether C1 evaluates this span using physical capacity or requested S before the capacity refusal. The append collision above has identical physical and logical lengths. |
| G2 explicit carry | A7 `IDENTITY_COPY.py:54–60` and A6 `GPU.py:108–117` omit carry on EB3/4. Historical DS1 defaults to row, main defaults to partition, and G2 registers the same *explicit* carry. | The compact reference call needs authorization to spell out the sealed carry. A1's authorized carry addition names EB2b. |

The first two rows use CPU signature binding and Python operand inspection. The two capacity rows are source traces. The historical A7b GPU receipt `artifacts/apa_ds1_a7/b/gpu/G3-capacity-b.json:138–143` records the expected DS1 messages on module `b83523a2ec9c7f529dbd7a5816abe7faf5c77094381cf4086619b7fd01333f8d`. It is a reference for the copied assertions. No B or P device call was executed.

## Binding and copy receipts

- `BINDING_A1.json` contains 142 source rows at 141 distinct call sites, including both dump branches. On the signatures C8 preserves, 96 call shapes bind and 40 refuse. Four observer forwards have dynamic argument packs and two extracted host-helper lookups are recorded separately. Each concrete row gives its source expression, keywords, entry, signature location and result. The EB2b call at A7 `COVERAGE.py:32` binds after supplying `delta=8.1, carry="row"` in a signature-only probe.
- `COPY_DEPS.json` records 18 pinned source/dependency hashes, verified against both the DS1 commit and its source worktree. There were zero executable copies, rebindings and adaptation diffs. No assertion was edited. No L41 staged-line record exists. A Build P binding census requires an implemented P.
- The round-one concern about the copied per-token timer remains recorded below. A separate staged block driver is available under W2 once the mechanism check clears. No timing result was collected.

## Rulings, gates and disposition

| Item | Round-two disposition |
|---|---|
| C1/C3 validation order, C2 status, C5 TQ4, C6 checks, C7 binding and C8 entries | No product edits. All 49 mapped hunks remain at B. Zero applied, zero adapted this round. Design classification remains 22 applicable, 19 conflicting, 8 present. |
| C4/A1.2 pitched prepare, append, EB3 and EB4 | All four require switch to operand device and restoration on return or refusal. Implementation and device witnesses unscored for each. Existing EB3 guard and restoration are at `eb3.cuh:966,1123`, EB4 at `eb4.cuh:725,831`. Compact prepare/append remain at B per C8/A1.3. |
| G0 | Zero B/P/hook/mutant builds, module hashes, frozen manifests or wrapper dry runs. No patch. |
| G3/G7 host and G8 CPU | Zero executed cases, status controls or paired suite IDs. |
| Device lines | Unstaged. Compact, identity, distinct, MD1–MD5, prefix, tickets, status, five logit cells, twenty windows, five copy lines, sixty timing blocks and suite shards have no dry-run exits. |
| L56 and CHANGELOG | Zero of three script repairs used. No product change for the component changelog. |

**Lead decision needed.** Authorize the compact reference keyword changes, name the dump case and expected outcome for each supported compact form, and resolve the double-invalid capacity probes. The dtype probe can retain its historical expected substring if the lead seals a correctly shaped rotated-row operand, with the existing double-invalid fixture retained as a separate main-first refusal. The report records this as a decision for the lead.

**L160 file disposition.** Commit candidates this round are `artifacts/apa_ds1port_impl/{REPORT.md,LEDGER.md,BINDING_A1.json,COPY_DEPS.json}`. The two JSON receipts are ignored. Round one's receipts remain in place. The round-two audit helper is retained scratch at `/tmp/ds1port_impl_scratch/a1_preflight.py`. The shim owns `logs/apa_ds1port_impl_r2.log`. No deletes or DELETE_ME moves.

```text
 M artifacts/apa_ds1port_impl/LEDGER.md
 M artifacts/apa_ds1port_impl/REPORT.md
```

## Prior art

Python PEP 362 (2006) supplies signature binding. Project-Tensor DS1 A6/A7/A7b and P1 (2026) supply the call shapes, historical expectations and main binding contract. This round maps those existing checks to the pinned sources. It introduces no product algorithm, optimization or timing estimator.

---

## Round-one mechanism report (preserved)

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
