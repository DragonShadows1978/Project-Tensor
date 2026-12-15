# ENG8H-REV2 — RED

**H01 still has a wrong-result path.** A valid empty host query can leave one stale INT4 key marked valid after a device mismatch. The next ordinary attention call can return about 0.119203 instead of 0.268941. This is a residual from E, inferred from source. F also introduces new refusals on previously served inputs.

Reviewed `447e27d37` → `9ad4fec22` with the post-round rulings. Source locations below use F. Receipt basenames refer to `artifacts/eng8h_f1/` unless qualified.

## H01–H13

| ID | Verdict | File and evidence |
|---|---|---|
| H01 | PARTLY FIXED | kernels.cu:8497–8501,8315–8317. All five operands listed, but an empty host q escapes before rewind. GHF_CPU_GATES.json:353–389 confirms the nonempty case. |
| H02 | FIXED | kernels.cu:6129–6131,719–725. Nonempty other reaches float dispatch first. GHF_CPU_GATES.json:220–242 matches B. |
| H03 | PARTLY FIXED | autograd.cpp:90–96. Rank 9 restored byte for byte at GHF_CPU_GATES.json:244–251. Empty contributions still break ordering or message parity. |
| H04 | FIXED | kernels.cu:6033–6053. Host range validation stays first. CUDA index checks precede scratch. GHF_CPU_GATES.json:29–60,252–283. |
| H05 | FIXED | kernels.cu:4984,5443,5703. All three guards precede attribute changes. GHF_CPU_GATES.json:61–128. |
| H06 | PARTLY FIXED | kernels.cu:3096–3100,3893–3904 and ops.cpp:1179–1183. Named cases pass at GHF_CPU_GATES.json:129–215. The backward guard also rejects unused operands. |
| H07 | PARTLY FIXED | autograd.cpp:225,241–243,261–269. GHF_CPU_GATES.json:390–483 covers native rollback. Omitted leaves and Python callback refusals escape. |
| H08 | FIXED | gpu/gh5_F/RESULT.json:977–1058. Both lead-run GH5 rows identify the host side and record zero calls. |
| H09 | FIXED | eng8h_gh0_lint.py:249–297. All 29 misplaced locations corrected, including GH0_LINT_F.json:128,1769,2684. |
| H10 | FIXED | test_bwdf2_fixes.py:259–266,295–307. Exactly 19 registered row IDs, other preflights retain B. |
| H11 | FIXED | test_eng6_operand_contracts.py:135–158. All 22 registered keys require an integer zero for the guard exception. Missing counts fail. |
| H12 | FIXED | GHF_CPU_GATES.json:954–965. Refused host scale_ parameter has equal bytes and revision. |
| H13 | FIXED | core.h:730–733. Explanatory comment removed. |

## Findings by severity

| ID | Severity | File and line | Finding |
|---|---|---|---|
| R2-01 | BLOCKING | kernels.cu:8498 | Empty host q still permits stale-key reuse after device mismatch. |
| R2-02 | MAJOR | kernels.cu:8497 | The profiler refuses an all-host zero-row call B and E served. |
| R2-03 | MAJOR | kernels.cu:3893 | Zero query rows need only output fills, yet F rejects host k. |
| R2-04 | MAJOR | kernels.cu:3893 | The dk product changes the pre-call overflow error. |
| R2-05 | MAJOR | ops.cpp:1371 | A host onehot masks reduction output byte overflow. |
| R2-06 | MAJOR | autograd.cpp:90 | Empty CUDA g can launch a reduction before the host gradient refusal. |
| R2-07 | MAJOR | autograd.cpp:94 | Host broadcast accumulation changes the refusal to `reduce: out`. |
| R2-08 | MAJOR | autograd.cpp:243 | Closures write leaves absent from the snapshot. |
| R2-09 | MAJOR | autograd.cpp:261 | A storage refusal inside a Python VJP bypasses typed rollback. |
| R2-10 | MAJOR | MULTI_CALL_CENSUS.json:1538 | INTn selection is wrong and call orders are incomplete. |
| R2-11 | MINOR | eng8h_gh0_lint.py:324 | File-independent line matching can approve unrelated edits. |

## Answers to questions 1–7

1. **Profiler.** The check lists q, k, v, codes and scales before either rewind. A typed storage refusal leaves the workspace untouched. A valid CPU q[1,1,0,2] with CUDA K,V passes the empty exemption, changes valid_rows from 0 to 1, then fails device equality. The next append skips row 0 (kernels.cu:177–180,8279–8296,8315–8324,8497–8512).
2. **Precedence.** All 16 registered comparisons match B byte for byte. The census misses constructor checks for dk and the cross-entropy reduction, and a mixed backward path (PRECEDENCE_CENSUS.json:108–116,152–168).
3. **Ordering.** The named GEMV, split-K, embedding and masked-fill paths are early enough. The universal claim fails at autograd.cpp:90–96. A CUDA [0] contribution reduces to [1] before refusal. Several checks run without a consuming call. Of 46 observed entries, 37 give counts without order (MULTI_CALL_CENSUS.json:22,1088,1538).
4. **Rollback.** Native accumulation replaces the array via ew_binary, so the old handle suffices for that path (autograd.cpp:94–96, kernels.cu:1382–1397). It cannot undo an actual in-place write. Frozen leaves and Python callback refusals can escape. The snapshot copies shape metadata and retains old device buffers until exit. Ordinary exception cleanup is unchanged, but extra retention can cause an earlier allocation failure and partial progress (core.h:116–120, autograd.cpp:241–269).
5. **H08–H13.** Fixed within the evidence above. Both mixed GH5 receipts are now available. The rebase checks match the registered ID sets. The lint’s location correction is sound despite the separate diff-classification issue.
6. **Regressions.** F changes two served results to refusals, including the zero-CUDA profile. It also changes two overflow messages and a reduction refusal outside the accepted changes (R2-02–05, R2-07).
7. **New defects.** R2-02–07 identify product regressions. R2-01, R2-08 and R2-09 are unresolved guarantees. R2-10 and R2-11 concern evidence. I found no new abort, out-of-range access or CUDA error slot left set in the diff.

## Probe commands and exits

No engine probe ran. L58 forbids importing a file with a visibility hit. The pinned F extension matched. The source hit at bwd_selftest.cpp:148 reads the variable. I found no evidence of an override there. No GPU work or suite ran.

The following checks ran with `TMPDIR=/tmp/eng8hrev2_scratch/`, `CUDA_VISIBLE_DEVICES=99`, `PYTHONDONTWRITEBYTECODE=1` and `timeout 120s nice -n 19 bash -c`.

- `command grep -rn --exclude=test_eng8h_host_guard.py --exclude-dir=support 'CUDA_VISIBLE_DEVICES' tensor_cuda/tensor_cuda tensor_cuda/tests | cut -d: -f1 | sort -u | wc -l` exited 0. Output was 22 test files, no package source hits. Exclusions honor L74.
- `command grep -rl 'CUDA_VISIBLE_DEVICES' tensor_cuda/build-eng8h/F/pkg/tensor_cuda` exited 0. Only `_tensor_cuda.cpython-312-x86_64-linux-gnu.so` matched.
- `sha256sum tensor_cuda/build-eng8h/F/pkg/tensor_cuda/*.so` exited 0. Output was `6a849045bfd09b7f11f415506a5668a0633c741af62b628116ea3489ce33adef`.

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, supplied instructions, `orders/{ENG8H_F1_REV1_FIXES,ENG8H_HOST_OPERAND_GUARD}.md`, `artifacts/eng8h_rev1/findings.json`, `artifacts/eng8h/{INTENDED_CHANGES,GH0_LINT}.json`.
- `artifacts/eng8h_f1/{PRECEDENCE_CENSUS,MULTI_CALL_CENSUS,GHF_CPU_GATES,GH0_LINT_F,INTENDED_CHANGES,GHF7_CPU99_COMPARE,GHF7_CPUEMPTY_COMPARE,MUTANTS,MUTANT_RESULTS,GPU_LINES}.json`.
- `artifacts/eng8h_f1/gpu/gh5_F/{RESULT,row_C.matmul_mixed_0,row_C.matmul_mixed_1}.json`.
- `tensor_cuda/src/{autograd.cpp,bindings.cpp,bwd_selftest.cpp,kernels.cu,ops.cpp,matmul.cu,apa_sp1_1.cuh,apa_sp2.cuh,conv.cu,gemm_apa.cu}`, `tensor_cuda/include/tc/{core,autograd}.h`, `tensor_cuda/tensor_cuda/{__init__,functional,nn,optim,quant,apa_packed,apa_sp2}.py`.
- `scripts/eng8h_gh0_lint.py`, `tensor_cuda/tests/{test_bwdf2_fixes,test_eng6_operand_contracts}.py`. Search-only coverage included the package and source trees, permitted tests and F package. No excluded files opened.

## Evidence and limits

The following producing paths are source inferences from the specified E-to-F diff and the surrounding unchanged calls. B behavior on unregistered inputs is inferred from the validation and launch code shared by E and F. No new runtime result is claimed. I applied the rollback ruling in place of the original pre-check clause. I allowed post-first-call validations to lose precedence and the two specified message changes. The zero-call and unused-operand examples below do not depend on those allowances.

### R2-01 — BLOCKING — `tensor_cuda/src/kernels.cu:8498`

H01 residual. An empty host query can still revive stale keys after a device mismatch.

Use FP32 B=H=KVH=1, D=2, VD=1, S=2. Create a CUDA workspace on K=[[1,0],[3,0]], replace K with [[2,0],[3,0]] and reset. Profile with CPU q[1,1,0,2], CUDA K and V=[1,0], append_rows=1, warmup=0, repeats=1. Catch "apa_selective_int4 device mismatch". Retry ordinary fused attention with CUDA q=[1,0], scale=1 and zthr=0 on this workspace.

Source reasoning. bindings.cpp:2532-2543, kernels.cu:177-180,8497-8512,8315-8324. L=0 is valid. The guard skips q, valid_rows goes from 0 to 1 before the device error. Append at 8279-8296 now starts at row 1. Row 0 keeps scale 1/7 instead of 2/7 (6872-6894). At 7047-7049,7082-7090,7100-7140 the lower score stays bulk, giving about 0.119203 instead of 0.268941. Same refusal class as H01, no shape error or empty read. GHF_CPU_GATES.json:353-389 covers nonempty q only. This residual predates F.

### R2-02 — MAJOR — `tensor_cuda/src/kernels.cu:8497`

The profiler now rejects an all-host zero-row call B and E served without device work.

Use the same geometry as R2-01 but all q,k,v on CPU, L=0, and a CUDA workspace already at valid_rows=1 with capacity 2. Set append_rows=1, warmup=0, repeats=1.

Source reasoning. __init__.py:1246-1254 and bindings.cpp:2532-2543 forward this input. In B/E all three devices match, rewind writes 1 again, the empty output allocates no bytes (256-257) and 8350-8351 returns before the workspace check, timer or pack. Stage times stay zero. F raises "apa_int4_profile: k must be a CUDA tensor (got host storage)". The accepted rename covers existing refusals only.

### R2-03 — MAJOR — `tensor_cuda/src/kernels.cu:3893`

H06 residual. Attention backward rejects unused inputs on the fills-only path.

Call tc.apa_selective_bwd with FP32 CUDA q,dO[1,1,0,1], CUDA lse,thr[1,1,0], CPU k[1,1,1,1] and CUDA kq,v[1,1,1,1].

Source reasoning. bindings.cpp:2628-2638 calls the bare entry. At kernels.cu:3884-3904,3925 E returns empty dq and zero dk,dv. Only output storage reaches the two fills. There is no kernel because rows=0. F raises "apa_selective_bwd: k must be a CUDA tensor (got host storage)". MULTI_CALL_CENSUS.json:1027-1035 assumes one launch.

### R2-04 — MAJOR — `tensor_cuda/src/kernels.cu:3893`

The new dk extent product can replace a zero-CUDA constructor error.

Pass FP32 empty tensors with CUDA q[33554432,1,0,256], k=kq[0,1,1073741824,256], v[33554432,1,1073741824,0], dO[33554432,1,0,0], lse=thr[33554432,1,0] to the bare backward entry. Use empty reshapes. No huge allocation is needed.

Source reasoning. bindings.cpp:1989,2631 and kernels.cu:81-88,119-124,651-685,1153-1158,3884-3896. The bare entry does not compare k batch. dq is empty. B/E raise "NDArray: byte size overflows int64 for shape [33554432, 1, 1073741824, 256] and dtype float32 (nonzero extents count next to zero)" before allocating dk. F forms 2^63 first and raises "numel_of: the element count of a shape overflows int64". PRECEDENCE_CENSUS.json:164-168 omits this validation.

### R2-05 — MAJOR — `tensor_cuda/src/ops.cpp:1371`

The cross-entropy check can mask a zero-CUDA reduction validation.

Reshape a CUDA FP32 empty vector to [2305843009213693952,0] and call tc._C.cross_entropy with FP32 CPU onehot[1,1].

Source reasoning. bindings.cpp:1989,2359, ops.cpp:1097-1102,1360-1374, kernels.cu:81-98,651-685,1153-1158,1575-1609. The zero makes reshape legal, strides fit, reduce_max needs [2305843009213693952,1]. B/E raise "NDArray: byte size overflows int64 for shape [2305843009213693952, 1] and dtype float32 (nonzero extents count next to zero)" before a call. F sees positive rows and last extent zero, then raises "ew_binary: a must be a CUDA tensor (got host storage)". PRECEDENCE_CENSUS.json:152-162 misses it.

### R2-06 — MAJOR — `tensor_cuda/src/autograd.cpp:90`

An empty CUDA contribution can launch a reduction before the host gradient refusal.

Seed a CPU FP32 trainable b[1] with b.backward(). Use trainable CUDA FP32 a[0]. Call (a+b).backward().

Source reasoning. bindings.cpp:1987,2077, ops.cpp:58-63, kernels.cu:1199-1201,1382-1384,906,1045. Forward and seed are empty on CUDA. In b.accumulate_grad, g.numel()==0 disables the hoist. At 1673-1676 reducing [0] to [1] produces one CUDA output and launches at 1629-1635 before autograd.cpp:96 reaches kernels.cu:1392 and refuses host a of ew_binary. E refused grad immediately. No seed argument is needed, contrary to PRECEDENCE_CENSUS.json:116. MULTI_CALL_CENSUS.json:1633-1639 misses this path.

### R2-07 — MAJOR — `tensor_cuda/src/autograd.cpp:94`

Host broadcast accumulation changes the refusal to reduce, outside the two accepted renames.

Repeat R2-06 with a[0] also on CPU and b.grad already defined on CPU.

Source reasoning. E at autograd.cpp:90 raised "accumulate_grad: grad must be a CUDA tensor (got host storage)". F at 90-96 takes reduce_to. kernels.cu:1673-1676,1629-1635 refuse "reduce: out must be a CUDA tensor (got host storage)" before ew_binary. B would launch to produce the nonempty sum. This is neither a zero-call validation restoration nor the accepted ew_binary message.

### R2-08 — MAJOR — `tensor_cuda/src/autograd.cpp:243`

H07 residual. A leaf written by a closure can be absent from the snapshot.

Use CPU FP32 a[0] and b[1], initially trainable. Form y=a+b, then set a.requires_grad=False and call y.backward(). An initially frozen a works too. Alternatively seed x2[1], attach a VJP over trainable x1,x2 returning (dy,dy), then freeze x1 before backward.

Source reasoning. bindings.cpp:1918-1921, autograd.h:78, autograd.cpp:118-120,145,184-185,225,241-243,261-265. DFS skips the disabled leaf but ops.cpp:60-62 writes a.grad unconditionally. The reduction for b refuses, leaving a defined empty grad. The VJP uses the attachment-time active mask and writes a nonempty x1.grad before x2 refuses. The catch has neither omitted leaf. GHF_CPU_GATES.json:390-483 covers stable active leaves.

### R2-09 — MAJOR — `tensor_cuda/src/autograd.cpp:261`

H07 residual. A guard raised inside a Python VJP bypasses typed rollback.

Use distinct CPU FP32 [1] tensors. Attach inner to trainable b with a fresh detached value and callback lambda dy,mask: (dy+dy,). Attach root to [trainable a,inner] with another fresh detached value and callback lambda dy,mask: (dy,dy). Call root.backward() with a.grad initially None.

Source reasoning. autograd.cpp:159-185 installs a.grad and inner.grad before visiting inner. dy+dy invokes bindings.cpp:2077, ops.cpp:59, kernels.cu:1392. The native refusal crosses Python as RuntimeError. The Python call at bindings.cpp:2773 propagates pybind11 error_already_set, not HostStorageRefusal. autograd.cpp:266-269 clears intermediates only, leaving a.grad defined. This differs from GHF4 where the callback returns successfully and native accumulation then refuses. Binding behavior inferred, not runtime-probed.

### R2-10 — MAJOR — `artifacts/eng8h_f1/MULTI_CALL_CENSUS.json:1538`

R-HF3 path and call-order census is incomplete and misstates INTn selection.

Choose INTn FP32 x[1,16385], bits=2, group_size=5, packed uint8[1,4097], scales fp16[1,3277] and empty zeros. Also consider valid attention backward variant f with B=H=KVH=L=S=1, D=VD=64.

Source reasoning. kernels.cu:5236-5267,5435-5451 selects GEMV and the attribute call for 65540 bytes even though neither K nor group is divisible by eight, contrary to MULTI_CALL_CENSUS.json:1522,1538. ops.cpp:1484-1485 and kernels.cu:4181-4207 select two launches for f, missing from 1082-1089. 37 of 46 observed entries substitute unordered counts for order, e.g. line 22. See also R2-03 and R2-06. This is an evidence gap, not an INTn launch defect.

### R2-11 — MINOR — `scripts/eng8h_gh0_lint.py:324`

The new global line allowlist accepts unrelated product edits.

An added standalone throw; inside an unrelated function, for instance just inside Tensor::backward() at autograd.cpp:203, would be categorized as rollback. No line removal or added CUDA statement is needed.

Source reasoning. At scripts/eng8h_gh0_lint.py:323-327,365-383,439-447 matching ignores file, function and multiplicity. A bare rethrow outside an active exception would terminate the process but create no lint failure. This is a false-pass scenario only. The reviewed diff has no such stray throw.

## GH0 location reconciliation

E statement site → corrected F guard line, excluding pure source shifts.

apa_sp1_1.cuh:172 → 171, apa_sp1_1.cuh:218 → 217, kernels.cu:1821 → 1820, kernels.cu:3105 → 3107, kernels.cu:3115 → 3117, kernels.cu:3503 → 3505, kernels.cu:4192 → 4197, kernels.cu:4201 → 4206, kernels.cu:4412 → 4417, kernels.cu:4557 → 4562, kernels.cu:4716 → 4721, kernels.cu:5723 → 5731, kernels.cu:6041 → 6052, kernels.cu:6072 → 6083, kernels.cu:6679 → 6691, kernels.cu:7515 → 7527, kernels.cu:7523 → 7535, kernels.cu:7537 → 7549, kernels.cu:7552 → 7564, kernels.cu:8403 → 8415, kernels.cu:8638 → 8651, kernels.cu:8649 → 8662, kernels.cu:8668 → 8682, kernels.cu:8676 → 8690, kernels.cu:8684 → 8698, kernels.cu:8916 → 8930, kernels.cu:10017 → 10031, kernels.cu:1050 → 1048, kernels.cu:6123 → 6135.

## Receipt reconciliation

- **Profile.** GHF3 records E changing valid_rows from 0 to 1 and F keeping 0 with no counted work. The next and fresh runs enter at 0 and finish at 2 with matching call counts. No per-buffer hashes, full input comparison or numerical retry appear in GHF3. For an actual HostStorageRefusal at 8498, unchanged bytes follow from the absence of any earlier store or launch. Without a rewind, the normal implementation handles device equality, workspace checks and packing at kernels.cu:8315–8317,8363–8372,8388–8396. R2-01 is a device mismatch on valid geometry. No operand reads from empty storage are required.
- **Ordering.** GHF_CPU_GATES.json:8–27,215–216 reports 123 GH1 refusals, 201 named GH2 refusals and 11 variants without a failure. Lines 217–352 have the same 16 row names as PRECEDENCE_CENSUS.json and identical B and F message strings, plus 70 equal NO/HOST/REF cases. Lines 977–982 report 2,486 matched B no-work rows. These are finite samples. The work list omits allocation, so embedding scratch order also depends on source at kernels.cu:5981–6003,6040–6045. A host index read is permitted, empty idx returns early, and zero width with device idx only passes idx to the validation launch.
- **Path selection.** Split-K is selected at kernels.cu:3170–3178,3484–3492. Checks at 3096–3098 follow part validation and private allocations, preserve stats/split/merge operand order and precede the first launch. Masked fill checks broadcast and rank, then nonempty CUDA float fill eligibility (ops.cpp:1164–1183, kernels.cu:903–919,1812–1835). GEMV checks are inside the selected dtype and shared-memory branch at 4975–4992,5435–5451,5695–5711. The attribute call requires more than 48 KiB and at most 96 KiB. The smaller path still launches. The expert entry shares the MXFP4 launcher. For axpy_, an empty other skips scalar dispatch, and the existing shape test prevents a nonempty destination then. The normal cross-entropy reduction gate matches rank, dtype and grid but misses the output byte bound. The accumulation census also misses the axes-empty clone at kernels.cu:1675 when shapes differ.
- **Rollback cost.** NDArray holds a shared Storage and a vector shape (core.h:48,114–120). The loop walks the DFS order and copies the shape and handle for each leaf. No device copy, synchronization or extra launch is issued by the snapshot. A second backward on many large CUDA leaves keeps the old buffers alive as replacements are allocated. E could release each old buffer at assignment. Under memory pressure, F can fail a later allocation with earlier leaf updates still installed. This is a lifetime inference, not a measured OOM. The same non-refusal at the same step still takes the old catch-all cleanup. BackwardLane releases its flag on unwind (autograd.cpp:31–49). Consumed callbacks remain consumed as documented (bindings.cpp:2805–2811).
- **Aliasing.** Normal reduce_to clones equal shapes and sum returns a new array otherwise (kernels.cu:1659–1676). Addition allocates fresh output. No built-in in-place gradient accumulation was found. True writes through a shared alias would persist, including a revision bump via a retained gradient handle (bindings.cpp:144–146,1973–1986, core.h:133–136). Arbitrary user side effects are outside the native accumulation evidence.
- **Rebases and lint.** Parsed the two constant sets without importing tests. Their symmetric differences with the parameter IDs in artifacts/eng8h/INTENDED_CHANGES.json:10–31,98–121 are empty. The guard-specific ENG6 branch rejects missing, Boolean and nonzero counts. A failed match still compares all five B fields, so a guard message with missing count cannot pass. Exact B records retain the old equality route. The excluded counter implementation was not audited. The GH0 statements match E in order and text across 246 rows. For 145 guarded and two hand-mapped rows each reported location contains a guard. Of those 147, 117 are one line before, 19 inline, nine cover conditionals or branches, and two map to ops.cpp:839. The other 92 exclusions and seven internal buffers carry no guard claim.
- **Comparisons and mutants.** Both GHF7 comparisons at lines 5–29,145–152 report 6,335 E and 6,354 F IDs. The only differences are the 19 registered additions, passing in each lane. There are still 2,451 failures in lane 99 and 2,247 in the empty lane on each build, and both report a collection error for test_selector_accuracy.py. MUTANTS.json and MUTANT_RESULTS.json:29,51,85,111,147,187,234,601 agree on mHF1 through mHF8. All eight are marked killed with markers. mHF7 covers two unregistered rows and mHF8 covers 22 late refusals. Missing count behavior follows from source. The lead’s GH5 results appeared during verification. The mixed matmul rows at gpu/gh5_F/row_C.matmul_mixed_{0,1}.json:9–40 show both orders, zero calls including cuBLAS and unchanged CUDA hashes and revisions. MULTI_CALL_CENSUS.json:204–226 agrees. The existing device validation at matmul.cu:117,183 precedes the storage guard at 227. No verdict on the rest of the GPU lines.

## Package operand census

Direct callers found by source search in `tensor_cuda/src` and `tensor_cuda/tensor_cuda`. Python line numbers without a module refer to `__init__.py`. Bindings are in `bindings.cpp`.

| Reordered entry | Callers |
|---|---|
| INT4 profiler | Python 1250 → binding 2537 → kernels.cu:8489. Warmups and repeats enter impl at 8505,8511. |
| Split-K dispatch | Python 1212,1339 → bindings 2504,2609 → ordinary and sink attention at kernels.cu:3175,3489. |
| Attention backward | Python 1595 → binding 2631. Python 1602 → binding 2397 → ops.cpp:1032 training VJP. Binding 2644 and ops.cpp:1024 → variant a at ops.cpp:1480. |
| Fused INT4 and INTn | Python 1109,1152 → bindings 2375,2385 → ops.cpp:924,965. |
| MXFP4 launch | Python 1173,1182 → bindings 2389,2391 → ops.cpp:975,984 → kernels.cu:5745,5764 for ordinary and expert. |
| Embedding forward | nn.py:121 → Python 1401 → binding 2365 → ops.cpp:1421. Backward at 1426. |
| axpy_ | Binding 2708 calls the primitive directly. No other in-package caller found. |
| masked_fill | functional.py:295 and quant.py:254,302,303 → binding 2065 → ops.cpp:1164. |
| cross_entropy | nn.py:871 → Python 1424,1430 → binding 2359 → ops.cpp:1366. |
| backward_impl | optim.py:146 and binding 1987 → autograd.cpp:204. Checkpoint replay at binding 227 → autograd.cpp:208. |
| accumulate_grad | autograd.cpp:185 attached VJP, 245–246 seed, bindings.cpp:236 checkpoint, and the ops.cpp closures below. |

Direct `ops.cpp` accumulation callers by closure and line

- add 61–62, sub 68–69, mul 75–76, div 82/85, add_scalar 90, mul_scalar 94, neg 98, exp 104, log 108, sqrt 113, relu 119, sigmoid 125, tanh 131, gelu 146, gelu_exact 161, silu 170, abs 177, sin 184, cos 190, tan 196, asin 203, acos 210, atan 216, sinh 222, cosh 228, log2 234, log10 240, nan_to_num 254, reciprocal 260, clamp 269, maximum 276–277, minimum 283–284, slice 293.
- matmul 871/885/896, int4_grad 911 and intn_grad 950 for both linear forms, apa_selective_train 1025–1027/1034–1036, sum 1055, reshape 1101, transpose_last 1107, pow_scalar 1140/1143, where 1160–1161, masked_fill 1187, max 1201, min 1214, prod 1233, cumsum 1243, gather 1252, flip 1258, topk 1269, permute 1280, expand 1309, cat 1339, cast 1385, im2col 1393, col2im 1401, avg_pool2d 1408, max_pool2d 1416, embedding 1426.

## Outside scope

The nonfused INT4 and INTn entries record a dequant launch before an existing matmul device validation (MULTI_CALL_CENSUS.json:709–725,749–765). These rows are labeled storage_refusal=false. No severity assigned. ENG8H-RES1, other branches, speed, promotion and GPU execution are outside this review.

## Review record

The specified read-only git diff exited 0. Source scans and JSON comparisons were run in the foreground. The read-only checks used Python 3.12.3 with bytecode disabled. No product, test, order, ledger, changelog or repository metadata was modified. The only files written are `artifacts/eng8h_rev2/REPORT.md` and `artifacts/eng8h_rev2/findings.json`. The scratch directory is empty. Nothing was deleted or moved.

## Prior art

This review applies ENG8H-REV1 and ENG8H-F1 (Project-Tensor, 2026) to additional boundary cases. The rollback analysis uses Abrahams’ exception-safety distinction (1998, cited at autograd.cpp:235). No new algorithm was implemented or proposed.
