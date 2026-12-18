# ENG8H-REV1 — RED

**One pre-existing blocking path, seven major findings, four minor findings and one nit.** A rejected profiling call can change the next attention output from about 0.269 to 0.119. This is a source-derived example. The new guards cover the in-scope CUDA operands, but the change does not preserve every no-CUDA error.

| ID | Severity | File and line | Finding |
|---|---|---|---|
| H01 | BLOCKING | `tensor_cuda/src/kernels.cu:8486` | Rejected profiling can revive stale INT4 keys and change the next output (pre-existing). |
| H02 | MAJOR | `tensor_cuda/src/kernels.cu:6117` | The axpy_ hoist replaces a zero-CUDA dtype error. |
| H03 | MAJOR | `tensor_cuda/src/autograd.cpp:90` | The accumulation hoist replaces a zero-CUDA rank error. |
| H04 | MAJOR | `tensor_cuda/src/kernels.cu:6027` | Embedding reads host indices or initializes device scratch before refusal. |
| H05 | MAJOR | `tensor_cuda/src/kernels.cu:5696` | Large GEMV changes CUDA function settings before checking storage. |
| H06 | MAJOR | `tensor_cuda/src/kernels.cu:3114` | Some mixed calls do device work before a later refusal. |
| H07 | MAJOR | `tensor_cuda/src/autograd.cpp:92` | Backward can publish a leaf gradient before a later refusal. |
| H08 | MAJOR | `artifacts/eng8h/gpu/gh5_E/RESULT.json:277` | GH5 has no mixed matmul row. |
| H09 | MINOR | `scripts/eng8h_gh0_lint.py:297` | GH0 mislocates 28 checks and cites a macro header for another. |
| H10 | MINOR | `tensor_cuda/tests/test_bwdf2_fixes.py:287` | The shared preflight rebase can accept a spurious empty-operand refusal. |
| H11 | MINOR | `tensor_cuda/tests/test_eng6_operand_contracts.py:147` | The ENG6 rebase admits a refusal after as many CUDA calls as B. |
| H12 | MINOR | `artifacts/eng8h/R_H5_CENSUS.json:61` | The cited GH4 mixed evidence does not include scale_. |
| H13 | NIT | `tensor_cuda/include/tc/core.h:729` | The declaration comment restates the guard rule. |

## Answers

1. **Coverage.** All 147 in-scope tensor statements have operand coverage. Of these, 145 have local or branch guards and two rely on the sole caller at `ops.cpp:839-840` before cuBLAS at `:736,743`. No missing operand found. H09 affects the evidence.
2. **Placement.** No check is inside launch arguments. Checks inside dtype dispatch preserve its errors. H02–H07 show earlier refusals, reads, CUDA work or effects outside the stated allowances.
3. **Transfers.** No intended host side is refused. `kernels.cu:1020-1063` guards the device side of uploads and downloads and both sides of CUDA clones.
4. **In-place.** The native optimizers, scale_, axpy_ and ordinary workspace path cover their operands before mutation. The census misses the profiler rewind and effects across backward accumulations (H01, H07). GH4 lacks a scale_ snapshot (H12).
5. **Empty operands.** The helper skips zero elements at `kernels.cu:179`. All 2,486 recorded GH3 no-work rows match. H02 and H03 disprove general zero-CUDA equivalence.
6. **Other refusals.** I found no previously successful no-CUDA call newly refused. Two previous errors change. The new message names the primitive and operand without thread-local naming (`kernels.cu:177-180`).
7. **Consumers.** No concrete broken external caller found by grep. The report indexes package, GRM, GRAPA and Voice sites. Dynamic devices and aliases remain uncertain. Python optimizer loops can partially update a mixed list (`optim.py:54-61`).
8. **Tests and receipts.** The rebases retain the old alternatives. H10–H11 allow false passes. Raw GH6/GH7 maps show only 17 registered additions per lane. All six mutants failed their registered assertions with markers reported. mH5 changed revisions only among watched state, and mH6 left an unmatched push despite a successful follow-up. GH5 misses mixed matmul.
9. **New defects.** H02 and H03 change error precedence. I found no new wrong result, abort or out-of-range access in the diff. H01 is a pre-existing wrong-result path derived from source. No GPU reproduction was attempted.

## Probe commands and exits

No engine probe ran. L58 excludes importing a file with a visibility hit. The scoped source census found 36 hits in tests and none in package Python. The additional Build E scan matched the native module. No import exit code exists.

```sh
export TMPDIR=/tmp/eng8hrev1_scratch CUDA_VISIBLE_DEVICES=99
timeout 300 nice -n 19 grep -rn --exclude-dir=support --exclude=test_eng8h_host_guard.py --exclude=test_bwdf1_zero_extent.py --exclude=test_bwdf2_fixes.py --exclude=test_eng4_matmul.py --exclude=test_eng6_operand_contracts.py --exclude='LEDGER*' --exclude-dir=logs CUDA_VISIBLE_DEVICES tensor_cuda/tensor_cuda tensor_cuda/tests  # exit 0
timeout 300 nice -n 19 grep -rn CUDA_VISIBLE_DEVICES tensor_cuda/build-eng8h/E/pkg/tensor_cuda  # exit 0
timeout 300 nice -n 19 python3 -B -P "$TMPDIR/check.py"  # exit 0
timeout 300 nice -n 19 python3 -B -P "$TMPDIR/results.py"  # exit 0
timeout 300 nice -n 19 python3 -B -P -c 'import math;print([1/(1+math.exp(t)) for t in (2,1)])'  # exit 0
```

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/{ENG8H_HOST_OPERAND_GUARD,ENG8H_A1_RH6_RETAKE}.md`, `docs/ENG8_S0_SURVEY.md:31-167`, `artifacts/eng8_s0/CENSUS_ITEM1.json`.
- `tensor_cuda/src` and `tensor_cuda/include/tc` source scan, including all ten product diff files. Diff hunks only for `tensor_cuda/tests/test_{bwdf1_zero_extent,bwdf2_fixes,eng4_matmul,eng6_operand_contracts}.py`.
- `scripts/eng8h_{gh0_lint,gates,compare}.py` and `artifacts/eng8h/{GH0_LINT,R_H5_CENSUS,SUCCESSORS_R_H2,GH_CPU_GATES,INTENDED_CHANGES,GH6_CPU99_COMPARE,GH6_CPUEMPTY_COMPARE,MUTANTS,MUTANT_RESULTS,GPU_VERDICT,GH7_GPU_COMPARE}.json`, all 58 `gpu/*/RESULT.json` and `suite/{cpu99_B_r2,cpu99_E_r3,cpuempty_B,cpuempty_E_r3,gpu_B,gpu_E}/outcomes.json`.
- Package Python, permitted visibility matches in tests, Build E package scan and module hash. Consumer grep only in `GraftRepository/core`, `GRAPA-Native-LLM` and `Project-Voice/engine`. The report includes the file and line index.

## Prior art

ENG8 S0 and ENG3/ENG5 (Project Tensor, 2026) supplied the census and comparison patterns. I independently checked statement offsets, raw ID sets and failure paths. Thompson (1968) supplied the regular-expression search precedent, unverified — lead to check “Thompson regular expression search algorithm 1968”.

## Failure paths and evidence

### H01 · BLOCKING · `tensor_cuda/src/kernels.cu:8486`

Rejected profiling can revive stale INT4 keys and change the next output (pre-existing).

FP32, B=H=KVH=L=1, S=2, D=2, VD=1. Create a CUDA workspace from K=[[1,0],[3,0]]. Change K to [[2,0],[3,0]] and reset as documented. Call _apa_int4_profile_stages with host q=[1,0], CUDA K and V=[1,0], scale=1, zthr=0, warmup=0, repeats=1, profile_append_rows=1. Catch the device mismatch. Retry ordinary attention on CUDA with the same workspace and no further K mutation.

Source inference. __init__.py:1215-1253, bindings.cpp:2094-2104,2532-2543, kernels.cu:8465-8467,8484-8497. The profiler assigns valid_rows=1 after reset to 0, before :8302-8304 and :8358. Append at :8267-8287 packs only row 1. Row 0 still uses scale 1/7 instead of 2/7 (:6843-6881). At :7000-7075 the first score is below the mean in either case, so stays bulk. The second is exact. At :7087-7127 the first softmax weight is about 0.119203 instead of 0.268941. R_H5_CENSUS.json:36-51 starts inside impl. GH_CPU_GATES.json:1244-1250 tests the ordinary mismatch. The rewind and mismatch predate the diff. This is an R-H5 gap, not a newly introduced wrong result.

### H02 · MAJOR · `tensor_cuda/src/kernels.cu:6117`

The axpy_ hoist replaces a zero-CUDA dtype error.

Pass two nonempty CPU int64 vectors [1] to tc._C.axpy_(p,o,1.0). Equal shapes pass every shape check.

bindings.cpp:98,111-119,2708. B calls ew_scalar first at kernels.cu:6118. Host allocation and DISPATCH_FLOAT at :1399-1405,719-725 raise "op supports float32/float16/bfloat16 only" before any CUDA call. E raises "axpy_: param must be a CUDA tensor (got host storage)" at :6117. R-H1 and L10 require equality on this path.

### H03 · MAJOR · `tensor_cuda/src/autograd.cpp:90`

The accumulation hoist replaces a zero-CUDA rank error.

Make a CPU float32 leaf via tc.tensor with shape (1,)*9 and requires_grad=True. Call backward twice. The first host seed and clone install a one-element gradient.

__init__.py:68-75, bindings.cpp:111-119,1987 and kernels.cu:659-686 admit this shape. autograd.cpp:239-240 and :91-93, kernels.cu:903-914,1660,1042-1054 lead B to ew_binary at :1378 and check_meta_rank at :1256-1260 before dispatch. B raises "ew_binary: rank 9 exceeds TC_MAX_DIMS=8, the size of the op's metadata arrays (operand a [1, 1, 1, 1, 1, 1, 1, 1, 1], operand b [1, 1, 1, 1, 1, 1, 1, 1, 1]); refused before any allocation". E raises "accumulate_grad: grad must be a CUDA tensor (got host storage)". R_H5_CENSUS.json:32 equates defined nonempty grad with reaching a launch.

### H04 · MAJOR · `tensor_cuda/src/kernels.cu:6027`

Embedding reads host indices or initializes device scratch before refusal.

Use float32 weight [2,1] and int64 Tensor idx=[0]. With CUDA weight and CPU idx, validation reads idx first. With CPU weight and CUDA idx on a cold thread, the error record is allocated, filled and marked dirty before the weight refusal.

bindings.cpp:2365, ops.cpp:1411-1417, kernels.cu:5915-5921,5972-5995,6024-6044. CPU validation reads p[k] before :6040. In reverse, :5982,5990,6033 precede :6040. Bad CPU indices must retain B’s range error and a zero-width host result can return at :6030. The literal before-any-read rule conflicts with B validation here. No unchecked CUDA read was found.

### H05 · MAJOR · `tensor_cuda/src/kernels.cu:5696`

Large GEMV changes CUDA function settings before checking storage.

Use CPU FP32 x[1,16384], uint8 blocks[1,512,16] and uint8 scales[1,512] in mxfp4_linear. K=16384 gives 65536 bytes of shared memory. The engine requests 98304 bytes before the refusal. A failed request can mask it.

kernels.cu:5625-5637,5668-5702,5733-5742. The same ordering holds at :4977-4985 for fused INT4 with group 128 and :5435-5443 for INTn. cudaFuncSetAttribute is a state change outside the R-H1 allowances. scripts/eng8h_gates.py:35,47-50 does not count it.

### H06 · MAJOR · `tensor_cuda/src/kernels.cu:3114`

Some mixed calls do device work before a later refusal.

Select split-K attention with CUDA q[1,1,1,64], CUDA k,kq,v[1,1,4096,64], FP32 host sinks[1] and TC_APA_SELECTIVE_PATH=2. Stats and split launch before merge refuses sinks. A CUDA float vector masked_fill with an equal-length CPU bool mask also launches full before where refuses.

bindings.cpp:2605-2615,2065. kernels.cu:3458-3489,3096-3119 and ops.cpp:1179-1180 with kernels.cu:915-918,1820-1828. Also CUDA q with host dO and other CUDA operands in apa_selective_bwd zeroes dk,dv at :3890-3891,898 before :3903. The per-call checks are complete. These are real earlier launches or fills beyond the listed R-H1 allowances, all to private outputs. No caller write inferred. GH2 at scripts/eng8h_gates.py:121-123 tests B work and E naming only.

### H07 · MAJOR · `tensor_cuda/src/autograd.cpp:92`

Backward can publish a leaf gradient before a later refusal.

For fresh CPU FP32 leaves a[0], b[1] requiring grad, call (a+b).backward(). Forward broadcasts to [0] and returns with no launch. The first leaf gains a defined empty gradient. Reduction for b then refuses the nonempty host output. The exception leaves a.grad changed from None.

kernels.cu:1199-1201,1384,1660,1673-1676,1629-1635. ops.cpp:58-63 orders the two accumulations. autograd.cpp:90-93,239-258 clears only nodes with grad_fn on failure. bindings.cpp:144-146,1921 exposes the change. A nonempty variant uses attach_vjp with two CPU inputs, the second already seeded via backward, returning (dy,dy) for matching inputs. autograd.cpp:156,181-182 consumes the callback and assigns the first leaf before :90 refuses the second. The existing per-variable check protects only one accumulation.

### H08 · MAJOR · `artifacts/eng8h/gpu/gh5_E/RESULT.json:277`

GH5 has no mixed matmul row.

The only GPU matmul sample uses two CPU operands. A check on a alone would pass that sample even if b could reach cuBLAS from host storage when a is CUDA.

orders/ENG8H_HOST_OPERAND_GUARD.md:114 requires a mixed row per family. gpu/gh5_E/RESULT.json:276-295 and GPU_VERDICT.json:48-51 use host mode, both devices cpu and the refusal names a. The actual guard at matmul.cu:227 covers both. This is a missing GPU witness.

### H09 · MINOR · `scripts/eng8h_gh0_lint.py:297`

GH0 mislocates 28 checks and cites a macro header for another.

Two guards sharing an initial string cause raw.index(gtxt[:40], ...) to return the earlier one. The embedding row for weight cites the idx-only branch.

GH0_LINT.json:1755 says 6036 for kernels.cu:6041, actual 6040. Line 2670 says 896 for :1050, actual 1048. Line 114 says 163 for apa_sp1_1.cuh:172, actual 171. The guard operands come from the correct statement. Full reconciliation in REPORT.md.

### H10 · MINOR · `tensor_cuda/tests/test_bwdf2_fixes.py:287`

The shared preflight rebase can accept a spurious empty-operand refusal.

For an all-empty cat preflight expecting CUDA error at cat, a RuntimeError saying "cat: a must be a CUDA tensor (got host storage)" with zero allocations now satisfies guarded. B never launched that member.

Diff hunk :286-295 applies to every preflight, including the unchanged controls described by INTENDED_CHANGES.json:10,72. kernels.cu:1965-1969 skips zero members but still checks last error. The added branch has no affected-ID restriction. This is a false-pass scenario, not evidence E actually returns this message.

### H11 · MINOR · `tensor_cuda/tests/test_eng6_operand_contracts.py:147`

The ENG6 rebase admits a refusal after as many CUDA calls as B.

For embedding-admitted, retain B outcome, exception type and result. A late embedding_fwd refusal after a launch, with count equal to B or lower, passes the new inequality. A missing count also defaults to zero.

Diff hunk :147-159 skips message and count equality for registered keys when the prefix matches and E count <= B count. INTENDED_CHANGES.json:98,117-118. The inequality cannot prove refusal before launch. A returned success still fails outcome equality.

### H12 · MINOR · `artifacts/eng8h/R_H5_CENSUS.json:61`

The cited GH4 mixed evidence does not include scale_.

The only operand of scale_ is host in mixed:0. No CUDA-labelled operand remains to snapshot, so the gate skips the row and would miss a host revision bump before refusal.

scripts/eng8h_gates.py:192-198 skips absent or empty snapshots. GH_CPU_GATES.json:824-1243 contains 22 mixed rows plus one leaf row, none for scale_. GH1 :491-492 records the message. kernels.cu:2155-2163 puts the actual revision after launch.

### H13 · NIT · `tensor_cuda/include/tc/core.h:729`

The declaration comment restates the guard rule.

The new declaration explains the first-match predicate already expressed in the helper.

core.h:729-730 and kernels.cu:177-180. The separate prior-art citation at kernels.cu:174-176 is allowed.

## Evidence and limits by question

Paths in this section use `tensor_cuda/src/` for engine basenames, `tensor_cuda/tensor_cuda/` for package basenames and `artifacts/eng8h/` for receipt basenames. Locations in changed tests refer only to the new side of the authorized hunks. The baseline is ed595ee10 and product is 447e27d37. I reviewed the specified diff and the in-place source. I did not consult the author's reports or reproduce the gates.

### 1. Coverage and computed pointers

Source reasoning and receipt reconciliation. I independently counted call tokens by path and line, retaining duplicate sites. I inspected each call through its statement terminator, compared the tensor names with the actual nearby guard expressions, and examined exceptions and branches separately. I did not invoke the author's lint. The two multiset differences are empty. The 246 rows occupy 244 distinct file/line pairs. There are 201 launch, 7 cuBLAS, 2 CUB and 36 copy/fill occurrences (`GH0_LINT.json:5-20`). The in-scope tensor subset comprises 126 launches, 7 cuBLAS, 2 CUB and 12 copies/fills. Seven further operations are internal. No new check occurs after a configuration push within an argument expression.

| Path | Source evidence |
|---|---|
| Launch groups | `kernels.cu:1622-1635` covers each mutually exclusive reduction branch with the same a/out pair. The where macro contains the guard then the launch at `:1819-1833`. `conv.cu:123-126,178-214` places six checks inside DISP. `apa_sp1_1.cuh:163-175,212-221` and `apa_sp2.cuh:85-87,106-108` cover the extra header launches. |
| GEMM | `matmul.cu:218-245` maps ap/bp/cp to a/b/out, even with the column-major swap. `ops.cpp:833-840` passes bp/ap/cp to run with the same mapping and guards before handle setup. The raw calls at `:736,743` have intervening handle/configuration work (`:708-735`), so literal adjacency at the cuBLAS line is false. There is also a pre-existing CUDA requirement at `:799-801`. `gemm_apa.cu:236-244,445-451` covers workspace, repeated accum and exact output. |
| CUB | `gemm_apa.cu:690-711` maps counts to x.counts, row_ends and total to ends. Sizing passes null scratch. Execution adds scratch. Compaction and counting retain ends. |
| Computed launch inputs | `kernels.cu:5733-5761` carries both MXFP4 owners alongside the exact and expert-offset pointers to `:5701-5706,5722-5727`. `:6034-6042,6065-6073` maps ip to idx, including the two null-data branches. bad comes from the index record. frac_ptr comes from the global counter at `:8621-8656`. |
| Conditional arguments | The same conditions control guard and argument for optional sinks and selected (`apa_sp1_1.cuh:163-174`), WRITE_KV (`kernels.cu:4067-4074`), zero-points (`:4818-4823,4984-5011,5310-5315,5442-5469`), cache_bulk (`:7502-7542`) and DIAG (`:10011-10017`). |
| Non-tensor storage | `kernels.cu:5982-6008,8525-8529,8624-8626` shows four record operations and three refinement counter operations. No NDArray storage is hidden in these buffers. |
| Scope boundary | 92 excluded rows (75 launch, 17 copy/fill) under the base order at lines 158-163. These do not all have adjacent checks. Existing entry checks include `apa_spo/eb3.cuh:935`, `eb4.cuh:699`, `packed_launcher.cuh:137-140`, `spq4.cuh:376`, `spq6.cuh:203`, `paint_bake.cu:37`, `paint_raster.cu:73`, `paint_inpaint.cu:30`, `terrain.cu:2134`, `terrain_objects.cu:379-402` and `dda.cu:229-230`. No blanket certification of those families. |

The survey's “27” is a historical classification of launch text, not 27 uncovered E checks. I included calls that mix computed and direct pointers. H09 corrections follow, written as call line, recorded guard, actual guard.

- `apa_sp1_1.cuh` — 172/163/171, 218/212/217.
- `kernels.cu` — 1050/896/1048, 1821/1819/1820 (macro header), 3105/3096/3104, 3115/3096/3114, 3503/3190/3502, 4192/4067/4191, 4201/4067/4200, 4412/4067/4411, 4557/4550/4556, 4716/4709/4715, 5723/5701/5722, 6041/6036/6040, 6072/6067/6071, 6123/6117/6122, 6679/6672/6678, 7515/7502/7514, 7523/7502/7522, 7537/7502/7536, 7552/7502/7551, 8403/8358/8402, 8638/8610/8636, 8649/8610/8647, 8668/8597/8667, 8676/8610/8675, 8684/8610/8683, 8916/8908/8915, 10017/10011/10016.

### 2. Placement

I applied the explicit allowances at order lines 61-71 to the interval before refusal. H04–H06 distinguish CPU validation, device configuration and earlier private device work from passing a host pointer to CUDA. The distinction matters if the lead intended to permit all intermediate work on private outputs. Additional examples include `int4_linear` with CUDA weights and host x, which dequantizes before matmul (`kernels.cu:4818-4825,4833-4835`, `matmul.cu:227`), and CUDA logits with a CPU onehot, which computes log_softmax first (`ops.cpp:1357-1366`). Both checks still precede the first CUDA use of the rejected pointer. `fill_` already refuses host at `kernels.cu:975`, before its pointer query and device management at `:981-992`. Unsupported dispatch inside guarded branches still reaches the original fallback at `:724` or `conv.cu:126`. The two exceptions H02–H03 sit outside dispatch.

### 3. Transfers

`kernels.cu:1012-1041` uses raw host src/dst, CPU memcpy or the appropriate device guard. `:1042-1064` clones same-type storage and selects only the CUDA owner on opposite-type copies. `matmul.cu:297-304` and `gemm_apa.cu:765-767` read into host containers. `apa_decode_session.py:28` explicitly supplies CPU float32 tables, required by `bindings.cpp:3170-3173` and uploaded at `apa_spo/packed_launcher.cuh:119-124`. This path is unchanged. A1-4 expressly accepts device-side-only checks and passing the MXFP4 owners.

### 4. Mutation boundaries

- Lion, RAdam, RMSprop, Adagrad and scale_ guard before launch and revision at `kernels.cu:2101-2163`. SGD and Adam do likewise at `:6132-6158`. Each has one launch. The union for axpy_ precedes the scalar operation at `:6117-6118` and the final copy and bump at `:6122-6125`. No native optimizer bump before a later host refusal found. Fill and write_rows are single-branch at `:992-1009,8896-8922`.
- `autograd.cpp:90-93` protects the existing gradient in a single ordinary accumulation. H07 covers the public backward call. In the callback variant, use separate one-element FP32 CPU leaves, seed only the second, and attach an identity-pair VJP to a separate detached CPU value. No mutation inside the callback is required.
- `kernels.cu:8350-8359` precedes the ordinary append. H01 occurs in the outer profiler before that code. A mismatched host q already fails at `:8304` in B and E. The wrong follow-on output requires reuse after refusal. The separate refinement denominator at `:8632` is protected by equal devices and a prior pack guard at `:8544,8597`. No host-refusal path through that increment found.
- `bindings.cpp:2434-2438` and `ops.cpp:1402-1407` use local scales and argmax outputs. Direct C++ callers passing an existing output handle to maxpool2d can observe rebinding at `conv.cu:206` before `:208`. That fresh output is private on the bound path. The review did not assume native optimizer atomicity extends to Python loops.

### 5–6. Emptiness and message preservation

`kernels.cu:81-88,177-180` checks null, zero-first numel and CUDA type. A scalar counts as one. No shape indexing, entry-name TLS or new cross-device rule was added. Empty cat members skip the launch at `:1965-1969`. Matmul returns earlier for empty output or K=0 at `matmul.cu:194-197`. A zero-element input can still produce a nonempty host result that requires a guarded launch, as in H07. No new rejection of an empty operand itself was identified.

`GH_CPU_GATES.json:499-534,758-824` records 123 named host refusals, two held at B and 70 other unchanged rows. The 123 names match the S0 measured set. The two held cases are a missing workspace and timer creation failure, as accepted in A1-4. GH2 records 201 named and 31 equal mixed outcomes, 232 follow-ups, against 232 static operand positions. These are summary counts. The JSON does not retain every successful mixed row or its calls. `scripts/eng8h_gates.py:112-141` iterates available E rows. GH3 records 2,486 equal no-work rows plus seven named equal controls, and 133 guard refusals among 270 B-work rows. The remaining 137 are not necessarily successful launches. The gate counts them without checking equality (`:150-154`). The broad inference in `SUCCESSORS_R_H2.json:26-31` is unproved. The historical rank-three INT4 example there at lines 12-16 already fails `kernels.cu:4772-4773`. Empty reads in backward and duplicate-axis permute remain outside this review. No fix claimed.

### 7. Consumers

The census below includes explicit calls, re-exports, function references and possible indirect sites. I used grep on the three named roots, excluding WorkTree, artifacts, logs, ledgers and prohibited material. No direct C/C++ engine binding hit was found there. The counts are from the mounted snapshots, independent of S0's historical totals. A grep cannot establish receiver types, all indirect calls or runtime placement.

| Root | Device evidence and changed paths |
|---|---|
| Package | `__init__.py:68-101,340-343,1391-1401` defaults factories to CUDA and uploads non-Tensor indices. Explicit host tensors can pass through. `nn.py:107,121,387,449`, `quant.py:125-127,291-292`, `optim.py:40,60,80,108,123,137,173,198` reach guarded entries. Adam and RAdam increment t at `optim.py:55,93` even for a host leaf with a seed gradient. With a CUDA parameter first, a later host refusal leaves the earlier update and revision. This is an existing wrapper boundary outside the product diff. |
| GRM | `qwen38_tc.py:504-505,546,556,892-894,952` uploads arrays and calls compute. `gpt_oss20b_tc.py:1020,1027,1042,1044` calls MXFP4. CPU loads at `qwen38_tc.py:799,1203,1405` and `gpt_oss20b_tc.py:510,522,550` use safetensors with framework pt. `gemma4_tc.py:423` forwards a variable device. `qwen3_1p7b_tc.py:70` names a fork-specific int6 function absent here. |
| GRAPA | `grapa/model.py:83,91`, `attention.py:81,89,95-98`, `update_clip.py:83-85,98-102`, `train.py:1270,1277`, `grad_clip.py:56`, `grad_norm.py:119`, `tripwire.py:349` include the where, axpy_ and scale_ aliases. The CPU factory in `scripts/bp_census_1_cpu.py:71-88` uses torch and substitutes operators. |
| Voice | `kokoro_tc/model.py:412-414,725,728,799-812,850,862` uploads weights/indices and calls matmul and embedding. `kokoro_tc/tail_vjp.py:213-214` forwards dev. `kokoro_tc/tools/max0_decode.py:21` selects CPU for WhisperModel. |

### 8. Tests and receipts

The four hunks all retain the old B alternatives. A returned success in place of the expected exception fails. A missing guard can still pass under the old CUDA-error alternative. A1-3's word suffix and unrestricted nonspace operand do not verify the exact operand or prove no earlier call. For example, the zero-axis case at `test_bwdf1_zero_extent.py:410-411` accepts “reduce: a must be a CUDA tensor (got host storage)” even though the expected nonempty operand is out. `test_eng4_matmul.py:170-171` requires the literal colon after matmul, consistent with B's prefix including that delimiter and `INTENDED_CHANGES.json:81`. It would reject a suffixed primitive. `test_bwdf2_fixes.py:287-295` admits the axpy_ hoist for the two registered f12 controls and accepts reduce_lastdim. H10 concerns the broader predicate. `test_eng6_operand_contracts.py:135-158` restricts the exception to 22 keys and still checks type, outcome and result. H11 concerns late calls.

I compared the raw outcome keys directly, bypassing the normalization and prefix-only logic at `scripts/eng8h_compare.py:17-24,33-54`. All additions have the exact registered module followed by the pytest delimiter. No common outcome changed and no key disappeared. All 48 registered controls passed in the empty lane, all skipped in 99 and GPU. Examples in `suite/cpuempty_E_r3/outcomes.json:2319-2322,5085,5428`.

| Comparison JSON, lines 2–35 | B → E IDs | New pass / skip | Failures each arm |
|---|---:|---:|---:|
| GH6_CPU99_COMPARE | 6318 → 6335 | 17 / 0 | 2451 |
| GH6_CPUEMPTY_COMPARE | 6318 → 6335 | 17 / 0 | 2247 |
| GH7_GPU_COMPARE | 6323 → 6340 | 1 / 16 | 113 |

Every lane retains the same collection error in `test_selector_accuracy.py:40`, “ValueError: invalid literal for int() with base 10: 'run'” (outcomes maps, lines 12-14). Parity cannot establish suite health. All 56 GPU suite part receipts show runner exit 0 and no timeout. All 28 B parts report the E interlock. The 19 GH5 rows have exit 0, their expected message and no launch. Five have a single host operand, thirteen mix devices and one is all-host matmul. H08 concerns that last row. GH9 cost receipts were read for scope only. No timing conclusion.

| Mutant and registration line in MUTANTS.json | Observed killing evidence in MUTANT_RESULTS.json | Marker reported |
|---|---|---|
| mH1 12 | GH1 T.relu, launch 1 and CUDA error, lines 16–32 | yes |
| mH2 18 | GH2 C.add mixed:1, returned ok and launch 1, lines 47–63 | yes |
| mH3 24 | GH1 T.relu, launch 1 then refusal, lines 78–92 | yes |
| mH4 30 | GH3 rev3f02_s0 refused empty bulk, B ok, lines 107–140 | yes |
| mH5 36 | GH4 Adam mixed:0–3, no refusal and revisions moved, bytes unchanged, lines 155–203 | yes |
| mH6 42 | GH2 T.relu followup:0, second call ok and push minus pop 1, lines 218–238 | yes |

Marker booleans are receipt evidence only. The excluded stderr files were never opened. The narrower byte-only and success-only wording in order lines 127–128 would not kill mH5 or mH6. Adam actually has one launch. These kills do not measure dropping a true multi-launch hoist.

### 9. Diff boundary

No change to a kernel body, arithmetic formula or tensor index found. The product diff adds 141 guard lines, eight helper lines, two declaration lines and three MXFP4 signature/call adjustments (`GH0_LINT.json:12-18` and source diff). The error-precedence changes are introduced by the hoists. H01 and the underlying partial-update ordering predate the patch. No change or promotion performed.

## Review ledger and reproducibility

The dispatch is the registration. I used the two ordered read-only diffs with `git --no-optional-locks -C "$PWD" diff ed595ee10 447e27d37 --` and their specified path sets. The working directory was the dispatched worktree. Commands above show equivalent direct invocations under the same visibility, TMPDIR, timeout and niceness as the shell wrapper. No build, suite, mutant, GPU, engine import or benchmark ran. The prescribed unrestricted visibility grep would also open explicitly forbidden files, so I excluded them and the hunk-only files. The separate native binary hit does not demonstrate a visibility override. There is a getenv read at `bwd_selftest.cpp:148`.

- Visibility grep returned 36 lines across 18 test files. Additional output was `grep: tensor_cuda/build-eng8h/E/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so: binary file matches`. SHA256 matched `bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6`.
- Site comparison returned `sites 244 Counter() Counter()` and 29 source location differences enumerated above. Raw ID results are in the table. Python scalar arithmetic returned `[0.11920292202211755, 0.2689414213699951]`. These are analytical softmax values, not observed device output.
- The scratch census formatter index2.py had `IndentationError: unexpected indent` at line 47. The corrected index3.py exited 0. The initial target directory did not yet exist. I created it. No file was deleted. Scratch under `/tmp/eng8hrev1_scratch/` can be discarded by the lead. Only REPORT.md and findings.json are deliverables.
- Prior art for the ledger is the Project Tensor ENG8 S0 (2026) grep census, ENG3/ENG5 (2026) comparisons and Thompson's 1968 regular-expression search. I used local statement offsets, literal ID sets and independent control-flow counterexamples. The external historical attribution is unverified — lead to check “Thompson regular expression search algorithm 1968”. No new engine algorithm proposed.
- Changelog entry for the lead — 2026-12-15 ENG8H-REV1 reviewed 447e27d37 over ed595ee10 for R-H1 through R-H9 and A1. Review only. See findings.json for the open issues.


## Read manifest supplement

- `tensor_cuda/src/` — `apa_sp1_1.cuh`, `apa_sp2.cuh`, `apa_spo/baseline_dump.cuh`, `apa_spo/d1.cuh`, `apa_spo/eb2b.cuh`, `apa_spo/eb2b_values.cuh`, `apa_spo/eb3.cuh`, `apa_spo/eb3_tuning.cuh`, `apa_spo/eb4.cuh`, `apa_spo/eb4_tuning.cuh`, `apa_spo/launcher.cuh`, `apa_spo/merge.cuh`, `apa_spo/packed.cuh`, `apa_spo/packed_launcher.cuh`, `apa_spo/packed_prefill.cuh`, `apa_spo/parallel.cuh`, `apa_spo/spq4.cuh`, `apa_spo/spq6.cuh`, `apa_spo/tensor.cuh`, `autograd.cpp`, `bindings.cpp`, `bwd_selftest.cpp`, `conv.cu`, `dda.cu`, `gemm_apa.cu`, `gemm_apa_refine.cuh`, `kernels.cu`, `matmul.cu`, `ops.cpp`, `paint_bake.cu`, `paint_inpaint.cu`, `paint_raster.cu`, `terrain.cu`, `terrain_objects.cu`.
- `tensor_cuda/include/tc/` — `autograd.h`, `bp_op_timing.h`, `core.h`, `ops.h`.
- Visibility match files under `tensor_cuda/tests/` — `test_apa_ds1def_host.py`, `test_apa_p1_tickets.py`, `test_apa_p1f1_cpu.py`, `test_apa_pf2_nonfinite.py`, `test_bwd_r1_bf16.py`, `test_bwd_r1_core.py`, `test_bwd_r1_hook.py`, `test_bwd_r4_checkpoint_revision.py`, `test_bwdf1_copy_ops.py`, `test_bwdf3_fixes.py`, `test_bwdf4_hardening.py`, `test_dlpack.py`, `test_eng3_f3.py`, `test_eng3_host.py`, `test_eng5s_status_checks.py`, `test_eng8a_gpu.py`, `test_eng8a_stand_in.py`, `test_narrow_i1_refusals.py`.
- GPU result subdirectories — `cost_BE`, `gh5_E`, `gpu_B_01` through `gpu_B_28` and `gpu_E_01` through `gpu_E_28`. Only RESULT.json in each.
- Scratch retained — `annex`, `annex2`, `answers`, `assemble.py`, `calls`, `calls2`, `check.py`, `contexts`, `evidence`, `imports`, `index.py`, `index2.py`, `index3.py`, `operators`, `product`, `record.py`, `results.py`, `roots`, `table`, `table2`, `visibility`.

## Caller index for question 7

Read paths relative to the root above each list. Numbers are source lines. D lists named calls or references to the CUDA engine, wrappers and relevant factories. M lists possible Tensor methods, W lists functional, module and optimizer routes. O, in the final section, gives candidate operator and indexing lines in files with engine context. These are grep candidates. They include unrelated numeric operations, NumPy, torch, comments and test doubles. No dynamic call graph is inferred. Ranges compress consecutive matches. Extra explicit aliases include `grapa/update_clip.py:83` for where and `__init__.py:25` for attach_vjp. The session table transfer is at `apa_decode_session.py:28`.

Direct/reference line counts including factories are 144 package, 356 GRM, 147 GRAPA and 107 Voice. No direct named invocation of C.add, C.mul or C.apa_selective_fwd_train_variant was identified. Arithmetic operators can reach the first two implementations through Tensor bindings.


### `tensor_cuda/tensor_cuda/`

* `__init__.py`
  * D  `_C._apa_int4_profile_stages 1250` · `_C.apa_blend_softmax 1359` · `_C.apa_blend_softmax_sink 1375` · `_C.apa_gemm_selective_attention 1294` · `_C.apa_gemm_selective_attention_cached 1297` · `_C.apa_gemm_selective_debug 1326` · `_C.apa_gemm_selective_quantize_k 1310` · `_C.apa_int4_sdpa_noncausal 375` · `_C.apa_int4_workspace 1222` · `_C.apa_selective_attention 1212` · `_C.apa_selective_attention_int4 1242` · `_C.apa_selective_attention_int4_workspace 1239` · `_C.apa_selective_attention_sink 1339` · `_C.apa_selective_bwd 1595` · `_C.apa_selective_fwd_train 1590` · `_C.apa_selective_train 1602` · `_C.arena_row_pair_transaction 1092` · `_C.argmax_last_axis 1021` · `_C.attach_vjp 25` · `_C.cat 1405` · `_C.causal_softmax 350` · `_C.checkpoint 1501` · `_C.cross_entropy 1424,1430` · `_C.embedding 1401` · `_C.empty 208` · `_C.evict_row_pairs 1084` · `_C.evict_rows 1413` · `_C.export_rope_rows 1052` · `_C.export_row_pair 1059` · `_C.export_row_pairs 1067` · `_C.export_rows 1047` · `_C.fused_sdpa_noncausal 360` · `_C.gated_delta_step 1205` · `_C.int4_dequant 1142` · `_C.int4_linear 1101` · `_C.int4_linear_fused 1109` · `_C.intn_dequant 1161` · `_C.intn_linear 1147` · `_C.intn_linear_fused 1152` · `_C.kv_int4_pack 1189` · `_C.kv_int4_unpack 1194` · `_C.matmul 343` · `_C.mse_loss 1379` · `_C.mxfp4_linear 1173` · `_C.mxfp4_linear_expert 1182` · `_C.rms_norm 1028` · `_C.rope_apply 1035` · `_C.splice_rows 1409` · `_C.stack 1417` · `_C.swap_row_pairs_with_rope 1076` · `_C.tensor 63,75,90,101,1400,1430` · `_C.w8a16_matmul 1137` · `_C.where 1383` · `_C.write_rows 1043`
  * M  `.argmax 1020` · `.astype 63,82,89,589,606,735,1425` · `.cumsum 594,613` · `.isfinite 680,714,858` · `.tan 736`
* `apa_decode_session.py`
  * M  `.prod 146,149`
* `apa_packed.py`
  * D  `tc.matmul 389` · `tc.tensor 386-387`
  * M  `.astype 384` · `.expand 388` · `.isfinite 148-149,152,431,444` · `.log 151` · `.numpy 380,384-385` · `.sqrt 444`
* `apa_sp2.py`
  * D  `_C.apa_selective_attention_sp_epsilon 147`
  * M  `.isfinite 46,56` · `.sqrt 56`
* `functional.py`
  * D  `tc._C._masked_nonfinite_keys 152` · `tc._C._nonfinite_value_keys 217,252` · `tc._C.where 107,130` · `tc.cat 163,172,176,205,410` · `tc.causal_softmax 309` · `tc.fused_sdpa_noncausal 281` · `tc.matmul 154,173,207,210,219,254,284,315` · `tc.tensor 76,92,208,399,433` · `tc.where 209,211`
  * M  `.__lt__ 105` · `.abs 431` · `.astype 78,208,431` · `.cos 399` · `.floor 423` · `.log2 418,421,423` · `.masked_fill 295` · `.maximum 257` · `.min 108` · `.nan_to_num 158,191` · `.numpy 222,226` · `.permute 371,385` · `.sin 399` · `.slice 164,167,169,171,174,200-201,204,226,408-409` · `.softmax 312` · `.sqrt 270` · `.sum 381`
* `nn.py`
  * D  `tc._C.avg_pool2d 480,675` · `tc._C.col2im 452` · `tc._C.im2col 384,410` · `tc._C.max_pool2d 468` · `tc.cross_entropy 871` · `tc.embedding 121` · `tc.matmul 107,387,449` · `tc.mse_loss 767` · `tc.ones 490,515` · `tc.stack 749` · `tc.tensor 18,75,77,84,163,500-501,536-537,841` · `tc.where 207,792,808` · `tc.zeros 489,514,739-740`
  * M  `.__add__ 207,778` · `.__gt__ 206,807` · `.__lt__ 791` · `.abs 772,778,788` · `.astype 84,106,109,142,149-151,162,307,309,311,526,531-532,542,607,621-622,624,642,647-649` · `.cos 840` · `.exp 207,778,838` · `.gelu 171,229,237,353,865` · `.gelu_exact 176` · `.log 778,829,838` · `.maximum 197` · `.mean 143,145,308,496,534,614,643,673,772,779,792,808,819,830` · `.numpy 66,68,84,498-499,535-537` · `.pow 146,310,505,541,615,644,789,802-803,817-818` · `.prod 127,611` · `.relu 167,353,778,806,819,865` · `.sigmoid 184,701-702,704,720-721` · `.silu 180,245` · `.sin 839` · `.slice 227-228,701-704,720-722,743,846` · `.softmax 215` · `.sqrt 100,376,404,440` · `.sum 414,801-803,817-818,830` · `.tanh 188,687,703,706,722` · `.transpose 326,337,387,390,448-449` · `.var 497,534,614,643`
  * W  `F.scaled_dot_product_attention 336`
* `optim.py`
  * D  `_C.adagrad_step 137` · `_C.adam_step 60` · `_C.lion_step 80` · `_C.radam_step 108` · `_C.rmsprop_step 123` · `_C.scale_ 173,198` · `_C.sgd_step 40` · `tc.zeros 13`
  * M  `.backward 146` · `.cos 234,247,302` · `.isfinite 166` · `.numpy 166,193` · `.sum 166,193`
  * W  `.step 147,174` · `AdamW 64`
* `quant.py`
  * D  `tc._C.apa_quantize_gather 126` · `tc.matmul 125,127,248,291-292,331` · `tc.tensor 76-78,150,152` · `tc.where 327`
  * M  `.abs 52,250` · `.astype 54,65,74,131,149,326` · `.cumsum 39` · `.exp 27` · `.expand 124` · `.ge 265` · `.log 26,102,105` · `.masked_fill 254,302-303` · `.max 52,256` · `.maximum 27,148` · `.pow 122` · `.sign 64` · `.slice 185,189` · `.softmax 330` · `.sort 41,51` · `.sqrt 102,105,264,286` · `.sum 48,50,122,182,186,189` · `.transpose 125`
  * W  `F._causal_mask 254,301` · `F._causal_pv 331` · `F._check_causal_lengths 285` · `F._guarded_softmax 330`
* `quantization/__init__.py`
* `quantization/affine.py`
  * M  `.astype 61,63,103,112-115,130,166,170-171,190,196-198,212,217-218` · `.max 57,158` · `.min 57,157` · `.round 163`

### `/mnt/ForgeRealm/GraftRepository/core/`

* `deepseek_v2_lite_tc.py`
  * D  `tc.apa_selective_attention 474` · `tc.cat 345,379-380,394-395,455-456,525,556` · `tc.causal_softmax 415,436` · `tc.kv_int4_pack 201` · `tc.kv_int4_unpack 209` · `tc.matmul 410-411,413,416-417,431-432,434,437-438,536` · `tc.tensor 325,611-612,656,704,712,716,738,747,789` · `tc.write_rows 147-148,153,155,231-232,239,244,257-258,260-261` · `tc.zeros 107,110,115`
  * M  `.astype 96,111,325,543-544,611-612,656,704` · `.ceil 50` · `.clamp 190` · `.cos 611` · `.expand 453` · `.floor 48` · `.log 37,42-43` · `.max 186-187` · `.numpy 345,355,543-544,693` · `.round 190` · `.silu 519,524` · `.sin 612` · `.slice 213,239,244,266,328-329,340-341,348-349,365-366,377-378,451-452,523,548,669` · `.softmax 536` · `.to 693` · `.topk 537` · `.transpose 102,328-329,339,350,418,439,450,481`
  * W  `F.apply_rotary 367-368,375` · `F.scaled_dot_product_attention 478`
* `gemma4_tc.py`
  * D  `tc.apa_gemm_selective_attention 591,676` · `tc.apa_selective_attention 609,712` · `tc.apa_selective_attention_int4 596,682` · `tc.cat 403,405,654-655,702,889,926` · `tc.causal_softmax 637,737` · `tc.int4_linear_fused 129` · `tc.kv_int4_pack 251,270` · `tc.kv_int4_unpack 263,289` · `tc.matmul 630,644,730,742` · `tc.rms_norm 460` · `tc.rope_apply 536-537` · `tc.tensor 117-118,120,135,239,343,423,436,449,838-839,960,974,976,989,1054,1065,1067,1078,1134-1135` · `tc.write_rows 252-253,255,271-272,275-276,278,322,350,384` · `tc.zeros 139,226,228,233,318`
  * M  `.astype 104,292,422,425,838-839,1032` · `.cos 838` · `.gelu 777,779` · `.mean 463` · `.numpy 942,1117-1118,1122-1123` · `.pow 464` · `.sin 839` · `.slice 265,293-294,388,402-404,514-515,517,539-540,700,760-761,777-778,916,924` · `.softmax 641,741` · `.tanh 930` · `.to 942` · `.transpose 527,529,532,620,763`
  * W  `F._causal_mask 740` · `F.apply_rotary 541-542` · `F.scaled_dot_product_attention 747,752`
* `gpt_oss20b_tc.py`
  * D  `tc.apa_blend_softmax_sink 492` · `tc.apa_selective_attention_sink 744` · `tc.cat 368,429,496,710-711,714-715,1082` · `tc.matmul 363,371,486-487,495,954,1005,1008` · `tc.mxfp4_linear 1042,1044` · `tc.mxfp4_linear_expert 1020,1027` · `tc.tensor 248,415,554,619,629,667,802,841,915,918,933,936,939,942,945,948,983-984,986-987,994,1004,1007,1146,1149,1359`
  * M  `.astype 248,267,303,307,324,413-415,528,554,616-617,619,628-629,667,798,801,804,850,958,975,977,985,988,998,1004,1007,1054-1055,1161,1165,1307` · `.ceil 600` · `.clamp 340-341` · `.cos 616` · `.exp 323` · `.expand 367` · `.floor 599` · `.log 560,592-593` · `.max 1097` · `.mean 1093` · `.minimum 321` · `.numpy 526,551,679,681,1054-1055` · `.prod 243` · `.sigmoid 342` · `.sin 617` · `.slice 338-339,370,399-401,485,489,699-700,705-706,1017-1018,1060,1309` · `.softmax 369,961` · `.to 525,551` · `.topk 960` · `.transpose 674-676,815`
  * W  `F.apply_rotary 701-702,707`
* `graft_arena.py`
  * D  `tc.arena_row_pair_transaction 2605` · `tc.cat 2312,2470,2501,2513,2531,2533` · `tc.evict_row_pairs 2587` · `tc.evict_rows 2507` · `tc.export_rope_rows 422` · `tc.export_row_pair 446` · `tc.export_row_pairs 485` · `tc.export_rows 430` · `tc.rope_apply 396` · `tc.splice_rows 2495` · `tc.swap_row_pairs_with_rope 2565` · `tc.tensor 523-524,865,5555-5556`
  * M  `.abs 4965` · `.argmax 2342,2352,4580,4610,4802` · `.astype 369,497,514,516,523,525,534,828,842,866,1192,2784,4945,4951,5537,5555-5556,5564` · `.isfinite 1136,1158,1196,5024,5065,5334` · `.log2 1241` · `.max 4965` · `.mean 369,497,4965` · `.numpy 497,514,516,780,831,833,2342,2352,2784,4545,5537` · `.slice 401-402,425,431,543,565,651,2497,2500,2513-2514` · `.sort 1160,5338` · `.sqrt 1241,4964` · `.sum 2756,2759` · `.transpose 390`
  * W  `.step 3131` · `F.apply_rotary 405`
* `graft_quant.py`
  * M  `.abs 128,169` · `.astype 124,131-132,143-144,167` · `.max 128,169` · `.mean 168` · `.round 131` · `.sqrt 168`
* `grm_demand.py`
  * D  `tc.cat 451` · `tc.matmul 446`
  * M  `.argmax 382` · `.expand 450` · `.isfinite 144,175` · `.mean 460-463,474` · `.numpy 452` · `.slice 444,448` · `.softmax 451` · `.sum 455-457`
* `kv_graft.py`
  * D  `tc.tensor 123-124,229-230`
  * M  `.astype 123-124,141,229-230` · `.mean 141`
* `minicpm3_tc.py`
  * D  `tc.apa_selective_attention 295` · `tc.cat 169,212-213,221-222,269-270,294` · `tc.causal_softmax 242` · `tc.matmul 239-241,253-254` · `tc.tensor 114,354-355,363,397,402,404,408,412,423` · `tc.zeros 292`
  * M  `.astype 114,152,161,176,256,302,324,354-355,363,376,396-397` · `.cos 354` · `.expand 264` · `.mean 251` · `.numpy 169,183,251,391` · `.silu 311` · `.sin 355` · `.slice 116-117,163-164,173-174,200-201,211,262-263,297,378` · `.sqrt 320` · `.to 391` · `.transpose 116-117,162,175,255,261,301`
  * W  `F.apply_rotary 202-203,211` · `F.scaled_dot_product_attention 299`
* `mistral7b_tc.py`
  * D  `tc.apa_blend_softmax 283,298` · `tc.apa_quant_attention 485` · `tc.apa_selective_attention 475` · `tc.cat 287,301,417-418,435-436,454,551` · `tc.embedding 189` · `tc.int4_linear 139` · `tc.int4_linear_fused 137` · `tc.intn_linear 144` · `tc.intn_linear_fused 141` · `tc.matmul 172,279,281,285,296-297,300` · `tc.rms_norm 210` · `tc.tensor 117-119,164,168,183,204,597-598,616,667,677,680,705`
  * M  `.abs 228` · `.astype 61,65-66,164,168,230,235,243,339-340,350,508,568,597-598,616,624,668-669,678,681,685,693,706,709` · `.cos 597` · `.expand 221` · `.max 56,228` · `.mean 212,348` · `.min 55` · `.numpy 364,369,635,644-646` · `.pow 213,349` · `.round 61` · `.silu 545,550` · `.sin 598` · `.slice 278,295,399-400,412-413,549,630` · `.sqrt 458` · `.transpose 272-273,290-291,354-356,507`
  * W  `F.apply_rotary 401-402,414` · `F.scaled_dot_product_attention 491` · `tc.functional.scaled_dot_product_attention 7`
* `qwen35_tc.py`
  * D  `tc.cat 229,286,360,362,370,374-375,378-379` · `tc.gated_delta_step 241` · `tc.matmul 178` · `tc.tensor 166,175,226,272,452-453,522,524,535,537,547,550,552,554,564,631,633`
  * M  `.abs 183` · `.astype 151,452-453` · `.cos 452` · `.exp 183,279,551` · `.expand 260,262` · `.log 183` · `.mean 189,248,291` · `.numpy 339,341,501,616-617` · `.pow 190,249,266-267,292` · `.relu 183` · `.sigmoid 269,319` · `.silu 233,250,293,409` · `.sin 453` · `.slice 230,232,234,242-244,254-256,276-280,328-329,358-363,368-371,481` · `.sum 266-267,282,285` · `.to 501` · `.transpose 287,334-336,399`
  * W  `F.apply_rotary 360,362,370` · `F.scaled_dot_product_attention 396`
* `qwen35_translation_poc.py`
  * M  `.abs 3862-3863,3871` · `.argmax 2990,3605,3852-3853` · `.astype 774-775,821,831,955-956,1285,1295-1296,1327,1331,1333-1334,1493-1494,1752,1853,1890,2091,2123,2569,3851` · `.exp 142,1719` · `.isfinite 2260-2262` · `.log 142` · `.max 141,1718,3862,3871` · `.mean 1746,2590,2657,3048,3121,3175,3222,3339,3582,3770,3863` · `.min 2591,2658,3122,3177,3225,3340,3583,3772` · `.numpy 2518,3794,3796` · `.sort 3124,3255,3464,3585` · `.sqrt 1725` · `.sum 142,771-772,779-780,821,826,831,834,1285,1720,1740,1752,1757,3854` · `.transpose 722,1709,2569`
* `qwen38_tc.py`
  * D  `tc.cat 591,593,955,1058` · `tc.export_rows 464-465` · `tc.intn_linear 952,1352` · `tc.intn_linear_fused 1353` · `tc.matmul 546,556` · `tc.tensor 504-505,552,879,892-894,932-934,1221,1223,1232,1234,1244,1246,1248,1250,1259,1348-1351` · `tc.write_rows 450-453,455-456` · `tc.zeros 381`
  * M  `.abs 137,279,418,437,442-443,1355` · `.astype 74,86-88,99,103,139-140,149,158,163,165,243,382,388,393,420,424,435,551,741,743-744,877,1343-1346,1348,1382,1384-1385` · `.ceil 282,287` · `.clamp 419` · `.exp 231,238-239,272,554,563-564,1247` · `.isfinite 280,1358` · `.max 72,137,230,272,279,418,437,444,446,553,737,1357` · `.maximum 138,237,439,562` · `.mean 438` · `.min 736` · `.numpy 435,499-500,734,770,1204,1352,1354` · `.prod 1448` · `.round 419,740` · `.sigmoid 523` · `.silu 525` · `.slice 466-468,581-582,589-594,1089,1121` · `.sqrt 438` · `.sum 232,273,555` · `.transpose 586-588,607`
  * W  `F.apply_rotary 591,593` · `F.scaled_dot_product_attention 600`
* `qwen3_1p7b_tc.py`
  * D  `tc.int6_linear_fused 70` · `tc.tensor 64-66,135,141,143,152,154,162,218,225,227,240,242,253,310,317,319,331,333,344`
  * M  `.abs 127,211,303` · `.astype 133,136,216,219,308,311` · `.max 127,211,303` · `.numpy 116,133,200,216,292,308,364,372-376,392,400-404,420,428-432` · `.to 116,133,200,216,292,308`
* `qwen3_tc.py`
  * D  `tc.tensor 71,77,79,98,100,108`
  * M  `.astype 54,70-71` · `.mean 51,92` · `.numpy 68` · `.pow 52` · `.to 68`
* `qwen_tc.py`
  * D  `tc.matmul 44` · `tc.tensor 64,69,71,84`
  * M  `.astype 63-64` · `.numpy 58` · `.to 58` · `.transpose 42`

### `/mnt/ForgeRealm/GRAPA-Native-LLM/`

* `grapa/__init__.py`
* `grapa/attention.py`
  * D  `tc.apa_selective_attention 76` · `tc.apa_selective_train 71` · `tc.matmul 81,89,115` · `tc.tensor 48,95,97` · `tc.where 112`
  * M  `.abs 92` · `.astype 111` · `.expand 36` · `.ge 109` · `.masked_fill 95` · `.pow 103,105,108` · `.relu 106` · `.softmax 114` · `.sqrt 133` · `.sum 102,104` · `.transpose 144-146,168`
  * W  `F._causal_mask 82` · `F.apply_rotary 147-148` · `F.scaled_dot_product_attention 151` · `nn.Linear 123-126` · `nn.RMSNorm 130-131`
* `grapa/attention_mla.py`
  * D  `tc.cat 119-120`
  * M  `.expand 113` · `.slice 94-95,100-101,104-105` · `.sqrt 84` · `.transpose 109,111,116-118,134`
  * W  `F.apply_rotary 110,112` · `F.scaled_dot_product_attention 124` · `nn.Linear 61,63,69,71,74` · `nn.RMSNorm 62,70,80-81`
* `grapa/cc5_branch.py`
  * M  `.isfinite 134`
* `grapa/cc5_screen.py`
  * D  `tc.tensor 253,487,518`
  * M  `.astype 292-293` · `.backward 521` · `.ceil 316-317` · `.exp 336,365` · `.gather 254` · `.isfinite 193,289-290,310,367,520,612,721` · `.log 450` · `.log_softmax 252` · `.mean 294,297,336,343-344,359,361-362,422,461,616` · `.numpy 255,520` · `.slice 247` · `.sum 331`
  * W  `.step 521,612` · `AdamW 483`
* `grapa/cc5_screen_banks.py`
* `grapa/cc5_train.py`
  * M  `.isfinite 262`
* `grapa/cc5_training.py`
* `grapa/checkpoint.py`
  * D  `tc.tensor 59-60`
  * M  `.numpy 31-32`
* `grapa/codebooks.py`
  * D  `tc._C.apa_quantize_gather 80` · `tc.cat 86` · `tc.matmul 79,85` · `tc.tensor 62-65,109-111`
  * M  `.abs 41` · `.astype 28,47,59,61,87,97` · `.max 41` · `.mean 40` · `.numpy 93-94,108` · `.pow 73-74` · `.slice 77-78,82-83` · `.sort 28,45` · `.sum 73`
* `grapa/copy_overfit_probe.py`
  * D  `tc.tensor 243,516-517`
  * M  `.abs 347` · `.argmax 304,349-350` · `.backward 585` · `.exp 281` · `.gather 245` · `.log_softmax 244` · `.max 347` · `.numpy 242,246,302,340,343,586` · `.prod 507` · `.slice 302,340,342`
  * W  `.step 589` · `AdamW 509`
* `grapa/cruise.py`
  * M  `.isfinite 52,185,202,221,536,585`
* `grapa/deterministic.py`
* `grapa/evaluate.py`
  * D  `tc.tensor 317`
  * M  `.argmax 391` · `.ceil 929,996` · `.exp 347,500,990` · `.gather 318` · `.isfinite 970,975` · `.log_softmax 316` · `.max 346` · `.mean 322` · `.numpy 319,337,390` · `.slice 390` · `.sum 348`
* `grapa/fwd_precision.py`
  * D  `tc.checkpoint 462` · `tc.matmul 470` · `tc.tensor 438`
  * M  `.astype 438,446,448,466,469`
  * W  `F.rope_tables 441`
* `grapa/grad_clip.py`
  * D  `scale_ 56`
  * M  `.clamp 40` · `.isfinite 22` · `.numpy 28,34` · `.sqrt 35` · `.sum 28,34`
  * W  `nn.utils.clip_grad_norm_ 7`
* `grapa/grad_norm.py`
  * D  `scale_ 119`
  * M  `.numpy 3,78,129` · `.prod 71` · `.sqrt 92,139` · `.sum 3,6,77,129`
* `grapa/loss.py`
  * M  `.gather 22` · `.log_softmax 21` · `.mean 25` · `.sum 27`
* `grapa/model.py`
  * D  `tc.matmul 91` · `tc.tensor 83`
  * M  `.astype 83` · `.silu 51`
  * W  `F.rope_tables 86` · `nn.Embedding 72` · `nn.Linear 46-48` · `nn.ModuleDict 73` · `nn.RMSNorm 57,59,75`
* `grapa/model_geometry.py`
* `grapa/model_mla.py`
  * D  `tc.checkpoint 101` · `tc.matmul 109` · `tc.tensor 89`
  * M  `.astype 89,95-97,108`
  * W  `F.rope_tables 92` · `nn.Embedding 82` · `nn.ModuleDict 83` · `nn.RMSNorm 67,69,85`
* `grapa/prefix_mask.py`
  * M  `.gather 259` · `.log_softmax 259` · `.numpy 260` · `.sum 229-230,243,245,247`
* `grapa/train.py`
  * D  `tc._C.scale_ 1270,1277` · `tc.tensor 1239-1240`
  * M  `.backward 1243` · `.cos 200` · `.isfinite 139,152,352` · `.max 1292` · `.mean 1291` · `.numpy 1290` · `.prod 850`
  * W  `.step 1281` · `AdamW 1067`
* `grapa/tripwire.py`
  * D  `scale_ 349` · `tc.write_rows 670` · `tc.zeros 655` · `tensor_cuda.write_rows 63`
  * M  `.astype 1345` · `.gather 361` · `.isfinite 222,229,253,317,534,1073,1091` · `.log_softmax 361` · `.numpy 16,19,327,362,393-394,413,807,1429` · `.prod 469,646,663,762` · `.sqrt 338,1326` · `.sum 323,327`
* `grapa/update_clip.py`
  * D  `.axpy_ 102` · `.scale_ 101` · `self.where 98` · `tc._C.axpy_ 85` · `tc._C.scale_ 84`
  * M  `.abs 95` · `.clamp 98` · `.isfinite 48` · `.numpy 96` · `.sqrt 42-43` · `.sum 96`
  * W  `.step 107,122` · `AdamW 3,24`
* `orders/seeds/attn_probe_cc9_lead.py`
  * D  `tc.matmul 53,66`
  * M  `.argmax 61` · `.log 62,78,80` · `.max 61` · `.mean 78,81` · `.numpy 55` · `.softmax 54` · `.sum 62`
  * W  `F._causal_mask 53`
* `scripts/bp_census_1.py`
  * D  `tc.tensor 332`
  * M  `.backward 337` · `.isfinite 201,217,223` · `.mean 215-216,366`
  * W  `.step 339`
* `scripts/bp_census_1_cpu.py`
  * M  `.abs 113` · `.astype 39` · `.backward 36` · `.expand 43` · `.gather 55` · `.log_softmax 53` · `.masked_fill 118` · `.mean 49` · `.numpy 34` · `.pow 50` · `.relu 52` · `.softmax 54,119` · `.sqrt 117,129` · `.sum 47,115-116` · `.to 38` · `.transpose 41-42,86,109-110` · `nn.functional.silu 51`
  * W  `AdamW 4` · `nn.functional.embedding 88`
* `scripts/cc10_ablation.py`
  * D  `tc.cat 2040-2041,2089-2090` · `tc.matmul 2042,2049,2134` · `tc.tensor 2121,3305-3306,3448-3449,3689-3690`
  * M  `.argmax 2707` · `.argmin 2672` · `.astype 2045,2121,2127-2128,2133` · `.backward 3317,3460,3705` · `.exp 2301` · `.expand 2039` · `.isfinite 1908,2298,2971` · `.log 2301` · `.max 2300,2973` · `.mean 2302` · `.min 2973` · `.numpy 2315,2667,2706,3311,3454,3695` · `.prod 3245,3416,3625` · `.slice 2028-2029,2031-2032,2034-2035,2075-2076,2079-2080,2083-2084,2315,2666,2705` · `.softmax 2049` · `.sum 2301,2976` · `.transpose 2034-2036,2038,2040,2050,2083-2084,2086,2088-2089,2107`
  * W  `.step 3318,3461,3706` · `F._causal_mask 2048` · `F.apply_rotary 2036-2037,2086-2087` · `F.rope_tables 2124` · `F.scaled_dot_product_attention 2093` · `nn.Linear 2066` · `nn.parameter 2015,2161`
* `scripts/cc17_common.py`
* `scripts/cc27_mem_attention.py`
  * D  `tc.matmul 101,103`
  * M  `.abs 52` · `.astype 52,57` · `.exp 59` · `.max 58` · `.maximum 54` · `.mean 53-54,76` · `.numpy 102,104` · `.slice 100` · `.sqrt 56` · `.sum 60,64`
* `scripts/cc27_tiny.py`
  * D  `tc.tensor 223-224`
  * M  `.backward 232` · `.isfinite 86` · `.max 87,92` · `.min 86` · `.numpy 228` · `.prod 196`
  * W  `.step 233`
* `scripts/cc28_tiny.py`
  * D  `tc.tensor 270-271`
  * M  `.backward 278` · `.isfinite 111` · `.numpy 275` · `.prod 243`
  * W  `.step 279`
* `scripts/cc29_tiny.py`
  * D  `tc.tensor 298-299`
  * M  `.backward 306` · `.isfinite 142` · `.numpy 303` · `.prod 272`
  * W  `.step 307`
* `scripts/cc30_tiny.py`
  * D  `tc.tensor 371-372`
  * M  `.backward 379` · `.isfinite 203` · `.numpy 376` · `.prod 344`
  * W  `.step 380`
* `scripts/cc31_bind_readout.py`
* `scripts/cc31_bridge_readout.py`
* `scripts/cc31_bridge_run.py`
* `scripts/cc32_bind_sensor.py`
* `scripts/cc34_cpu_model.py`
  * M  `.abs 108,118,163-164` · `.cos 183` · `.expand 136` · `.gather 100,195` · `.log_softmax 195` · `.masked_fill 108,113,118` · `.mean 85,163` · `.pow 163` · `.sin 183` · `.softmax 121` · `.sqrt 62,111,163` · `.sum 109-110,119-120` · `.to 76,96,101` · `.transpose 105-106,135,137-139,146` · `F.silu 158`
* `scripts/cc34_massive.py`
  * W  `nn.functional.silu 71`
* `scripts/cc34_probe.py`
  * M  `.abs 180` · `.astype 215` · `.backward 171` · `.mean 95,99,103,170,187-188,211-212` · `.numpy 165,172` · `.sqrt 126,180` · `.sum 94,99,103,176,179,192,201,206`
  * W  `AdamW 120`
* `scripts/cc36_adam_anatomy.py`
  * M  `.abs 308,325,472,474,575,734` · `.argmax 309,472` · `.astype 131,176-177,323-324,376,447,519,521-522,577-579,598,686-687,689-690,737,751` · `.backward 175` · `.clone 469` · `.cos 298` · `.max 310,330-331,583,601,734,757` · `.mean 174,331-332,385,402,756,758` · `.numpy 176,311,755` · `.sin 298` · `.sort 335,613` · `.sqrt 177,325,377,447,524,576-578,580,597-598,606,609,694,737,759` · `.sum 177,310,327-329,384,492,576-578,580-581,584,597-598,604,606,608,737,760` · `nn.functional.silu 300`
  * W  `AdamW 26,516`
* `scripts/cc36_uclip_gpu_smoke.py`
  * D  `tc.tensor 47,60,72,75`
  * M  `.abs 86` · `.astype 54-55` · `.backward 49` · `.numpy 39` · `.sum 47`
  * W  `.step 10,79-80` · `AdamW 61,73`
* `scripts/cc37_v3_seal.py`
* `scripts/cc38_counterfactual.py`
  * M  `.abs 145,213,585,597-598,691,698,703,754,862` · `.argmax 695-696` · `.astype 141-142,176,250,260,310,321,418,573-574,576,587-588,752,802,810,849` · `.backward 259` · `.cos 274` · `.max 145,380,585,597-598,692-694,696,698-699,703,754,862` · `.mean 258,264,379-380,501-502,906,962` · `.numpy 250,260,285` · `.sin 274` · `.sqrt 170,263,593,596,809` · `.sum 214,263,487,575-579,582,589-593,595-596,697,753,809-810,850,860,906-907,930-931,933,942` · `nn.functional.silu 282`
  * W  `AdamW 41,148` · `tensor_cuda.optim.AdamW 83`
* `scripts/cc39_grad_variants.py`
  * D  `tc.tensor 483-484`
  * M  `.astype 312,314,429,554-555` · `.backward 489` · `.isfinite 156` · `.numpy 498-500` · `.sum 506,559`
* `scripts/cc39b_which_op.py`
  * W  `nn.functional.silu 318,1297,1333,1338`
* `scripts/cc3_swap_census.py`
  * M  `.argmax 827,884` · `.exp 826,830-831` · `.isfinite 731,824` · `.log 713,826` · `.max 825` · `.mean 733,735,829,1078,1080-1081` · `.numpy 814` · `.slice 814` · `.sum 826` · `.tanh 765`
* `scripts/cc41_fwd_precision.py`
* `scripts/cc42_engine_gate.py`
* `scripts/cc46_determinism.py`
  * D  `tc.apa_selective_train 1269` · `tc.matmul 610,1215,1221,1348` · `tc.tensor 1212,1219-1220,1263,1265,1267,1348`
  * M  `.abs 1050` · `.astype 1205-1206,1250-1254,1264,1266,1268,1338` · `.backward 1270` · `.max 1050` · `.numpy 529,1200,1338,1356,1380,1383` · `.sort 1052` · `.sqrt 1051,1053,1255` · `.sum 304,1047,1051,1239,1241,1243,1415,1541`
* `scripts/cc46_grad_anatomy.py`
  * D  `tc.checkpoint 595` · `tc.tensor 577-578,605`
  * M  `.abs 1016` · `.astype 476,484-485,558,606,664,972-973,1001,1040,1141` · `.backward 581` · `.cumsum 1004,1019` · `.isfinite 913` · `.max 428` · `.maximum 421` · `.mean 902` · `.numpy 584,588,632,894,900` · `.sqrt 730,911,978-979,1005,1141` · `.sum 438,491,716,911,949,977,994-995,1001,1004-1005,1007,1019,1025,1141,1145` · `.to 894,900`
* `scripts/cc46c_reduction_probe.py`
  * D  `tc.tensor 300,302`
  * M  `.abs 220` · `.astype 168,220` · `.cumsum 82` · `.numpy 5` · `.sqrt 168` · `.sum 5,11`
* `scripts/cc47_ring_cost.py`
  * D  `tc.tensor 261`
  * M  `.numpy 4,151`
* `scripts/cc49_blow_anatomy.py`
  * D  `tc.tensor 460-461`
  * M  `.astype 217,315,320-321,416,476,488,627` · `.backward 464` · `.mean 547` · `.numpy 465,469` · `.sqrt 519,530` · `.sum 222,329,453,548`
* `scripts/cc49_regen.py`
  * M  `.astype 790,873` · `.isfinite 160` · `.numpy 563` · `.sqrt 568,880` · `.sum 563`
* `scripts/cc58_bind_anatomy.py`
  * D  `tc.matmul 363,372`
  * M  `.argmax 279,392` · `.numpy 368,389` · `.slice 368,389` · `.softmax 364,367` · `.sum 242,252`
  * W  `F._causal_mask 363`
* `scripts/cc5_batch_diagnostic.py`
  * D  `tc.tensor 34`
  * M  `.gather 35` · `.isfinite 47` · `.log_softmax 33` · `.numpy 35`
* `scripts/cc60_unit_census.py`
  * D  `tc.tensor 822,1146`
  * M  `.abs 595,671,706,733,736,1170,1218,1228,1244` · `.astype 541,550,552,555,599,627,666,815,823,1150,1213-1215,1513-1514,1516-1518` · `.ceil 479` · `.cumsum 536,574` · `.exp 1860` · `.floor 551` · `.gather 1147` · `.isfinite 592-593,1172,1795,2364,2593,2646` · `.isnan 1168` · `.log10 551` · `.log_softmax 1145` · `.max 1171` · `.mean 1617,1679,1705,1707` · `.nan_to_num 1170` · `.numpy 775,1133,1147-1148` · `.silu 214,783,797` · `.sort 508,657,1218-1219` · `.sum 497,535,549,571,592-593,626,632,647-648,672,692,702,813,1160,1244,1461,1463-1465,1513-1514,1528-1529,1531-1532,1536,1715,1717`
* `scripts/cc61_unknown_decision.py`
  * D  `tc.cat 498` · `tc.tensor 792,1182,1184`
  * M  `.abs 348,840,1208-1210,1212-1213` · `.argmax 706,1062,1113,1143` · `.astype 348,642,644,667,669-670,673,677-679,682-683,793,1128,1182,1184,1205-1207,1211-1212,1338` · `.isfinite 350,732` · `.isnan 346` · `.max 349,1208-1210,1212-1213` · `.maximum 739-740,1379-1380` · `.mean 668,739-740,834-835,840,1378-1380` · `.nan_to_num 348` · `.numpy 482,644,1038,1048` · `.silu 508,511` · `.slice 482,494-495,497,1038` · `.sqrt 361,668` · `.sum 672,679,684-685,690,694-695,1344-1347,1358-1360,1389` · `C.mean 739`
* `scripts/cc67_tiny.py`
  * D  `tc.tensor 584-585`
  * M  `.backward 593` · `.isfinite 246,364,421-422,590` · `.numpy 589` · `.prod 573`
  * W  `.step 594`
* `scripts/cc68_tiny.py`
  * D  `tc.tensor 420-421`
  * M  `.backward 429` · `.isfinite 225,312,341,426` · `.numpy 425` · `.prod 409`
  * W  `.step 430`
* `scripts/cc69_write_time.py`
  * D  `tc.matmul 511,517`
  * M  `.argmax 536` · `.isfinite 597,602` · `.numpy 515,533` · `.slice 515,533` · `.softmax 512-513` · `.sort 635` · `.sum 416,427`
  * W  `F._causal_mask 511`
* `scripts/cc72_query_side.py`
  * D  `tc.matmul 381,398`
  * M  `.abs 336` · `.argmax 422,574,595,609` · `.astype 629-630` · `.isfinite 335,423` · `.max 393,419` · `.mean 363,394` · `.numpy 358,384,389` · `.slice 358,384,389` · `.softmax 382-383` · `.sort 144` · `.sqrt 564` · `.sum 386-387,396,551`
  * W  `F._causal_mask 381`
* `scripts/cc73_report.py`
  * M  `.isfinite 40` · `.mean 43,45,360`
* `scripts/cc8/lead_loss.py`
  * D  `tc.tensor 89`
  * M  `.astype 94,101` · `.exp 100` · `.gather 91` · `.isfinite 93` · `.log_softmax 90` · `.mean 104` · `.numpy 92` · `.sum 68,103-106`
* `scripts/cc9_iid_eval.py`
* `scripts/cc9_swap_gap.py`
* `scripts/g1_fluency.py`
  * D  `tc.tensor 234`
  * M  `.argmax 254` · `.exp 76` · `.gather 235` · `.isfinite 68` · `.log_softmax 233` · `.mean 238` · `.numpy 236,253` · `.slice 253` · `.sort 128`
* `scripts/g2_closed_book.py`
  * D  `tc.tensor 161`
  * M  `.argmax 167` · `.gather 162` · `.log_softmax 160` · `.mean 166` · `.numpy 163` · `.sqrt 58`
* `scripts/g3l_mem_likelihood.py`
* `scripts/run7/ga1s_preamble.py`
  * M  `.isfinite 259`
* `tests/cc35_standin.py`
  * M  `.astype 64,92` · `.sqrt 136` · `.sum 35`
* `tests/cc36_standin.py`
  * M  `.abs 41` · `.astype 44` · `.maximum 47` · `.minimum 47` · `.sum 50`
* `tests/cc41_engine_double.py`
  * D  `tc.checkpoint 13` · `tc.tensor 499`
  * M  `.abs 178,335` · `.astype 481,502-503` · `.backward 134,313,501` · `.expand 154` · `.gather 190,499` · `.log 138,256,264,271,277,300,311,367,377` · `.log_softmax 184,498` · `.masked_fill 193,335,341` · `.mean 169,500` · `.numpy 128,502-503` · `.pow 187` · `.relu 172` · `.softmax 181,342` · `.sqrt 339` · `.sum 166,336-338` · `.to 157,160,197,245,255,342` · `.transpose 148,254,330-331` · `nn.functional.silu 175`
  * W  `nn.functional.embedding 276`
* `tests/cc42_fake_engine.py`
* `tests/cc42_tf32_double.py`
  * M  `.backward 136` · `.log 108` · `.to 46,107` · `.transpose 103`
* `tests/cc46_standin_leg.py`
  * M  `.astype 124`
* `tests/cc46b_standin_probe.py`
  * M  `.astype 71`
* `tests/cc46c_standin_probe.py`
  * D  `tc.embedding 56`
  * M  `.prod 64` · `.sum 42`
* `tests/cc47_standin.py`
  * D  `tensor_cuda.write_rows 10,82`
  * M  `.exp 238` · `.log 238` · `.max 236` · `.numpy 142,144,176` · `.sum 238`
  * W  `nn.Module.state_dict 12`
* `tests/fixtures/cc60_unit_census_sealed_d45329ae.py`
  * D  `tc.tensor 688,1003`
  * M  `.abs 461,537,572,599,602,1027,1075,1085,1101` · `.astype 407,416,418,421,465,493,532,681,689,1007,1070-1072,1364-1365,1367-1369` · `.ceil 345` · `.cumsum 402,440` · `.exp 1699` · `.floor 417` · `.gather 1004` · `.isfinite 458-459,1029,1634` · `.isnan 1025` · `.log10 417` · `.log_softmax 1002` · `.max 1028` · `.mean 1457,1518,1544,1546` · `.nan_to_num 1027` · `.numpy 641,990,1004-1005` · `.silu 208,649,663` · `.sort 374,523,1075-1076` · `.sum 363,401,415,437,458-459,492,498,513-514,538,558,568,679,1017,1101,1315,1317-1319,1364-1365,1379-1380,1382-1383,1387,1554,1556`
* `tests/test_cc11_geometry.py`
  * M  `.numpy 64`
* `tests/test_cc12_widening.py`
  * W  `nn.Parameter 125` · `nn.ParameterDict 127`
* `tests/test_cc13b_phase_override.py`
* `tests/test_cc14_post_onset_lr.py`
* `tests/test_cc16_corpus.py`
* `tests/test_cc31_side_run.py`
* `tests/test_cc31g_lowshare.py`
* `tests/test_cc35_clip.py`
  * D  `scale_ 53`
  * W  `nn.utils.clip_grad_norm_ 85`
* `tests/test_cc38_counterfactual.py`
  * M  `.abs 58,71,93,120,124` · `.astype 52,183-185,188,216,230-231,267-269` · `.backward 158` · `.sort 185` · `.sqrt 46,183,185` · `.sum 122`
  * W  `.step 163`
* `tests/test_cc3d_dense_census.py`
* `tests/test_cc41_fwd_precision.py`
  * M  `.astype 100-101,577` · `.isfinite 190` · `.prod 579`
* `tests/test_cc42_engine_amendment.py`
  * M  `.isfinite 277`
* `tests/test_cc46_grad_anatomy.py`
  * M  `.abs 259` · `.astype 231,276,285,389,391,395,397,413` · `.isfinite 259` · `.numpy 231,275` · `.sqrt 180,231,414` · `.sum 231,259,285`
* `tests/test_cc46b.py`
  * M  `.astype 227` · `.numpy 227` · `.sqrt 227` · `.sum 227`
* `tests/test_cc46c.py`
  * D  `tc.tensor 335`
  * M  `.astype 49,72,94,138,140` · `.backward 232` · `.isnan 156,159` · `.numpy 75-76` · `.sqrt 94,105,140` · `.sum 75-76,114,522-523`
  * W  `.step 239` · `tc.nn.Embedding 334`
* `tests/test_cc47_tripwire.py`
  * D  `eng.write_rows 848`
* `tests/test_cc48_v3_return.py`
  * D  `tc._C.scale_ 245`
* `tests/test_cc60_cpu.py`
  * M  `.abs 132,183-186,210-212,216` · `.astype 28,42,71,132,170,198-200,237,243,262-264,269,281,303,631,634,637` · `.exp 32,237,306,631` · `.mean 138,333,378` · `.round 28,42` · `.silu 274` · `.sort 74,161` · `.sum 135,192,203,206,211-212`
  * W  `nn.Module.__init__ 261,668`
* `tests/test_cc61_cpu.py`
  * D  `tc.matmul 626` · `tc.tensor 46-47,125-126,148,152`
  * M  `.argmax 68` · `.astype 95,97,106,113,125-126` · `.maximum 198` · `.mean 96,198` · `.numpy 152-153` · `.silu 620` · `.sqrt 96` · `.sum 229,235` · `.transpose 623`
  * W  `nn.Linear 622`
* `tests/test_cc64_cpu.py`
  * M  `.astype 1009,1011,1014-1015`
* `tests/test_cc69_cpu.py`
* `tests/test_cc72_cpu.py`
  * M  `.argmax 176` · `.exp 363` · `.max 363` · `.mean 176` · `.sum 364`
* `tests/test_cc73_cpu.py`
  * W  `F.FakeModel 94` · `F.FakeTC 93` · `F.fresh_classes 95`
* `tests/test_cc9b_integration.py`
* `tests/test_g0_parity.py`
  * D  `tc.tensor 66`
  * M  `.abs 78` · `.astype 48,66` · `.backward 68` · `.isfinite 84` · `.max 80,89-90` · `.maximum 78` · `.numpy 70`
  * W  `.step 69` · `AdamW 54`
* `tests/test_resume_kill.py`
  * D  `tc.tensor 61`
  * M  `.astype 48` · `.backward 63` · `.numpy 65`
  * W  `.step 64` · `AdamW 73,78`
* `tests/test_tokenizer_pinning.py`

### `/mnt/ForgeRealm/Project-Voice/engine/`

* `kokoro_cuda/third_party/kokoro_4b647d3/custom_stft.py`
  * W  `F.conv1d 116,124` · `F.conv_transpose1d 160,167` · `F.pad 44,112`
* `kokoro_cuda/third_party/kokoro_4b647d3/istftnet.py`
  * W  `F.interpolate 155,157,337` · `F.leaky_relu 307,321` · `nn.Conv1d 38,40,42,47,49,51,282,286,289,355-356,360,400-402` · `nn.ConvTranspose1d 272,352` · `nn.Dropout 348` · `nn.Identity 350` · `nn.InstanceNorm1d 24` · `nn.LeakyReLU 341` · `nn.Linear 25,238` · `nn.ModuleList 37,46,55,60,267-269,274,395` · `nn.Parameter 65-66` · `nn.ParameterList 65-66` · `nn.ReflectionPad1d 292` · `nn.Sequential 402` · `nn.Tanh 239` · `nn.Upsample 266`
* `kokoro_cuda/tools/torch64_sinegen.py`
  * W  `nn.Upsample 13,167`
* `kokoro_tc/__init__.py`
* `kokoro_tc/bundle.py`
  * M  `.astype 43,54,56,61`
* `kokoro_tc/capture_tap.py`
* `kokoro_tc/grad.py`
  * D  `tc.cat 341,346` · `tc.checkpoint 225` · `tc.tensor 284,327,470,610`
  * M  `.astype 434,455-456,480` · `.backward 470` · `.cumsum 428` · `.isfinite 65,468,570` · `.numpy 475,514,518,541` · `.slice 102-103` · `.sum 470`
* `kokoro_tc/hooks.py`
  * M  `.abs 182` · `.astype 47,55,61,117-118,195-196,267,306` · `.max 182` · `.maximum 195-196` · `.std 61`
* `kokoro_tc/model.py`
  * D  `tc.cat 825,835,882,885,906` · `tc.embedding 802,850,862` · `tc.empty 896,899-902,922,933` · `tc.matmul 725,728,810,812` · `tc.tensor 412,414,507,799,822-823,840,894,974,1004,1010-1011`
  * M  `.astype 47,108,114-115,144,485,954` · `.expand 824,826` · `.isfinite 789-790,946,962` · `.maximum 720` · `.numpy 483,485,487,843-844,926-930,936,938-939,1010-1011,1014,1019-1021,1023` · `.permute 735,807-809,812,828,833,835-836,838-839,850,853-854,856-857,861,863,866-867` · `.prod 346,468` · `.reciprocal 755` · `.sigmoid 840` · `.sin 756` · `.slice 749-750,802-803,831-832` · `.softmax 811` · `.sum 840,979,1017` · `.tanh 818`
* `kokoro_tc/ops.py`
  * M  `.astype 6,31,42` · `.cumsum 39` · `.isfinite 28` · `.maximum 30`
* `kokoro_tc/s4.py`
  * M  `.astype 47,51-52` · `.sum 53-54`
* `kokoro_tc/s4b.py`
  * M  `.abs 69,71-72,100` · `.astype 72,100` · `.max 69,71-72,100,108` · `.min 108`
* `kokoro_tc/stages.py`
  * M  `.abs 95,98,125,138,140` · `.astype 122,124,140,148,155-157,259-264,272` · `.floor 124` · `.isfinite 93,266` · `.max 95,98,140` · `.min 138` · `.sum 113,136-137,167`
* `kokoro_tc/tail_vjp.py`
  * D  `tc.attach_vjp 217` · `tc.cat 175,190` · `tc.empty 235` · `tc.tensor 213-214` · `tc.zeros 174`
  * M  `.backward 108` · `.cos 128,186,188` · `.exp 126` · `.ge 196` · `.gt 197` · `.maximum 122` · `.numpy 96` · `.prod 171` · `.sin 127,129,186` · `.slice 124-125,144` · `.sum 108`
* `kokoro_tc/tests/test_adain_parts.py`
  * D  `tc.tensor 241`
  * M  `.abs 102` · `.astype 813-814,817-818` · `.isfinite 857,917,1011` · `.max 102,518-519` · `.min 518` · `.numpy 513,689,692,721,790` · `.sqrt 93` · `.sum 93,815-816`
* `kokoro_tc/tests/test_b16_bundle.py`
* `kokoro_tc/tests/test_edited_weights.py`
  * M  `.abs 154` · `.astype 112,114,154,175` · `.max 154` · `.numpy 112,142`
* `kokoro_tc/tests/test_gpu.py`
  * D  `tc.empty 61,66,86,90,93` · `tc.tensor 59-60,87,92,101`
  * M  `.astype 92,100` · `.numpy 64,69,95,103,106-108`
* `kokoro_tc/tests/test_gpu_b16_bundle.py`
* `kokoro_tc/tests/test_gpu_residency.py`
  * D  `tc.tensor 62`
  * M  `.astype 49,61,65-66,103,107` · `.isnan 67,69` · `.numpy 64-65` · `.std 107` · `.sum 68`
* `kokoro_tc/tests/test_grad.py`
  * D  `tc.tensor 121`
  * M  `.abs 427,451-452,691,1136` · `.astype 414,424,451-452,481,531,628,652,661,683,730-731,763,801,814,816,824,840-841,909` · `.cumsum 624-625` · `.isfinite 447,681,736,1135,1140,1228` · `.log10 415,424` · `.max 426,451-452,691,1136` · `.maximum 415,424` · `.mean 427` · `.minimum 118,413` · `.numpy 121,808` · `.prod 808` · `.sum 427,848,1219`
* `kokoro_tc/tests/test_guards.py`
  * D  `tc.empty 241,252,259` · `tc.tensor 210,241,258,274` · `tc.zeros 261`
  * M  `.isfinite 323` · `.numpy 274`
* `kokoro_tc/tests/test_intervene.py`
  * D  `tc.tensor 508,560,643,656,791,812,892-893,1086,1283,1291,1297-1298,1307,1359,1423` · `tensor_cuda.checkpoint 1374`
  * M  `.abs 515,588,591,918` · `.astype 515,588-589,591-592,636,666,693-694,819,843,851,853,884-885,909-912,964,979,981,987,989,1083,1110-1111,1281,1359,1424` · `.isfinite 1116,1315,1439` · `.max 515,588,591,918` · `.numpy 557-558,562,568,577,581-583,641,789,884,891,1253` · `.prod 641,789` · `.sum 294,701,779,804,1371,1376`
* `kokoro_tc/tests/test_ops.py`
  * M  `.astype 31-33,42` · `.maximum 42` · `.sum 20,29-30`
* `kokoro_tc/tests/test_residency.py`
  * M  `.astype 76,108`
* `kokoro_tc/tests/test_s4b.py`
  * M  `.abs 97,104` · `.astype 95-97,104` · `.max 97,104`
* `kokoro_tc/tests/test_tail_vjp.py`
  * D  `tc.empty 440,714` · `tc.tensor 243-247,251,258,438-439,444,503,712-713`
  * M  `.abs 277,279,284` · `.argmax 280` · `.astype 242,251,503,516-517,525-526,717,719,721,729-730,777-778,786-788` · `.backward 263,504` · `.cos 84-85` · `.isfinite 272,332` · `.max 279,281-282,284-285` · `.numpy 264,443,447,449,490-491,505,717,719,721,770-771` · `.sin 84-85` · `.slice 88` · `.sum 88,262,497,504,726`
* `kokoro_tc/tests/test_unit_dose.py`
* `kokoro_tc/tools/b16_bundle.py`
  * M  `.abs 79,84` · `.astype 74,81,84-85,92,99,111,115` · `.max 79` · `.round 82`
* `kokoro_tc/tools/d6p.py`
  * M  `.abs 438` · `.astype 166,331,438` · `.max 438` · `.sum 522`
* `kokoro_tc/tools/dev_compare.py`
  * M  `.abs 15,36` · `.astype 35` · `.max 15,36`
* `kokoro_tc/tools/graph_dump.py`
* `kokoro_tc/tools/h_diag.py`
  * M  `.abs 14,17` · `.argmax 20` · `.max 14,19` · `.sort 22`
* `kokoro_tc/tools/max0_decode.py`
* `kokoro_tc/tools/register.py`
* `kokoro_tc/unit_dose.py`
  * D  `tc.tensor 76`
  * M  `.isfinite 31,56,60` · `.permute 78-79`
* `kokoro_tc/unit_dose_parity.py`
  * M  `.astype 350-351` · `.isfinite 181,185,251,304,347` · `.maximum 350-351`
* `tensor_requests/p1t_tests/adapters/mutants/t2_fp16_accumulate_seq.py`
  * W  `F.pad 37`
* `tensor_requests/p1t_tests/adapters/mutants/t2_fp16_partial_sums.py`
  * W  `F.pad 38`
* `tensor_requests/p1t_tests/adapters/mutants/t6_linear_upsample.py`
  * W  `F.interpolate 19`
* `tensor_requests/p1t_tests/adapters/mutants/t6_replicate_pad.py`
  * W  `F.pad 19`
* `tensor_requests/p1t_tests/adapters/tensorcuda_stub.py`
  * D  `_C.im2col 21,80` · `tc._C.col2im 124` · `tc._C.im2col 93` · `tc.matmul 95,122` · `tc.tensor 60,71` · `tc.zeros 205`
  * M  `.astype 71` · `.mean 143,155,157,170` · `.numpy 17,64-65,217-218` · `.pow 145,158,172` · `.transpose 95,97,120,122` · `.var 144,171`
  * W  `nn.Conv2D.forward 91` · `nn.ConvTranspose2D.forward 118` · `nn.GroupNorm.forward 165`
* `tensor_requests/p1t_tests/adapters/torch_ref.py`
  * W  `F.conv1d 47` · `F.conv_transpose1d 58` · `F.group_norm 116` · `F.instance_norm 103` · `F.layer_norm 110` · `F.pad 44,131` · `nn.LSTM 82`
* `tensor_requests/p1t_tests/adapters/torch_ref_cuda.py`
  * M  `.cpu 16,106,178` · `.cuda 162,168` · `.fill_ 101` · `.numpy 106,178` · `.permute 177`
  * W  `nn.LSTM 168`
* `tensor_requests/p1t_tests/check_oracles.py`
  * W  `nn.LSTM 10` · `nn.functional.group_norm 105`
* `tensor_requests/p1t_tests/oracles.py`
  * W  `nn.LSTM 149,156` · `nn.functional.pad 46`

### Operator candidates by root and file


#### `tensor_cuda/tensor_cuda/`

* `__init__.py`  3-4,39,48-51,53-54,69-70,80-81,84,86-88,104-106,108,110,116,135-136,141,143,146,150-151,153-155,158-160,187,190,194-196,198,201,206-207,211,217,219,223,225-226,228,237,247-248,252,256,259,261,265-266,271,273,277,280,290,303,307-309,314-316,326-327,334-335,341-342,347-348,354,356-357,364,366-369,372,380,382-383,386-387,393,397,412,415,417,436,438,456,473,477,503-505,530,532-535,552,556-557,566,573-575,577,582,584,586,592-595,598,602,611-613,635,640-641,670,682,714,718,721,723,730,736-737,762-764,779,791,860,862,868,873,885,887,896-897,899,925,927-929,931,933,935,937-941,943-945,947,949,951,969,1001,1015-1019,1024,1026,1032,1034,1039-1041,1099-1100,1105-1107,1113,1116-1117,1120,1132,1141,1146,1151,1160,1167,1170-1171,1177,1186-1188,1193,1199-1200,1202-1203,1209-1211,1216,1218,1220,1228,1230,1232,1235-1236,1273,1275,1277,1280-1281,1285,1304,1307,1316,1325,1333,1343-1345,1348-1351,1353-1355,1357,1363,1368,1371-1372,1394,1396-1397,1421-1422,1426-1428,1445,1447,1467,1475,1480,1483,1486-1487,1493,1498,1505,1507,1512-1513,1526,1529-1530,1588-1589,1594,1599-1600,1603,1605,1608,1613-1614,1618,1624,1666-1667,1673,1680,1684,1686,1689,1692,1699-1701,1711,1721,1726-1727,1732-1733,1735,1741-1742,1744-1745,1751,1756-1757,1760,1770-1772,1774,1777-1779,1784,1786-1787,1789-1790,1805,1817,1830,1840,1842,1848,1851-1853,1867-1868,1870,1879,1891-1892,1895,1902,1913
* `apa_decode_session.py`  1,13,18,21,43,54,56-57,59-62,70,93,98-99,117,121,123,125-126,131,140-141,146,149,153,156,160,167,170
* `apa_packed.py`  1,3,7,11-12,14,16,19-21,23-26,28-30,32,53,57,61,63,65,67-69,71-73,75,79,88,100,122,124-126,137,139-140,144,148-149,151-152,155,167-168,173,175-176,178-179,181-183,201,209,227,233,235,238-239,241,256-257,263-265,276,278,309,323,331,335,338,344-347,353-354,361,364-367,373,375,389,399,409,431-433,435,443-446,448-449,453,456-457,463,467-468,470,479,483-484,491,494-498,500,517,521,523,526-528,531,533-534,538,541
* `apa_sp2.py`  1,5,23,46-48,50,55-57,64,66,68,73,75,88,103,111,115,117,131,138,146
* `functional.py`  4,21,23-24,26-27,29,31-32,37,48,50,53-56,58-61,65-70,72,75,79,83,88,92,94,99,112,114,117-119,122,124-127,131,134-135,140,146,150,155,157,162,164,167,169-172,174,176,179-181,183-186,188,190,192,199-205,208,216,220,223,225-227,229,234-235,237,244-249,255-257,259,265-267,269-271,274,280,283,285,287-289,294,298,300-302,304-305,308,310,312,315,319,321-322,332,334,342,344,346-347,350,352,356,360-363,375-377,396-398,400,405-406,408-411,418-419,423-424,428,431-432
* `nn.py`  1,31,33,35,59,61,66,68,70,75,77,79,82,84,100,102,110,118,125,133,136,144-146,148,151,162-163,175,197,207,211,219,222,227-229,277,287,291,295,308,310,332,357-359,375-376,378,382-383,385,388-389,392,397,404-405,411-416,419,440,442,447-451,455,484,500-501,505,509,536-537,541,546,551,559,567,579,581,583-584,595,599,608-612,615-617,620,623,628,644,646,649,653,661,670,687,694-695,699,701-706,714-715,720-723,743,772,777-778,788-791,796,801-806,817-819,823-824,829,838-840,845-846,862-863,866
* `optim.py`  1,18,30,46,48,70,72,84,86,95-99,102-103,113,127,158,166,170,183,188,193-196,223,233-234,244-247,257-258,267,271,276,280,285-286,297-302,311-313,325,331-332
* `quant.py`  1,4-5,7,25-27,30,33,35-38,40-41,44,48-52,54-55,61,65-66,72,74-75,79-80,84,86,93-108,114,122-123,125,127,129,139,143,146-150,153,157-158,164-171,173-175,177-178,180-181,183,185-186,189,194,196-204,206-209,211-212,216-217,219-223,225-228,232-234,236-241,245,252-253,255,257-260,262-265,267,271,276,278-279,283,285-286,297-298,300,305,311-314,316,318,329-330
* `quantization/__init__.py`  1,5
* `quantization/affine.py`  1,3,17,30,34,36,40,42-44,48,50,56-57,68,72,74,76,78,82,85-87,94,97,101,103-104,110,113,118-119,121-123,133-134,137-138,149,153,159,163,191,196-197,210,213,216-217,223-224,231-234

#### `/mnt/ForgeRealm/GraftRepository/core/`

* `deepseek_v2_lite_tc.py`  1,3,5-6,23-24,30-31,35,37,42-43,52,58,75,84,100,102,119,122,131,135,163,186,188-191,205,208,217,220,250-252,298,300,303,314,317,319,327,342-343,352-353,360,365-366,371-372,388,394-395,399,404,419,436,440,450,457,464-467,481,491,508-509,517-519,522-524,536,541,547,551-554,557,566,574-575,598-600,604-607,611-612,616,633,644,655,660,662,668-669,681,692,705,731,756,767,777,786,797,804,808,819-820
* `gemma4_tc.py`  3-7,10-13,16-20,24-28,56,66-68,74,79,85,93-102,104,109-111,114-115,124-128,137,147,151,153,156,160-163,165,167,170,174-175,177-178,181-189,198,200,202,207,209,213,219,223-224,237-238,240,249,258-260,268,281-282,284-286,293,299,302,305,309-310,313,315,318,320,325,341-342,355-358,361-362,364-366,368-369,372,374-375,377,382,385,392,394,396-397,403,405,413-415,419,421-422,426,437,450,455,457,460-461,463-464,466,471-473,485,494-496,500-502,512,514-515,517,530,544,546-547,549,555-558,564,570,573-575,582,584,587,589,594,600,616,620,625-626,632-633,635,638,641,644,648-650,654-656,660,666,669,675,680-681,683,689,692-695,698,706-709,711,713,717-718,722,724-725,727,729,733,736,740-742,746,749,756,758,760-761,763,776,779,790,795-796,799,801-802,808,818,822,824-828,830-832,834,836,843-845,848,855,860-863,865,867-869,872,878-879,884,896,899,901,905,911,915-917,920-921,923-924,930,950,956,987,992-993,996-997,999-1000,1010-1012,1015,1028,1033-1034,1036,1038,1045,1058-1059,1061,1064,1076,1081-1082,1088-1089,1099-1101,1105-1107,1113,1115,1138,1140
* `gpt_oss20b_tc.py`  1,3,5,23,36-43,64-65,70,72,79,81,87-88,94,134,137,147-148,154,156,158,191-192,194-196,201,206,222-223,249,268,271,280,282,286-287,294-296,300-303,306,316,322-324,328,330,334,337-342,355,365,368-370,386,388-389,394-401,404,406,411,413-415,447,450,456,458-460,462,468,474,479,484-485,489-491,499,508,512,516,522,533,536,540,549,552,558,560,564,572,580,592-593,602,607-612,614-617,623,625,627-628,641,657,694,699-700,709,714-716,728,731,742,756,758,800,815,820,822,836,852,856,858-859,872,897,904,911,960-961,966-967,970-971,975,977,983-988,999,1008,1015-1016,1030,1045,1052,1059,1063-1064,1069,1072,1075,1086,1088,1093,1097,1101,1118,1139,1163,1167,1171,1174,1176-1178,1180-1182,1187,1190-1191,1194-1195,1197,1201-1202,1205-1206,1214,1219,1235,1238,1244,1259,1264,1277-1279,1287,1291,1293,1299,1301,1308-1309,1317,1320-1321,1327,1333,1338-1339,1353,1367
* `graft_arena.py`  3,6,9,12,15,17-18,21-22,24-25,90,92-93,95,103-108,120-121,123,126-128,131-132,134,136,139-140,151,153,158,161,172-174,192,240,251,257-258,283,285,297,328,330-334,337-340,353-354,359,368,372,379,383,389-391,400,404,409-411,414-415,440-444,453-456,467,479,482-483,489,493,498,502,508,510,512,523,525,536,544,549,562,564-565,567-568,570,580-582,591,594,604-606,628,633,647,651,667,672,675,681,691-692,703,706-709,713,716,718,722-723,727-728,750,756-758,761-762,764,778,782,784-785,787,789-790,793,801,803,806,810-811,813-815,820,826,829,834-835,839-841,849-850,852,866,878,882-885,887,890,893,895,904,927,942-943,945,948-949,951,954,956,958,962-963,965,970,990,992,999-1001,1003,1006-1007,1010-1011,1013,1015,1017-1018,1031,1042-1045,1048,1067-1069,1074-1076,1078,1090,1092,1097,1107,1118,1135,1137,1147-1148,1157,1160,1164-1166,1180,1182,1185,1192,1202,1214,1219,1224,1226,1236,1241,1244,1246,1248,1250-1252,1254-1255,1263,1265-1266,1269,1274,1289,1299,1305,1316,1318,1329,1331,1338,1349,1354,1356,1363,1365,1367,1369-1371,1391-1392,1398-1399,1401-1402,1404,1406,1413,1418-1419,1421-1422,1429-1431,1435,1441-1442,1444,1446-1449,1452,1462,1466,1488,1490,1492-1494,1496-1497,1500,1519,1526-1529,1531,1541-1543,1564,1566-1567,1572,1579,1582-1585,1597,1608,1610,1615,1620,1626-1627,1629-1631,1633-1634,1637-1638,1640-1642,1652,1654,1656,1671,1673-1675,1677,1682,1698-1701,1705,1711,1714,1727-1728,1739,1741,1752,1755,1757-1758,1773,1775,1790,1793-1794,1802,1805,1807,1815,1821-1822,1826,1830,1833,1837,1840-1841,1845,1855,1860-1861,1870-1872,1875,1878,1880,1882-1883,1896,1898-1899,1901,1903,1917-1919,1921,1943-1944,1951,1963,1968-1969,1976-1977,1979,1984,1989,1998,2017,2020-2021,2027,2029,2033-2034,2039-2040,2044-2045,2067,2073-2076,2079-2080,2095,2100-2101,2103,2109-2113,2116-2117,2122,2125-2127,2129,2132-2135,2143,2151,2161-2162,2165-2166,2170,2173,2180,2186-2187,2191,2195,2205-2206,2211,2213,2219-2220,2222,2224,2231,2235,2239-2241,2246-2248,2252,2254,2256,2265-2266,2268-2269,2271,2275,2281-2283,2285,2287,2292-2293,2297,2299,2310-2312,2317,2321,2324-2326,2335,2342-2343,2348,2352,2370,2378-2379,2383,2387,2389,2401-2402,2404,2406-2408,2410,2412,2431,2433,2444-2446,2449,2452,2457,2464-2466,2468-2470,2472,2479,2498-2500,2512,2514-2515,2519-2521,2529-2535,2562-2563,2569,2577,2584-2585,2589,2599-2600,2609,2620,2624,2633,2636,2645,2652,2658,2661,2663,2670,2675,2683-2685,2688-2689,2691-2693,2700,2713,2716,2721-2722,2727-2729,2731,2733,2735-2736,2745,2755-2756,2758-2763,2766,2768-2769,2778,2784,2787,2791,2793,2808,2811,2813-2816,2820,2828,2831,2833,2841,2848,2850,2857-2858,2873,2876,2882,2893,2896-2897,2901,2907,2912,2914,2918,2922,2926,2928,2958,2966,2983,2996,2998,3000,3003,3007,3009,3018,3025,3027,3029,3078,3091,3106,3109,3112-3113,3118,3127-3128,3130,3143-3144,3152,3162,3165,3180,3184,3187,3191,3194,3212,3217,3219,3233,3248,3250-3252,3259,3261,3266,3277,3284,3290,3297,3301,3311,3323-3324,3337,3344,3346,3349,3354,3381,3387,3389,3394-3395,3400-3401,3411,3430,3445-3448,3451,3453,3457,3463,3480,3496,3499,3505,3519,3521,3526,3528,3530,3532,3539-3540,3543,3545,3549,3560,3562,3577,3580-3581,3615,3622-3626,3643,3646-3647,3649-3650,3653-3654,3658-3662,3664,3666-3668,3670-3674,3683,3689,3699,3701,3703,3717,3721,3726,3736,3741,3743-3745,3751,3758,3762,3781,3798,3802,3804-3805,3807-3808,3814,3824-3825,3828,3830-3834,3844-3846,3849,3853-3854,3867,3869,3872,3904,3928,3936,3940,3942,3954,3966,3968-3970,3976,3980,3995,4006,4023,4028,4035,4050-4051,4057,4065,4067-4069,4082,4084-4086,4088,4103,4111,4120,4130-4132,4135,4167-4168,4193,4210,4215,4275-4276,4278,4309,4316-4320,4323,4327,4329,4332-4333,4337,4351,4353,4355,4376,4408,4413,4429-4431,4454,4456,4490,4499,4507,4514,4523,4528,4532-4533,4542,4550,4558,4571,4583-4584,4587-4588,4590,4596,4599,4601-4602,4606,4613,4615,4618,4622,4635,4637-4638,4650,4652,4654,4658,4664,4667-4668,4674,4676,4680,4685-4686,4693,4709,4713,4717,4752,4759,4769,4789,4795,4800,4804,4816,4818,4820,4825,4834,4850,4855,4857-4858,4860,4870,4890,4892-4900,4903,4911-4913,4917,4931,4938,4955-4961,4963-4964,4969-4970,4974-4975,4983,4988,4990,4993-4994,4996,4999,5001-5004,5007,5022,5026,5048-5050,5052,5062,5064,5067,5072,5074,5089,5097-5098,5103,5105,5111,5116,5126,5131-5132,5136-5137,5144,5146-5148,5166,5181,5187-5192,5201,5210-5212,5219,5240,5247,5265,5271,5274-5275,5280,5282-5283,5285,5292,5301,5305,5308,5315,5330,5333,5337-5338,5340,5369-5370,5376-5377,5392,5395,5414,5418,5420-5421,5449,5452,5465,5471-5472,5474,5487,5518,5526,5529,5531-5534,5555-5556
* `graft_quant.py`  1,3-9,12-13,16-20,22-24,26,28-29,31-32,34,36-37,39-42,45-47,49,51,53-54,64-65,67-69,75-76,80,83,96,100,103-104,109-110,116,118,120,123,125,128-129,131,137,141-143,150-152,156,158,166-168,178-179,181-182,187,190-191,194-197,205,220-221,225,227,232,234,242,257,264-267,282,285-286,292,294
* `grm_demand.py`  1,3,5-7,9-11,15-16,19-20,24,28,30,45,53,60,63,70-73,86,92,104,115-116,119-120,124,131,133,138,152,161,182,199,203,220,224-225,245-246,252-253,256,263-264,276,278-281,286-287,294-295,299,314,379,389,394,398-399,401,404-405,407,435,439,442-444,448-449,451,454-458,467-468,471,474,481,483,487-488,495,499-502,509,514,516-517,521,528,543,554,563,577,580,595,598-599,615,618-619,622,662
* `kv_graft.py`  1,3,6-7,11-12,14,20,22,30,46-48,51,54,57-58,74,82-84,86,99,105,112,121,123-124,126,133-134,136-138,141-142,148,150,164,168,175,177-178,193-194,202,206,215,217,219,227,229-230,233,235,244-245,248
* `minicpm3_tc.py`  1,3-5,7-9,12,14-17,19,22-24,46-47,50,62,68-69,78-80,87-89,94-98,105,115,122,125,129-131,134,138-139,143,147,149-150,160,165-167,171-172,176,178-181,192,200-201,206-207,215-218,221-222,224,230-231,234,244-247,250,255,259,261,266-267,271,273,280-286,290,292,301,311,320,329,331,345,349-352,362,364,366,368,377-379,401,420-421,429
* `mistral7b_tc.py`  3-4,8,10,12,23,46,48,57,60,63-64,77,79-80,83,85,87-91,105,120,133,135,153-154,158,165,169,173,195,197,203,212-213,217,221,226-230,232-233,241,244,250-252,254-258,260-262,265-267,270-273,276-278,285,290-291,294-297,312-313,315,317,319,321-322,324,333-334,341,348-349,351,358-360,362,365,367,371-372,387,390,392,399-400,405,407,409-411,416,420-421,426,428-431,433-434,438,440-442,446-447,450-451,457-459,461-462,464-466,468-470,479-480,482,484,493,495,499,507,514-515,523,534,536,543-545,548-550,555,557,573,575,580,593-596,602,615,620,625-626,628-630,648,650-654,675,701-702,718,729
* `qwen35_tc.py`  1,3-7,10,14-17,21,23,48,55,86-87,90,127,131,135,138,145-146,155,163,165,170-171,182-183,187,189-190,195-197,204-205,207,210,215,222-224,226,228,230,232,234,240,244,246,248-251,256,258,265-267,270,273,281-285,291-294,302-304,314,319,327-329,343-344,352,358-359,361,363,366-367,371,373,378-379,387-389,391,393-394,398-400,409,428,430,445,449-451,468,471,473,480-481,495,500,520-521,523,526,536,538,546,548,551,553,562,565,592-596,606,609-610
* `qwen35_translation_poc.py`  1,4,25,45,47,63,85,97-99,142,178,180,182-184,188,191,194,198,210,213,215,217,231,234,236-237,246,251,253,255,267,301,383,393,412,416,424,435-436,455,459-460,493,509-510,517,533-534,540-541,566,570,634-635,639,682,685-686,693-694,698,720,722,736,768-770,772,776-778,780,784,786-788,798-800,819-821,824,826-827,829-831,833-835,844,846,854,862-867,873,879,890-893,897-899,901,907-908,912,917,955-956,958,963,973-974,979,985,1005-1010,1038-1039,1041,1105,1108,1126,1181,1207,1212,1238,1243,1262-1264,1268-1270,1272,1277-1278,1282-1285,1294-1296,1313,1320,1326,1330,1336,1346-1347,1355,1360-1361,1370,1375,1492,1534,1551-1552,1577,1595,1652,1669,1673,1676-1677,1680,1697,1713,1718,1720,1724-1725,1733-1734,1736-1742,1750-1757,1760,1769,1773,1779,1796-1797,1799,1815,1850,1852-1856,1859,1872,1886-1888,1890-1891,1958,1967,1995-1996,1998,2004,2010,2027,2058-2061,2074,2088-2089,2091,2094,2107,2119-2121,2123,2208,2228-2230,2237,2239,2241,2243,2245,2247,2258,2264-2265,2268,2270,2272,2312-2313,2321,2324,2327-2329,2369,2371,2375,2388,2398,2400-2401,2409,2418,2423,2434,2449-2450,2455-2456,2468,2488,2500,2504,2509,2522,2526-2528,2537,2546,2552,2559-2560,2563,2565-2568,2585,2593,2631,2652,2660,2668-2669,2710,2795-2796,2798-2799,2813,2826,2832,2835,2840,2850,2867,2877,2939,2946,2972,2982,2992-2994,3099,3127-3128,3132,3147,3150,3256,3258,3288,3296-3297,3309,3311,3313,3352,3356,3382,3400,3413,3419,3426,3433-3434,3437-3439,3446-3448,3469,3474,3482-3483,3501,3531-3533,3541,3547,3588-3589,3593,3608-3609,3617,3643,3658,3671,3674,3678,3744,3751,3754,3767,3801,3803-3804,3806,3808,3813-3814,3816,3825,3829,3851-3853,3865,3867,3871-3872,3887,3941,3971,4003,4066,4107,4113,4116,4120,4157-4161,4163,4190,4239,4259,4261,4263,4267,4271,4273,4276,4281,4283,4309,4311,4318,4381,4403,4423,4466,4479,4482,4504,4513,4515,4529,4535-4537,4539-4543,4545,4547-4549,4551,4553-4556,4558-4559,4561,4563,4566,4568,4570,4573,4575-4577,4580-4581,4583,4585,4587,4589,4592-4596,4599,4602,4604-4608,4610,4614,4621,4623,4625,4627-4633,4637,4644,4646,4648,4650,4652-4654,4656-4661,4668,4670,4672,4674-4678,4680-4682,4684,4686-4688,4691-4694,4699,4702-4707,4709,4714,4717,4719,4726-4732,4734,4738-4739,4743,4748,4753-4755,4757-4760,4762,4764-4765,4768-4774,4776,4778,4780,4782,4788-4789,4791-4793,4796,4798,4801-4804,4807-4809,4811-4813,4815-4818,4824-4826,4831,4833,4835-4839,4841-4842,4846-4847,4849,4851-4862,4864-4867,4869-4875,4877,4879-4880,4882-4884,4887,4892-4903,4905,4907-4908,4910,4920,4938,4959,4984,5010,5021,5038,5065,5085,5103,5118,5135,5167,5181,5206,5209-5210,5231,5250,5270,5289,5306,5323,5337,5356,5390,5409
* `qwen38_tc.py`  1,4,8,10,13-14,35-36,40,44,47-48,53,55-56,61,63,68,72,76-83,85-88,96-97,99-101,103-104,108,128,130,132,135,137-140,147,149,153,159-160,162-163,165,178,185,187,197,204,209-212,215-216,219,221,223-225,227-233,238-241,243,252-253,263-265,268-273,276,278,280,282,287,292,342-343,386,397,408,418-419,424,427-428,430,436-439,441,461-462,476-477,481,493-494,496,499-500,504-505,510,517,523,525,529,531-533,540,542,544,546,548-550,552,554,557,563-566,571,580-582,592,594,596,602,607,630,640,665-667,696,707,724,727,733-735,738,740,742-744,750,756,765,769-770,773,777,794,799,803,821,823,825,832,836,848,859-861,866,876,878,895,900,903-906,916,919,928,930,932-934,936,942,944,951,955,961,983,988-989,1008,1023,1034,1040,1044,1046,1051,1053,1064,1075,1078,1080,1086-1087,1089,1096,1106,1110,1112,1118-1119,1121,1135-1143,1145-1149,1154-1155,1157-1160,1162-1163,1167,1171,1173,1183,1186,1195,1197,1203,1216,1220,1222,1224,1233,1235,1243,1245,1247,1249,1258,1260,1307,1334,1340,1343,1346,1355-1356,1358,1374,1377-1378,1381-1387,1395,1403,1405,1407,1410-1411,1416,1418-1424,1426,1435,1437-1445,1448-1452,1456-1458,1460-1462,1468,1472,1479,1486-1487,1489-1491
* `qwen3_1p7b_tc.py`  1,3,5,7-11,14-15,17,19,22-23,26-27,39,41-44,48-49,67,84,87,94,100-101,120-121,127,129,140,145,151,168,173,175,179-182,187-190,204-205,211,213-214,224,229,239,258,260-261,268-270,273-274,276,281-282,296-297,303,305-306,316,321,349-350,352-353,362,378,380-383,386,391,406,408-411,414,434,436-439,441,447-449,451,463-464,476-477,479
* `qwen3_tc.py`  1-2,4,7-8,25,28,35,42-43,47-48,51-52,55,76,81-84,92,97,112,120,127-128,131,136
* `qwen_tc.py`  1-2,4-5,21,24,31-32,36,41-43,68,95-96,103-106

#### `/mnt/ForgeRealm/GRAPA-Native-LLM/`

* `grapa/__init__.py`  1-2,5
* `grapa/attention.py`  1-2,5-7,9-14,32,37,44,48,50,55,57,59,62,65-66,68,70,73,75,79,84,86,91,94,97,101-109,114,123-128,133-136,150,155,161,168
* `grapa/attention_mla.py`  1,3-4,7-10,13-16,18-19,21-23,39,45-46,58,60,63,65,67-69,72,74,76-79,84,92,99,103,108,115,123,126,130,134
* `grapa/cc5_branch.py`  1,3-5,25,31,39-40,43,51-52,56,70,78,81-82,87,97,102,116,125,129-130,135,158,160
* `grapa/cc5_screen.py`  1-5,31,34-35,37-39,41,43,46,48-51,54,56-59,61,65,68-69,73,77,84,88,98-99,102-103,111,119,122,124-125,128-129,147-148,151,160,163,167-168,176,184-185,193-194,200,206,208-210,212-215,218,222-223,230,232,234,236-237,242-243,247-248,250,252,275-276,279,285,292,294,305-306,310-311,314-320,325,334,344,359,363-365,367,372,374,377,379,382,387-390,392-394,409-410,413,415,417,419-420,430,432-434,444-447,450,454-455,461,467,473,483-484,503-504,527,537-538,545-546,555,561-562,588-589,594-595,597-598,615,627,631,639-640,647-648,661-662,671-672,679,683,685,687-688,695,697,700,702,706,712
* `grapa/cc5_screen_banks.py`  1-3,18-20,29-30,34-36,40-42,44,49-51,56,62,64,67,91-95,97,107,116,120,126,128-129,133-135,137-142,152,162-166,168-172,174-175,188,191,198-200,203,205,207,212
* `grapa/cc5_train.py`  1-2,7-8,12-14,17-19,21-22,24-26,36,45-46,48,64,80,87,94-99,108,112-113,121,140-141,175,195,260,262,272,281,285,287,290,299-301,303-305,308-313,318,337,339-347,364-365,367,377,380,382-383,387-388,390,396-398,402-406,408-413,415-419,423-424
* `grapa/cc5_training.py`  1-3,12-15,19,28,32,35,45,49,53,61-62,64,67,69-70
* `grapa/checkpoint.py`  1-6,11,15-16,48,68,70,72,77
* `grapa/codebooks.py`  1-2,5-7,11,15-16,25-27,31,34,40-41,46,51,56-57,59-60,64,69-70,73-74,81-82,86,90-91,97-101,104,108
* `grapa/copy_overfit_probe.py`  6-7,12,28,41,43-44,60-65,69,103,112,114-115,127,130,136,138,145,151-152,158,160-162,166-167,170,172-174,176,178,195-197,200-203,211,236-237,244-246,252-254,256,267,270-271,278,283,286,297,299,302,334-336,343,346,348,351,353,367-368,409-410,412,423-428,430,433-434,437,439-444,446-448,458,467,473,480,519,524,537,548,571,577,583-584,586,645
* `grapa/cruise.py`  1,3-6,19,28-30,32,34,39,50,58-59,66-67,73,80,83,85,88,90,93-94,96,103-104,110-111,114,117,121-123,128,132,134,137-138,140-143,147-149,163,165-167,169,175,186-187,193,197-198,203,208,211,218-221,227,235-236,239,242,248-252,257,264,267-268,277-278,281-283,285,289,300,304,310,313,321,324-328,330-331,333-335,339-340,342,362-363,366,376,392-394,416,419,431,443,453,456,473,477,490,501,512,526,536-538,546,553,557,560-561,575,585-587,597,604,608,617-618,627,635-636,638,644-645,647,653-654,656,666-667,684,742,745-746,781,794,804,806-808
* `grapa/deterministic.py`  1,3-4,6,9,13,16-17,21-23,25-26,33,36,39,41-42,104,132,134
* `grapa/evaluate.py`  1,5,8,11-13,16-20,38,51-52,63-66,103,106,158,160,177,200,213,219,227-228,234-235,247,256,269-271,273,278,281-282,288-289,291-292,310-311,316,318-319,322,332,342-344,346,349,354-355,359,365-367,369,378,386-387,390,449,467,475-476,488,498,502-504,506-508,511,513,515,522-524,535,537,541,544,573-575,584-586,589-590,597,599,601,606-607,620,622,627,632-633,638,642,645,648-649,652,657-658,660,662-663,665-667,698,707-708,726,728,742-743,745-746,766-767,776-777,783-784,830,836-839,843-844,852,854,861-862,868-870,874,881,888,894,897,902,905,910,915,918,923-924,928-929,932-933,941,943,948,951-954,959,966-967,969-971,975-976,981,988-990,996-999,1001-1002,1005,1008-1009,1017-1019,1021,1023,1036,1042,1046,1048-1049,1053,1059-1060,1062-1063,1071,1084-1085,1093,1116
* `grapa/fwd_precision.py`  1,5,11,13-15,17,19,21,32,34,37-38,41-43,47,51,53-54,56-58,60-61,64-65,68,70-73,78,86-87,89,101-104,107-108,113,119,122,126,129,142-143,145-149,151,162-164,171,183,190,195,205,232,246,263,289-291,313,329,333,339-340,342,344,347,367,377-378,396,402,426,429,448-449,454,474,481
* `grapa/grad_clip.py`  1,5-6,8,11-12,16,22-23,28,34,39,41,47-48,64
* `grapa/grad_norm.py`  1,3,5,7,11-13,15,19,21,23-27,29-30,33-34,36,38-42,44-46,53,58,60,62,64,75,77-78,87,96,101,106,108,110,116,125,129,134
* `grapa/loss.py`  1-2,4,11,20-21,23,27
* `grapa/model.py`  1-4,6-7,9-11,27-28,32-33,37-40,51,63-64
* `grapa/model_geometry.py`  1,3,15-19,38,40,50-51,57-58,61,76,85-86,93,107-108
* `grapa/model_mla.py`  1,3,10,29-30,32-34,36,40-41,49-61,73-74
* `grapa/prefix_mask.py`  1-2,4,6,9-11,18-21,23-27,29-30,32-35,40-47,49,60,65-66,69,71-72,74,84,90-93,100-101,105,109,112,114-116,128-130,134-135,152,155,173,216,218,220,230,234,236,244-247,253-254,259-260,264
* `grapa/train.py`  3-4,8-10,13-15,17-18,20-22,34,59-60,62-63,79,95,102,109-114,123,127-128,133,135-137,139,143,152-155,191,195,197,199-200,206,232,251,266,270-271,289-290,316,350,352,356,360,362,365,374-376,378-380,383-388,393,409,411-419,425,427,429,443,447-448,459,483-485,493-494,498,503,506,508,531-532,534,545,547-550,553,555-557,559-560,563-564,566,572-574,578,580-582,584-588,590-596,600,602-603,605,607,610-614,616-617,619,621-623,625,627-628,630-631,634-635,637-638,641,644,651-652,654,656-657,660,662,664-665,669-671,673,678-679,683,685,693,695,712,723-725,739,747-749,752,754,756-757,767,780,806,815,825,831-833,842,856-857,875,882,911,914-915,925-926,928-929,932,934,959,980,1046,1080,1092-1095,1098,1103-1104,1108-1109,1113,1140,1148,1150,1165-1166,1185,1203-1204,1218,1236,1244,1248,1254,1266,1274-1275,1283,1286,1299,1305,1311-1313,1316-1317,1321,1332,1344,1349
* `grapa/tripwire.py`  1,3-5,9-10,13,15,17,22-23,27,30-37,40-41,44-45,48-49,55,57,59-62,64,67,69-71,74,76-79,81-83,85,87,89-94,96,98,100-103,105-107,112-113,136-138,142-143,145-147,149-152,156-160,162-163,165-167,176-180,182,184,188-190,195,197-198,201-204,206-210,213,216,222-223,229-230,236,241,244-245,253-254,259-260,267,274,277,294,318,323,327,332,361-364,370,399-400,428,438,460,462,468-469,472,478-479,481,485,487-488,491,493-495,497,501-503,507,523,531,545,571,574-575,581,583,585,591,602,621-624,626,646,662-663,679,682,693,697,727,737-738,741-743,748,759,766,769-772,785,800,808-809,818,826-828,835,853,866,868,874,906,924,936,938-940,942-943,948,954,974,987,989,1006,1011-1012,1019,1053-1054,1071,1076,1078,1081,1084,1101,1107,1109,1111,1118,1131,1142,1162,1170,1186,1192,1202,1213,1228,1239-1240,1250-1251,1256,1265,1267,1279,1281,1298,1301,1309,1311-1312,1316-1317,1336-1338,1345,1351,1364,1375-1377,1385,1388,1390,1394-1395,1401,1411,1415,1423,1429,1432-1433,1435-1436,1439,1451,1467,1491,1497,1505,1512
* `grapa/update_clip.py`  1,3-5,7-8,12,18-20,22,25,27,30-33,35,40,42-43,48,54,58,68,73-75,89,94-95,98-99,107,114,125
* `orders/seeds/attn_probe_cc9_lead.py`  1-5,11,18,29,34,37-40,52-54,56,60,62-63,65,70,77-83
* `scripts/bp_census_1.py`  1-2,5-6,8,28-31,33-36,39-40,43,49,78,86,94-95,104,114,118,120-121,124-125,133,136,142,153,167,170,174,187,201,204-207,217-218,221-223,231-232,235-240,268,270-271,294,296-297,310-311,320,345,349,361,366,372-373,390-392,400,407-408,427,429-430,441,447,450-451,453,457,466,474,478-479,484
* `scripts/bp_census_1_cpu.py`  1,6,42,56,58-59,61,72,81-82,86,106,108-111,114-119,125-129
* `scripts/cc10_ablation.py`  1-2,4,6-10,12-18,20-22,24-25,27,45,50-55,57,59-60,62,64-66,68,70,72,74,76-77,79-80,82,84,86-89,91,93,95,97,102,108-109,111-112,114,116,118,135,137,148-149,156,162,176,186-193,198,209,215-217,221-222,224-230,235-237,239,241,244,247,249-250,252-253,255-256,258,262,266,268,270-271,273-274,276-281,283-284,286-287,290,293,296-297,301-303,306-307,309,312-313,316-317,320-321,325,328-329,332,336-337,340,344,346-347,349-350,353-354,357-358,361-362,365,370-371,373-374,377,380,382,385,387,390-391,393,397-398,402-405,408,412,414,416,420,422,424,428,430,432,436,438,440,444,446,448,452,454,456,460,462,467-471,474,478,482,486,490,494,498,502,505,508,511,514,517,520,524,528,537-538,541,545,549,556,560,567,569,573-575,578,589,594-597,601,616,619-620,622,637-639,651-654,680,683,689-693,696,700,703,714,720-721,730,733,735,740,743,747,751,760,763,765,774,776-778,780,785,788,799,805,811,814-815,817,823,828,835,839,844-845,847,851,854-855,857,861,863,874-875,878,890,893-894,896,898-899,908,910-911,914,917,921,923-924,927,929,932,934-936,938,941,943-944,946,948-949,960,962-963,966,969,972,974,978-979,981,984,986,988,992,994,996,998-1001,1004,1006-1007,1009,1011-1012,1023,1025-1026,1029,1032,1035,1037,1042-1043,1045,1047,1049,1051,1054,1056,1059-1061,1066,1068-1069,1071,1075,1077,1079,1081-1083,1086,1088,1091-1092,1094-1095,1097,1099-1100,1108-1113,1115,1123-1125,1128,1130,1132,1136-1138,1140,1148-1150,1153,1155,1158,1164,1166,1168,1170,1178-1180,1183,1185,1187,1189,1191,1194,1202,1204-1205,1216,1224,1229-1230,1233,1236,1239,1241,1243,1245-1246,1251,1253,1258-1259,1262,1264,1266,1268,1270-1271,1277,1279,1284-1285,1288,1290,1292-1294,1298-1299,1302,1307,1311,1316-1317,1325,1327-1328,1331,1334-1336,1339,1341,1346-1347,1349,1351,1353,1355,1357,1360,1362,1365,1367-1368,1370,1372-1373,1386,1389,1391,1393,1396,1399,1405-1406,1409,1411,1414-1415,1420-1421,1423,1426,1429,1431,1438,1443,1445,1449,1453-1454,1456,1467,1472,1482,1488,1491-1492,1495-1496,1500,1506,1512,1517,1521,1528,1556,1572,1578,1580,1583,1585,1596-1599,1605,1629,1631,1634,1637,1639-1640,1643,1646,1655,1663,1666,1670,1672,1675,1677,1683-1685,1691,1706,1710,1718,1769,1777,1783-1785,1788,1793,1796,1799-1800,1802,1812-1814,1821,1828,1837,1847,1850-1854,1857,1869,1876-1877,1881,1894,1897,1905,1908,1918,1926,1933,1935-1937,1947-1948,1950,1959-1961,1967,1979-1982,1993,2019-2023,2033,2046,2048-2050,2059,2062-2064,2067,2080,2082,2092,2095,2107,2117,2142,2146,2159,2181-2184,2189-2191,2196,2199,2202,2204,2206,2208,2210,2212,2220-2222,2226,2229,2231-2233,2243-2244,2250,2254-2256,2258,2263,2265,2267,2278,2280-2281,2285-2287,2289-2290,2300-2302,2306-2307,2316-2317,2319,2323,2341,2344,2346-2347,2354-2358,2362-2364,2367,2369,2371-2372,2376-2378,2385,2398,2404,2411-2414,2418,2420,2422-2423,2426,2428,2430,2433,2437-2438,2440,2461,2468-2470,2473,2475,2482,2486-2487,2499,2504-2506,2511-2512,2524-2529,2545,2551,2559,2562,2565,2572,2586,2597-2598,2601-2602,2606,2610-2613,2620,2624-2626,2629,2632,2638-2640,2644,2647,2651-2653,2655,2668,2681,2686,2688-2689,2699-2701,2706,2725,2731,2733-2735,2741,2743,2745,2747,2751,2763,2782,2788,2790-2791,2797,2799-2800,2805,2810-2811,2815-2816,2818-2822,2830,2834-2836,2841,2843,2847,2849,2857,2860,2862,2864,2866,2868-2869,2874-2875,2877,2882,2886,2894,2900,2905,2909-2912,2916-2918,2921,2928,2931,2935,2938,2942,2967,2970,2972-2973,2978-2986,3010,3013-3016,3019-3021,3024-3026,3031-3032,3036,3048-3049,3056,3059,3069-3070,3087,3109,3170,3172-3173,3176-3177,3182,3187-3190,3196-3197,3201,3205,3209,3213,3224,3229,3247,3262,3278,3341,3344-3345,3347,3349,3356,3364,3383-3386,3394,3399,3418,3426,3432,3498,3513,3558,3561,3565,3570,3574,3587,3592,3606,3610,3615,3628,3636-3637,3651-3657,3667,3681,3685,3696,3718,3722-3723,3734,3751-3752,3767-3770
* `scripts/cc17_common.py`  1-2,4-8,21,29,35,37,51,58,63,85,94,138,141-144,171,176,187
* `scripts/cc27_mem_attention.py`  1-2,4-5,7-8,24,37,39-40,45-46,49-51,53-56,58,60,62,64,70-71,81,89,99-100,105-107,118,120,122,142,144,156,159-160
* `scripts/cc27_tiny.py`  1,3-6,28-29,33,45,47,51,66,68,76,86-87,93,100,102-103,128-130,137,143-144,153,160-161,164,182,206-207,253-254
* `scripts/cc28_tiny.py`  1,3-5,25-26,30,46,48,51,65,85,88,112,116,123-126,133,153-154,158,160,165,171,176,181-182,184,193,199,204,211-212,229,254-255,300-301
* `scripts/cc29_tiny.py`  1,3-6,27-28,32,51,58,70,72-74,81,83,88,99,114,117,143,147,149,156-159,179-180,184,186,191,197,202,207-208,210,220,225,230,239-240,257,282-283,327-328
* `scripts/cc30_tiny.py`  1,3,5-7,28-29,33,53,63,75,87,91,95,110-111,117-118,122,124,141-142,147,159,174,177,204,208,210,217-220,240-241,245,247,252,258,263,268-269,271,278,283,288,311-312,329,353-354,400-401
* `scripts/cc31_bind_readout.py`  1-2,5-9,22,31,33,43,51-52,59-60,66-67,70,82-84,108,110,113,123-124,126-127,135-136,147,153,161,163,169,180-181,183-184,186,191,194-195,198,202,206-207,209,211,213,215,218,223,227-228,230,232,234,238,242,244,248,250,258-261,282,284,304-306,308,311,313,319,332,336,339,341,351,360,368,375,379-380,384,390,392,423,430-431,438-439,445,458-459,465,469
* `scripts/cc31_bridge_readout.py`  1-2,4,6,32-33,51,71,75,84,89,91,102-104,109,116,145-148,164,166,168,170,173,180,182,192,194,205-206,209,224,227,230-231,233,235-236,243,245,250,253,264-265,267,269-270,275,277,279,284,292-293,298,300,308,328
* `scripts/cc31_bridge_run.py`  1-2,4-6,21,30-31,40,52,59,63,82,84,91,98-99,101,106-107,113-115,117-124,126,131,133,140-141,150,157,162,165,168,172-173,183-184,187,191,194,196,202,206,211,213,217,225,243-244,254,256,262,264-266,268-273,276-278,282-284,290,294-295,300,303,308,314,319,324,330
* `scripts/cc32_bind_sensor.py`  1-2,5-6,8,19,27,29-30,44,56-57,77-78,87,94,105,112-114
* `scripts/cc34_cpu_model.py`  1-2,4-6,10,13,15,17,37,40,44,51,61-62,72,79,82,85,89-91,94,97-99,101,105-106,109-112,119-121,125,133,137-138,143-144,146,150,156,158-159,163,168,176,178-182,185,194-195,198
* `scripts/cc34_probe.py`  1-2,4-5,9,11-12,14,17,19-22,36,42-43,63-64,72,74,80,88,94-95,99,103,113-115,121-126,134,137,148,155,157,159,176-177,179-180,182,184,186-188,191-193,195-196,200-202,204,206-207,211-212
* `scripts/cc36_adam_anatomy.py`  1-2,9-10,13,15,17-19,23-25,27,30-31,33,37,50,55-56,58-61,64-66,71,78,95,126,130-132,135,143-144,152,166,173,177-179,181,192-193,195-198,200-202,204,206,219,223,245,249-250,252-253,268,272,288-293,295,298,300,307,310,315,325,327-329,331-332,335,337-338,342-344,358,360,364,377-378,380-381,383-385,400,402,410-411,414,416-417,419-420,423-424,428-431,433,440-441,443,447,454-458,461,464,468-469,472-475,477-481,493,496,503,509,518,520-524,526,533,540,544,551-552,559-562,574,576-584,587,589-591,593-594,597-604,606,608-619,621,632,636,641,645,649,652,664,669,671,677,679,685-687,689,691-694,706,726,731,734,737,739,743,746,748,751-752,758,760-761,765,775,780,783,786-789,791,794-796,798-800,811,819,825,827,829,831,833-836,839-840,844-845,850,855-856,863-864,870,880,886-888,890-891,894,901,903,909,912,915-916,918,920-921,923-924,927,932,938,944,947-948,950,960-961,988
* `scripts/cc36_uclip_gpu_smoke.py`  1-2,7,12,15,18,20,27-28,47-48,55,78,82,85-86,91,97
* `scripts/cc37_v3_seal.py`  1-2,4,7,9-10,13,15,17-18,21,27-29,34,37,41,46,49-50,54-56,60,64,69,71-72,78-81,100,137,159,166,178,180,182,186,188,192,199,208,210,233,243,249-250,254,261,279,282-284,291,293,300-302,304,314,321-322,332,342,353,360,377,387,391,412,420,430,441,446-447,452,454,465,470,472,475-476,489,500,502-503,509-511,520,528,541,546,548,575,581-582,587,615-616,620-621,623,644,650,652,658,661,674-676,679,682-685,693,705,707-710,713,724,726-727,729-730
* `scripts/cc38_counterfactual.py`  1-2,4-6,10-11,13,19-20,23-24,26,28,30-32,34,36-39,41,43,45-46,49,53-54,71,77,79,81,83-85,87-88,91,94,96-97,110,128,135,140,143-145,149-153,157-158,163-164,170,174,176,183,193-196,199,205,207,211-213,216,231-232,234,246,267,269-273,276,280,282,284,290,301,310,324,329,333,338,340,345,348,351,363,366,380,385,390,401,417-419,421-422,436-439,441,450-451,456,465,468-470,480-482,486-487,490,492-494,496,498-500,502-503,505,509,511,517,529,538,546,554-555,558,561,573-579,585-593,595-598,600,602,604-605,612-616,619,624-629,631,635,648-650,653,655,660-665,669,671,674,682,689,691,693-694,697-699,701-702,714-715,729,735,748,751-753,758,760,762-763,777-778,790,792,794,801,804,808,810,814-815,822,824,827,835,843-844,847,849-851,856-858,860-862,872-873,876,878-879,884,888,892,906-907,913,922,927-929,931,933,936-937,939-940,942,946-947,956,961-962,985,988,997-998,1004,1009,1023,1031,1043,1045,1051,1053,1060-1061,1071-1073,1081,1084-1085,1093
* `scripts/cc39_grad_variants.py`  1,6-10,12-13,15-16,19-22,24,28,31,35,39-40,42-43,46-48,50,52,57-58,62,64,66,68,72-73,75-77,79-83,86,88-91,93-94,111,115-118,122,126-128,162,190,232,236,239,245,247,254,257,259,265-266,270,279,287,301-302,312,320,329,334,341,350,352,355,357,359,366,372,376,381-382,394,399,405,408,429,438,447,459,479,481,496,508,517,520,522-523,526,548,554-561,570,573,581,588-591,594-598,602-603,609,615,628-631,634-638,642,645-646,655,658,661-662,672,688-690,692-693,699-700,710-711,714,721,724,727,729,732,734,740-744,747-748,760,762,767,774,779,781,787,792-793,796,800,802,805-806,809,812-813,815-817,821,829,836-837,839-842,844,848,850,865,873,875,878-879,888,902,904-905,918,923,928,930,933-934,938,964,969-972,974,976-983,986,990-992
* `scripts/cc3_swap_census.py`  1-2,4-5,7,28,40-44,46-48,50-69,71-72,84,90,94,102,107,133-134,152-153,157,168,170-171,173-174,180-181,183-184,186,196-197,205,211-213,215,218-219,226-228,232-233,236-237,242,244,246-247,254,264-265,267,275-277,280,286-287,298,301-302,309-310,312,318,320,324,326,332,340-342,348-349,351,356,360-361,363,366,371,375,379,381,385-389,395-397,404-405,408,426,435,437,439,450-451,454-458,462-465,469,484,495-496,498-500,503-505,537,539,558-559,567,571,577,579-580,584,589-590,592-594,598-599,601-602,622-625,628-629,637,640-641,650,653-654,671,673,689,691,696-697,705-706,711-714,721,723,728-729,731,737,752,764-765,768,774-775,777,792-793,805-806,808,813-814,821,824-833,837-839,847,849-850,852,856-857,860-861,869-870,876,882-883,900,905,907-908,918,920-921,933-934,942-945,956,964,978,994-995,1007-1008,1011-1012,1018,1026,1032,1035-1036,1042,1046,1048,1052,1058,1078,1080,1103,1111,1113,1118,1125,1129,1131,1144,1151,1155,1157,1167,1177,1181,1191,1194,1196,1204,1206-1209,1212,1229,1239,1250,1257,1259,1266-1269,1273,1275,1279,1281-1282,1284-1285,1288,1291,1296,1303,1307-1309,1311-1312,1314-1315,1319-1320,1330-1331,1333-1334,1338,1340,1353-1354,1370,1383
* `scripts/cc41_fwd_precision.py`  1-2,6-10,12-13,15-17,19-20,22-24,27-29,31,35-40,42,44-47,49-52,55-57,59,75,82-87,90,93-96,98-101,103,106,108,115-116,127,139,141,143-144,152,158,160,164,166-172,174,184-186,193,198,200-204,206-207,209,211,213,216-217,222-225,231-233,236-237,245-246,248-249,251,253,257,260,272,288-290,295,316-318,332,352-353,355,358,374,392,401,413-414,418-419,425,445,449,451-453,459,468,476,481-483,489,500-501,504-505,516-519,521-523,525-527,530,533-535,537-540,542-547,555,559-560,562,564,566,575,581,588,591,596-597,599-601,603-604,609,611,614-619,621-622,624-626,628,630-631,635-636,638,640,642,644,647-648,650,653-659,666,669,677,680,683,687,698,705,715,727,752,754,764-765,786,788-789,791,793,797,802,807,809,814-815,817,819-820,823,825,828-829,842,848,850,855,858,860,863-864,867-868,875-876,884,887,901,907,912,914,923,930,933,944,951,955,964-965,969,980,984-985,987,998,1000-1002,1006,1008,1016,1019-1022,1025-1026,1028-1032,1036-1038,1040-1041,1043-1044,1046-1051,1058
* `scripts/cc42_engine_gate.py`  1-2,4,7-10,12-13,15,19,26-30,32-33,37-39,41-45,47,49,58-59,63,65-67,79,90-91,93,95,98,100-103,105,107-109,112,122-123,136-137,148-149,152,162-163,171,173,178,188,190-192,199,203,205,207,209-212,220,223-224,248,254-256,260,263-265,269,272-273,279-280,282-283,285-286,293,296,307-308,310,318,343-344,352,354,356,358,360,372,398-399,403,423,437,441,443,449,473,475,499,505,509,522-523,526-527,547-548,552,554,557-558,560,562-564,567,570-571
* `scripts/cc46_determinism.py`  1-2,4-5,7-9,11,13-14,16-17,21-22,25-26,28-30,32-33,35,39-40,44-45,47,52-54,56-57,59-60,64-66,68,71,93,99-100,103-105,107,110-116,122-125,127,129-132,135-136,138-139,144-145,149-152,154,164,166,170,172,179,183,194-199,201,203-206,208-209,214-215,217,220-224,226-230,232,234-237,240-246,248,251,256,261,263,270-271,273,276,279,281,283,288,290-291,293,296,298-299,301,304-306,318,330,335,341,343,345,347-348,352-353,356,358-359,363,365,369,372-375,377,379,384,386-387,409,413,415,417,433,449,476,489,502,528,569,571-572,574-575,579,583-584,586-588,590,592,594,610-611,623,640-641,644,648-650,654,659,665,667-671,674-676,680,683,686-688,699,708,711,724-725,727,733,740,742,748,756,758,768-769,771-772,776-777,779,781-782,794,803,809,815-816,818,820,828-829,834,836,841-842,854-855,878,884,914-915,922,927,931,937,939-940,947,951-952,966,969,971,973,975,982,985,995,999,1004,1007-1008,1014,1016,1029,1031,1033,1037,1044-1047,1051-1053,1060,1070,1073,1075,1085,1087,1090,1092,1105,1124,1129,1131,1135,1137,1148-1149,1164,1166-1167,1185-1187,1192,1198,1229,1246-1247,1252,1255-1256,1270,1275-1276,1279-1280,1284,1288,1291,1311,1319,1321,1323,1327-1329,1333,1339-1341,1363,1365-1366,1368-1370,1379,1382,1410,1413-1414,1416-1419,1421,1423,1425,1427,1430-1432,1438-1439,1446-1447,1451,1467,1469,1471,1476,1479,1483-1487,1490-1493,1496-1497,1499-1501,1505,1516,1518-1519,1524-1525,1536,1541-1543,1546,1548,1550-1551,1554-1555,1567-1569,1572,1575,1577,1581-1582,1585-1586,1592,1600,1602,1609,1611,1616-1617,1625,1627,1632,1641,1647-1648,1650,1652,1657-1658,1660-1661,1670-1671,1696,1699-1700,1709,1716,1718,1720,1737-1738,1747-1748,1760,1768,1771-1772,1774,1776-1777,1782,1790,1794,1802,1817,1833,1835-1836,1858-1859,1866,1871,1886,1889,1891,1893,1895,1902,1905,1915,1920,1925,1930,1933-1934,1940,1943,1952-1954,1959,1968-1969,1977-1983,1985,1987,1989-1990,1992-1994,1996,1999-2007,2017,2019-2020
* `scripts/cc46_grad_anatomy.py`  1,4-5,10,12-15,17,21-23,26,29-33,35,37-42,46-48,53-56,59-61,64-65,67,69,71-72,90,96,109,112-114,116-118,121-122,124,130,132,141-143,154,156,158-162,169-171,177-178,180,182,185,187-189,194-196,198-199,202,205,207-208,210,219,224-226,228,235-237,242,245,249-250,252,257-258,263,265-266,288,295,300-301,311,313,322,326,328,332,350,358,360,362-363,368,373,375-376,402,404,420-422,424-425,427-428,438,442-443,455-456,458,465,468-469,471-473,475-477,479,482,484,491,504,512,515-516,518-520,522,529-530,534,537,548,552,558,562,573,587,595-598,608,620,632,634,636,647,664,678,682,699,723,726,730,733,750,757,766,768-769,777,791,811,815-816,818-819,829,834-835,837-839,843,847,857,867-868,879,881,891,898-900,904,912,927-928,930,943,947,952,966,972-978,989-990,995,1001,1003-1008,1014,1018-1019,1022-1024,1026-1028,1034,1040,1042-1045,1047-1048,1050-1052,1061,1064,1079,1083-1084,1086,1088,1105,1108,1110-1112,1116,1118,1121,1124,1128,1130,1136-1138,1140-1141,1143-1145,1152,1155-1156,1159-1161,1164,1169,1172,1175-1176,1184,1188-1189,1191,1198,1202,1230,1237,1247-1248,1257,1259-1260,1265,1267,1286,1288,1291,1294-1295,1298,1303,1305,1313-1314,1317-1318,1320,1328-1330,1332,1341
* `scripts/cc46c_reduction_probe.py`  1-2,4-5,7-8,10-11,13-14,16-18,22-24,29-30,32-33,35-36,39,41,58,66-68,72,74-76,79-82,86,88,93,96,114-117,125,131,153-154,173-174,177,179-181,194,203,211,213,218,225,232,248,251,255,257,287,299,312,316,321,338-340
* `scripts/cc47_ring_cost.py`  1-2,6,9,12,14,16-19,21-25,27-33,35,38-39,52,56-58,60-65,67,79,98,101,105,110,118,120-121,129-131,135,148-149,154,161,173,189,196,198,204-205,208-209,211-212,215-217,219,224,231,237,242,250,263,271,279,291,294-297,299-300,308,312,319,322,330,333,338,343,351,356,361,366-367,369,376,379-380,383-384,387-388,390-392,394-396,398,400,402,404,411,413,415
* `scripts/cc49_blow_anatomy.py`  1-2,5,10-12,14-15,20-23,25-27,29-33,35,37,39-41,44-47,49-52,54-59,77,82,95,97,99-100,102-108,112,123,126,150-151,156,160,165-166,169,171,173,177,181,183-187,192,196,199-201,210,214,217,221-222,227,233-235,239,243-244,246-249,272,277-278,289-290,293,298-300,302,308,310-312,314-316,318,320,329,347,350,354,356-357,359-360,362,368-369,384,392,400,416,425,438,446,472,482,488-489,493,507,512-513,519-521,527,531,540-542,544,548,555,575,584,586-588,592,602,614-615,627,629,647,655,660-661,664,666-669,671-672,678,681,693-697,701,723,727-728,741-742,746,758-760,782-783,787,790-795,799-802,805
* `scripts/cc49_regen.py`  1-2,4-8,10-12,14-16,19,21-22,25,28,32-34,36,40-41,43,46,49-50,54,58,60-61,63-65,67-71,93,96-98,109-110,112,116-118,120,123-126,129,154,175,187,208,213,224,234,236,240,242,250-251,256-257,259-260,262,287,292-293,301,308,325,327,343-344,350,352-355,371-372,374-377,380-383,387,401,406,423,427,434,446,455,460,463-465,480,502,563,573,593,596,603,607,615-616,626,634,648,652-653,659-661,694-695,697-698,708,719-720,725,730-731,739,748,750-752,777,783,785-786,790,795,797,801-802,813,815,818-819,825,837,842-844,846,856,858,860,864-865,868-870,873,882,885,887,890,902,914,919-920,940-942,956,964,969,971,974,993,1005-1006,1013,1020-1022,1024,1060,1075,1085-1086,1095,1101-1102,1105,1108,1133,1136,1140-1141,1143,1157,1163-1164,1171,1180-1182,1184,1187-1190,1192-1193,1199
* `scripts/cc58_bind_anatomy.py`  1-2,4-5,7-8,23,31,38-40,49,59,61,74,77,79-80,87-88,90,92-94,97,99-100,104,132-133,139-140,156,172,179-180,185,188-189,193,196,199,201-202,205,223,227,235,237,239,242,247-248,250-252,257,270-271,274-278,286,289,291,293,299,305-306,317,320,325,327,329,335,351-352,355,362-364,367,370-371,382,387,389,399,401,403,412,414-415,419-421,432,437-439,445,452,458,461,463,469,471,474,476,478,480-482,484,486,488,491,504-505
* `scripts/cc5_batch_diagnostic.py`  3,5,16,24,28-30,33-34,36,46,59,66,78,82-83
* `scripts/cc60_unit_census.py`  1-2,5-6,9-12,14-17,19,21,26-29,33-34,41-42,47,64,69,74-78,80,83,85,91,93-94,103,128,130,132,134,137-139,141,143-144,148,154,156-161,164-165,171,173,194-196,198-199,201,203,206-212,214-215,217,219,221,223-225,228-230,237,239-240,244,246,248,253-254,256,259,263,267,273-274,277-281,284-286,288-290,292,296,299,304,308-310,317,319-320,323,328-330,336-338,341,344,346,349,355-359,361-362,364-365,371-375,378,385,389,394-395,399-400,402-405,408-409,428,432-433,457,461,463-465,473,478-479,486,495,497-500,504-508,513,519,521-523,526-528,531-536,538-541,546,550-554,561-565,567-568,572-573,576-584,588-592,596,601,605,608,615-621,624-626,636,638-643,650,666,670-672,678,683,686-687,695,707-709,711,713,724,727,729,733,748,768,776-777,781,783,785,788-789,792-793,799,810,813-814,816,864,868,870,872,892,897,900,903,908-912,932,941,945-950,956,965,969,980,982,998,1001,1006-1007,1009-1011,1013-1014,1017,1034,1050,1059,1062-1063,1066,1074,1078,1086,1099,1139,1141-1142,1145,1147,1154,1157-1158,1160-1161,1166,1170,1191,1196,1198,1207,1212-1216,1218-1219,1221-1223,1225-1226,1235-1237,1239-1241,1243-1244,1246-1247,1257-1258,1268,1272,1277,1279,1282,1287,1294,1302,1308-1309,1311,1315,1321,1326-1327,1330,1336,1340,1347,1355,1357,1359,1362-1363,1365-1366,1368,1379,1402-1403,1436-1437,1443,1445,1459,1461-1462,1464-1466,1470,1472,1474,1476,1483,1488,1492,1494,1499-1500,1503-1504,1507,1515,1521,1523,1525,1529,1532,1535,1541,1563,1567,1581,1584,1598,1612,1624,1632,1634,1638,1645,1650,1654,1660,1662,1664,1666,1674-1675,1677,1680-1682,1685-1686,1692,1695,1703,1705,1715,1717,1724-1725,1731,1733,1739-1740,1742,1744,1750,1752,1754,1762-1764,1769-1770,1782-1783,1797,1819-1823,1828,1834,1843,1849-1850,1859-1861,1863,1876,1890,1893-1894,1914,1918,1929,1934,1936-1937,1940,1944,1974,1978,1984-1986,1988,1999,2008,2012,2016,2023,2032,2044-2045,2052-2053,2069,2077,2082,2084,2087-2089,2093,2096,2098,2101,2103-2104,2106,2109-2110,2120,2124,2126,2128,2143,2145-2146,2156,2162-2163,2165,2168,2172,2184-2185,2191,2195,2199,2201,2205-2206,2208,2215,2217,2223-2225,2229,2245,2255,2260,2281-2284,2286,2289-2291,2302-2305,2314,2323,2325,2329,2335,2337,2342,2356,2363,2366,2370,2372,2374,2381,2383,2390,2393,2406,2410,2417,2423-2425,2428,2433-2434,2436,2441,2455,2461,2464-2465,2476,2481-2482,2489,2501-2502,2509-2510,2526,2532,2545,2549,2553,2575,2586,2605,2608-2609,2611-2617,2630,2648-2649,2654,2658,2660-2661,2663,2665,2671-2677,2683,2694,2697-2700,2704,2714,2716,2723-2724
* `scripts/cc61_unknown_decision.py`  1,8,10,12,14,16-17,20,23,29,32-35,37-41,46-48,53,71,78,82-83,85,88-92,94-100,102,106,113-115,117,129-139,142,144-145,147,155,175-182,184,186-191,193-194,196-199,202-204,207-208,210-212,214-215,220-222,228-229,232,234-237,240,244,246,249,251,253-264,266-268,270,273-274,276,296,300-301,332,337,339-340,344,348,355-356,358-362,369,372,395-396,398,400,410,426,432-433,440,443,449,452-455,473,481,488-491,493,495-498,506,508-509,513,576,579,582,613,641-642,651,655,657,660-661,668-669,671-673,677-679,682-688,690-691,693,700,705,712,714,716-717,724-726,732-733,737,739,754,756,758,769,771,773,785-786,792,801,808-809,814-815,818,825-826,830-831,833,847,849,855,857,859,862,864,866,870,873-876,890,894,897,900,909,930,935,942,955,963,971,975,983,996,1009,1018,1023,1033,1036,1038,1046,1054,1058,1072,1076,1089,1097,1104-1105,1114,1119,1126-1127,1134,1144,1152,1158,1168,1171,1178,1181,1184,1186,1188-1189,1193-1195,1199-1200,1208-1210,1212-1213,1215-1217,1224-1225,1228-1229,1234,1236,1240,1250,1253,1259,1268,1274,1304,1317,1324,1333,1335,1337-1339,1341,1345-1347,1350-1351,1354-1355,1358,1369,1379,1382-1385,1396-1397,1412,1415,1426,1432,1443,1471,1473,1486,1491,1494,1500,1502-1505,1511,1524,1529,1552-1556,1560,1568,1577,1579-1581,1595,1607,1609-1610,1616-1617,1632-1635,1641
* `scripts/cc67_tiny.py`  1,3-5,8-9,40,43,47-48,52,62,68,71,73-74,79-80,88-90,92-93,112-114,120-122,130,136,142-144,148-150,153-154,157-159,161,169,177,179,187-188,197-205,207,234-236,241,246,266,277,289,296,305-306,315,323-324,343,364,369-370,377,382-383,388-389,392,407-408,410,413,415,418,420,429,439-440,442,454,457,463,469,471,479-480,482,488,498,510,513,517,529,543,554,557-558,561,580,607,616
* `scripts/cc68_tiny.py`  1,3-6,8,10-11,40-41,45,50,55,60,63,65-66,68,75,82,84-85,97,102,106,110,112,117,119,122,132,145,154,162,173,177-178,191,195-196,213,215,218-219,222,224,240,254,259-260,272,277,288,294,304,315,317,329,341,346-347,355,364,378,390,393-394,397,416,442,451
* `scripts/cc69_write_time.py`  1-2,4,6-11,30,33,36-40,43,45,48-49,58,72,94,98-100,104,110,112,115,120-121,124-125,127,135,137-138,140,143-144,147-148,150,158,160-161,166,169,172-173,175-177,186,188,195,200-201,203,206,208,210,212-213,216,219,226,232,234,244,251,253-255,265,285,287-288,293,298-299,304,307-308,312-318,323-324,327,335-337,340,342-346,350-352,355,364,366,372,380,383,388-389,393,395-397,402,407,410,416-417,425-427,429-430,435-436,444,451,453,455,466,468,472,477-479,481,483,488,496,503,507,510-513,527-528,530,532-533,543,545,547,550,557,565-566,570,572,576,580,589-590,598,600,602-603,609-610,631,635,639,644,646,648,655-656,665,673-674,677,680-681,691,697,699,704,710,732,734-736,739,747-749,757,762,782
* `scripts/cc72_query_side.py`  1-2,4,6,9-10,27,30,33-36,39-41,61,71,84,90,93,95-96,102,107,110,114,132,153-154,156,169,171-172,174-176,194,197,204,208,219-220,226,229-230,235,238-242,247-248,252-254,261,264,274,278-279,286,292,301,304,309,316,333-334,336,338-339,343-345,355,358-361,364,379-383,386-387,390,393-394,396,416,421,430,437,447,451,457,464,472,474-475,480-481,487,492,494,496,501,506,513,517,521,525,532,536,538,541,547,550-552,557,561-565,569-570,573,575-576,578,583-584,590,592-593,603,608,612,619-620,622,624,628,631,636,642,647,649,652-660,666,679-680,684-685,689,693-694,697-699,704-705,715-716,719-720,732-734,739,741,748-750,752-756,758,773
* `scripts/cc73_report.py`  1,3-7,24,36,41,54,59-61,64-67,69-75,77,82,88-89,95,98,106-108,113,125,129,135-136,141,146,153-154,156,158,173-174,181,187-188,192,196,199,205,227,236,246-247,249,251,259,275,278-282,284,290-292,295,299-301,307,315,326,336,344,353,368,373,379,405,409-410,415-416,418,427-428,433,439,441,446-447,455,471,473-474,479,484,487,489,498-500,502,508,512-513,521,526,530,538-539,553-554,563,566,570,576,589-592,597-598,601
* `scripts/cc8/lead_loss.py`  1,3-5,7-9,19,29,32-33,36,39,41-42,44,47-48,51,55,61-64,66,73,87,89-90,100-102,104-106
* `scripts/cc9_iid_eval.py`  1-2,4-7,9-10,25,42-43,56,60,63-65,75-76,78,80,99,110-111,128-133,135-136,142-143,148,150,179,191,194,202,217,231,241,257,272,291,295,299,312-313,319-320,337,342-343,345-348,359,365-366,368,376,386-387,399-402,419-420,435,437-439,463,465-466,496,498-499,515,519-520,523,526,531,535,548
* `scripts/cc9_swap_gap.py`  1-2,4-9,21,36-38,55-56,71-74,82,90,92-94,114,116,139-140,153,163,168,173-174,179,191-192,194,197,199,202
* `scripts/g1_fluency.py`  1-2,4,8-10,25,30,36,43,46,51,53-54,60,68,70,72-74,95,97,113,136-137,139,141,146-147,150,152,154-155,157-162,166,169-170,174,183-184,186-187,193,199,201,226,228-229,233,235-236,244,253,269,271,273-275,282,290,297-298,305,315,325
* `scripts/g2_closed_book.py`  1-2,5-11,22,42-43,47,52-59,63,65,67-68,72-73,75-78,90,92,96,100,107,109,111,113,117,119,124,127,146,149,153,155-157,160,163,175,177,180-181,189,198-200,205-207,209-210,214,223,229,233,251,254,270,285-286,293,297,309-310
* `scripts/g3l_mem_likelihood.py`  1-2,4-5,18,32-34,36,44-45,48-49,63-64,69-70,77-78,81-84,87,89,104,130,132
* `scripts/run7/ga1s_preamble.py`  1,3-6,27,50,109,112,114-115,120-121,157,167-168,181,192-194,196-198,200,203,208-210,215,218,223-224,231,237,241,251,255,267,272-273,276,279,284,300,303-304,306,308,310-311,326-327,331,335,340,343-347,351,358,376,380,382,385-386,390,393,398,400,402,412,414,422,433,435,438,440,442,444-445,464,466,473,475,485,487-489,493-497,501,511,518-520,522,524,539,542-544,548,551,556,560,568,586,589,602-603,605
* `tests/cc35_standin.py`  1,3-5,8,20-21,26,32,42,64-65,69,72-73,92-96,116,132-136,151,163-165,177-178,192
* `tests/cc36_standin.py`  1,3-4,6-9,32,35,38,44,73-74
* `tests/cc41_engine_double.py`  1,3-5,7,19-26,30,32-33,37,52,63,67,74,136,157,180,183,197,234,245,254-255,261-262,292,327,329-331,334,336-342,359,369,371,389,396,419,425,452,454,459,466,481,485,494,498-499,512
* `tests/cc42_fake_engine.py`  1,3-4,10-11,13-14,16,18,23,48,59,79-80,82,111-115,126,129-130
* `tests/cc42_tf32_double.py`  1,5,8,10-11,13,20,23,25,33,41,47,52,65,88-89,103,105,107,110,124
* `tests/cc46_standin_leg.py`  1-5,8-11,13,15-16,21-22,32,37,43,46,56,62-63,76,89,96,100,107,115-116,124,139
* `tests/cc46b_standin_probe.py`  1,3,5-10,14-15,17-18,26,31,40-41,44,53,55,70,84,88,95
* `tests/cc46c_standin_probe.py`  1,3-7,9-11,15,25,34,61,64,68,86,93
* `tests/cc47_standin.py`  1,3-4,6,9,11-13,15,38-39,43-44,48,51,82-84,88-89,91-99,101,103,108-109,117-118,122,134,142,144,146,161,168,170,174,177,182,184,199,211,213,222,237-238
* `tests/fixtures/cc60_unit_census_sealed_d45329ae.py`  1-2,5-6,9-12,14-17,19,21,26-29,35-36,41,58,63,68-72,74,77,79,85,87-88,97,122,124,126,128,131-133,135,137-138,142,148,150-155,158-159,165,167,188-190,192-193,195,197,200-206,208-209,211,213,215,217-219,222-224,231,233-234,238,240,242,247-248,250,253,257,261,267-268,271-275,294,298-299,323,327,329-331,339,344-345,352,361,363-366,370-374,379,385,387-389,392-394,397-402,404-407,412,416-420,427-431,433-434,438-439,442-450,454-458,462,467,471,474,481-487,490-492,502,504-509,516,532,536-538,544,549,552-553,561,573-575,577,579,590,593,595,599,614,634,642-643,647,649,651,654-655,658-659,665,676,679-680,682,730,734,736,738,758,763,766,769,774-778,798,807,811-816,822,831,835,846,848,864,867,872-873,875-877,879-880,883,900,916,923,931,935,943,956,996,998-999,1002,1004,1011,1014-1015,1017-1018,1023,1027,1048,1053,1055,1064,1069-1073,1075-1076,1078-1080,1082-1083,1092-1094,1096-1098,1100-1101,1103-1104,1114-1115,1125,1129,1134,1136,1139,1144,1151,1159,1165-1166,1168,1172,1178,1183-1184,1187,1193,1197,1204,1212,1214,1216,1219-1220,1222-1223,1225,1235,1258,1290-1291,1297,1299,1313,1315-1316,1318-1320,1324,1326-1327,1329,1336,1341,1345,1347,1351,1354-1355,1358,1366,1372,1374,1376,1380,1383,1386,1392,1395,1414,1418,1439,1453,1464,1472,1474,1478,1490,1494,1500,1503,1505,1513-1514,1516,1519-1521,1524-1525,1531,1533,1542,1544,1554,1556,1563-1564,1570,1572,1578-1579,1581,1583,1589,1591,1593,1601-1603,1608-1609,1621-1622,1636,1658-1662,1667,1673,1682,1688-1689,1698-1700,1702,1715,1729,1732-1733,1760-1763,1767
* `tests/test_cc11_geometry.py`  1,3-5,38-46,61,72,106,111,125-128,139,161,170,178,190,194,203
* `tests/test_cc13b_phase_override.py`  1,3,5-7,23,25,43,59,71,102-103,124,141,157,197,200,208,222,249-251
* `tests/test_cc14_post_onset_lr.py`  1,4-6,26,42,53,74-75,77,123,168,175,178,182-186,197,208,218,222,230,235,239,245,249-250,258,261-262,264
* `tests/test_cc16_corpus.py`  1,3,41,57-58,66,97,107,112,161,168,170,181,185,195
* `tests/test_cc31_side_run.py`  3-4,24-25,41-42,52,59,69,75-83,88,90-91,95-96,102-103,111-112,114,118,128-130,143,155,218,227,231,235,251,257-259,265,269,271,276,278-279,283,286,302,310-311,314,327,329-330,333-334,338,342,344-345,349,352,365-366,369,375,378-379,383,385-386,390,392,409-410,415,417,423,442,446-447,449,451,456,458-459,463,466,484,504
* `tests/test_cc31g_lowshare.py`  1,3-6,32-34,36,59,64,66,91,108,126,145,147,153,157,166,174,176,180,226,229-232,236-239,244,248,257,259-261,264-265,270,272,279,295,297,302,304,306,312,315-316,322,330-331,336,341,345,349-350,355-356,366,368,371,374-375,378,387-388,407,418-420,431,437,448,450,457-458,460-461,467
* `tests/test_cc38_counterfactual.py`  1,3-6,8,10,24,35-36,38-39,42-47,52,57-58,61,64,67,71,74-75,79,82,92-93,97,99-102,104,108,112,114,117,120-125,129,133-134,139,146,149,153,157,180,183-185,191-193,196,206,212-213,215-216,229-232,235-238,241,245-247,251-252,257-258,262,286,289,298,301-302,305,308,313,315-318,322,324,326,329,349,352,356,358,361-362,395-396,400
* `tests/test_cc3d_dense_census.py`  1,3-4,21,28-38,42,49,58-59,72,78-79,86,97,109,112,130,161-163,168-170,179,184-185,190,193,196,217,248-249
* `tests/test_cc41_fwd_precision.py`  1,3-6,8,10,26,44,46,71-72,91,100-102,109-114,116,118-119,121-122,129,133-134,140,149,151,153,157,163-164,168-169,174,179,182,189,202,210,214,219,222,225,227,234,236,252,257-260,264,272,277,297-298,305-306,310,314,318,324,326,329,331,336,339-340,348-350,353-356,371,378,382,388-389,391,396,399-400,405,415,420-421,436,448,450-451,457-458,461-464,469,472,495,497,499,504-505,507-508,510,515,517-519,523,533,540-544,546-547,550-551,569,575,577,582-584,586-587,591,595-596,601,605,608-610,613,615-617,619-621,625,634-636,640-643,648,651-652,658,660-663,672,680-683,696-698,700-701,704-705,709,711,717-718,726,728,730,733,735-736,745,747-748,750-751,753,756,770,776,782-784,786,791-795,797,799,808-809,816-818,822-824,826,830,838-839,841,843-844,846-848,858,861,864,867,869,874,876,878,883,887,889,895-899,907,913-915,918,921-922,926-927,932-933,939,951-953
* `tests/test_cc42_engine_amendment.py`  2-3,5-7,24,51,56-57,59,66,75,79,84,86,91,95,122,138,141,155,187,226,233-234,259,276,287,292,296,299,308-309,311,314,318,320,324,326,328,330,334-335,338,341,343,346,357-359,362,387,406-407,413-414,419-421,434,436,438-439,441,443,445-447,451-454,461-464,467-471,473,481,487,494,498,506-507,509,514,519-521,528-529,531-532,534,538-543,546,548,550-551,553,569,600,610,613,615,621,635-636,638,644-645,648-650,655,657,673-674,676-677,682,711,717,721,731-733,737-738,745,756,758,766,769,771-773,784,791,805-806,812,818-819,826-831,833-835,839-840,847,849-850,854,857-859,869,878,880,887-889,892,897-898,906,909,916-917,938,943,947,950,955-956,958,967,973,975-976,981,992-994,999,1013,1016-1018,1020-1022,1026,1029,1031-1033,1037,1039-1040,1045-1047,1051-1052,1061-1062,1065-1067,1076,1083-1084,1086,1088-1092,1101,1108-1109,1116,1120-1121,1126,1128,1135-1136,1145,1149,1158-1159,1161,1167-1169,1173,1178,1185-1186,1188,1192
* `tests/test_cc46_grad_anatomy.py`  1,3-8,24,46,51,53,61,67,71,80,90-92,94-99,107,111,113,115,124,131-132,169-170,172,176,179,187-188,190,195,201-202,208,211-213,223,254,259,261,266,270,275,279,282,284-286,292-293,298,305,317,320-321,324,332,341,352,366,372,375,386,390-393,400,402-404,409,411-412,414-415,421,424,431,434,436-437,439-440,442,446,448-449,462,479,481,491
* `tests/test_cc46b.py`  1-3,5-6,22,40-44,50,54,59,61,63-64,69-70,74,76,79,84,86,99,104,123-124,126,129,133,138,142,144-145,154,156-157,162-164,166,175-176,181-184,187-188,195,197-200,202-203,205-206,217,255-256,272-273,277,287,295,297-299,321-322,333,335,337,342-343,349,365,372-373,375,381-382,385,390,392-393,395-396,400,405,408,413,416-417,420-422,424-427,430-431,442,445,448,450,457-458,462-464,466,473-475,477,484,530,539-540,561,570,572-573,575-576,591-593,604,610,613,615,636,640,644,654,669,681,695-696,700,702
* `tests/test_cc46c.py`  1-3,5-9,24,49,54,59-60,64,66,72,75,82-83,97,100,103,105,130,138,142,147,151,159,171,183-184,206,213,215,235,241,243,250-259,281,287,293,295,305,311,326,328,330,332,341,343,345,347,349,356,366,388-389,395-396,401,404,407-408,412,415,421,424,426,428-429,431,433,440,442,444,446,449,451,456-457,460,462,465,476,478-479,486,488,494-497,516,530,537,541,545-548,550,556,559,562,566,568,578,592-593,599,602
* `tests/test_cc48_v3_return.py`  2-4,6,21,36,38,49,57-58,60,65-66,75,109-110,117,122-124,134,138,151,157,161,163-164,172,180,185-189,191,193-194,202,212,214-215,218-219,225-227,236,238,272,279,285,307-309,313,315,323,327,333,339-340,342,346,348,354,356-361,363,365,374,376-377,380,383-385,388,390-391,406-407,410-411,418,429,455,460,463-466,469
* `tests/test_cc60_cpu.py`  1,3-8,10,22,28,32,42,51,57-58,63-64,74,85,90-93,101-105,109,120,122,125,133,135,138-140,147-150,155,168,170,178,180-187,192,200,204,206,211-212,214,216-217,219,228,237,240,254,273-274,293,305-306,312-314,318-323,333,335,351,363,377-378,380-382,393,401-402,408-410,425,441,444,457-460,474,477,484-485,490,495,497,504,513,516,521,523-524,530-531,543,548,594,599,602,604,606-607,616,622,631,634,650,652,658,699-700,705,710,734-735,737,743,751,758,770,775-776,803-804,808,810,822,827,830,832,848,853,861,868,876-877,884,888,895,901-902,906-908,919-922,933,939,945,948,950,952,955,960,976,986,990-991,993,995-997,1011,1014,1018-1019,1021,1044,1052,1058,1070
* `tests/test_cc61_cpu.py`  2,4-5,8,18,46-47,64,70-72,75,77-78,81,85,89,96-98,101,105-106,108,112-113,130,132,134,152,155-156,167,170-173,189,192,194-196,198,200-202,208,213,229,231,234-235,243,249,265-266,281,298,300,302,319,325-328,330,332-335,348,350,356,368,370,374,389,431,437-440,442,444,446,449,454-455,458,460,465-466,520,525,544-545,549,553,558,561,569,584,586,589,602-604,608,612-613,619-625,635,640,643,645-646,655,657-658,667,670,680
* `tests/test_cc64_cpu.py`  1-2,6-7,26,36-39,41,51,61-63,72,74,77-78,86,90,104,110-111,124,165-167,181-184,186,196,202,211,213-214,218-224,228,241,263,276,291,319,326,346,352,362,394,406-407,411,425,452,458,470-471,477,479-481,489,501-502,525,527,546,549,551,576,578,586-588,599,613,618,622-625,631-632,659-660,667,671,674,685,691-692,701,707,715-719,741-742,747-748,759,766-768,770,776-779,781,784,792-793,812,822,825,830,833,835,863-864,866,872-873,889,893,907-913,941,943,947,964-965,967-969,978,980,984,989-990,997,1000-1002,1013,1015,1022,1024,1026,1035-1037,1040,1059,1061,1064,1068,1079-1080,1084-1087,1117,1126,1128
* `tests/test_cc69_cpu.py`  3-4,20,31,35-37,46-47,51,53-54,64,67,72-73,78-82,84-86,95,99,110,113-114,116,120,126,128-130,144,148,158,164-166,179,202,204-205,207-208,213,228,231,240,249,251-252,254,259,267,276,283,293-294,301,303,316,318,322,356,386,390-391,393-395,405-408,418-419,425,435,450,462,465,469,482,503,507
* `tests/test_cc72_cpu.py`  1,3,5,20,27,42,45-49,54-55,69,76,80,97-99,106,108-109,117,122,134-135,137,141,151-152,156-158,163,165,170,176-177,202,211,215,219,221,281,303,306,323,344,356-357,361,363-364,366-367,370,372,386,404
* `tests/test_cc73_cpu.py`  3-5,37,43,53,56,66,72,74-75,77,79,82,85,91-92,97,99,103-104,112,114,130,133,140,146,150,153,155,157,169,181,206,211,222,232,235,257,269,272,275,277,279,282,328,335,339,341,343,345,353,355,363,381,391-393,401,403,405,414-416,425,430,432,447,458-463,486-489,491,503,505-506,520,545,551-552,559-560,565,570,575-576
* `tests/test_cc9b_integration.py`  1,24-25,38,40,49,60,68,73,75,105,111,118,138-139,146,189,191,193,197,203,206,216,247,263,275,287,302,318-321,324-325,331,340,343
* `tests/test_g0_parity.py`  4-7,10-12,16,21-22,43,47,54,64,74,76,78-79,85-86,89-91
* `tests/test_resume_kill.py`  1,3-4,7-8,13,18-19,39,44-45,47-48,66,70,73,78,81,85
* `tests/test_tokenizer_pinning.py`  26,48,59,72,75-76,86,90,92,94,100-102,106-107,109

#### `/mnt/ForgeRealm/Project-Voice/engine/`

* `kokoro_tc/__init__.py`  1
* `kokoro_tc/bundle.py`  1,3-5,16-17,29,31-32,35-36,47-48,52-57,74-75,78,80-81,91
* `kokoro_tc/capture_tap.py`  1,4-6,42-43,47-48,52
* `kokoro_tc/grad.py`  14,16-17,19-22,35,47,64,67,96-97,99,105,111-112,130,136,139,142,147,156,159,178,193,196,235,237,243,262,275,290,310,312,315,317,319-322,324,327,343,347,354,356,362,367,370,372-374,378,386,392,399,408-409,415,426,428,432-434,438,444,454-455,457,465,470,474,506,514,518,526,555,572-573,598,604,610,612,618,620,623,625-626,630,632,635-636
* `kokoro_tc/hooks.py`  1,4-6,8-12,25-29,39,50,54-55,61,85,103,106,109,111,119-120,122-123,125,141,154,157-160,165,169,182,208,211-213,224,235,246,250-251,306,312,324,326,334,344
* `kokoro_tc/model.py`  1,4,7-12,14,18-22,24-25,27-29,32-35,37,39-42,44-45,50,52-55,60-65,67-69,82,84,86,89,94,107-109,121,131,149,157-159,163,189-192,204,211,214,225,235-236,248,255,257,259,261,264-265,267,270,282,286,292,309,322,325-328,331,337,339,347-348,354,372,380-382,386,392,398,403,406-410,412,414-417,423,429,449-450,452,459,463,467-468,476,482-483,485,487,500,503,507-508,521,523-524,533,548,554,556,560,568,571-573,576-583,587-588,593-595,598,604,613-622,624,635,647-649,652-653,662-666,668,670,673-674,676,679-680,683-684,686-690,692,695,697,702-703,705,707-708,711-712,720,722-723,725,728,734,752,755-757,771,779,786-791,802-804,810-811,813-814,816-820,822-823,828-829,833-834,837,840,853,860,863,890-892,914,917-920,931-932,944,947,952,954,962-963,972,987-989,1002,1014,1019,1030
* `kokoro_tc/ops.py`  1-2,6-7,9-12,14-18,26,29-30,35-38,40,46,49
* `kokoro_tc/s4.py`  1,3-4,6-9,11,23-26,31,34,40,46,48,53,56,82,84-85,89,91,94
* `kokoro_tc/s4b.py`  1-3,5-6,8-13,15-16,28-31,38,41-42,46,53,61,67,69-72,91,99-100,105-107,110-111,132,134,136,148,158-159,163-164,166,168,173,176,182,197-198,207,211
* `kokoro_tc/stages.py`  1-2,4-6,8-11,14-16,29-36,41,47,52,68-69,77,85,94,98,110,114,120-125,127-128,138-141,148-149,154,156,161,163-164,182,185-186,188-189,192,206,223,228,232,236,249,252-253,257,267-268,310
* `kokoro_tc/tail_vjp.py`  1-2,4,12,14-18,21,23-25,28-29,31,33,35-36,40-43,45,47-49,51-53,56,59,62-65,68-70,72,74,88,90,95,103-104,106-108,111-113,117,120-121,130-131,142-143,148-149,155,157,169-171,173,175-177,180,182-189,191,195,198,223,226-227,229-231,234
* `kokoro_tc/tests/test_adain_parts.py`  1,21,28-30,32-33,37-39,43-44,55,66,68,70-72,74-75,77-79,92-93,98,102,107,136,158,162,166,170,174,178,182,186,190,206,235,247-249,269,272-273,276,278,280,285,289,296-298,305,311,317,322,324,326,348,350,353,355,362,364-367,370,373,376,380,382,404-405,411-413,423,432,442,444,446,450,464,466,476,485-486,502-503,506-509,535-537,540,543,553,558,566,574-575,577-578,584,596,609,611,619-620,628,639,650,659-660,665-666,679,689,692,696,699,702,710-711,721,723,725,727,734,740,742,746-747,751,755-756,770-771,779,782,805,816-818,822-823,826,830,841-842,851,854-855,857-860,876-877,885-886,896,903-907,910,916,918-920,925-926,932,942,944,964,970,972,974,987-988,990,1005,1008,1011-1012,1014,1018,1024-1026,1032-1033,1038,1040,1046,1048,1056,1059,1067,1074,1081,1087-1089,1095
* `kokoro_tc/tests/test_b16_bundle.py`  1,4,19-21,50-51,79,81,84,86,123,129
* `kokoro_tc/tests/test_edited_weights.py`  1-2,4-7,9-15,17-21,23-25,41,45-48,62,68-70,72,86,88,93,111-112,114,126-127,142,146,148,153-154,157,162,164,170,173,179-182,184,199-200,210,212,217,226,232
* `kokoro_tc/tests/test_gpu.py`  1,6,8,19-22,26,38,47,58,65,80,82-83,95,100,103,106-108,117,122
* `kokoro_tc/tests/test_gpu_b16_bundle.py`  1-3,18
* `kokoro_tc/tests/test_gpu_residency.py`  1,5,7-10,23-26,28,45,48,57-58,78,91,99,102-103,107,113-114
* `kokoro_tc/tests/test_grad.py`  1,4-5,7,10-28,32-35,37-42,62,66-68,71-72,76-78,80,85-87,89,92-94,96-98,100,104,107-108,110,114,118,121-122,130,136-137,139-140,142,163,171,192-193,204-205,236,244,258,267-271,273,278-280,282,295,342,350-352,364,371-372,378,397,402,405-406,411,413-415,419,424,426-427,435,440-441,446-448,451-452,456-457,462,475,480,482-484,486,488-489,497,500-501,507,522-523,527-528,531,534,537,540,546,554,559,561-562,565,568,571,574-575,579-580,584-588,594-595,604,612,618-619,622,624-627,629-636,640,646,670-671,675-676,680,682-683,685-687,690,693,701,708-709,714-715,717,735-736,738-739,743,749-751,753-754,756-757,763-764,771,779-781,785,795,797,801-802,808,820,824,833,836,840-844,846-847,849-859,864,868,873,876,878,883-884,889,901,907,909,923,925,927,939-940,953,955,960,967-968,970,985-987,989,1006-1007,1010-1011,1015-1016,1027,1051-1052,1059-1064,1068,1070-1071,1074,1077-1078,1084-1085,1091,1093,1095-1098,1101,1104-1105,1109,1116-1117,1122,1128-1131,1133,1139-1140,1149,1152-1153,1157,1159,1165,1177,1179,1186,1189,1192-1193,1200-1201,1205-1206,1210,1219-1220,1226,1230,1232,1236-1238,1245-1246,1265,1268-1269,1277,1288,1290-1292,1298-1299,1304-1306,1314-1316,1324-1326,1340-1341,1343-1344,1349-1352,1356,1358-1360,1366
* `kokoro_tc/tests/test_guards.py`  1-3,5-8,10,12-13,15,18-19,21-23,25-32,34-36,38,54,58-60,73,79-81,83,97,100,105,111,120,123,143,150,154,156,158,161,163,166-171,175-179,182-184,193,195-196,217,236,249,254,263,267,274,278,281-282,298-299,309,314,328,334-335,343,345,350,359,365
* `kokoro_tc/tests/test_intervene.py`  1,5-9,12,15-19,22-23,25,28-30,32-35,37-49,52-54,56-57,59-60,79,83,85-86,92-93,95,97,99,103-106,108-109,111-117,119-122,128,133,136-137,155,176,191,197,210,219,221,228,253,258,267,269,274,279,291,294,299,309,334-335,347,351,353-354,358-360,374,378-379,383,387,389,399-400,402-403,406,411,413,416,421,426,437,441-442,446,454,456,475,478,487,501,505,507-509,512,514-515,518,520,525,529-530,536,543,555,557-558,560-561,567,571,581-583,587,589-590,597,603,609-610,614,616,623,634-635,641,647,655,658,663,666,670,675,687,689,693-697,699-700,702-705,708,710-712,714-715,717-718,720-721,723-724,729,733,743,746,750,760-761,765-770,772,777,779,789,802-803,809,819,828,834-835,842,844,846,848,851,853,855-859,863,868,875,883-885,893,896,900,910-915,918-920,924,934-935,940,946-949,956-957,974,979,981-982,987,989,991-996,998-1003,1005-1006,1011,1016,1026-1027,1031-1032,1034,1045-1046,1051,1054,1059,1063,1065,1070,1075-1076,1083-1084,1086-1087,1092,1099,1101-1102,1105,1113-1114,1117-1118,1123,1138-1139,1144,1152,1164-1165,1176-1178,1188,1191,1198-1200,1205-1207,1211,1213,1223,1226,1242,1249,1271-1272,1274,1276,1281,1286,1289,1293,1300,1309,1314-1315,1318,1320,1324,1329-1330,1334,1336,1353-1355,1359,1363,1367,1373,1390,1392,1394,1399-1400,1404,1414-1416,1423,1433,1436,1439-1440,1442,1447-1449,1487,1489-1493,1496-1497,1501-1502,1509,1511,1536,1538-1539,1547-1549,1553-1556,1560,1562-1563,1569
* `kokoro_tc/tests/test_ops.py`  1,15,19,33,40
* `kokoro_tc/tests/test_residency.py`  1,3-5,21-24,38,45,50-51,54,56,59,61,63-65,67,71-72,78,82,88,97,107-108,118,120-123,125,129,139-141,151,157,186,191,193,196,198,202,205,209-210,220,226,236-237,246,258,272,277-279
* `kokoro_tc/tests/test_s4b.py`  1,14,44,48,55,61,65,67,75,79-80,82,89,95-97,102-104
* `kokoro_tc/tests/test_tail_vjp.py`  1-3,6-7,10-18,20-21,23-24,27-31,50,54-55,57-58,60-61,63,65,69,72,74-77,79-81,84-85,90-95,116,135,156-157,163-165,167,215,217-218,220-222,231,239-240,242,251-252,262,272,277-279,282-283,285,291,310,317-318,330-331,333,347,369,372,374-375,377,379,384,386-387,389,397,418,423,425,428,436-437,455-456,466-467,470-471,480,485-486,488,493,504,507,513,515,522,524,545-546,555,558,575,581,583,586,591,594,608,615,618,622,624,634,641,646,654-656,667,669,671-673,676,682-684,686,688,692,695-696,701,710-711,719-722,724-726,731-732,750,761,766-767,772-774,776,782,784,786,789,791,794,796,798,810-811,817-818,833,841-842,845
* `kokoro_tc/tests/test_unit_dose.py`  1,3,5,28,38-39,70,73,82,89,101,114-117,124-125,127-129,133,137,153-154,160,165-166,169-170,179,187-188,195,199,203-204,207-208
* `kokoro_tc/tools/b16_bundle.py`  3,5-6,26,63,77-79,82-83,85,89,96-97,100,102-103,109,111,115-117,119-120,123,127,132,135,137
* `kokoro_tc/tools/d6p.py`  1-2,4-9,12-14,16,18-21,38-41,43-49,70,75-77,83,86,116,118,128,133-134,139-143,145,159,173,188,208,210-214,216-217,224,226-227,235-236,246-247,259,268-269,273,285-286,291-292,312,316,331,346,364-366,395-396,413-415,420,438,450-451,456-457,460,467,477-478,480,483,485-486,489,491,500-501,503-509,511-514,516,519-521,524-526,528,532-533,536,543-544,552
* `kokoro_tc/tools/dev_compare.py`  2,8-9,15,19-22,26,29,34,37
* `kokoro_tc/tools/graph_dump.py`  3,17-18,46
* `kokoro_tc/tools/h_diag.py`  1-2,4-5,14,17,19,21-22
* `kokoro_tc/tools/max0_decode.py`  1-2,4,6,11-12,14-16,27,31,40,46-47
* `kokoro_tc/tools/register.py`  1,6-7,19-23,37,44,46-53,56-87,91,93,95,97-98,101,103-104,108-111,114-118,120-122,126-127,129-130,132-133,137-139,141-144,146,150-152,156,160-167,171,173-176,180-182,184-190,194-196,198-199,202,204
* `kokoro_tc/unit_dose.py`  1,3,18-20,32,34,48-49,51-52,54,57,61-62,69,71-73,76,80-81,83,87,92-93,95,100
* `kokoro_tc/unit_dose_parity.py`  1,3,5-8,31-36,38-40,71,80,102-103,105,126-130,132,141,143,149,157,159,164,170,177-180,183,185,188,191,212,229,245,247,252,261,275,280,293-294,296,300,314-315,320,322,331,335,338,343,346-347,358,370,380,382,384,386-389,391,393-394,401,416,418,425,434,436,440-442,452,465
* `tensor_requests/p1t_tests/adapters/tensorcuda_stub.py`  1-3,6-9,11,13,15,21,23-27,29,31-32,39,42,44-52,80-81,83,85,91,94,96,99,106,109,112,118,121-123,126,132-134,140,145-146,151-153,156-158,160,165,169,172,174,179,197,203,211,217
* `tensor_requests/p1t_tests/adapters/torch_ref_cuda.py`  1-3,9-10,13,17,19-22,39,43,59,76,82,96,106,117,119,126-127,137,147,149-150,156,172-175

