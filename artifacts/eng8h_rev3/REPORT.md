# ENG8H-REV3 — RED

**Two blocking wrong results.** Build G propagated a stale gradient on CPU. A successful empty host profile can also revive stale packed keys after reset, inferred from source. Four further findings cover rollback, message precedence, census coverage and linting.

Reviewed only the F2 changes from `9ad4fec22` (F) to `e06f84b1b` (G), plus callers, downstream consequences and the requested receipts. Source lines use G unless labeled F. Receipt basenames refer to artifacts/eng8h_f2. Named REV2 reproductions are assessed separately from the broader H items. The lead's post-round rulings apply.

## Confirmation

| Item | Verdict | G source and evidence |
|---|---|---|
| R2-01 | FIXED | kernels.cu:8520–8541. Empty host q mismatch restores 0 or 2. GHG1_ROWS.json:3–51. |
| R2-02 | FIXED | kernels.cu:8371–8372,8537–8544. Four zero times match B. GHG1_ROWS.json:52–96. |
| R2-03 | FIXED | kernels.cu:3915–3925. Zero rows disarm the check. GHG1_ROWS.json:99–125 shows B's two fills. |
| R2-04 | FIXED | kernels.cu:3915–3918,914. The dk constructor owns overflow again. GHG1_ROWS.json:126–139. |
| R2-05 | FIXED | ops.cpp:1368–1372, kernels.cu:1630. Reduction overflow wins. GHG1_ROWS.json:140–157. |
| R2-06 | FIXED | autograd.cpp:90–94, kernels.cu:1653. No reduction launch before refusal. MULTI_CALL_CENSUS.json:3365–3384. |
| R2-07 | FIXED | autograd.cpp:90–94, kernels.cu:194–198. E's message, no work. GHG1_ROWS.json:201–239 and p1. |
| R2-08 | FIXED | autograd.cpp:117,243–251,271. Both frozen cases and attached slots restored. GHG1_ROWS.json:240–305. |
| R2-09 | FIXED | autograd.cpp:270–274. The Python refusal unwinds through rollback. GHG1_ROWS.json:306–321 and p1. |
| R2-10 | PARTLY FIXED | MULTI_CALL_CENSUS.json:2767–2799,2938–3396,3414. Named rows ordered, paths missing in R3-05. |
| R2-11 | PARTLY FIXED | eng8h_gh0_lint.py:368,389–405. Stray throw fails, column-zero increment escapes. GHG1_ROWS.json:377–418 and p3. |
| H01 | PARTLY FIXED | kernels.cu:8525–8530,8372. Exception rewind fixed including RES1. Successful zero-row rewind can revive stale keys. |
| H03 | FIXED | autograd.cpp:90–94, kernels.cu:1399–1414. Rank 9 wins before storage refusal. PRECEDENCE_CENSUS.json:149–152 and p2. |
| H06 | FIXED | kernels.cu:3915–3931, ops.cpp:1368–1373. No late operand check or unused zero-row refusal found within the rulings. |
| H07 | PARTLY FIXED | autograd.cpp:248,270–274. Native replacement rolls back. Python in-place writes survive. |

## New findings by severity

| Severity | ID | File and line | Finding |
|---|---|---|---|
| BLOCKING | R3-01 | kernels.cu:8530 | A successful all-host zero-row profile can mark stale INT4 keys valid. |
| BLOCKING | R3-02 | autograd.cpp:117 | Re-enabling a frozen parent can propagate an old gradient through a zero VJP slot. |
| MAJOR | R3-03 | autograd.cpp:248 | Rollback cannot undo an in-place gradient write by a Python VJP. |
| MAJOR | R3-04 | kernels.cu:3917 | A representable dk allocation can replace F's host refusal with an allocator error. |
| MAJOR | R3-05 | MULTI_CALL_CENSUS.json:3414 | Ordered samples omit distinct work sequences on changed paths. |
| MINOR | R3-06 | eng8h_gh0_lint.py:368 | The diff parser drops a column-zero C++ preincrement as a file header. |

### R3-01 — BLOCKING — tensor_cuda/src/kernels.cu:8530

FP32 B=H=KVH=1, S=2, D=2, VD=1. Create a CUDA workspace for K=[[1,0],[3,0]]. Change K to [[2,0],[3,0]] and reset. Profile host copies of that K and V=[1,0] with CPU q[1,1,0,2], append_rows=1, warmup=0, repeats=1. Next use the CUDA K, V and q=[1,0] with that workspace, fused path, scale=1, zthr=0, noncausal.

Source reasoning. F kernels.cu:8497-8498 refused host k. G:8524-8541 changes 0 to 1. G:8371-8372 returns before 8384-8393, so there is no pack and no exception. G:8300-8317 now packs only row 1. At 6893-6915,7044-7070,7103-7161 row 0 uses scale 1/7 instead of 2/7 and stays below threshold. Output is about 0.119203 instead of 0.268941. GHG1_ROWS.json:52-96 starts at 1. No device run.

### R3-02 — BLOCKING — tensor_cuda/src/autograd.cpp:117

CPU FP32 [1]. Set p=x.reshape([1]). Attach a VJP to [a,p] returning (dy,dy), then freeze p and run backward. Attach a new VJP to [b,p] while p is frozen, returning (dy,None). Re-enable p before the second backward. A second case uses an already consumed VJP as p.

Build G p1.py. First p.grad=[1.0], x.grad=None. Second succeeds with x.grad=[1.0] even though p received None. F omitted the second edge at autograd.cpp:119. G:117,143,175-183,221-225,258-268 traverses p using its current flag and old gradient. ops.cpp:1100-1101 forwards it. For a consumed p, G:235-237 raises 'attach_vjp(old): callback already consumed' on the inactive edge. F comparison by source.

### R3-03 — MAJOR — tensor_cuda/src/autograd.cpp:248

Seed a trainable CUDA FP32 leaf x with x.backward(). Attach a fresh VJP with input x. In the callback call x.grad.fill_(7) then raise ValueError. Only gradient storage is modified. For the separate graph boundary, zero_grad on an unlisted leaf in a failing callback also survives.

Source reasoning. bindings.cpp:144-146,1921,1951-1964,2773 and kernels.cu:995-1016 expose the same gradient storage to fill_. core.h:114-120 and autograd.cpp:248,270-274 save and restore a shared handle, so the bytes remain 7 instead of 1. Native addition is out of place. GHG1_ROWS.json:322-363 covers replacement only. CPU p2.py restores a listed reference but leaves a separate leaf cleared. No CUDA probe.

### R3-04 — MAJOR — tensor_cuda/src/kernels.cu:3917

Bare apa_selective_bwd on the specified 12 GiB device, pooling off. FP32 CUDA q[16,1,1,1], empty k=kq[0,1,1073741824,1], v[16,1,1073741824,0], dO[16,1,1,0], CPU lse=thr[16,1,1]. Use empty reshapes. Assume space for 64-byte dq.

Source reasoning. bindings.cpp:2631 and kernels.cu:120-125,3906-3917 accept this shape combination. F:3893-3896 forms a representable count and refuses 'apa_selective_bwd: lse must be a CUDA tensor (got host storage)'. G:673-707,913-920,278-304 requests 64 GiB before the guard and reaches 'cudaMalloc failed: ' plus the runtime error on failed retry. No work call. R-HG3 allows allocating, but GHG2_EXPECTED.json:21-25 requires the same message for allocation-only differences. No allocation attempted by this review.

### R3-05 — MAJOR — artifacts/eng8h_f2/MULTI_CALL_CENSUS.json:3414

Profile with an up-to-date workspace, append_rows=0, L=1, S=2, TC_APA_SELECTIVE_PATH=2 and TC_APAMQ_DF_V4=1. Also call cross_entropy with matching CUDA FP32 [2,1] tensors, and attention backward variant b with FP16 and all extents 1 except D=VD=64.

Source vs receipt. kernels.cu:8301,8422-8431,7504,7534-7586 skips packing then launches stats partials, stats reduction, split and merge. Census:6,3414-3455 gives only pack plus fused attention for the profiler. At 1044-1097 cross_entropy lacks generic reductions for extent 1 (kernels.cu:1641-1658). At 2968-3007 variant b ends in two copies, while kernels.cu:4085-4087,4115,1106-1108,1133-1137 emits two casts for FP16.

### R3-06 — MINOR — scripts/eng8h_gh0_lint.py:368

Insert an unindented ++v->data.offset; just inside Tensor::backward() at autograd.cpp:202. The added line starts with +++ in the unified diff.

CPU p3.py returns [] for that hunk and retains an indented control. At eng8h_gh0_lint.py:361-371,389-396 the addition never reaches file, function or count checks. It contains no CUDA statement. This is a lint false pass scenario only.

## Answers

1. **Profiler.** Yes for the only rewound field, `valid_rows`, on all C++ exception exits. No for byte identity after packing. Yes for B's all-host zero-row result. Successful zero rows can advance validity without writing keys (kernels.cu:8311–8321,8372,8520–8544).
2. **Deferred checks.** Every traced tensor work call has a guard. Pending checks run after the preceding zero-CUDA validations and before first work. Allocator calls and optional timing can precede guards. E's accumulation wording returns. I found no stale deferred slot (kernels.cu:177–202,918–920,1070–1072,1414,1644,1653,3930).
3. **Backward.** All declared reachable leaves are snapshotted. Active intermediates are accumulated into without snapshots and cleared. Native gradient replacement restores reference and bytes, including on Python exceptions. Callback writes through aliases and unlisted side effects escape. Snapshot copying alone does not change successful arithmetic. The expanded parent list changes execution (autograd.cpp:117,223,248–273).
4. **Census.** Ordered for the recorded examples, incomplete for changed paths (MULTI_CALL_CENSUS.json:1044,2968,3414).
5. **Lint.** The registered throw fails. A column-zero preincrement bypasses classification (eng8h_gh0_lint.py:368–370).
6. **Regressions.** G changes a successful gradient and can newly refuse a host-only call F served. A consumed callback can now win preflight and allocator errors can replace storage messages. The profiler and overflow restorations are ruled changes. I found no additional refusal attributable to the deferred checks on a B zero-CUDA success (autograd.cpp:117,235–237, kernels.cu:3917).
7. **New defects.** Two wrong-result paths, incomplete callback rollback, an allocation-dependent message change, incomplete path evidence and a lint false pass. No new abort, late tensor work guard or leaked deferred slot found in the reviewed paths.

## Mechanism evidence

### Workspace

Source reasoning. The argument check at kernels.cu:8514–8517 precedes every mutation. The guard records the exception depth and count before either loop. Both calls, the intervening stage vector allocation and return are inside that scope. Rewind writes only the count. Device and shape errors at 8336–8348 precede pack. GHG2_COMPARE.json:384–396 shows ENG8H-RES1 change from 0 → 1 to 0 → 0 with the same shape error. The next-entry sequences in GHG1_ROWS.json:12–23 show pack calls, without a numerical comparison.

The stronger byte-equality question has a different answer. Example with valid append semantics and no non-append mutation of the valid prefix. Create a length-two workspace, invalidate the suffix with `_rewind(1)` (bindings.cpp:2101–2105), supply a different appended second key, and profile S=L=2 with append_rows=1, warmup=0, repeats=1 and TC_APA_SELECTIVE_PATH=2. The append writes codes and scales at kernels.cu:6913–6915 and finishes at 8319–8321. Lines 8422–8425 then throw `apa_selective_int4: TC_APA_SELECTIVE_PATH=2 requires L==1`. Line 8525 restores 1. The changed suffix is invalid again. This illustrates R-HG1's limit, with no claim of a newly wrong valid prefix on that exception. By contrast R3-01 marks unrefreshed bytes valid on success even after the documented reset (__init__.py:1215–1222).

### Deferred checks

Source reasoning and recorded sequences. Work uses the definition in MULTI_CALL_CENSUS.json:3. The vector in core.h:735–746 copies operand addresses. Their targets live through the calls. Construction publishes the pointer only after vector construction. The destructor removes an unconsumed top entry. The while loop pops each entry before inspection, including a throwing check. On nested unwind any unconsumed outer entry remains owned by its live scope. No catching continuation or callback before first work was found in these three paths. Thread-local state is independent per thread. The p2 rank failure exercises unwinding before consumption and the next independent first accumulation succeeds.

| Entry | Ordering and limits |
|---|---|
| apa_selective_bwd | kernels.cu:3906–3931 checks extents and shapes, constructs dq, arms for positive rows and constructs dk then dv. Each nonempty CUDA zero fill has its own guard at 918. If dk is empty, the first check may be dv's guard or the kernel guard. Host fills use memset. Zero rows never launch. Rows outside int range with all outputs empty return without work. If no fill fires, row, cap and dispatch checks precede the kernel guard. PRECEDENCE_CENSUS.json:90 overstates ordering for dv. When dk is nonempty CUDA the pending check has already run before dv construction. In that case B already made a CUDA call before dv validation. |
| cross_entropy | ops.cpp:1360–1373 arms for CUDA logits with rank at least one and no zero leading extent. reduce_max runs rank, axis, stride, product and output validation first (kernels.cu:1597–1631), then grid if applicable and dispatch before either reduction guard. Host logits hit their own guard first if work is needed. Zero leading rows keep log_softmax and compatible multiplication empty. A later reduction of empty data can still produce a scalar and is locally guarded. The positive-row zero-class ruling stands. |
| accumulate_grad | autograd.cpp:90–94 arms for a defined nonempty previous gradient. reduce_to at kernels.cu:1681–1698 takes clone for equal shapes or no reduction axes, otherwise a reduction. A nonempty device clone checks before the copy, host clone uses memcpy, empty clone skips it. A reduction producing a nonempty result checks even if its source is empty. When neither has device work, reshape and ew_binary validations including H03 run before the add guard. A first contribution can be a served host clone. A pending refusal names grad first, then g. GHG1_ROWS.json:158–239 and MULTI_CALL_CENSUS.json:3372–3383 show the missing F reduction launch in G. |

A literal CUDA API call can precede a guard. Pool initialization, allocation, retry and release are distinct from tensor work (kernels.cu:230–243,278–304). GHG1_ROWS.json:119–123,164–168 shows this. Optional BP timing starts at autograd.cpp:88 before arming and can synchronize, sample and record events (bp_op_timing.h:53–66,83–86, bindings.cpp:2730). The timing path predates F2. R3-04 concerns the resulting message when allocation fails, separate from the permitted allocation itself.

### Backward

The execution DFS checks current flags. Snapshot traversal ignores those flags and uses a separate reached set. All ordinary accumulation closures listed below target declared parents. The root seed and attached input slots are covered. Active nonleaves, including the root of an operation, deliberately have no saved gradient. They are cleared at autograd.cpp:268,272–273. Checkpoint replay has a separate backward over fresh inputs (bindings.cpp:207–236). Python VJP re-entry is refused at autograd.cpp:34–35. Callback consumption at 157 is one-shot even on failure. I saw no declared leaf missed by the new traversal.

Native addition writes a fresh output (kernels.cu:1404–1419), so reinstating the saved NDArray restores the old storage. GHG1_ROWS.json:322–363 shows a matching pointer, hash and revision across a ValueError. Python receives a wrapper sharing the storage (bindings.cpp:144–146). The listed leaf in p2 recovers its reference after zero_grad, while a separate side effect on an unlisted leaf is beyond graph reach. R3-03's in-place counterexample concerns a listed leaf. No in-place device write was run.

R3-02 depends on the same parents vector feeding both traversals. The first callback sees an active p slot at attachment and supplies dy while p is later frozen. The execution DFS skips p, leaving p.grad defined. At the second attachment p is frozen, so its slot is inactive and returns None. Re-enabling it changes DFS membership without changing that mask. G executes the reshape closure on the old gradient. F omitted the second edge. The consumed-callback control needs no old gradient. G checks the unused parent before seeding. This also supplies a zero-CUDA refusal on a path served with F's parent filtering. B parity here is inferred from the pre-F2 behavior, without an independent B run.

### Census, lint and regression receipts

- MULTI_CALL_CENSUS.json lists 46 observed entries and 33 variant rows. All 46 report equal F all-CUDA sequences. No recorded mixed storage refusal had preceding work. INTn K=16385, group 5 correctly sets the attribute before launch (kernels.cu:5456–5472). All eight named backward variants appear, including both f launches (ops.cpp:1478–1484, kernels.cu:4218–4229). The positive-row description at 3193 also assumes two nonempty outputs. R3-05 gives other valid paths with different sequences. PRECEDENCE_CENSUS.json contains nine checks and 21 rows.
- GH0_LINT_G.json:5–45 reports 246 statements and 201 launches, with 145 guarded, two hand-mapped, seven internal and 92 excluded. The new ALLOW key and count check work for parsed additions. The parser flaw in p3 bypasses both. A second source example is `require_cuda_storage("test", {}); throw; zero_grad(); // ENG8H-F2 R-HG5` inside Tensor::backward. Lines 409–411 permit interior semicolons and classify that entire line as a guard. Neither stray line is present in G.
- GHG2_EXPECTED.json:5–39 and GHG2_COMPARE.json:3,294–408 cover 4,621 rows, 15 allocation-only differences, two accumulation messages, two profiler restorations and zero unexplained differences. The profiler message changes include `apa_int4_profile: q must be a CUDA tensor (got host storage)` to `apa_selective_int4 device mismatch`. R-HG1 and R-HG3 account for the profile and constructor precedence changes.
- INTENDED_CHANGES.json:4–45 and both GHG4 comparisons:2–34,127–134 show 6,354 F and 6,369 G IDs with 16 registered differences per lane and no unexpected differences. The comparison keys E/F mean F/G. The two G lanes still report 2,452 and 2,248 failures respectively and a shared collection error for test_selector_accuracy.py. These are comparisons only.
- MUTANTS.json and MUTANT_RESULTS.json:44,80,118,188,241,367,379–392 report seven kills. The mHG7 bare throw still fails on the mutant. Its two other constructed cases distinguish the implementations. GPU_LINES.json:14–150 lists GH5, cost and six suite shards. All eight are staged only for this review.

## Package operand census

Searched tensor_cuda/src and tensor_cuda/tensor_cuda. Python numbers below refer to __init__.py unless named.

| Entry | Direct callers and routes |
|---|---|
| apa_selective_attention_int4_profile | Python 1250 → bindings.cpp:2537. Warmup and repeat enter impl at kernels.cu:8534,8540. |
| apa_selective_bwd | Python 1595 → bindings.cpp:2631. Python 1602 → bindings.cpp:2397 → ops.cpp:1032 in apa_selective_train. Variant dispatch at ops.cpp:1478 from bindings.cpp:2644 or ops.cpp:1024, with the latter selected for non-a training variants. |
| cross_entropy | nn.py:871 → Python 1424 or 1430 → bindings.cpp:2359 → ops.cpp:1366. |
| DeferredStorageCheck | kernels.cu:3915, ops.cpp:1368, autograd.cpp:90. |
| backward_impl | bindings.cpp:1987 → autograd.cpp:202. Checkpoint replay bindings.cpp:227 → autograd.cpp:206. optim.py:146 is a usage example. |
| from_op | autograd.cpp:152 via Python 25 and bindings.cpp:2768, bindings.cpp:198 via Python 1501 and binding 2751, plus the ops.cpp sites below. |
| accumulate_grad | Root seed autograd.cpp:254–255, attached slots 183, checkpoint inputs bindings.cpp:236 and the ops.cpp closures below. |

Direct ops.cpp sites, given as from_op / accumulation line numbers

- add 60/61–62, sub 67/68–69, mul 74/75–76, div 81/82,85, add_scalar 90/90, mul_scalar 94/94, neg 98/98, exp 104/104, log 108/108, sqrt 112/113, relu 118/119, sigmoid 124/125, tanh 130/131, gelu 136/146, gelu_exact 151/161, silu 166/170, abs 176/177, sin 183/184, cos 189/190, tan 195/196, asin 201/203, acos 208/210, atan 215/216, sinh 221/222, cosh 227/228, log2 233/234, log10 239/240, nan_to_num 253/254, reciprocal 259/260, clamp 266/269, maximum 274/276–277, minimum 282/283–284, slice 292/293.
- matmul 847/871,885,896, int4_linear and fused 918,926/int4_grad 911, intn_linear and fused 958,968/intn_grad 950, apa_selective_train 1022/1025–1027 and 1030/1034–1036, sum 1052/1055, reshape 1100/1101, transpose_last 1106/1107, pow_scalar 1127/1140,1143, where 1158/1160–1161, masked_fill 1185/1187, max 1197/1201, min 1210/1214, prod 1230/1233, cumsum 1241/1243, gather 1251/1252, flip 1257/1258, topk 1268/1269, permute 1279/1280, expand 1308/1309, cat 1336/1339, cast 1382/1383, im2col 1390/1391, col2im 1398/1399, avg_pool2d 1405/1406, max_pool2d 1413/1414, embedding 1423/1424.
- Additional from_op sites without accumulation are causal_softmax 439, fused_sdpa_noncausal 447, apa_int4_sdpa_noncausal 459, rms_norm 468, rope_apply 506, w8a16_matmul 934, mxfp4_linear 976 and mxfp4_linear_expert 986.

## CPU probes and exits

The L58 visibility grep excluded the forbidden test and support subtree. Hits were confined to tests. No imported package Python file had an override. The Build G module SHA-256 matched `850df7abb2e482276a22b1a3b04d9e8ed30c5884da317e8991b79a75c38c0281`. Only small CPU tensors were used. p3 reads the lint parser and passes it strings in memory.

```bash
export TMPDIR=/tmp/eng8hrev3_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/tensor_cuda/build-eng8h/G/pkg" OPENBLAS_NUM_THREADS=1
timeout 120s nice -n 19 python3 -B -P "$TMPDIR/p1.py"
timeout 120s nice -n 19 python3 -B -P "$TMPDIR/p2.py"
timeout 120s nice -n 19 python3 -B -P "$TMPDIR/p3.py"
```

Each named run exited 0. The same bodies first ran via `python3 -B -P -` with quoted standard input under timeout and nice, also exit 0 with the same outputs. p1's last row uses a reshape of a rank-one leaf. Its second refusal occurs on the rank-one leaf. p2 directly constructs a rank-nine leaf to exercise H03.

### p1.py — exit 0

```python
import tensor_cuda as t
def leaf(req=True,n=1):
    return t.ones(n,device='cpu',requires_grad=req)
def grad(x):
    return None if x.grad is None else x.grad.numpy().tolist()
def run(y):
    try:
        y.backward()
        return 'ok'
    except Exception as e:
        return type(e).__name__+' '+str(e)
def root(a,b,second=True):
    return t.attach_vjp(leaf(False),[a,b],lambda dy,m:(dy,dy if second else None))
x=leaf()
p=x.reshape([1])
y=root(leaf(),p)
p.requires_grad=False
print('park',run(y),grad(p),grad(x))
a=leaf()
z=root(a,p,False)
p.requires_grad=True
print('thaw',run(z),grad(a),grad(p),grad(x))
x=leaf()
p=t.attach_vjp(leaf(False),[x],lambda d,m:(d,),name='old')
print('consume',run(p))
p.requires_grad=False
a=leaf()
z=root(a,p,False)
p.requires_grad=True
print('preflight',run(z),grad(a))
x=leaf()
a=leaf()
inner=t.attach_vjp(leaf(False),[x],lambda d,m:(d+d,))
print('callback',run(root(a,inner)),grad(a),grad(x))
b=leaf()
print('seed',run(b))
a=leaf(False,0)
print('broadcast',run(a+b),grad(a),grad(b))
print('unrelated',run(leaf()),run(b))
x=leaf()
r=x.reshape([1]*9)
print('rank',run(r),run(r))
```

```text
park ok [1.0] None
thaw ok [1.0] None [1.0]
consume ok
preflight RuntimeError attach_vjp(old): callback already consumed None
callback RuntimeError ew_binary: a must be a CUDA tensor (got host storage) None None
seed ok
broadcast RuntimeError accumulate_grad: grad must be a CUDA tensor (got host storage) None [1.0]
unrelated ok RuntimeError accumulate_grad: grad must be a CUDA tensor (got host storage)
rank ok RuntimeError accumulate_grad: grad must be a CUDA tensor (got host storage)
```

### p2.py — exit 0

```python
import tensor_cuda as t
def one():
    return t.ones(1,device="cpu",requires_grad=True)
def run(y):
    try:
        y.backward()
        return "ok"
    except Exception as e:
        return type(e).__name__+" "+str(e)
x=t.ones([1]*9,device="cpu",requires_grad=True)
print("rank leaf",run(x),run(x))
a=one()
print("after rank",run(a),run(a))
b=one()
print("seed",run(b))
def fail(d,m):
    a.zero_grad()
    b.zero_grad()
    raise ValueError("callback stopped")
y=t.attach_vjp(t.ones(1,device="cpu"),[a],fail)
print("zero",run(y),a.grad.numpy().tolist(),b.grad)
print("after callback",run(one()))
```

```text
rank leaf ok RuntimeError ew_binary: rank 9 exceeds TC_MAX_DIMS=8, the size of the op's metadata arrays (operand a [1, 1, 1, 1, 1, 1, 1, 1, 1], operand b [1, 1, 1, 1, 1, 1, 1, 1, 1]); refused before any allocation
after rank ok RuntimeError accumulate_grad: grad must be a CUDA tensor (got host storage)
seed ok
zero ValueError callback stopped [1.0] None
after callback ok
```

### p3.py — exit 0

```python
import runpy
l=runpy.run_path('scripts/eng8h_gh0_lint.py')
for a in ('  throw;', '++v->data.offset;', '  ++v->data.offset;'):
    print(repr(a),l['added_lines_with_lines']('@@ -201,0 +202 @@\n+'+a+'\n'))
```

```text
'  throw;' [(202, '  throw;')]
'++v->data.offset;' []
'  ++v->data.offset;' [(202, '  ++v->data.offset;')]
```

## Outside scope and limits

No GPU, sanitizer, suite, build, mutant or stand-in execution. The order reserves GPU work to the lead and excludes the test support. B, E and F were not imported. Baseline evidence is the authorized diff, REV2 items and F2 receipts. Profiling bytes outside the restored valid prefix and optional timing calls are boundaries of the stated guarantees. No new severity assigned to those pre-existing behaviors. No speed, general compatibility or promotion conclusion.

## Files read

- /mnt/ForgeRealm/HOUSE_RULES.md, supplied AGENTS instructions and REV3 order, orders/ENG8H_F2_REV2_FIXES.md.
- artifacts/eng8h_rev2/{findings.json,REPORT.md} and artifacts/eng8h_f2/{PRECEDENCE_CENSUS,MULTI_CALL_CENSUS,GHG1_ROWS,GHG2_EXPECTED,GHG2_COMPARE,GH0_LINT_G,INTENDED_CHANGES,GHG4_CPU99_COMPARE,GHG4_CPUEMPTY_COMPARE,MUTANTS,MUTANT_RESULTS,GPU_LINES}.json.
- scripts/eng8h_gh0_lint.py, tensor_cuda/src/{kernels.cu,ops.cpp,autograd.cpp,bindings.cpp}, tensor_cuda/include/tc/{core.h,autograd.h,bp_op_timing.h}, tensor_cuda/tensor_cuda/{__init__.py,nn.py,optim.py}. Package searches covered tensor_cuda/src and tensor_cuda/tensor_cuda.
- L58 grep only in tensor_cuda/tensor_cuda and tensor_cuda/tests with the forbidden test and support excluded. Build G pkg/tensor_cuda Python files for override search and import, _tensor_cuda.cpython-312-x86_64-linux-gnu.so for hash and import. Review probes /tmp/eng8hrev3_scratch/p{1,2,3}.py and the two REV3 outputs for verification.

Search-only test matches under tensor_cuda/tests were test_apa_p1f1_cpu.py, test_bwdf1_zero_extent.py, test_eng8a_gpu.py, test_eng4_matmul.py, test_eng3_host.py, test_bwdf2_fixes.py, test_eng8a_stand_in.py, test_dlpack.py, test_eng6_operand_contracts.py, test_bwdf3_fixes.py, test_apa_pf2_nonfinite.py, test_bwd_r1_bf16.py, test_eng5s_status_checks.py, test_apa_p1_tickets.py, test_apa_ds1def_host.py, test_eng3_f3.py, test_bwd_r4_checkpoint_revision.py, test_bwdf1_copy_ops.py, test_narrow_i1_refusals.py, test_bwd_r1_core.py, test_bwdf4_hardening.py and test_bwd_r1_hook.py. No excluded sources were opened.

## Review record

The authorized read-only diff was `git --no-optional-locks -C "$PWD" diff 9ad4fec22 e06f84b1b -- tensor_cuda/src tensor_cuda/include scripts/eng8h_gh0_lint.py`. No product or git writes. Deliverables are artifacts/eng8h_rev3/REPORT.md and findings.json. Disposable scratch left for the lead is /tmp/eng8hrev3_scratch/{p1,p2,p3}.py. No deletes or moves.

## Prior art

Review only. No product algorithm, optimization or selection rule proposed or implemented. The reviewed scope guard follows Alexandrescu and Marginean (2000) and the rollback question uses Abrahams (1998) on strong exception safety, as named in the order. Unverified — lead to check “ScopeGuard Alexandrescu Marginean 2000” and “Abrahams exception safety 1998”. No prior art known to me for the specific new reproductions.
