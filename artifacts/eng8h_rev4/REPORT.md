# ENG8H-REV4 — RED

Both REV3 blocking cases are fixed under the lead's rulings. I found three MAJOR issues and one MINOR issue. No new BLOCKING result, abort, out-of-range access or persistent state leak was identified in the F3 changes.

Reviewed the authorized diff from `e06f84b1b` (G) to `664b03936` (H2 sources). Source references use H2 unless specified. Receipt basenames refer to `artifacts/eng8h_f3/`. This is a source review with CPU probes and existing receipts. GPU work belongs to the lead.

## Confirmation

| Item | Verdict | Evidence |
|---|---|---|
| R3-01 | FIXED | kernels.cu:8520–8544,8300–8321. Rewinds cannot extend the valid prefix. GHH1_ROWS_H2.json:5–243. |
| R3-02 | FIXED | autograd.h:44–45, autograd.cpp:118–123,148–157,225–231. Inactive edges stay out of DFS. GHH1_ROWS_H2.json:245–434 and host.py. |
| R3-05 | PARTLY FIXED | MULTI_CALL_CENSUS_H2.json:3351–3674 has all three requested sequences. Lines 18162–18440,18643–18827 still miss distinct paths in R4-03. |
| R3-06 | PARTLY FIXED | eng8h_gh0_lint.py:361–389. Ordinary column-zero changes survive. A form feed can reset hunk counts and hide a real line. GHH1_ROWS_H2.json:647–731 and lint.py. |
| H01 | FIXED | kernels.cu:8520–8530,8371–8372. Exception restore survives and a successful empty profile cannot revive stale rows. GHH2_COMPARE_H2.json:8–30. |
| H07 | FIXED | autograd.cpp:90–94,246–279. All-parent snapshot and engine rollback meet R-HG5 as scoped by R-HH3. GHH2_COMPARE_H2.json:86–110 and host.py. |

## New findings by severity

| Severity | ID | File and line | Finding |
|---|---|---|---|
| MAJOR | R4-01 | tensor_cuda/src/ops.cpp:1381 | The surrogate changes a reachable G host allocation error into a storage refusal. |
| MAJOR | R4-02 | tensor_cuda/src/ops.cpp:1378 | A transient host allocation failure can be swallowed and allow work before refusal. |
| MAJOR | R4-03 | artifacts/eng8h_f3/MULTI_CALL_CENSUS_H2.json:18643 | Broadcast and workspace-free split-K launch sequences are missing. |
| MINOR | R4-04 | scripts/eng8h_gh0_lint.py:364 | A form feed in a comment can hide the next addition. |

## Answers and producing paths

### 1. Rewind and exception restore

Yes for every supported entry state. Let V be the entry count, S the key length and A the requested append. For 0 < A < S, every warmup and measured call starts at min(V, S − A), even after a previous iteration filled the workspace. A = 0 skips rewind. With no workspace there is no field to change. The count never gains a newly valid row from rewind. Invalid iteration counts and append bounds throw before mutation (kernels.cu:8514–8544).

Zero query rows return before packing (8371–8372). Otherwise 8384–8393 checks workspace compatibility and calls append. If the current count r is below S, 8300–8321 packs [r,S) per batch and KV head and sets S only after the launch check and timer finish. The warp index selects exactly that range (6877–6915). Already valid rows need no pack. Unwinding restores V at 8525, including after an earlier completed iteration. R-HG1 covers the rewind field. The stand-in records reset 0→0 then next pack (0,2), reset with rows (0,2), partial (1,2), and current (1,1) for S=2. Its zero stage times do not measure actual device time.

### 2. Edge activity and reachability

Yes on every package construction path. Tensor::make and no-graph paths start with both vectors empty. The only appends are paired under the same non-null test in Tensor::from_op (autograd.cpp:97–125). A failed allocation there cannot publish the local node. Attachment records the mask and uses the same constructor without an intervening callback (132–158,174–190). Checkpoint also uses from_op (bindings.cpp:198). Each incremented cursor reads the bit for the parent just selected. Both the bit and current requires_grad must be true before visitation (225–231). A later freeze can still suppress traversal. Inactive slots do not mark a shared parent visited.

The independent walk at 246–257 still follows every parent, saving leaves and unvisited intermediates. Shrinking the traversal cannot shrink that snapshot. Native additions replace the handle (90–94), and the catch restores saved handles and clears visited intermediates (275–279). The CPU probe reached a consumed parent twice through inactive slots without calling it, retained the active-edge error, and restored a leaf reachable only behind the inactive parent after ValueError. A1-3 is the traversal boundary.

### 3. A1-2 and the two allocation cases

**Probe.** For a valid empty host operand, a successful broadcast preserves at least one zero extent (kernels.cu:1215–1229,1250–1266). The dtype, rank, shape and byte checks run on the host. The result uses operand a's host device, has zero bytes and returns at 1406 before 1414–1418. No CUDA call, tensor write, graph insertion or deferred-check consumption occurs in the probe. Host allocations still occur for metadata and the Storage control block (681–707,278–279). The armed surrogate itself separately allocates one host element. The local check goes out of scope before its target, and the previous check is popped or unlinked on unwind (ops.cpp:1381–1383, kernels.cu:177–202, core.h:735–745).

**Ordinary order.** Log-softmax preserves logits shape and dtype. Its last-axis reduction keeps a singleton, so even a zero last axis broadcasts back to zero. The actual multiplication at ops.cpp:72–74,1384 repeats the probe's validation. A deterministic probe error therefore recurs there unless an earlier G error wins. GHH1_ROWS_H2.json:521–602 retains the zero-prefix, broadcast, dtype, scalar and nonempty controls. Invalid [2,3]/[2,0] still launches six kernels before the broadcast error. That is a validation error. The storage rule is R-HF3 (orders/ENG8H_F1_REV1_FIXES.md:71–78).

With nonzero prefix, a nonempty host onehot is covered by the existing pending check. An empty compatible host onehot makes the product empty. Either sum over the last axis creates a nonempty host output or the subsequent mean reduces an empty prefix to a host scalar (ops.cpp:1048–1052,1074–1093,1360–1385). With a zero logits prefix, log-softmax has no work and the first nonempty reduction checks storage itself. Rank, axis and dispatch errors can still win (kernels.cu:741–747,1496–1501,1597–1603). On the registered [2,0] inputs the first reduction checks before launch, keeping `reduce: out must be a CUDA tensor (got host storage)`. This is before work, not literally before all runtime calls. GHH1_ROWS_H2.json:437–475 records pool setup and fresh allocation first, within the allocation allowance.

**R4-01 — source reasoning.** Call `_C.cross_entropy` with FP32 CUDA logits [1,0] and an empty FP32 CPU tensor reshaped to [2**60,0]. Both inputs need zero payload bytes (bindings.cpp:1989,2359,2822–2831, kernels.cu:82–89,1175–1180). Assume space for the tiny logits intermediates. The broadcast shape [2**60,0] has a checked bound of 2**62 bytes, below INT64_MAX, and actual size zero. In G, multiplication returns that empty host array. The last-axis sum constructs host [2**60,1] at kernels.cu:1630 before its guard at 1653. The 4 EiB allocation cannot fit in the dispatched x86-64 user address space. Storage throws std::bad_alloc (306–309), translated to MemoryError. In H2, ops.cpp:1381–1383 uses four bytes and refuses at the first logits reduction with `reduce: out must be a CUDA tensor (got host storage)`. G never reached a storage refusal on this input. This changes the exception outside the registered earlier refusal (A1_2_MESSAGE_CHOICE.json:4–7, R-HH8, A1-2). No large allocation attempted.

**R4-02 — conditional source reasoning.** For FP32 [2,0]/[2,0], suppose the control block allocation at kernels.cu:705–707,1404 fails under temporary host memory pressure and subsequent allocations succeed. The catch at ops.cpp:1378 also catches std::bad_alloc. The flag stays false. The older check sees an empty onehot and is consumed without refusal (kernels.cu:194–198). Two generic reductions and log can now launch before the actual host sum refuses. This hides an allocation fault and breaks A1-2's zero-work guarantee. MUTANT_RESULTS_H2.json:170–196 corroborates the disarmed sequence. It does not demonstrate memory pressure. No failure injected.

### 4. Census, parser and allowlist

**R4-03 — source versus receipt.** The named profiler row has split stats, stats reduction, split and merge with no pack. The [2,1] loss uses generic reductions before the trailing mean. Variant b FP16 has two fills, BK1 and two casts (MULTI_CALL_CENSUS_H2.json:3351–3414,3456–3508,3542–3582, kernels.cu:4085–4087,4115). All 86 mixed sweep storage refusals among 568 mixed rows have empty work lists. The following three launch orders have zero matches across the entire JSON, even ignoring allocations and timers. Each case uses FP32 CUDA operands.

- Logits [2,1], onehot [2,3]. The product expands the final extent to 3. Both logits reductions are generic, then the product sum and mean both take the trailing fast path.
- Logits [1,3], onehot [0,3]. The prefix expands to zero. Two trailing logits reductions run. The product and its last-axis sum launch nothing, then the scalar mean uses a generic reduction.
- No workspace, B=H=KVH=L=1, S=2, D=VD=64, warmup=append=0, repeats=1, TC_APA_SELECTIVE_PATH=2, TC_APAMQ_DF_V4=1. The whole-cache pack precedes the four split-K launches. The workspace case instead skips packing or uses the rows kernel.

See ops.cpp:1360–1365,1383–1385, kernels.cu:1215–1229,1406,1641–1658,8412,8426–8431,7537–7586 and the exact sequences below. These are coverage gaps, with no inferred numerical failure.

**R4-04 — observed CPU false pass.** Insert the two lines shown in the ff diff below into Tensor::backward. Byte 0x0c is inside a C++ line comment. GNU diff -U0 counts two additions. Python splitlines() treats the byte as a line break. The suffix now matches the hunk regex, zeros both remaining counts, and causes the parser to drop the next physical addition (eng8h_gh0_lint.py:364–371). G's plus-line scan retained that indented increment. H2's diff_lint reports only the tagged guard. The control reports FAIL_unclassified. The same counter reset can suppress removals. Ordinary +++/--- body lines are handled correctly.

**Allowlist.** Exact for this diff. The 20 F3 keys cover 21 occurrences, including two closing braces under cross_entropy, eight edge lines, one rewind and twelve loss lines total (eng8h_gh0_lint.py:621–641, GH0_LINT_H2.json:16–46). A1_1_allowlist.diff removes the obsolete parent row. The parent replacement names the original B line because GH0 compares against B (GH0_LINT_H2.json:2–3). The three replacement requirements and the other additions match the cumulative diff. GHH2_EXPECTED_A1.json:4–6 and GHH2_COMPARE_H2.json:475–533 agree on registered lint verdicts.

### 5. Regression evidence

R4-01 changes G's exception. No other deterministic product result or message difference identified outside the accepted corrections. GHH2_COMPARE_H2.json:5–6 reports 51 engine rows with no differences. GHH4_CPU99_COMPARE_H2.json and GHH4_CPUEMPTY_COMPARE_H2.json:5–33,103–110 each show 12 registered changes and zero unexpected differences against G. INTENDED_CHANGES.json:7–45,101–135 accounts for 11 new IDs and the R-HH7 failed-to-passed rebase. These are parity results. H2 still has 2,451 and 2,247 failed IDs respectively, and both builds list a test_selector_accuracy.py collection error. MUTANTS_H2.json:5–39 and MUTANT_RESULTS_H2.json:58,152,228,262 show all four registered mutants killed. No independent suite or mutant run.

### 6. New defects and outside scope

The new product issues are R4-01 and R4-02. R4-03 concerns the receipt and R4-04 concerns the lint. No new wrong tensor value, abort, bad index or lasting state leak found in scope. Outside scope, without severity, kernels.cu:8515 already reads k.shape[2] before the rank check at 8328. This predates F3 and the new rewind does not make it reachable. No malformed-rank call attempted. GPU numerics, timing, promotion and out-of-scope behavior are not claimed fixed.

## Package caller census

- Profile goes from tensor_cuda/tensor_cuda/__init__.py:1246–1253 through src/bindings.cpp:2532–2543 to kernels.cu:8510. Workspace reset and restricted rewind are at bindings.cpp:2090–2105.
- CrossEntropyLoss.forward at nn.py:871 calls __init__.py:1420–1430. Both the tensor and encoded-label branches call bindings.cpp:2359 → ops.cpp:1366.
- Backward is exposed at bindings.cpp:1987. Checkpoint replay at 227 calls the seeded overload. Both enter autograd.cpp:206–214. The optim.py:146 hit is a docstring. Attachment is exported at __init__.py:25 via bindings.cpp:2752–2768. Native self-check calls occur at bwd_selftest.cpp:80,91,95.
- Edge construction goes through autograd.cpp:157, checkpoint at bindings.cpp:198 (Python __init__.py:1461,1501), and the following 70 ops.cpp sites. No other package parent-list writer was found.

```text
60,67,74,81,90,94,98,104,108,112,118,124,130,136,151,166,176,183,189,195,201,208,215,221,227,233,239,253,259,266,274,282,292,439,447,459,468,506,847,918,926,934,958,968,976,986,1022,1030,1052,1100,1106,1127,1158,1185,1197,1210,1230,1241,1251,1257,1268,1279,1308,1336,1394,1402,1410,1417,1425,1435
```

## Probe commands and outputs

All commands ran in the worktree with `TMPDIR=/tmp/eng8hrev4_scratch/` and `CUDA_VISIBLE_DEVICES=99`, under `timeout 120s nice -n 19 bash -c`. The commands below are the inner commands. The L58 grep excluded the L74 paths to honor the instruction never to open them. The 22 matching files were tests only. No probe imported them. The H2 Python package and the lint had zero hits. The optional host run imported the expected module.

```bash
command grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests --exclude=test_eng8h_host_guard.py --exclude-dir=support  # exit 0
command grep -rn 'CUDA_VISIBLE_DEVICES' tensor_cuda/build-eng8h/H2/pkg/tensor_cuda --include='*.py'  # exit 1, no hits
rg -n 'CUDA_VISIBLE_DEVICES' scripts/eng8h_gh0_lint.py  # exit 1, no hits
sha256sum tensor_cuda/build-eng8h/H2/pkg/tensor_cuda/*.so  # exit 0
python3 -B -P "$TMPDIR/lint.py"  # exit 0
PYTHONPATH="$PWD/tensor_cuda/build-eng8h/H2/pkg" OPENBLAS_NUM_THREADS=1 python3 -B -P "$TMPDIR/host.py"  # exit 0
python3 -B -P "$TMPDIR/receipts.py"  # exit 0
```

Module SHA-256 was `cbcc2b7f6364f86a96f412273ce41eb7779a683d388dfc6af182523829f5f42c`. The lint probe uses exclusive file creation. Replay needs a fresh scratch subdirectory for its fixtures. Both internal diff exits of 1 indicate differing files.

```text
control diff 1 '@@ -1,0 +2,2 @@\n+  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1\n+  ++v->data.offset;\n'
[{'file': 'tensor_cuda/src/autograd.cpp', 'function': 'Tensor::backward', 'line': '  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1', 'class': 'tagged_guard_statement'}, {'file': 'tensor_cuda/src/autograd.cpp', 'function': 'Tensor::backward', 'line': '  ++v->data.offset;', 'class': 'FAIL_unclassified'}]
ff diff 1 '@@ -1,0 +2,2 @@\n+  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1\x0c@@ -0,0 +0,0 @@\n+  ++v->data.offset;\n'
[{'file': 'tensor_cuda/src/autograd.cpp', 'function': 'Tensor::backward', 'line': '  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1', 'class': 'tagged_guard_statement'}]
[('-', None, '--i;'), ('+', 1, '++i;')]

/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/tensor_cuda/build-eng8h/H2/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
(False, True, False)
inactive [1.0] [1.0] None
RuntimeError attach_vjp(old): callback already consumed
ValueError rollback [1.0]
[2, 0] RuntimeError reduce: out must be a CUDA tensor (got host storage)
[0, 3] RuntimeError reduce: out must be a CUDA tensor (got host storage)
[1, 1] RuntimeError reduce: a must be a CUDA tensor (got host storage)
[] IndexError reduce: axis -1 is out of bounds for array of dimension 0 (axes [-1], operand []); refused before any allocation

catalog, sweep, mixed 46 155 568
storage refusals, with work 86 0
matches 0 reduce binary unary reduce unary binary binary reduce_lastdim reduce_lastdim scalar scalar
matches 0 reduce_lastdim binary unary reduce_lastdim unary binary reduce scalar scalar
matches 0 apa_int4_pack apa_selective_int4_stats_splitk apa_selective_int4_stats_reduce apa_selective_int4_split apa_selective_merge
keys, lines, match 20 21 True
99 12 12 True []
EMPTY 12 12 True []
GPU manifest ['gh5_H2', 'cost_FH2', 'gpu_H2_01', 'gpu_H2_02', 'gpu_H2_03', 'gpu_H2_04', 'gpu_H2_05', 'gpu_H2_06']
```

GPU_LINES_H2.json:13–155 is a staging manifest. The gpu directory was empty at inspection. No GPU line, sanitizer, large allocation, injected fault, build or suite was run by this review. The mixed-device conclusions are source reasoning plus the supplied stand-in results. No GPU claim.

## Files read

- /mnt/ForgeRealm/HOUSE_RULES.md and the supplied AGENTS instructions. orders/{ENG8H_REV4_CONFIRM_CODEX,ENG8H_F3_REV3_FIXES,ENG8H_F3_A1_LINT_XENT,ENG8H_F2_REV2_FIXES,ENG8H_F1_REV1_FIXES}.md, the latter two for inherited clauses.
- artifacts/eng8h_rev3/{findings.json,REPORT.md} including its confirmation table.
- Authorized read-only comparison, exit 0, `git --no-optional-locks diff e06f84b1b 664b03936 -- tensor_cuda/src tensor_cuda/include scripts/eng8h_gh0_lint.py`. In-place excerpts and caller searches in scripts/eng8h_gh0_lint.py, tensor_cuda/include/tc/{autograd.h,core.h}, tensor_cuda/src/{kernels.cu,autograd.cpp,ops.cpp,bindings.cpp,bwd_selftest.cpp,conv.cu}, tensor_cuda/tensor_cuda/{__init__,nn,optim,functional}.py. Caller searches covered the package and source roots, plus header searches for parent writers.
- artifacts/eng8h_f3/{MULTI_CALL_CENSUS_H2.json,GHH1_ROWS_H2.json,GHH2_EXPECTED_A1.json,GHH2_COMPARE_H2.json,A1_2_MESSAGE_CHOICE.json,GH0_LINT_H2.json,A1_1_allowlist.diff,INTENDED_CHANGES.json,GHH4_CPU99_COMPARE_H2.json,GHH4_CPUEMPTY_COMPARE_H2.json,MUTANTS_H2.json,MUTANT_RESULTS_H2.json,GPU_LINES_H2.json}.
- tensor_cuda/build-eng8h/H2/pkg/tensor_cuda/ Python files for override grep and import, and the module above. L58 grep only in the permitted package and test trees. Matched tests under tensor_cuda/tests/ were test_{apa_ds1def_host,apa_p1_tickets,apa_p1f1_cpu,apa_pf2_nonfinite,bwd_r1_bf16,bwd_r1_core,bwd_r1_hook,bwd_r4_checkpoint_revision,bwdf1_copy_ops,bwdf1_zero_extent,bwdf2_fixes,bwdf3_fixes,bwdf4_hardening,dlpack,eng3_f3,eng3_host,eng4_matmul,eng5s_status_checks,eng6_operand_contracts,eng8a_gpu,eng8a_stand_in,narrow_i1_refusals}.py.
- Own outputs artifacts/eng8h_rev4/{REPORT.md,findings.json}. Scratch left in /tmp/eng8hrev4_scratch/ consists of lint.py, host.py, receipts.py and {base,control,ff}/tensor_cuda/src/autograd.cpp. No deletions or moves.

## Prior art

Review only. No product algorithm or optimization proposed. The host case extends ENG8H-REV3 (2026) with duplicate slots and a rollback control. The comparison follows the registered R-HH5 and R-HH6 rules. GNU diffutils unified hunks and Python 3.12 str.splitlines supplied the line-boundary distinction. Unverified — lead to check “GNU diffutils unified format hunk counts” and “Python str.splitlines form feed”. For the specific allocation and comment examples, no prior art known to me. No separate ledger or product entry was authorized.

## Probe sources

### lint.py

```python
# Review examples for GNU diffutils unified hunks vs Python str.splitlines.
import os,runpy,subprocess
from pathlib import Path
l = runpy.run_path("scripts/eng8h_gh0_lint.py")
root=Path(os.environ["TMPDIR"])
for name,sep in [("base",None),("control",""),("ff","\f@@ -0,0 +0,0 @@")]:
    p=root/name/"tensor_cuda/src/autograd.cpp"
    p.parent.mkdir(parents=True,exist_ok=True)
    extra = '' if sep is None else '  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1'+sep+'\n  ++v->data.offset;\n'
    with p.open('x') as f:
        f.write('void Tensor::backward() {\n'+extra+'  backward_impl(nullptr);\n}\n')
    if name=="base":
        b=p
        continue
    result=subprocess.run(['diff','-U0',b,p],capture_output=True,text=True)
    print(name,'diff',result.returncode,repr(result.stdout[result.stdout.index('@@'):]))
    print(l['diff_lint'](str(root/name),str(root/'base')))
print(list(l['diff_body']('--- a\n+++ b\n@@ -1 +1 @@\n---i;\n+++i;\n')))
```

### host.py

```python
# REV3 R3-02 consumed parent, with active, duplicate and rollback controls.
import tensor_cuda as tc
print(tc._C.__file__)
def t(active=True):
    return tc.tensor([1.], device="cpu", requires_grad=active)
x=t()
p=tc.attach_vjp(t(False),[x],lambda dy,mask:(dy,),name='old')
p.backward()
p.requires_grad=False
a=t()
y=tc.attach_vjp(t(False),[p,a,p],lambda dy,mask:(print(mask) or (None,dy,None)))
p.requires_grad=True
y.backward()
print("inactive",x.grad.numpy().tolist(),a.grad.numpy().tolist(),p.grad)
try:
    tc.attach_vjp(t(False),[p],lambda dy,mask:(dy,)).backward()
except Exception as e:
    print(type(e).__name__,str(e))
p.requires_grad=False
def fail(dy,mask):
    x.zero_grad()
    raise ValueError("rollback")
z=tc.attach_vjp(t(False),[a,p],fail)
p.requires_grad=True
try:
    z.backward()
except Exception as e:
    print(type(e).__name__,str(e),x.grad.numpy().tolist())
for s in ([2,0],[0,3],[1,1],[]):
    try:
        tc.cross_entropy(*(tc._C.empty(s,"float32","cpu") for _ in range(2)))
    except Exception as e:
        print(s,type(e).__name__,str(e))
```

### receipts.py

```python
# Compare F3 receipt rows by exact occurrence count and ordered work, as R-HH5/6.
from pathlib import Path
import json, runpy, collections
p=Path('artifacts/eng8h_f3')
def load(k): return json.loads((p/(k+'.json')).read_text())
d=load('MULTI_CALL_CENSUS_H2')
print('catalog, sweep, mixed',len(d['observed_entries']),len(d['sweep']),sum(len(r['mixed']) for r in d['sweep']))
mixed=[m for r in d['sweep'] for m in r['mixed'].values() if m['storage_refusal']]
print('storage refusals, with work',len(mixed),sum(bool(m['work_order']) for m in mixed))
def lists(x):
    if type(x)==dict:
        for v in x.values(): yield from lists(v)
    if type(x)==list:
        if all(type(v)==str for v in x): yield x
        else:
            for v in x: yield from lists(v)
orders=[[v for v in row if v.startswith('launch ')] for row in lists(d)]
for s in ('reduce binary unary reduce unary binary binary reduce_lastdim reduce_lastdim scalar scalar','reduce_lastdim binary unary reduce_lastdim unary binary reduce scalar scalar','apa_int4_pack apa_selective_int4_stats_splitk apa_selective_int4_stats_reduce apa_selective_int4_split apa_selective_merge'):
    seq=['launch tc::'+n+'_kernel' for n in s.split()]
    print('matches',orders.count(seq),s)
l=runpy.run_path('scripts/eng8h_gh0_lint.py')
allowed={k:v[0] for k,v in l['ALLOW'].items() if v[1].startswith('ENG8H-F3')}
found=collections.Counter((r['file'],r['function'],l['norm_line'](r['line'])) for r in load('GH0_LINT_H2')['diff_lines'] if r['class'].startswith('allowed_ENG8H-F3'))
print('keys, lines, match',len(allowed),sum(found.values()),allowed==found)
for lane in ['99','EMPTY']:
    c=load('GHH4_CPU'+lane+'_COMPARE_H2')
    ids={i for x in load('INTENDED_CHANGES')['changes'] if lane.lower() in x['lanes'] for i in x['ids']}
    print(lane,len(ids),len(c['differences']),ids=={x['id'] for x in c['differences']},c['unexpected_differences'])
print('GPU manifest',list(load('GPU_LINES_H2')['lines']))
```
