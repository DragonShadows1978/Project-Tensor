# ENG8A-REV4 · RED

**1 BLOCKING, 3 MAJOR, 1 NIT.** A write through a detached alias can silently erase the gradient of a finite forward input. This is a source prediction. Build H reproduced the rank and index failures on the CPU. The R-G2 value-gradient calculation matched in all 32 positions on the host. No GPU run.

Baseline G `261efb7b0` to H `80f705b20`. Scope is the four-file diff, its reachable paths and the requested receipts. Lines refer to H unless labeled G. Short source names use the paths in Files read. Receipt names under F3 use `artifacts/eng8a_f3/`.

## REV3 disposition

| Item | Status | Evidence |
|---|---|---|
| REV3-F01 | PARTLY FIXED | `ops.cpp:253-257` fixes R-G2 for stable inputs. The saved array aliases writable storage and `kernels.cu:1773` rejects rank nine. |
| REV3-F02 | PARTLY FIXED | `functional.py:255-265` wraps ordinary failures. A raising type name and a direct subclass of `BaseException` escape. |
| REV3-F04 | FIXED | `CLEANUP_CENSUS.json:655-665` traces the indirect release and classifies failed frees correctly. |
| REV3-F05 | FIXED | `bp_op_timing.h:74-105` separates tokens from positions and cleans each popped row’s live handles. |
| REV3-F06 | FIXED | `CLEANUP_CENSUS.json:673-693` credits only R-K5 to F3. |

REV3-F03 stands as ruled under R-K3. R-K1 and R-K2 are **not claimed fixed** in full.

## Findings by severity

| Severity | ID | File and line | Finding |
|---|---|---|---|
| BLOCKING | REV4-F01 | `tensor_cuda/src/ops.cpp:254` | Backward rereads mutated input storage and can silently return zero instead of one. |
| MAJOR | REV4-F02 | `tensor_cuda/src/ops.cpp:257` | The new select refuses rank nine after a successful forward. |
| MAJOR | REV4-F03 | `tensor_cuda/tensor_cuda/functional.py:264` | Type-name lookup can replace the index error with a new exception. |
| MAJOR | REV4-F04 | `tensor_cuda/tensor_cuda/functional.py:263` | A caller-defined direct `BaseException` subclass escapes R-K2. |
| NIT | REV4-F05 | `artifacts/eng8a_f3/CLEANUP_CENSUS.json:312` | The APA Scope locator still names G’s line 1014. H uses 1017. |

## Answers to questions 1–6

1. **R-K1.** Forward is unchanged. For unchanged inputs through rank eight, the select passes the gradient at finite elements and returns zero at NaN and both infinities for float32, float16 and bfloat16. R-G2 matched 32/32 by host arithmetic. Mutation and rank nine break the general claim. The mutation also reaches `_pv_hiding` through `tc.causal_pv` (`ops.cpp:253-257`, `functional.py:192-208,283-291`).
2. **R-K2.** No, two exception paths escape. Both precede engine CUDA work. Every successful conversion goes into the tuple used for arithmetic. I found no unconverted path (`functional.py:255-291`).
3. **R-K4.** Yes on both counts. The attached-VJP row covers the indirect release and `fixed_this_round` lists only R-K5 (`CLEANUP_CENSUS.json:655-665,673-693`).
4. **R-K5.** Yes for cleanup, nulling and no-drop row semantics. No surviving token can name another row within the same thread and session. A failed destroy may be retried. Each successful destroy occurs once (`bp_op_timing.h:61-105`, `bindings.cpp:2713-2727`).
5. **R-K6.** Yes, H can change a correct finite gradient and refuse a previously accepted rank. It also adds a rank error and can emit `RuntimeError: name lookup failed` instead of the named refusal (`ops.cpp:254-257`, `functional.py:264`).
6. **New defects.** The wrong gradient is blocking. The rank refusal and type-name failure are new. The direct `BaseException` gap persists from G. I found no new abort, out-of-range access, double successful destroy or uncleared error slot in the reviewed paths (`bp_op_timing.h:34-39,78-105`, `kernels.cu:153-173,1773`).

## Evidence and producing paths

### Forward and gradient

**Source reasoning.** The call at `ops.cpp:253` still uses `ew_nan_to_num` with the same arguments (`kernels.cu:1330-1336,1412-1416`). For nonempty arrays the float dispatch covers exactly the three types above (`:711-717`). Empty arrays bypass that dispatch. At backward, `ops.cpp:256-257` constructs zero with the gradient's shape, type and device. The unary kernel loads the input in float and writes 0 or 1 in the input dtype (`kernels.cu:687-694,1288-1293,1323-1326,1391-1400`). The condition and data have separate dispatch. The ternary reads the selected value (`:1726-1736,1794-1809`), including positive zero for a non-finite input with infinite upstream gradient. This is a value claim. The half and bfloat loads/stores go through float, so no claim of NaN payload preservation.

**REV4-F01, source prediction.** With ordinary CUDA defaults and gradients enabled, the following is a producing path. It was not executed.

```python
x = tc.tensor([2.0], requires_grad=True)
y = x.nan_to_num()
x.detach().fill_(float("inf"))
y.backward()
```

G passes the unit seed. H returns zero even though the forward input was 2. Reversing finite and infinite values gives the opposite error. The `NDArray` copy at `ops.cpp:254` and detached tensor at `:1378` retain the same `shared_ptr<Storage>` (`core.h:113-119`, `autograd.h:73-78`). The public write is allowed and advances the revision (`bindings.cpp:1942-1954`, `kernels.cu:963-983,998`). There is no snapshot or revision check on this closure. Direct backward seeds one and calls it after the write (`bindings.cpp:1978`, `autograd.cpp:103-118,237-249`). The attached-VJP checks do not apply.

**Caller example, source prediction.** Use CUDA float32 weights `[[1.]]`, trainable V `[[+inf, 3.]]`, `chunk_rows=1`, `first_query=-1`, default window. Take `out = tc.causal_pv(w, v, chunk_rows=1, first_query=-1)`, then `loss = out.slice(-1, 1, 1)`. Fill V through its detached alias with +inf before `loss.backward()`. The sole key is hidden because hi is zero. The cleaned operand is `[[0, 3]]` and the gradient entering the clean branch is `[[0, 1]]`. G passes that correct gradient. H tests the rewritten `[[+inf, +inf]]` and returns `[[0, 0]]`. See `matmul.cu:292-303,364-370`, `functional.py:192-208,235-238,283-291`, `ops.cpp:290-297,900-905,1334-1349`. With stable storage the two package callers change only contributions through cleaned non-finite elements. Raw slices retain their own gradients.

**REV4-F02, CPU observation and source comparison.** `tc.ones([0] + [1]*8, device="cpu", requires_grad=True).nan_to_num().backward()` reaches the new guard. The public factory keeps the shape (`__init__.py:78-95`, `bindings.cpp:102-110`). Zero elements skip allocation work and kernel launches (`kernels.cu:248-250,883-897,1391-1395,1412-1416`). Rank eight succeeds. At nine the check at `:1773` runs before the empty return at `:1789` (`core.h:27`, `kernels.cu:1238-1242`). G's direct accumulation at G `ops.cpp:254` uses the equal-shape clone (`autograd.cpp:86-92`, `kernels.cu:1635-1636,1029-1040`). It has no such guard. The same source path predicts a refusal on a one-element rank-nine CUDA leaf with direct backward. No reduction or second accumulation is needed.

**R-G2 host arithmetic.** `test_eng8a_gpu.py:24,306-319,408-431` supplies seed 20261243 and the masks. For sum backward, each selected row contributes its weight to every component of a visible value key (`ops.cpp:897-905`). The reference skips the disconnected zeros. The grouped calculation sums the raw and cleaned branches separately and applies R-K1 only to the cleaned part (`functional.py:183-213,216-231`). At key 2 only row 0 contributes, giving 0.25 versus G's 1.75. At key 6 rows 2 and 3 give 1.5 versus G's 2.125. The other six keys agree. The host probe compares every component as float32 bits. It does not measure GPU output or weights gradients.

**GPU test review.** The new rows at `test_eng8a_gpu.py:434-458` use exactly representable quarters, eighths and replacements. The multiplier at (1,4) supplies +inf at +inf input (`ops.cpp:72-77`). The finite and hidden checks are separate. The dtype comparison at line 454 checks exported NumPy types only. Both bfloat16 and float32 export as float32 (`bindings.cpp:113-130`), so this assertion alone cannot distinguish them.

### Index refusals

**Build H CPU and source.** The original full type pass still precedes conversion. The first engine key scan is at `functional.py:283`. Lines 265-282 use the converted values for range, window and divisor checks. The later bounds at 287-290 use them too. The six H receipt rows at `GK1_CPU_ROWS.json:161-412,583-684` have named TypeErrors, chained causes, zero calls and slot zero. G failed those rows. In the independent probe, the subclass converting 4 to −7 reached the negative-window message with −7. All index probes stop on host refusals. No user code in these examples calls CUDA.

- **REV4-F03.** `BadName(np.int64)` disables `__index__`. The type gate accepts it. Conversion raises `TypeError: 'NoneType' object is not callable`. The metaclass property for `__name__` raises `RuntimeError: name lookup failed` while line 264 builds the message. The original exception survives only as context. G let the original TypeError escape. The failure is in the new handler.
- **REV4-F04.** `Stop(np.int64).__index__` raises `StopIndex('bad index')`, a direct subclass of `BaseException`. Line 263 misses it. All three positions reproduced both cases. This finding follows the literal “if operator.index raises” at `ENG8A_F3_REV3_FIXES.md:68-69`. It uses a custom index error and requires no system interrupt. Whether to exempt non-Exception exits is a lead decision.

### Cleanup and timing

**R-K4, source and receipt.** `bindings.cpp:2743-2749` takes the GIL and releases the Python owner. `autograd.cpp:80-83,150-167,195-197` moves out the callback before revision validation or clears it through GC. A stale save can thus release the last callable-owned tensor on unwind. The deleter itself makes no CUDA call. Last ownership runs through `autograd.h:40-45,56-58` to `core.h:115`. Failed internal frees are recorded and consumed (`kernels.cu:586-592,629-633`). External storage uses the separate drain and restore path (`:375-405,601-626`). This supports the census classification. Lines 673-693 separate the five F1 entries, three F2 entries and F3 timer work. **REV4-F05** is a separate navigation defect. Following line 312 reaches the replay flag declaration at `ops.cpp:1014`. The Scope is at 1017 as `OPERAND_CENSUS.txt:33-35,43` records.

**R-K5, source.** At `bp_op_timing.h:61-76` configuration requires an empty stack. Each successful begin appends a row, pushes its vector position and returns its increasing id. Active positions increase strictly up the stack. Removing the top may shift completed rows above that position, but all remaining stack positions are smaller. The id check at 80 and membership check at 97 therefore cannot address a shifted active row. The caller at `ops.cpp:1015-1016` still indexes by position. This is a per-thread, per-session conclusion within the representable counter range. Configuration resets the namespace.

`end` clears start immediately on success before attempting stop, and clears stop on success before popping (`:87-90`). If stop fails, the start stays null. During unwind `drop` visits every popped row down to the owner, attempts each non-null handle once, consumes failures using `quiet` and erases that row (`:92-105,112-115`). Failed attempts are distinct from successful destroys. A failed final cleanup attempt does not establish resource reclamation. Without drops, id and position progress together, child accounting and iteration order are unchanged, and `bindings.cpp:2713-2727` exports no id. This compares schema and accounting for identical samples. Actual times and byte counts can vary.

**Supplied CPU receipts.** `GK1_CPU_ROWS.json:25-160,415-582` shows H's manual child with one destroy per handle. After a failed end the two handles had one and two attempts respectively, with one success each. Both paths preserved `ValueError: eng8af3 replay refusal` and slot zero. G reused token 5 among 3, 4, 5. H issued 6, 7, 8 and refused stale 5 with `BP timer stack mismatch` before any CUDA call. Later closure succeeded. G's stale-token success was itself wrong under R-K5.

## Operand census

Source grep over `tensor_cuda/tensor_cuda` and `tensor_cuda/src`, checked against `OPERAND_CENSUS.txt:3-43,62-74`.

- `nan_to_num` routes through `bindings.cpp:2014` → `ops.cpp:252-257` → `kernels.cu:1412-1416`. The two package uses are `functional.py:159` in `_causal_pv` (SDPA at 323 and 346, quantized attention at `quant.py:331`) and `functional.py:192` in `_pv_hiding` (masked SDPA via 345 and 231, public causal PV via 291). The new test calls it at line 446. The test_eng1 hit is NumPy per the census. External roots were not searched in this seat.
- Python `tc.causal_pv` is exported at `__init__.py:1555,1567` from `functional.py:253`. No direct package caller found. The three private helper calls above are distinct. Native `gemm_apa.cu:737` calls the separate C++ function at `matmul.cu:373`.
- Four `bp::Scope` sites are `autograd.cpp:88` (gradient accumulation), `:245` (node VJP), `bindings.cpp:209` (checkpoint replay) and `ops.cpp:1017` (APA initial/replay). Manual methods are bound at `bindings.cpp:2710-2713`.

## Receipt boundaries and outside scope

`GK2_CPU_COMPARE.json:5-38,122` and `INTENDED_CHANGES.json:4-42` agree on 6,309 → 6,320 IDs, eight added passes and three added skips. No existing outcome changed. Both sides have 2,451 failures and the same collection error for test_selector_accuracy.py. A per-ID outcome comparison cannot exclude message changes. `MUTANTS.json:5-56` and `MUTANT_RESULTS.json:11-50,63-89` show CPU kills for mK2 and mK3. mK1 has a build receipt only. All seven entries in `GPU_LINES.json:5-13` remain staged. No GPU, suite, injected-failure probe, build, speed or promotion check ran in REV4. The order reserves GPU work for the lead. The nonempty CUDA witnesses and G behavior are source inferences. No independent judgment on other code, cross-session tokens or registered exclusions.

## Probe commands and outputs

All commands used the worktree root, scratch TMPDIR, device mask 99, timeout 120 s and nice 19. L58 preceded probes. The explicit L74 exclusions took precedence over an unfiltered test-tree grep. No matching file was imported. The following command bodies ran under the same environment and bounds.

```bash
command grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests --exclude=test_eng8a_stand_in.py --exclude-dir=support --exclude-dir=__pycache__
command grep -rn 'CUDA_VISIBLE_DEVICES' --include='*.py' tensor_cuda/build-eng8a/H/pkg
sha256sum tensor_cuda/build-eng8a/H/pkg/tensor_cuda/{*.so,functional.py} tensor_cuda/tensor_cuda/functional.py
```

The first grep exited 0 with test-only hits. The second exited 1 with no matches. Test-only hits in `tensor_cuda/tests/test_*.py` had stems apa_p1f1_cpu, bwdf1_zero_extent, eng8a_gpu, eng4_matmul, eng3_host, bwdf2_fixes, dlpack, eng6_operand_contracts, bwdf3_fixes, apa_pf2_nonfinite, bwd_r1_bf16, eng5s_status_checks, apa_p1_tickets, apa_ds1def_host, eng3_f3, bwd_r4_checkpoint_revision, bwdf1_copy_ops, bwd_r1_core, bwdf4_hardening and bwd_r1_hook. Hash check exited 0. The H module matched `25b7a4255e1bc24c3a1b356288919d46e4010bb677f597efabe4a824e8cd095f`. Both functional.py copies matched `4649a4b61d1b827e595c4a6a6e81c25e30eb4da84ba14bb1e62bbac69633a9a5`. Python 3.12.3 and NumPy 2.4.2 version queries exited 0.

The initial index probe's reporter also invoked the raising name property. The second uses fixed labels. All four commands were repeated for this transcript with the same exits. Zero exit on a probe records completion, including observed product refusals.

### rg2.py · exit 0

```bash
TMPDIR=/tmp/eng8arev4_scratch/ CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 timeout 120s nice -n 19 python3 -B -P /tmp/eng8arev4_scratch/rg2.py
```

```text
G [2.75, 2.125, 1.75, 2.25, 2.5, 2.375, 2.125, 2.25]
H [2.75, 2.125, 0.25, 2.25, 2.5, 2.375, 1.5, 2.25]
reference [2.75, 2.125, 0.25, 2.25, 2.5, 2.375, 1.5, 2.25]
matching H elements 32 / 32
```

### index.py · exit 1

```bash
TMPDIR=/tmp/eng8arev4_scratch/ CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tensor_cuda/build-eng8a/H/pkg timeout 120s nice -n 19 python3 -B -P /tmp/eng8arev4_scratch/index.py
```

```text
/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/H/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
['tensor_cuda', 'tensor_cuda._tensor_cuda', 'tensor_cuda.apa_decode_session', 'tensor_cuda.apa_packed', 'tensor_cuda.apa_sp2', 'tensor_cuda.functional', 'tensor_cuda.nn', 'tensor_cuda.optim', 'tensor_cuda.quant', 'tensor_cuda.quantization', 'tensor_cuda.quantization.affine']
chunk_rows Missing TypeError causal_pv: chunk_rows must be an int (got Missing) cause TypeError context TypeError
chunk_rows Fail TypeError causal_pv: chunk_rows must be an int (got Fail) cause ValueError context ValueError
chunk_rows Stop StopIndex bad index cause NoneType context NoneType
Traceback (most recent call last):
  File "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/H/pkg/tensor_cuda/functional.py", line 262, in causal_pv
    converted.append(operator.index(arg))
                     ^^^^^^^^^^^^^^^^^^^
TypeError: 'NoneType' object is not callable

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/tmp/eng8arev4_scratch/index.py", line 29, in <module>
    try: tc.causal_pv(w,v,**args)
         ^^^^^^^^^^^^^^^^^^^^^^^^
  File "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/H/pkg/tensor_cuda/functional.py", line 264, in causal_pv
    raise TypeError(f"causal_pv: {name} must be an int (got {type(arg).__name__})") from exc
                                                             ^^^^^^^^^^^^^^^^^^
  File "/tmp/eng8arev4_scratch/index.py", line 19, in __name__
    def __name__(cls): raise RuntimeError('name lookup failed')
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: name lookup failed

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/tmp/eng8arev4_scratch/index.py", line 31, in <module>
    print(name, type.__getattribute__(kind,'__name__'), type(e).__name__, str(e), 'cause', type(e.__cause__).__name__, 'context', type(e.__context__).__name__)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/eng8arev4_scratch/index.py", line 19, in __name__
    def __name__(cls): raise RuntimeError('name lookup failed')
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: name lookup failed
```

### index2.py · exit 0

```bash
TMPDIR=/tmp/eng8arev4_scratch/ CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tensor_cuda/build-eng8a/H/pkg timeout 120s nice -n 19 python3 -B -P /tmp/eng8arev4_scratch/index2.py
```

```text
/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/H/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
['tensor_cuda', 'tensor_cuda._tensor_cuda', 'tensor_cuda.apa_decode_session', 'tensor_cuda.apa_packed', 'tensor_cuda.apa_sp2', 'tensor_cuda.functional', 'tensor_cuda.nn', 'tensor_cuda.optim', 'tensor_cuda.quant', 'tensor_cuda.quantization', 'tensor_cuda.quantization.affine']
chunk_rows Missing TypeError causal_pv: chunk_rows must be an int (got Missing) cause TypeError context TypeError
chunk_rows Fail TypeError causal_pv: chunk_rows must be an int (got Fail) cause ValueError context ValueError
chunk_rows Stop StopIndex bad index cause NoneType context NoneType
chunk_rows BadName RuntimeError name lookup failed cause NoneType context TypeError
chunk_rows Converted ValueError causal_pv: window must be >= 0 (got -1) cause NoneType context NoneType
first_query Missing TypeError causal_pv: first_query must be an int (got Missing) cause TypeError context TypeError
first_query Fail TypeError causal_pv: first_query must be an int (got Fail) cause ValueError context ValueError
first_query Stop StopIndex bad index cause NoneType context NoneType
first_query BadName RuntimeError name lookup failed cause NoneType context TypeError
first_query Converted ValueError causal_pv: window must be >= 0 (got -1) cause NoneType context NoneType
window Missing TypeError causal_pv: window must be an int (got Missing) cause TypeError context TypeError
window Fail TypeError causal_pv: window must be an int (got Fail) cause ValueError context ValueError
window Stop StopIndex bad index cause NoneType context NoneType
window BadName RuntimeError name lookup failed cause NoneType context TypeError
window Converted ValueError causal_pv: window must be >= 0 (got -7) cause NoneType context NoneType
```

### empty.py · exit 0

```bash
TMPDIR=/tmp/eng8arev4_scratch/ CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tensor_cuda/build-eng8a/H/pkg timeout 120s nice -n 19 python3 -B -P /tmp/eng8arev4_scratch/empty.py
```

```text
8 forward (0, 1, 1, 1, 1, 1, 1, 1)
8 backward (0, 1, 1, 1, 1, 1, 1, 1)
9 forward (0, 1, 1, 1, 1, 1, 1, 1, 1)
9 backward where: rank 9 exceeds TC_MAX_DIMS=8, the size of the op's metadata arrays (cond [0, 1, 1, 1, 1, 1, 1, 1, 1] float32, x [0, 1, 1, 1, 1, 1, 1, 1, 1] float32, y [0, 1, 1, 1, 1, 1, 1, 1, 1] float32); refused before any allocation
```

### Probe sources for reproduction

The failed index.py used the same cases as index2.py. Its loop used `for kind in (Missing,Fail,Stop,BadName,Converted)` and its print used `type.__getattribute__(kind,'__name__')` in place of `label`.

`rg2.py`

```python
# Prior art: Linnainmaa (1970), reverse accumulation. Apply R-K1 to the R-G2 data (2026).
import numpy as np
rng = np.random.default_rng(20261214 + 29)
w = (rng.integers(1, 8, (1,1,4,8))/8).astype('f')[0,0]
v = (rng.integers(-8, 9, (1,1,8,4))/4).astype('f')[0,0]
v[[2,6]] = np.inf
visible = (range(4), range(3,5), range(4,8), range(6,8))
hidden = np.array([[j in (2,6) and j not in cols for j in range(8)] for cols in visible])
ref = np.zeros_like(v)
for i in range(4):
    for j in range(8):
        if not hidden[i,j]:
            ref[j] += w[i,j]
raw, clean = np.zeros_like(v), np.zeros_like(v)
for mask in np.unique(hidden, axis=0):
    rows = (mask == hidden).all(axis=1)
    dv = w.T @ np.broadcast_to(rows[:,None].astype('f'), (4,4))
    raw[~mask] += dv[~mask]
    clean[mask] += dv[mask]
g = raw + clean
h = raw + np.where(np.isfinite(v), clean, 0)
print('G', g[:,0].tolist())
print('H', h[:,0].tolist())
print('reference', ref[:,0].tolist())
print('matching H elements', np.count_nonzero(h.view('u4') == ref.view('u4')), '/', ref.size)
assert np.array_equal(h.view('u4'), ref.view('u4'))
assert np.flatnonzero((g != ref).any(axis=1)).tolist() == [2,6]
```

`index2.py`

```python
# Prior art: PEP 357, Oliphant (2006), index conversion. Cases test R-K2 and type-name lookup.
import os, sys
assert os.environ['CUDA_VISIBLE_DEVICES'] == '99'
import numpy as np
import tensor_cuda as tc
print(tc._C.__file__)
print(sorted(k for k in sys.modules if k.startswith('tensor_cuda')))
w = tc.ones(8,6,device='cpu')
v = tc.ones(6,1,device='cpu')
class Missing(np.int64):
    __index__ = None
class Fail(np.int64):
    def __index__(self): raise ValueError('bad index')
class StopIndex(BaseException): pass
class Stop(np.int64):
    def __index__(self): raise StopIndex('bad index')
class Meta(type):
    @property
    def __name__(cls): raise RuntimeError('name lookup failed')
class BadName(np.int64, metaclass=Meta):
    __index__ = None
class Converted(np.int64):
    def __index__(self): return -7
    def __lt__(self, other): raise AssertionError('unconverted')
for name in ('chunk_rows','first_query','window'):
    for label,kind in zip(('Missing','Fail','Stop','BadName','Converted'),(Missing,Fail,Stop,BadName,Converted)):
        args = dict(chunk_rows=4, first_query=1, window=-1)
        args[name] = kind(4)
        try: tc.causal_pv(w,v,**args)
        except BaseException as e:
            print(name, label, type(e).__name__, str(e), 'cause', type(e.__cause__).__name__, 'context', type(e.__context__).__name__)
        else: raise AssertionError(name)
```

`empty.py`

```python
# Prior art: TensorCUDA TC_MAX_DIMS (2026), check the R-K1 host shape boundary with zero elements.
import os
assert os.environ['CUDA_VISIBLE_DEVICES'] == '99'
import tensor_cuda as tc
assert "TC_OP_TIMING" not in os.environ or os.environ["TC_OP_TIMING"] != "1"
for rank in (8, 9):
    x = tc.ones([0]+[1]*(rank-1),device='cpu',requires_grad=True)
    y = x.nan_to_num()
    print(rank,'forward',y.shape)
    try: y.backward()
    except RuntimeError as exc:
        print(rank,'backward',str(exc))
        assert rank == 9 and 'where: rank 9 exceeds TC_MAX_DIMS=8' in str(exc)
    else:
        print(rank,'backward',x.grad.shape)
        assert rank == 8 and x.grad.shape == x.shape
```

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8A_F3_REV3_FIXES.md`, `artifacts/eng8a_rev3/findings.json` and the supplied REV4 dispatch and AGENTS instructions.
- Under `artifacts/eng8a_f3/` — `CLEANUP_CENSUS.json`, `OPERAND_CENSUS.txt`, `GK1_CPU_ROWS.json`, `GK2_CPU_COMPARE.json`, `INTENDED_CHANGES.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `GPU_LINES.json`.
- Under `tensor_cuda/` — `src/{ops.cpp,autograd.cpp,bindings.cpp,kernels.cu,matmul.cu,gemm_apa.cu}`, `include/tc/{bp_op_timing.h,core.h,autograd.h}`, `tensor_cuda/{functional.py,__init__.py,quant.py}`, `tests/test_eng8a_gpu.py`, `CMakeLists.txt` (flag grep). The diff used only the four ordered files.
- Build H under `tensor_cuda/build-eng8a/H/pkg/tensor_cuda/` — `_tensor_cuda.cpython-312-x86_64-linux-gnu.so`, `{__init__,functional,nn,optim,quant,apa_decode_session,apa_packed,apa_sp2}.py`, `quantization/{__init__,affine}.py` via import. Grep also scanned package sources, Build H Python files and permitted tests.
- Scratch `/tmp/eng8arev4_scratch/{rg2,index,index2,empty}.py` and verified outputs `artifacts/eng8a_rev4/{REPORT.md,findings.json}`. The four scratch files remain in place. No deletions, moves, product changes or git writes.

## Prior art

Linnainmaa (1970) supplies reverse accumulation for the host arithmetic. PyTorch (Paszke et al., 2019) supplies the finite-mask derivative reference named by the order. F3 uses selection for the ruled non-finite case. PEP 357 (Oliphant, 2006) supplies the integer protocol. Alexandrescu and Marginean (2000) describe scope guards. DeMillo, Lipton and Sayward (1978) supply the mutation-testing context for the existing receipts. TensorCUDA (2026) supplies the row data and rank boundary. My work was to trace these cases, calculate the grouped and independent reference gradients and exercise the host boundaries. No product algorithm proposed or implemented. External details unverified — lead to check “Linnainmaa 1970 reverse accumulation”, “PyTorch derivatives.yaml nan_to_num”, “PEP 357”, “ScopeGuard 2000” and “mutation testing 1978”.
