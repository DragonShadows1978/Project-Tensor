# ENG8A-REV5 — RED

Diff-only review of H `80f705b20` to I `88004db91`. One native C++ abort path by source inspection and one message change reproduced on the host. No GPU work.

| Item | Status | Evidence |
|---|---|---|
| REV4-F01 | PARTLY FIXED | `ops.cpp:254-260` removes the saved-input read. A native grad-mode change during forward can still leave a registered backward without a mask. |
| REV4-F02 | FIXED | `ops.cpp:258-260`, `kernels.cu:1135-1140,1773-1789` limit the select to rank one and restore the original shape. |
| REV4-F03 | FIXED | `functional.py:254-256,265,271` bypasses caller name hooks at both refusals. The separate R-L5 message issue is below. |
| REV4-F05 | FIXED | `CLEANUP_CENSUS.json:324` points to the Scope at `ops.cpp:1020`. |

REV4-F04 is ruled under R-L3. No finding.

## New findings

| Severity | ID | File and line | Producing path |
|---|---|---|---|
| BLOCKING | ENG8AREV5-F01 | `tensor_cuda/src/ops.cpp:256-260` | A native thread enables global grad mode between the mask check and `from_op`. Backward can dereference null mask storage. Source inference only. |
| MAJOR | ENG8AREV5-F02 | `tensor_cuda/tensor_cuda/functional.py:256,265,271` | A default-metaclass class stores a `str` subclass as its name. H prints its formatter’s alias and I prints the stored text. Reproduced at both refusals. |

## Answers

1. **Mask.** The closure reads the private forward mask and incoming gradient. It uses the parent for accumulation. In serialized calls, grad mode and input `requires_grad` must both be true. Later changes cannot install a missing closure or remove its mask. Finite positions select the incoming gradient and all others select zero. The native exception occurs *during* forward at `ops.cpp:256` and `autograd.cpp:106`.
2. **Rank.** The select handles scalars, empty tensors and arbitrary accepted ranks. Reshape shares storage, preserves order and has no shape failure for these equal counts. The engine cannot represent a genuinely strided incoming gradient (`core.h:113-145`, `kernels.cu:1103-1140`, `bindings.cpp:1243-1255`).
3. **Names.** Both lookups bypass caller code. All 18 ordinary comparisons matched. A custom formatter on a stored name changes the message even with metaclass `type` (`functional.py:256,265,271`).
4. **Census.** All 12 anchors matched. The four Scope sites are `autograd.cpp:88,245`, `bindings.cpp:209` and `ops.cpp:1020` (`CLEANUP_CENSUS.json:42-115,324`).
5. **Regressions.** I found no other numerical change on H-correct inputs. Stable no-grad and frozen-input calls add no mask allocation or launch. The false-to-true native transition can abort and the reverse can waste a mask. The formatter case exceeds the stated message exception (`RL1_FORWARD_WORK.json:4-36`, `INTENDED_CHANGES.json:3`).
6. **New defects.** The two findings above are the only ones identified. I found no new saved-input read, incorrect element index or uncleared CUDA error slot (`ops.cpp:254-260`, `kernels.cu:153-159,586-592,629-633,1731-1736,1809`).

## Producing paths and evidence

### ENG8AREV5-F01 — native scope

I count the declared C++ interface in `tensor_cuda/include/tc/ops.h:68` and `autograd.h:93-95` as callable. This is a source-level interleaving, with no GPU execution or claim of a reproduced crash.

1. Outside a VJP callback, start with global mode off. Thread A calls `tc::ops::nan_to_num(x,0,0,0)` on a one-element CUDA float32 leaf requiring grad. It skips mask creation at `ops.cpp:256`.
2. Thread B only calls `tc::set_grad_enabled(true)` before A reaches `autograd.cpp:106`. Both accesses use the global atomic (`:17-25`). There is no concurrent mutation of the tensor. A's second load allows `from_op` to install the closure (`:103-117`). H's captured input handle was defined independently of this decision. The reverse schedule in I computes a mask then discards the closure.
3. A alone calls `y.backward()` (`autograd.cpp:237-249`). Default `finite` has null storage and empty shape (`core.h:113-132`). The empty shape counts as one element (`kernels.cu:81-88`). Its reshape to `[1]` shares the null handle. The shape checks at `:1210-1225,1773-1775` accept three `[1]` shapes. The launch arguments at `:1794-1799` evaluate `c.data_ptr()`, dereferencing `storage->ptr` at `:682-684` on the host. This is undefined behavior with a concrete crash path.

Only one backward runs, consistent with `bindings.cpp:2787-2791`. The shipped pybind entry at `:2014-2015` retains the GIL. I found no equivalent interleaving through ordinary Python calls alone. A mode change after return, including exiting `no_grad` (`__init__.py:1538-1545`), has no effect on the saved decision. Setting `requires_grad` later only sets a flag (`autograd.h:77-78`). A backward on the resulting disconnected output can seed it but skips the null function at `autograd.cpp:242`. The unresolved requirement is that mask creation and closure installation agree.

### ENG8AREV5-F02 — R-L5 decision

The exact descriptor read and `str.__str__` return plain text before interpolation. In H, a class with `type(Plain) is type` and `Plain.__name__ = Label('Plain')` where `Label(str).__format__` returns `'Alias'` yielded `causal_pv: chunk_rows must be an int (got Alias)`. I yields `causal_pv: chunk_rows must be an int (got Plain)`. An `np.int64` subclass with `__index__ = None` takes the second branch and preserves its TypeError cause. The probe covers all three argument positions. The tensor arguments are unreachable in both cases.

The stated exception covers metaclass overrides only. `INTENDED_CHANGES.json:3,35` and `GL1_CPU_ROWS.json:148-193` include a raising string formatter. The example here uses a successful one. Matching arbitrary formatter output would require running caller code. The lead needs to rule on including stored name subclasses in the message exception. The original raising-metaclass failure is fixed.

### Gradient and test coverage

- `kernels.cu:1323,1391-1400,1412-1416` shows separate fresh outputs for replacement and finiteness, queued before any later engine fill (`bindings.cpp:1942-1955`). The captured parent remains a gradient destination. `autograd.cpp:86-93` uses its shape and accumulated grad. No later read of the parent's data values is needed.
- `kernels.cu:81-88,651-678,883-892,1135-1140,1247-1256,1731-1736,1787-1799` gives explicit counts, including `[0]` for empties and `[1]` for scalars. All nonempty strides in this select are one. The predicate selects a value directly, so a masked NaN upstream contributes positive zero. There is no inferred dimension. Reshape copies metadata only. NumPy inputs are made contiguous at `bindings.cpp:102-110`. Equal-shape accumulation clones at `kernels.cu:1635-1636`. Ordinary allocation failures remain possible.
- `test_eng8a_gpu.py:464-483,487-514` checks both directions of alias writes across three dtypes and single-element or mixed rank 9/10 gradients. The mixed rows flatten before multiply, and `ops.cpp:1109-1114` restores the high rank before the tested backward. These are staged checks only.
- `GL1_CPU_ROWS.json:2-51,54-970` reports 14 I passes including the five rank cases with G's gradient shapes and nine refusal cases with zero calls. All 14 slots are zero. The stand-in does not establish GPU values. `RL1_FORWARD_WORK.json:4-36` reports one allocation and launch in H and I for each inactive case. Active I reports two of each versus one in H. The additional host predicate remains.
- `GL2_CPU_COMPARE.json:5-38,206` and `INTENDED_CHANGES.json:4-61` give 6,320 H IDs, 6,343 I IDs, 14 new passes and 9 new skips. Both runs retain 2,451 failures and the same collection error for `test_selector_accuracy.py`. PASS applies to the comparison only.
- `MUTANTS.json:7-54` and `MUTANT_RESULTS.json:33,77,86-97` record CPU kills for mL3 and mL2. mL1 has a build receipt only there. `GPU_LINES.json:5-16,31-32,48-49,65-66,82-83,99-154` stages eight lead lines. No lead GPU outcomes were used. Launch and cleanup checks are source inspection plus CPU receipts, with no fault injection.

## Operand census

Package and source grep agrees with `OPERAND_CENSUS.txt:32-36,43-51` on both direct method callers. `functional.py:159` is in `_causal_pv`, called by SDPA at `:330,353` and `quant.py:331`. `functional.py:192` is in `_pv_hiding`, called by `_masked_pv` at `:231` (SDPA at `:352`) and public `causal_pv` at `:298`. The method binding at `bindings.cpp:2014` calls `ops.cpp:253`, which calls `kernels.cu:1412` at `ops.cpp:254`. No internal call to public `tc.causal_pv` was found. It is defined at `functional.py:260` and exported at `__init__.py:1555,1567`. `gemm_apa.cu:737` calls the separate native `matmul.cu:373,380-381` implementation.

## Outside scope

Repeated high-rank accumulation into a populated grad can still reach the existing `ew_binary` rank guard (`autograd.cpp:92`, `kernels.cu:1358-1361`). That limit also applies to G's accumulation. The carried destructor range in `CLEANUP_CENSUS.json:382-387` locates `~BackwardGemm` at `ops.cpp:698` but ends at 707 before cleanup at 711-713. The moved initialization anchor is correct at 790. R-L4 concerns the Scope site. No severity assigned to these observations.

## Probe commands and exits

```sh
env TMPDIR=/tmp/eng8arev5_scratch/ CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 python3 -B -P /tmp/eng8arev5_scratch/names.py
# exit 0
env TMPDIR=/tmp/eng8arev5_scratch/ CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 python3 -B -P /tmp/eng8arev5_scratch/receipts.py
# exit 0
```

The host probe used Build I’s byte-matched Python functions and reconstructed H’s two name expressions from the diff. No extension import. The binary matched the visibility grep, so the L58 guard applied. No GPU, suite, sanitizer or native crash probe ran.

### Outputs

```text
False ('RuntimeError', 'lookup', 'NoneType', ('lookup',)) => ('TypeError', 'causal_pv: chunk_rows must be an int (got Gate)', 'NoneType', ())
False ('RuntimeError', 'lookup', 'NoneType', ('lookup',)) => ('TypeError', 'causal_pv: chunk_rows must be an int (got Bad)', 'TypeError', ())
True ('TypeError', 'causal_pv: chunk_rows must be an int (got Alias)', 'NoneType', ('format',)) => ('TypeError', 'causal_pv: chunk_rows must be an int (got Plain)', 'NoneType', ())
True ('TypeError', 'causal_pv: chunk_rows must be an int (got Alias)', 'TypeError', ('format',)) => ('TypeError', 'causal_pv: chunk_rows must be an int (got OtherBad)', 'TypeError', ())
18 ordinary matches, 12 named refusals without name hooks
matching anchors 12
GL1 shape or refusal and slot checks 14
GL2 registered additions 23 existing changes 0
mutants [('mL3', 'KILLED'), ('mL2', 'KILLED'), ('mL1', 'build only')]
staged lines 8
```

The boolean in the first four rows tests whether the metaclass is exactly `type`. The tuples give exception, text, cause type and hook events in H-expression then I order. Python 3.12.3. The Build I module SHA-256 matched `675d96e75a623695c54d1416c2beef216e41e806b96d00a46d7b25b8cd9776cf`. The extension contains the visibility string (`bwd_selftest.cpp:153` reads it). L58 exclusion-aware source grep yielded 44 lines across 20 test files, zero package source hits. No test files imported.

### Read-only commands

These ran inside `timeout 60s nice -n 19 bash -c` with the same environment. Diff, package census, visibility census and binary visibility grep each exited 0. L74 exclusions took precedence over an unrestricted tests grep.

```sh
git --no-optional-locks -C "$PWD" diff 80f705b20 88004db91 -- tensor_cuda/src/ops.cpp tensor_cuda/tensor_cuda/functional.py tensor_cuda/tests/test_eng8a_gpu.py
command grep -rnE --exclude-dir=__pycache__ 'nan_to_num|causal_pv|_pv_hiding|_masked_pv' tensor_cuda/tensor_cuda tensor_cuda/src
command grep -rn --exclude-dir=support --exclude=test_eng8a_stand_in.py --exclude-dir=__pycache__ "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests
command grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/build-eng8a/I/pkg
```

### Scratch files left in place

`/tmp/eng8arev5_scratch/names.py` and `/tmp/eng8arev5_scratch/receipts.py` may be retired after review. No deletes. Only the two requested files were written in the worktree.

<details>
<summary>Probe sources in command order</summary>

```python
from pathlib import Path
import operator
import numpy as np
src = Path('tensor_cuda/build-eng8a/I/pkg/tensor_cuda/functional.py').read_text().splitlines()
body = '\n'.join(src[253:298])
exec(body)
I = causal_pv
exec(body.replace('_type_name(arg)', 'type(arg).__name__').split('# ENG8A-F2 R-G1, ENG8A-F3 R-K2.')[1].split('\n',1)[1])
H = causal_pv
events = []
class Meta(type):
    @property
    def __name__(cls):
        events.append('lookup')
        raise RuntimeError('lookup')
class Gate(metaclass=Meta): pass
class Bad(np.int64, metaclass=Meta): __index__ = None
class PlainBad(np.int64): __index__ = None
class Label(str):
    def __format__(self, spec):
        events.append('format')
        return 'Alias'
class Plain: pass
class OtherBad(np.int64): __index__ = None
Plain.__name__ = Label('Plain')
OtherBad.__name__ = Label('OtherBad')
def run(fn, key, arg):
    kw = dict(chunk_rows=1, first_query=0, window=0)
    kw[key] = arg
    events.clear()
    try:
        fn(None, None, **kw)
    except Exception as e:
        return type(e).__name__, str(e), type(e.__cause__).__name__, tuple(events)
    raise AssertionError()
for key in ('chunk_rows','first_query','window'):
    for x in (False,1.2,None,'1',np.timedelta64(2),PlainBad(1)):
        assert run(H,key,x) == run(I,key,x)
    for x in (Gate(),Bad(1),Plain(),OtherBad(1)):
        a,b = run(H,key,x),run(I,key,x)
        assert b[0] == 'TypeError' and b[3] == ()
        if key == 'chunk_rows':
            print(type(type(x)) is type, a, '=>', b)
print('18 ordinary matches, 12 named refusals without name hooks')
```

```python
import json
from pathlib import Path
def receipt(name):
    return json.loads(Path('artifacts/eng8a_f4',name+'.json').read_text())
c = receipt('CLEANUP_CENSUS')
for a in c['anchors']:
    lo,hi = map(int,a['lines'].split('-'))
    src = Path(a['file']).read_text().splitlines()
    assert a['text'] in '\n'.join(src[lo-1:hi]), a
print('matching anchors',len(c['anchors']))
t = receipt('GL1_CPU_ROWS')
for k,rec in t['rows'].items():
    i=rec['I']
    assert i['slot_after']==i['child_exit']==0
    if 'rank' in k:
        assert i['outcome']=='ok' and i['grad_shape']==i['x_shape']==rec['G']['grad_shape']
    else:
        assert i['exc_type']=='TypeError' and i['calls']==0
print('GL1 shape or refusal and slot checks',len(t['rows']))
g=receipt('GL2_CPU_COMPARE')
ids={i:r['expected'] for r in receipt('INTENDED_CHANGES')['gl2_cpu']['changes'] for i in r['test_ids']}
assert ids == {r['id']:r['new'] for r in g['per_id'] if r['baseline'] is None}
assert len(ids)==g['differences'] and not g['existing_ids_changed']
print('GL2 registered additions',len(ids),'existing changes',len(g['existing_ids_changed']))
print('mutants',[(m,v.get('cpu',{}).get('verdict','build only')) for m,v in receipt('MUTANT_RESULTS')['mutants'].items()])
print('staged lines',len(receipt('GPU_LINES')['lines']))
```

</details>

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8A_F4_REV4_FIXES.md`, `artifacts/eng8a_rev4/findings.json` and the supplied REV5 order.
- Under `artifacts/eng8a_f4/` — `GL1_CPU_ROWS.json`, `RL1_FORWARD_WORK.json`, `OPERAND_CENSUS.txt`, `CLEANUP_CENSUS.json`, `GL2_CPU_COMPARE.json`, `INTENDED_CHANGES.json`, `MUTANTS.json`, `MUTANT_RESULTS.json` (results), `GPU_LINES.json`.
- Under `tensor_cuda/` — `README.md`, `CMakeLists.txt`, `src/{ops.cpp,autograd.cpp,bindings.cpp,kernels.cu,bwd_selftest.cpp,gemm_apa.cu,matmul.cu}`, `include/tc/{core.h,autograd.h,ops.h,bp_op_timing.h}`, `tensor_cuda/{functional.py,__init__.py,quant.py}`, `tests/test_eng8a_gpu.py`. Package and source grep covered `tensor_cuda/tensor_cuda` and `tensor_cuda/src`. Visibility grep covered allowed package and test files, excluding the forbidden stand-in, support and caches.
- `tensor_cuda/build-eng8a/I/pkg/` visibility grep, its `tensor_cuda/functional.py` and `_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (hash and grep only). The two scratch probes and both review deliverables were read back.

## Prior art

Review only. No new algorithm or optimization proposed. PyTorch autograd (Paszke et al., 2019) supplies the derivative context and CPython 3.12 (Python Software Foundation, 2023) supplies the descriptor and formatting behavior. The native interleaving and successful formatter are review cases. No prior art known to me for these specific cases. External attribution unverified — lead to check “PyTorch derivatives.yaml nan_to_num” and “CPython 3.12 type_name unicode_str __format__”.
