# ENG8A-REV6 | F5 confirm review

**REV5-F01 — FIXED** at `tensor_cuda/src/ops.cpp:254-264` and `tensor_cuda/src/autograd.cpp:103-118`. REV5-F02 was settled by R-M3 at `orders/ENG8A_F5_REV5_FIXES.md:63-65` and is excluded.

| New findings | Count | File:line |
|---|---:|---|
| BLOCKING | 0 | — |
| MAJOR | 0 | — |
| MINOR | 0 | — |
| NIT | 0 | — |

1. **Registration and timing.** Only `from_op` decides. `nan_to_num` reads neither grad mode nor the input flag. The calling thread fills the private holder exactly when `r.v->grad_fn` exists, before returning. A throw publishes no result. Backward cannot reach an empty holder. Concurrent writes through an input alias remain possible during either build’s forward. F5 adds no such writer or synchronization (`ops.cpp:255-263`, `autograd.cpp:109-118,214-225,240-249`).
2. **Lifetime.** The closure still owns the input and saved mask for its lifetime. The new holder owns no edge back to the result. No cycle or longer retention of existing data was found (`ops.cpp:256-262`, `include/tc/autograd.h:40-45`, `include/tc/core.h:113-130`).
3. **Census.** All 52 source hits and 10 header hits matched. No other native forward independently decides whether to save state needed by a registered backward. The ten guards only refuse inference operations. Checkpoint either returns directly or captures all replay state (`ops.cpp:483-659`, `bindings.cpp:146-153,168-190`).
4. **Regressions.** No changed result, message or device work found on correctly handled Build I paths. The accepted host allocation is new. F4’s flat select and shape restoration remain intact (`ops.cpp:255-263`, `kernels.cu:1731-1737,1769-1799`, `GM1_FORWARD_WORK.json:58-131`).
5. **New defects.** No producing path found for a new wrong result, abort, null read, out-of-range access or race. Hooked A1 changed from child exit `-11` in I to a defined mask and successful backward in J (`GM1_CPU_ROWS.json:231-255,270-291`).

## Evidence and limits

**Source reasoning.** The reviewed hunk replaces Build I's separate test at `ops.cpp:256` (failure path in `artifacts/eng8a_rev5/findings.json:3-9`). The mode accessor at `autograd.cpp:17-25` can change across calls. In J the one mode check is at `autograd.cpp:106`. The parent flag is checked at :107 and again for parent insertion at :115 within the existing implementation. The decisive observation at `ops.cpp:262` is the actual installed function. Even a mode change immediately after registration cannot remove the mask or cause a discarded closure to request one.

`from_op` allocates a fresh variable, stores the parent pointers and moves in the closure without invoking it. There is a brief private interval with a registered closure and an unfilled holder. No parent gets a pointer to the new child, no callback runs there, and traversal goes only toward parents. A failed mask operation unwinds both local owners. The first caller-visible result follows the assignment. Normal handoff to another thread after return permits only reads of the saved mask by this closure. `shared_ptr` controls lifetime. It does not serialize concurrent access to the input. Both builds issue separate reads of the input for the output and the mask. A concurrent write between these reads could change the sample in either build. The forward itself performs no such write. Later ordered in-place writes cannot change the saved mask. See `kernels.cu:1323-1337,1391-1401,1412-1417` for separate outputs and default-stream launches. Host return does not imply device completion.

The default holder has no Storage (`core.h:115-130`). A successful unary op constructs its own Storage even for zero elements (`kernels.cu:675-681,1391-1394`). With no closure, the empty holder dies locally. With a closure, I saved an NDArray by value and J retains the NDArray through a shared pointer. Both keep the input and mask until the last closure owner releases them. Backward clears temporary gradients at `autograd.cpp:251-256`, leaving the same saved state available for later traversal. The result is absent from the captures. For a scalar the flat extent is one, and for empty tensors it is zero. All three operands of `where_nd` have rank one even at input ranks 9 and 10. The zero branch still selects literal zeros, including with nonfinite incoming gradients, and empty output returns before condition access (`kernels.cu:883-892,1135-1140,1731-1737,1773-1789`).

**R-M2.** Compared file, line and stripped text, including duplicates, to `GRAD_MODE_CENSUS.json:90-587`. Checked broader spellings including `grad_fn` and `callback_grad_mode`. The latter is local to autograd's mode access, callback and backward handling (`autograd.cpp:18-24,34-35,51-54,152`). The ten single guards are at `ops.cpp:486,494,503,522,531,543,560,587,613,638`. They mutate in place or return detached tensors. The neighboring `rope_apply` at :510-519 has no independent mode read. Checkpoint's early return bypasses its own registration. On the other branch it captures fn, inputs and revisions unconditionally. The later reads at `bindings.cpp:201-226` are replay. The remaining matches are infrastructure, bindings, leaf creation, backward, self-test or comments. R-M2 excludes registration and attach_vjp (`orders/ENG8A_F5_REV5_FIXES.md:57-62`).

**Caller census.** Both Python functions call `value.nan_to_num(0., 0., 0.)` after optional reshape (`functional.py:152-159,183-192`). The method binding forwards the three arguments to `ops::nan_to_num` at `bindings.cpp:2014-2015`. There are no further direct calls in the two searched roots. The public C++ declaration is at `include/tc/ops.h:68`. The op's own `ew_nan_to_num` call and its kernel are downstream implementation sites.

## Supplied CPU and staging receipts

All receipt names below are relative to `artifacts/eng8a_f5/`. These outcomes come from the supplied records. No runtime or test-support code was executed by REV6.

| Hook site and mode change | I registration / mask | J registration / mask | J backward | GM1_CPU_ROWS.json lines |
|---|---|---|---|---|
| A0 before, on → off | 0 / 1 | 0 / 0 | absent | 162-177, 200-215 |
| A1 before, off → on | 1 / 0, child -11 | 1 / 1 | ok, shape [5] | 231-255, 270-291 |
| B0 after, on → off | 1 / 1 | 1 / 1 | ok, shape [5] | 316-340, 364-387 |
| B1 after, off → on | 0 / 0 | 0 / 0 | absent | 403-418, 432-447 |

- `GM1_CPU_ROWS.json:4-137,450-686` records four passes and four hook skips each on stock I and J, eight passes on hooked J and two failures on hooked I. The stock I/J row objects matched across all eight entries. `GM1_FORWARD_WORK.json:3-38,126-131` reports two launches and two allocations with registration, one of each without it for these nonempty cases. No extra device work on stable paths. The former on→off mismatch loses its unnecessary mask. The off→on mismatch gains the required mask.
- `SOURCE_MAP_COMPARE.json:3-14,34-64` reports only ops.cpp differs between I and J, zero worktree differences among 49 mapped files, and no hook markers in J. Local module digest and local ops.cpp blob match the specified build hash and the diff's new blob prefix, respectively.
- `GM2_CPU_COMPARE.json:5-38,39-101` and `INTENDED_CHANGES.json:3-32` agree on 6,343 baseline IDs, 6,351 J IDs, four new passes, four new skips and zero unexpected differences. Both had 2,451 failures and the same collection error in `tensor_cuda/tests/test_selector_accuracy.py`. This comparison measures outcome parity. It cannot establish message equality or numerical correctness. The hunk changes no diagnostic text or operator arguments.
- The split-read mutant mM1 was killed by A1 and A0. Its recorded A1 child exited -11 with registration 1 and mask 0, A0 returned 0 and 1 respectively (`MUTANTS.json:7-14`, `MUTANT_RESULTS.json:21-71,74-78`).
- `GPU_LINES.json:5-14,24-40,41-113` stages gm3_J (12 rows including in-place and high-rank cases) and gpu_J_01 through gpu_J_04. All are unrun here. No GPU parity, suite success or acceptance claim.

## Outside scope

The census has a locator detail outside the product diff. `GRAD_MODE_CENSUS.json:443-473` labels the self-test guard rows as `matmul_backward`. That declaration ends at `bwd_selftest.cpp:25-26` and the rows belong to `SelfTestGradGuard` at :33-37. Their file, line, text and self-test classification are correct. This does not affect R-M2 coverage. Earlier rulings and registered successors remain outside this review.

## Probe commands and results

No runtime probe or Build J import. The native interleaving is covered by source inspection and supplied hooked CPU receipts. GPU execution was excluded. All static checks below exited 0 under `TMPDIR=/tmp/eng8arev6_scratch/ CUDA_VISIBLE_DEVICES=99 timeout 600s nice -n 19 bash -c`. The report gives the full stdin and outputs.

- `git --no-optional-locks -C "$PWD" diff 88004db91 76f1a0f62 -- tensor_cuda/src/ops.cpp` and its `--numstat` form returned one hunk, +8/−6.
- `rg -n -uu -g '*.py' -g '*.cpp' -g '*.cu' -g '*.cuh' '(\.nan_to_num|ops::nan_to_num)\(' tensor_cuda/tensor_cuda tensor_cuda/src` found `_causal_pv` and `_pv_hiding` at `functional.py:159,192` and the binding at `bindings.cpp:2014`.
- `python3 -I -B -S -` checked the census, eight GM1 rows and eight GM2 additions. No existing ID changed.
- `sha256sum tensor_cuda/build-eng8a/J/pkg/tensor_cuda/_tensor_cuda*.so` matched the dispatch hash.

The L58 visibility search was restricted to respect L74. No product module or test was imported. The first short preview of GM1 through head printed `nl: write error: Broken pipe` when the reader closed. The full receipt was subsequently parsed successfully.

```bash
command grep -rn --exclude='test_eng8a_stand_in.py' --exclude='*eng8a_stand_in*' --exclude-dir=support --exclude-dir=__pycache__ --exclude-dir=logs --exclude='LEDGER*' --exclude='CHANGELOG.md' "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests
```

Exit 0. No package hits. Test hits were confined to the following 20 files under `tensor_cuda/tests/` (counts from piping the search to `cut -d: -f1 | sort | uniq -c`, exit 0).

```text
1 test_apa_ds1def_host.py
1 test_apa_p1_tickets.py
1 test_apa_p1f1_cpu.py
1 test_apa_pf2_nonfinite.py
1 test_bwd_r1_bf16.py
2 test_bwd_r1_core.py
1 test_bwd_r1_hook.py
1 test_bwd_r4_checkpoint_revision.py
2 test_bwdf1_copy_ops.py
4 test_bwdf1_zero_extent.py
4 test_bwdf2_fixes.py
3 test_bwdf3_fixes.py
3 test_bwdf4_hardening.py
2 test_dlpack.py
2 test_eng3_f3.py
5 test_eng3_host.py
3 test_eng4_matmul.py
5 test_eng5s_status_checks.py
1 test_eng6_operand_contracts.py
1 test_eng8a_gpu.py
```

Static comparison commands, each exit 0, shown inside the common wrapper.

```bash
git --no-optional-locks -C "$PWD" diff 88004db91 76f1a0f62 --numstat -- tensor_cuda/src/ops.cpp
python3 -I -B -S -c 'from hashlib import sha1; b=open("tensor_cuda/src/ops.cpp","rb").read(); print(sha1(b"blob %d\0"%len(b)+b).hexdigest())'
sha256sum tensor_cuda/build-eng8a/J/pkg/tensor_cuda/_tensor_cuda*.so
rg -n -uu -g '*.py' -g '*.cpp' -g '*.cu' -g '*.cuh' '(\.nan_to_num|ops::nan_to_num)\(' tensor_cuda/tensor_cuda tensor_cuda/src
python3 -I -B -S - <<'PY'
import json, re
from pathlib import Path
def receipt(name):
    return json.loads(Path('artifacts/eng8a_f5', name + '.json').read_text())
hits = receipt('GRAD_MODE_CENSUS')['hits']
for root in ['tensor_cuda/src','tensor_cuda/include']:
    files = sorted(p for p in Path(root).rglob('*') if p.is_file())
    rows = [(str(p),n,s.strip()) for p in files for n,s in enumerate(p.read_text().splitlines(),1)
            if re.search('grad_enabled|requires_grad|NoGradGuard|GradGuard',s)]
    listed = [(h['file'],h['line'],h['text']) for h in hits if h['file'].startswith(root+'/')]
    print(root,len(files),'files',len(rows),'hits',len(listed),'listed',sorted(rows)==sorted(listed))
    assert sorted(rows)==sorted(listed)
g = receipt('GM1_CPU_ROWS')
for key,arms in g['rows'].items():
    assert arms['I']==arms['J']
    j = arms['J_hooked']
    print(key, int(j['mode_after']), int(j['y_requires_grad']), int(j['mask_taken']),
          j['forward_launches'],j['forward_allocs'],(j['backward'] or {}).get('outcome'),j['child_exit'])
    assert j['mask_taken']==j['y_requires_grad']==bool(j['backward'])
    assert j['child_exit']==0 and (not j['backward'] or j['backward']['outcome']=='ok')
cmp = receipt('GM2_CPU_COMPARE')
intended = {i:c['expected'] for c in receipt('INTENDED_CHANGES')['gm2_cpu']['changes'] for i in c['test_ids']}
assert all(r['baseline'] is None for r in cmp['per_id'])
assert intended == {r['id']:r['new'] for r in cmp['per_id']}
print('GM2',len(intended),'matched additions, existing changes',cmp['existing_ids_changed'])
PY
```

```text
8	6	tensor_cuda/src/ops.cpp
ab33a074d49b64eda8f08d2efcc4f780905233dd
18782f352df415f1aad652890efe75400a7e52ecdf0bab91ae90402f6670ba57  tensor_cuda/build-eng8a/J/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
tensor_cuda/tensor_cuda/functional.py:159:    clean = value.nan_to_num(0., 0., 0.)
tensor_cuda/tensor_cuda/functional.py:192:    clean = value.nan_to_num(0., 0., 0.)
tensor_cuda/src/bindings.cpp:2014:      .def("nan_to_num", [](Tensor& t, double n, double p, double m) { return ops::nan_to_num(t, n, p, m); },
tensor_cuda/src 34 files 52 hits 52 listed True
tensor_cuda/include 5 files 10 hits 10 listed True
gm1_A0__1__1 0 0 0 1 1 None 0
gm1_A1__0__1 1 1 1 2 2 ok 0
gm1_B0__1__1 0 1 1 2 2 ok 0
gm1_B1__0__1 1 0 0 1 1 None 0
gm1_none__0__0 0 0 0 1 1 None 0
gm1_none__0__1 0 0 0 1 1 None 0
gm1_none__1__0 1 0 0 1 1 None 0
gm1_none__1__1 1 1 1 2 2 ok 0
GM2 8 matched additions, existing changes []
```

GM1 columns are row, mode after, result requires grad, mask, launches, allocations, backward outcome and child exit.

## Files read

- `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8A_F5_REV5_FIXES.md`, `artifacts/eng8a_rev5/findings.json`.
- `artifacts/eng8a_f5/{GRAD_MODE_CENSUS,GM1_CPU_ROWS,GM1_FORWARD_WORK,SOURCE_MAP_COMPARE,GM2_CPU_COMPARE,INTENDED_CHANGES,MUTANTS,MUTANT_RESULTS,GPU_LINES}.json`.
- The specified `ops.cpp` diff, all 34 files under `tensor_cuda/src/` and five under `tensor_cuda/include/` for the census. Detailed reads covered `ops.cpp`, `autograd.cpp`, `bindings.cpp`, `bwd_selftest.cpp`, `kernels.cu`, `tc/{autograd,core,ops}.h` and `tensor_cuda/tensor_cuda/functional.py`.
- Search only across `tensor_cuda/tensor_cuda/` and, for L58 only, permitted files under `tensor_cuda/tests/` with L74 exclusions. Hash only on `tensor_cuda/build-eng8a/J/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`.

Only `artifacts/eng8a_rev6/REPORT.md` and `artifacts/eng8a_rev6/findings.json` were written and read back. The designated scratch directory is empty. No files need disposal.

## Prior art

This review implements or proposes no new algorithm. The F5 site cites PyTorch GradMode and the nan_to_num derivative (`ops.cpp:251-253`, `autograd.cpp:15-16`, Paszke et al., 2019). TensorCUDA uses its own forward-time holder tied to registration. For that specific adaptation, no prior art known to me. The supplied mutation evidence follows DeMillo, Lipton and Sayward (1978), as cited in the order at :231-233. External references unverified — lead to check “PyTorch GradMode derivatives.yaml nan_to_num” and “DeMillo Lipton Sayward 1978 mutation testing”.
