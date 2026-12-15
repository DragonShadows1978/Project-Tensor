# ENG8H-REV5 — RED

One MINOR lint false pass, R5-01. No BLOCKING, MAJOR or NIT finding. The R-HI1 product change and the R-HI2 broadcast census check out. A bare carriage return can still put a changed line in the wrong function for the allowlist. None of the four reviewed H3 files contains a CR.

Reviewed the authorized product and lint diff from `9761507c5` (H2) to `7e04bb67e` (H3), using the post-round rulings in the dispatch. Lines refer to H3 unless labeled. Receipt basenames refer to `artifacts/eng8h_f4/`, C++ source basenames to `tensor_cuda/src/`, and the lint to `scripts/eng8h_gh0_lint.py`.

## Confirmation

| Item | Verdict | Evidence |
|---|---|---|
| R4-01 | FIXED | ops.cpp:1366–1372 uses the actual onehot throughout. ROWS_H3.json:137–194 and GHI1_ROWS.json:84–116 show the huge empty views in FP32 and FP16 with the ruled message, zero work and zero large host allocations. |
| R4-02 | FIXED | ops.cpp:1368–1371 and kernels.cu:178–200. No speculative multiply or catch remains. GHI1_ROWS.json:3–260 covers 16 class rows. |
| R4-03 | FIXED | MULTI_CALL_CENSUS.json:3858–4162,40322–40865,40982–41162. Both loss orders, the pack-first profile and the remaining broadcast orders are present. |
| R4-04 | FIXED | eng8h_gh0_lint.py:361–389,399–408. LF-only parsing keeps both additions. LINT_ROWS_H3.json:314–330 rejects the original form-feed case. |
| R3-05 | FIXED | MULTI_CALL_CENSUS.json:3495–3857,3858–4162. The three earlier rows remain alongside the REV4 rows. The source-derived work orders agree with the sweep. |
| R3-06 | PARTLY FIXED | eng8h_gh0_lint.py:364–381,406–415,560–561. Column-zero signs and hunk counts survive. Cross-function attribution still admits a false pass under bare CR, R5-01. |

## New findings by severity

| Severity | ID | File and line | Producing path |
|---|---|---|---|
| MINOR | R5-01 | scripts/eng8h_gh0_lint.py:406 | Two bare CRs in a new tagged guard shift the source map. A later conditional in `other_op` is accepted under `axpy_`. |

### R5-01 — CPU parser reproduction

The small `tensor_cuda/src/kernels.cu` fixture starts with these five LF lines.

```cpp
void axpy_() {
}
void other_op(const NDArray& other) {
  update();
}
```

GNU diff -U0 gives the following body, with each `^M` standing for byte 0x0d, separated by one space.

```diff
@@ -1,0 +2 @@
+  require_cuda_storage("x",^M ^M {}); // ENG8H-F1 R-HF1
@@ -3,0 +5 @@
+  if (other.numel() > 0)
```

The addition at LF line 5 makes `update()` conditional. F4 reads the diff as bytes and decodes it without newline conversion (399–404). It accepts the first addition as a complete tagged guard (426–430). The source read at 406 uses universal newline translation. It adds two line breaks before the end of `axpy_`. The map built at 318–358 assigns LF line 5 to `axpy_` and 409–424 spends its one allowance at 560–561. Neither diff row fails. Replacing the CRs with spaces or form feeds yields `other_op / FAIL_unclassified`. Passing the original unconverted source to the map also yields `other_op`.

**Why in scope.** The source read predates F4. H2's `text=True` also split the first diff addition immediately after the comma (lint_change.diff:14–29). The incomplete guard has no closing parenthesis or semicolon and fails classification. F4 newly admits the two-hunk example. The issue needs a specific source layout and an available matching allowlist entry. It affects the checker. No incorrect classification of the current product diff was observed. The existing CR row stays inside one function (LINT_ROWS_H3.json:446–462). It never tests a function boundary.

## Answers and evidence

### 1. R-HI1, validation and lifetime

**Source reasoning.** The H2 block at ops.cpp:1369–1382 is gone. H3:1366–1372 arms one check for CUDA logits with `&onehot.data()`, `"ew_binary"`, `"a"` and `include_empty=true`. The onehot is a borrowed reference to live input data (tensor_cuda/include/tc/autograd.h:75–76). There is no surrogate, validation probe, catch or second pending check. An allocation exception propagates. The constructor initializes the operand vector before publishing the thread-local pointer (kernels.cu:177–186). The element count returns zero before multiplying any huge dimensions when an extent is zero (82–89,1177–1182, tensor_cuda/include/tc/core.h:129).

**Refusal and precedence.** Every class input reaching a guard gets `ew_binary: a must be a CUDA tensor (got host storage)` before any work call. Earlier validation errors retain precedence under R-HI1. The message is therefore conditional on reaching a guard. See orders/ENG8H_F4_REV4_FIXES.md:54–68,91–97 and GHI1_EXPECTED.json:4–12,179–241.

- With a nonzero prefix, including rank one, `log_softmax` first reduces the last axis (ops.cpp:1360–1364). Rank, axis, stride, count, output size, applicable grid bound and dispatch checks precede the guard (kernels.cu:91–108,683–709,743–749,1280–1285,1488–1510,1599–1659). Width greater than one reaches 1646. Width zero or one reaches 1655. The deferred check runs before the direct one. This covers an empty host onehot even when its eventual multiply would have failed after logits launches.
- With a zero prefix, reduction outputs and all log-softmax intermediates are empty. No work or guard occurs there (kernels.cu:1400–1408,1435–1444,1643–1663). The multiply can still raise a dtype, rank, broadcast or size error before any work. For CUDA [0,3] and host [2,4], v05 keeps `shapes not broadcastable: [2, 4] and [0, 3] (extents 2 and 0 at output axis 0)` with an empty sequence (ROWS_H3.json:502–520). For a valid broadcast the zero prefix survives the product and its last-axis sum. The all-axis sum inside mean has scalar output, reaches 1655 and consumes the check before launch (ops.cpp:1048–1053,1074–1075,1093,1371–1372). Both [0,3] and [1,3] host targets get the class message (ROWS_H3.json:118–136,296–314).
- The work definition is MULTI_CALL_CENSUS.json:5 and GHI1_EXPECTED.json:6–11. Output allocation and pool setup can occur first (kernels.cu:232–245,280–305,1632, ROWS_H3.json:144–155). Resource exhaustion can interrupt allocation. No claim of zero runtime API traffic or immunity to OOM. The validation comparison with Build B is by the ruled flow and unchanged source plus H2/H3 receipts. No Build B run.

**Nesting and re-entry.** The helper links to the previous head on this thread. It pops before evaluating or throwing, and destruction restores the previous head only when still on top (kernels.cu:177–205). A pre-guard validation throw unwinds the still-linked object. Successful checks drain the chain. An inner throw leaves older entries for their own scopes. An unrelated re-entrant guard on the same thread could consume a pending entry in principle because there is no operation identity check. No such call path was found in the package between arming and the first guard. Forward construction stores gradient closures without executing them (autograd.cpp:97–125, ops.cpp:65–78,92–109,1048–1057). There is no nested deferred constructor on this forward path. No surviving arm or wrong-site firing found on package return or throw.

**Operand census.** Grep over `tensor_cuda/tensor_cuda` and `tensor_cuda/src` found the following.

| Site | Role |
|---|---|
| tensor_cuda/tensor_cuda/nn.py:870–871 | CrossEntropyLoss.forward calls tc.cross_entropy. |
| tensor_cuda/tensor_cuda/__init__.py:1420–1430,1567 | Tensor target goes straight to _C at 1424. Class labels become a onehot tensor at 1430. Line 1567 exports the wrapper. |
| tensor_cuda/src/bindings.cpp:2359, ops.cpp:1366 | Direct binding to ops::cross_entropy and its definition. No other package C++ caller found. |
| tensor_cuda/src/ops.cpp:1368–1369 | Only constructor call opting into empty checks. |
| tensor_cuda/src/autograd.cpp:90–91 | Variable::accumulate_grad uses the default false. |
| tensor_cuda/src/kernels.cu:3917–3918 | apa_selective_bwd uses the default false. |

The declaration at tensor_cuda/include/tc/core.h:735–746 defaults the flag to false and disables copying. The direct check at kernels.cu:202–204 still tests `numel() > 0`. R-H2 is unchanged elsewhere. This review covers rebuilt package callers.

### 2. R-HI2 census

**Receipt audit plus source reasoning.** The six named rows equal their sweep entries. The up-to-date workspace profile skips pack, [2,1]/[2,1] takes generic logits and product reductions then a trailing mean, and backward b FP16 records two fills, BK1, two casts (MULTI_CALL_CENSUS.json:3554–3561,3650–3664,3736–3744, kernels.cu:4085–4117). [2,1]/[2,3] takes generic logits reductions then trailing product and mean reductions. [1,3]/[0,3] takes trailing logits reductions, skips product work and finishes with a generic mean reduction and two scalar calls (3898–3912,3986–3998). The workspace-free profile packs the entire cache before split stats, stats reduction, split and merge (4037–4113, kernels.cu:8411–8433,7537–7589).

The independent reader derived each loss order from the recorded shapes and checked the actual launch subsequence, outcome, mixed behavior and distinct list. Let G and T denote generic and trailing reductions, B binary, U unary and S scalar. The logits prefix is empty work for zero rows, GGU for width 0, GBUGUB for width 1, TBUTUB for width above 1. A broadcast failure stops there. On success a zero product prefix adds GSS. Otherwise a nonempty product adds B, its sum adds G for width 0 or 1 and T for larger widths, and mean adds G for one row or T for multiple rows, followed by SS. Width 0 skips B. Broadcasting only preserves equal extents or expands ones, including expansion to zero (kernels.cu:1217–1231,1400–1444,1643–1667, ops.cpp:1360–1372,1093).

This accounts for all **18** broadcast work orders, including validation stops, across 261 loss configurations, 186 successful all-CUDA rows and seven additional loss orders versus F3. See MULTI_CALL_CENSUS.json:40322–40865,40982–41162. The sweep contains 391 configurations and 1,041 mixed rows. All 500 storage refusals have empty work lists. Of 261 host-onehot rows, 244 refuse and 17 stop at earlier validation. This is coverage of broadcast-dependent work order under the receipt definition. Allocation failures, resource limits and every possible runtime bookkeeping trace are outside that count.

### 3. R-HI3 and R-HI4

**CPU parser observation.** The parser splits only at LF and consumes additions, removals and context correctly across VT, FF, CR, FS, GS, RS, NEL, LS and PS. Both column-zero signs survive (eng8h_gh0_lint.py:361–389, LINT_ROWS_H3.json:6–312, GHI1_ROWS.json:931–1036). R5-01 concerns the independent source map. The bare CR is the exception there. CRLF contributes one line to both counts.

**Diff and receipt.** The allowlist delta is exact. Two header lines, five kernel lines including two citation lines, and one loss line have one allowance each (eng8h_gh0_lint.py:466–479,502–505,528–535,590–595). The old shared predicate count drops from two to one for the direct guard. The old arming condition and all 11 A1-2 keys covering 12 lines are gone (lint_change.diff:31–106). The staged diff matches the lint portion of the authorized diff byte for byte. GH0_LINT_H3.json:5–47,3938–4052,4944–4946,5012–5048 records 246 statement rows, 247 diff rows, eight F4 allowances and no failures. That result applies to the reviewed tree.

### 4. R-HI5 regression check

**Source, CPU receipts and small host probes.** No H2 result or message change found outside the ruled class. Host logits never arm this check. A CUDA onehot cannot fail the new device predicate. No computation changed after the check. GHI1_ROWS.json:261–634 keeps seven validation and eleven control outcomes and sequences. All 120 mixed sweep differences are host-onehot loss rows. No all-CUDA or valid-row difference is recorded (MULTI_CALL_CENSUS.json:41163–42376).

Both GHI3_CPU99_COMPARE.json and GHI3_CPUEMPTY_COMPARE.json:5–29,139–146 have 18 registered differences each, zero unexpected, consistent with INTENDED_CHANGES.json:7–58. These compare outcomes by ID. H3 still records 2,455 and 2,251 failed IDs respectively and both sides report a test_selector_accuracy.py collection error. MUTANTS.json:7–22 and MUTANT_RESULTS.json:68–111,184–200 show both registered mutants killed. The second mutant tests hunk splitting only.

### 5. New defects and outside scope

R5-01 is the sole new finding. No producing path found for an incorrect tensor value, abort, out-of-range index, work before storage refusal or state leak introduced by F4. The assigned GPU lines (GPU_LINES.json:13–156) belong to the lead. No GPU, suite, build, fault injection, mutant rerun or call-counting instrumentation was run by this seat. GPU numerical behavior, arbitrary external callbacks, performance and promotion are outside scope. No additional outside-scope finding.

## Probe ledger

From the worktree root, each shell ran with the following environment and under `timeout 120s nice -n 19 bash -c`. Commands below show the shell bodies. No files were deleted. All probe code and fixtures remain in `/tmp/eng8hrev5_scratch/`.

```sh
export TMPDIR=/tmp/eng8hrev5_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1
command grep -rn --exclude=test_eng8h_host_guard.py --exclude-dir=support --exclude-dir=__pycache__ 'CUDA_VISIBLE_DEVICES' tensor_cuda/tensor_cuda tensor_cuda/tests
command grep -n 'CUDA_VISIBLE_DEVICES' scripts/eng8h_gh0_lint.py tensor_cuda/build-eng8h/{H2,H3}/pkg/tensor_cuda/*.py
command grep -rn --include='*.py' 'CUDA_VISIBLE_DEVICES' tensor_cuda/build-eng8h/{H2,H3}/pkg/tensor_cuda
sha256sum tensor_cuda/build-eng8h/{H2,H3}/pkg/tensor_cuda/*.so
git --no-optional-locks -C "$PWD" diff 9761507c5 7e04bb67e -- tensor_cuda/src tensor_cuda/include scripts/eng8h_gh0_lint.py
```

The L58 census ran before probes with the L74 exclusions and cache directories omitted. Exit 0, hits in 22 test files only. The two import checks exited 1 with no matches. No test file imported. SHA check and diff exited 0. Comparing the lint portion with lint_change.diff using cmp exited 0.

```text
H2 cbcc2b7f6364f86a96f412273ce41eb7779a683d388dfc6af182523829f5f42c
H3 01b4f8cd6c89ac640b2292e0ae4cb85711bc8f4293afd7ebdfd81c2700d65f2a
```

### Lint probe

`python3 -B -P "$TMPDIR/lint.py"` exited 0. GNU diff -U0 returned 1 for differing fixtures as expected. The H2 comparison uses the former text-mode input on the CR fixture. No historical lint module was run.

```text
9/9 separators preserve both sides, context and column-zero signs
cr [(2, '  require_cuda_storage("x",\r \r {}); // ENG8H-F1 R-HF1'), (5, '  if (other.numel() > 0)')]
[('axpy_', 'tagged_guard_statement'), ('axpy_', 'allowed_ENG8H-F1_R-HF2_hoist_condition')]
LF map other_op open map axpy_
text=True first addition (2, '  require_cuda_storage("x",')
space [(2, '  require_cuda_storage("x",    {}); // ENG8H-F1 R-HF1'), (5, '  if (other.numel() > 0)')]
[('axpy_', 'tagged_guard_statement'), ('other_op', 'FAIL_unclassified')]
ff [(2, '  require_cuda_storage("x",\x0c \x0c {}); // ENG8H-F1 R-HF1'), (5, '  if (other.numel() > 0)')]
[('axpy_', 'tagged_guard_statement'), ('other_op', 'FAIL_unclassified')]
rev4 [(2, '  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1\x0c@@ -0,0 +0,0 @@'), (3, '  ++v->data.offset;')]
[('Tensor::backward', 'FAIL_unclassified'), ('Tensor::backward', 'FAIL_unclassified')]
```

### Host probes

`python3 -B -P "$TMPDIR/host.py" H2` and `python3 -B -P "$TMPDIR/host.py" H3` each exited 0. Both imported the pinned package, made only small CPU tensors, and printed the same six results. These controls exercise the unarmed path.

```text
(2, 3) (2, 3) float32 RuntimeError reduce_lastdim: a must be a CUDA tensor (got host storage)
(2, 0) (2, 0) float16 RuntimeError reduce: out must be a CUDA tensor (got host storage)
(0, 3) (1, 3) float32 RuntimeError reduce: out must be a CUDA tensor (got host storage)
(0, 3) (2, 4) float32 RuntimeError shapes not broadcastable: [2, 4] and [0, 3] (extents 2 and 0 at output axis 0)
() (0,) float32 IndexError reduce: axis -1 is out of bounds for array of dimension 0 (axes [-1], operand []); refused before any allocation
(2, 3) (2, 3) float32 RuntimeError reduce_lastdim: a must be a CUDA tensor (got host storage)
```

### Receipt reader

`python3 -B -P "$TMPDIR/receipts.py"` exited 1 with `KeyError: 'exc_type'`. Successful calls omit exception fields (ROWS_H3.json:559–610). `python3 -B -P "$TMPDIR/audit.py"` exited 1 with `KeyError: 'killed'`. That flag lives under cpu or lint. Both were errors in my scratch reader. `python3 -B -P "$TMPDIR/checked.py"` exited 0 after reading the actual schema. All inputs stayed unchanged.

```text
configs, mixed, storage refusals, named 391 1041 500 6
xent rows, success, distinct, new 261 186 18 7
['', 'GBUGUB', 'GBUGUBBGGSS', 'GBUGUBBGTSS', 'GBUGUBBTGSS', 'GBUGUBBTTSS', 'GBUGUBGGSS', 'GBUGUBGSS', 'GBUGUBGTSS', 'GGU', 'GGUGGSS', 'GGUGSS', 'GGUGTSS', 'GSS', 'TBUTUB', 'TBUTUBBTGSS', 'TBUTUBBTTSS', 'TBUTUBGSS']
host onehot outcomes Counter({'refusal': 244, 'validation': 17})
mixed changes Counter({('C.cross_entropy', 'onehot'): 120})
GHI1 {'R-HI1 class': 16, 'R-HI1 kept (logits_first)': 7, 'R-HI1 kept (control)': 11, 'R-HI3 parser': 14, 'R-HI3 tree': 7}
GH0 PASS 247 8 lint cases 21
CPU99 registered 18 unexpected 0
CPUEMPTY registered 18 unexpected 0
mutants 2 kills 2 GPU lines listed 8
```

## Files read

- Instructions supplied in the dispatch, `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/ENG8H_F4_REV4_FIXES.md`, `artifacts/eng8h_rev4/{REPORT.md,findings.json}` (review table and relevant sections).
- Authorized diff and source context in `scripts/eng8h_gh0_lint.py`, `tensor_cuda/src/{ops.cpp,kernels.cu,bindings.cpp,autograd.cpp}`, `tensor_cuda/include/tc/{core.h,autograd.h}`, `tensor_cuda/tensor_cuda/{__init__.py,nn.py}`. Operand searches covered `tensor_cuda/tensor_cuda` and `tensor_cuda/src`.
- Under `artifacts/eng8h_f4/` read `MULTI_CALL_CENSUS.json`, `GHI1_EXPECTED.json`, `GHI1_ROWS.json`, `ROWS_H3.json`, `GH0_LINT_H3.json`, `LINT_ROWS_H3.json`, `lint_change.diff`, `INTENDED_CHANGES.json`, `GHI3_CPU99_COMPARE.json`, `GHI3_CPUEMPTY_COMPARE.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `GPU_LINES.json`.
- Package imports from `tensor_cuda/build-eng8h/{H2,H3}/pkg/tensor_cuda/` were `__init__.py`, `_tensor_cuda.cpython-312-x86_64-linux-gnu.so`, `apa_decode_session.py`, `apa_packed.py`, `apa_sp2.py`, `functional.py`, `nn.py`, `optim.py`, `quant.py`, `quantization/{__init__.py,affine.py}`. Grep also covered the package Python trees.
- L58 grep only, using the exclusions above, covered `tensor_cuda/tensor_cuda` and `tensor_cuda/tests`. Test hits were `test_{apa_ds1def_host,apa_p1_tickets,apa_p1f1_cpu,apa_pf2_nonfinite,bwd_r1_bf16,bwd_r1_core,bwd_r1_hook,bwd_r4_checkpoint_revision,bwdf1_copy_ops,bwdf1_zero_extent,bwdf2_fixes,bwdf3_fixes,bwdf4_hardening,dlpack,eng3_f3,eng3_host,eng4_matmul,eng5s_status_checks,eng6_operand_contracts,eng8a_gpu,eng8a_stand_in,narrow_i1_refusals}.py`.
- Own files in `/tmp/eng8hrev5_scratch/` include the five scripts above and `{cr,space,ff,rev4}/` with base and new snippets and example.diff. Retained for review. Only worktree outputs are `artifacts/eng8h_rev5/{REPORT.md,findings.json}`.

## Prior art

The probe ledger uses GNU diffutils unified hunk counts and Python 3.12 (2023) newline behavior. ENG8H-REV4 (2026) supplied the separator case. The two-function CR fixture and controls are this review's extension. The receipt reader uses NumPy broadcasting (Harris et al., 2020) and TensorCUDA's reduction dispatch (Project Tensor, 2026) to derive the expected per-shape orders. The lifetime review follows the existing scope guard pattern (Alexandrescu and Marginean, 2000). No engine algorithm or optimization was added. External bibliography unverified — lead to check “GNU diffutils unified format”, “Python 3.12 open newline subprocess text”, “NumPy broadcasting Harris 2020” and “ScopeGuard Alexandrescu Marginean 2000”.
