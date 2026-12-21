# ENG9 S0-A: the three open autograd defects at 6f23891f7

Order: `orders/ENG9_S0_AUTOGRAD_SURVEY.md` (8e12723eb, branch `s0-1221`). Seat: Claude Opus 5.5 (Agent tool), 2026-12-21.
Base: production main `6f23891f7`. The worktree HEAD `d3b24b58d` differs from the base only by two order files
(`artifacts/eng9_s0a/preflight_L01.txt`). Every `file:line` below is at `6f23891f7`. This is a survey: it registers
nothing and changes no product code.

## 0. Verdicts

| Item | At 6f23891f7 | Shown by | Census (counts) | Witness |
|---|---|---|---|---|
| ENG-SAVED-VERSION | **live** | static reading + CPU probe | 62 accumulating closures: 42 read storage a caller can still write, **40 of them with no revision check**. 17 in-place entries: 11 bump the revision, 2 bump only some of the buffers they write, 4 never bump | CPU (stand-in) |
| ENG-FROZEN-ACCUM | **live** | static reading + CPU probe | 62 accumulating closures, 76 `accumulate_grad` sites; **60 closures (74 sites) accumulate with no check**; 2 are guarded (attach_vjp, checkpoint) | CPU (stand-in) |
| ENG-GRADMODE-GLOBAL | **live** | static reading + CPU probe | 24 C++ reads and writes (2 decisions read twice, 4 global writes inside engine entries, 10 single-read refusals); 7 product Python reads (1 decision read three times) | CPU, no device work |

Evidence classes: "static" means a source reading with `file:line`, with every table cite checked by token in
`artifacts/eng9_s0a/ITEM13_ENGINE_TABLES.json` (83 cites, 0 failed) and every other cite checked the same way in
`artifacts/eng9_s0a/DOC_CITE_CHECK.json` (91 cites, 0 failed). "CPU probe" means the module built from this base
with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`) and the repository's host-memory runtime stand-in
(`tensor_cuda/tests/support/eng8_fakert.c`) preloaded: `artifacts/eng9_s0a/probes/PROBES_r3.json`, 17 rows, all exit 0. r3 differs from r2 only by a comment in
the probe script, and its rows are identical to r2's; r2's first 15 rows are identical to r1's.
Under the stand-in a kernel launch is recorded and not executed. The probes therefore show which steps run, which refuse
and which `.grad` handles exist. They show no gradient values, and the scope of proof stops there.

## 1. Method, instruments, build

- Instruments (L01, `artifacts/eng9_s0a/preflight_L01.txt`):
  - Python 3.12.3;
  - GNU grep 3.11, called as `command grep` because `grep` is a shell function here;
  - ripgrep through `$HOME/.local/bin/rg`, exit codes recorded;
  - cmake 3.28.3, nvcc 12.6.85, gcc/g++ 13.3.0.
- **Build: yes, one.** The sources came from `git archive 6f23891f7` into `/tmp/eng9s0a_src` (`diff -r` against the
  worktree found no difference). The build dir is `tensor_cuda/build-eng9s0a/` (47 MB).
  - It ran in `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50` under `nice -n 19`, arch
    89, with the GPU hidden. At its start MemAvailable was 24.9 GB and `/mnt/ForgeRealm` had 53.9 GB free.
  - configure exited 0 and the build exited 0, in 3 min 26 s.
  - Module sha256 `9885ed30aadc47e320f70f14d1c47b655a75af6dda3464ec409a8f180852d047`.
  - Receipts: `artifacts/eng9_s0a/build/`.
- Probes (`probe_autograd.py`, `run_probes.py`): one child per row, `python3 -B -P`, `CUDA_VISIBLE_DEVICES=99`, stand-in
  preloaded.
  - Every probe array is nonzero and non-constant (L19 assert in `arr()`).
  - L58: no probe imports a file with a `CUDA_VISIBLE_DEVICES` hit (`L58_CENSUS.txt`: all hits are in
    `tensor_cuda/tests`).
- Censuses:
  - `census_closures.py` gives `ITEM12_CLOSURE_CENSUS.json`: every `from_op`/GradFn closure in `src/ops.cpp`,
    `src/autograd.cpp` and `src/bindings.cpp`, with its captures, the storage it reads at backward, and the operands it
    accumulates into.
  - `census_callers.py` gives `CALLER_CENSUS.json`, by grep. Its roots are this worktree, `/mnt/ForgeRealm/Project-Voice`,
    `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepository` (the order named
    `/mnt/ForgeRealm/GraftRepositoryMemory`, which does not exist: Deviation 1). Roles are product, test, harness,
    consumer-product, consumer-test and consumer-harness.
  - `census_tables.py` gives `ITEM13_ENGINE_TABLES.json`: the engine-side tables with token-checked cites.
- Roles in this repository:
  - product: `tensor_cuda/tensor_cuda/`, `tc_signal/tc_signal/` and the C++ sources;
  - test: `tensor_cuda/tests/`, `tc_signal/tests/`;
  - harness: `scripts/` (83 files) and `artifacts/` (686 files). Most of the `artifacts/` files are copied package trees
    and mutant copies, so harness counts overstate distinct call sites.

## 2. ENG-SAVED-VERSION

### 2.1 Still live? Yes.

- The counter already exists. `Storage::revision` (`tensor_cuda/include/tc/core.h:63-71`) is one `uint64_t` per
  allocation, shared by every view. `NDArray::revision()` and `mark_modified()` are at `core.h:133-136`.
- Three users check it today: `Tensor::attach_vjp` (`src/autograd.cpp:149`, `:156`, `:165-173`, `:186`), `checkpoint_py`
  (`src/bindings.cpp:175-181`, `:202-205`) and the terrain density cache (`src/ops.cpp:412`).
- The defect: ordinary op closures never consult it.
  - `Tensor::from_op` (`src/autograd.cpp:105-126`) records parents and `parent_active` but no revision.
  - `backward_impl` calls each `grad_fn` with no check (`src/autograd.cpp:261-271`).
- **L55 instance.**
  - Entry: `ops::mul` (`src/ops.cpp:72-78`).
  - Operand: `b`, captured as a live `Tensor` handle (`[a, b]`, `ops.cpp:74`).
  - Where the defect acts: `ops.cpp:75`, `a.v->accumulate_grad(nmul(g, b.data()))`. This line reads `b`'s storage as it
    is at backward time.
  - Probe `i1_mul_inplace_after_forward`: `b.revision` went 0 to 1 through `tc._C.scale_(b, 2.0)`, and
    `y.sum().backward()` completed with no error, giving `a.grad` a handle.
  - Probe `i1_external_write_then_mark_modified`: `b` was written to `[7, 8, 9]` through `data_ptr()` and then
    `mark_modified()` (revision 1); backward again completed.
  - Probe `i1_output_saved_exp`: after `scale_` on `exp`'s output, the backward completed.
  - Controls, same build: `attach_vjp` raised `attach_vjp(probe): saved input slot 0 was modified after attachment`, and
    `checkpoint` raised `checkpoint: saved input slot 0 was modified after the checkpointed forward`.

### 2.2 Census

**(a) Closures that read a saved operand at backward** (`ITEM12_CLOSURE_CENSUS.json`)

The file has 74 rows: 68 `from_op` lambdas, 2 GradFn factory lambdas (`int4_grad`, `intn_grad`) and 4 registration
sites that use those factories. Of the 70 closure bodies:
- 8 only throw (inference-only ops);
- 62 accumulate;
- 42 of the accumulating ones read storage a caller can write:
  - 2 are guarded by the revision (`attach_vjp`, `autograd.cpp:157`; `checkpoint`, `bindings.cpp:198`);
  - **40 are not guarded.**

The 40 unguarded closures, by what they read (all in `src/ops.cpp`, cite = the `from_op` line):

| Class | Ops (line) | Saved storage |
|---|---|---|
| parent operand, live `Tensor` (24) | mul 74, div 81, log 108, relu 118, gelu 136, gelu_exact 151, silu 166, abs 176, sin 183, cos 189, asin 201, acos 208, atan 215, sinh 221, cosh 227, log2 233, log10 239, maximum 282, minimum 290, matmul 862, pow 1142, max 1212, min 1225, prod 1245 | `a.data()` (and `b.data()` for mul, div, maximum, minimum, matmul) |
| output storage (6) | exp 104, sqrt 112, sigmoid 124, tanh 130, tan 195, reciprocal 267 | `out` (the result Tensor's storage) |
| alias of a parent (1) | clamp 274 | `ad = a.data()` (`ops.cpp:273`) |
| non-parent aux Tensor (7) | where 1173 (`cond`), masked_fill 1200 (`mask`), gather 1266 (`index`), topk 1283 (`idx`, returned to the caller as a Tensor at `ops.cpp:1286`), embedding 1437 (`idx`), int4_grad 923 and intn_grad 960 (`packed`, `scales`, `zeros`) | the aux Tensor's storage |
| aliases + output (2) | apa_selective_train 1037 (variant path: q, k, kq, v aliases and `out`), 1045 (default: q, k, kq, v aliases) | `qd kd kqd vd` (`ops.cpp:1034`), `out` |

- 20 accumulating closures read no caller-writable storage: add 60, sub 67, add_scalar 90, mul_scalar 94, neg 98,
  nan_to_num 257 (forward-time mask, ENG8A-F4 R-L1), slice 300, sum 1067, reshape 1115, transpose 1121, cumsum 1256,
  flip 1272, permute 1294, expand 1323, cat 1351, cast 1396, im2col 1404, col2im 1412, avg_pool2d 1419 and max_pool2d
  1427 (its `argmax` is fresh).
- Check of the totals: 40 + 2 + 20 = 62.

**(b) Entries that write a Tensor's storage in place** (`ITEM13_ENGINE_TABLES.json`, `item1_inplace_entries`)

| Entry | Binding | Implementation | Writes | Revision bump |
|---|---|---|---|---|
| `Tensor.fill_` | bindings.cpp:1951 | kernels.cu:997 | self | kernels.cu:1033 |
| `Tensor.mark_modified` | bindings.cpp:1973 | bindings.cpp:1976 | marker only | bindings.cpp:1976 |
| `write_rows` | bindings.cpp:2126 | kernels.cu:8927 (refused under grad mode, ops.cpp:486) | buf | kernels.cu:8985 |
| `sgd_step` | bindings.cpp:2688 | kernels.cu:6179 | param, buf | kernels.cu:6190-6191 |
| `adam_step` | bindings.cpp:2691 | kernels.cu:6193 | param, m, v | kernels.cu:6208-6210 |
| `rmsprop_step` | bindings.cpp:2695 | kernels.cu:2151 | param, sq | kernels.cu:2162-2163 |
| `lion_step` | bindings.cpp:2698 | kernels.cu:2120 | param, m | kernels.cu:2131-2132 |
| `radam_step` | bindings.cpp:2701 | kernels.cu:2134 | param, m, v | kernels.cu:2147-2149 |
| `adagrad_step` | bindings.cpp:2706 | kernels.cu:2165 | param, acc | kernels.cu:2176-2177 |
| `scale_` | bindings.cpp:2709 | kernels.cu:2179 | t | kernels.cu:2187 |
| `axpy_` | bindings.cpp:2710 | kernels.cu:6133 | p | kernels.cu:6177 (when bytes > 0) |
| `_spo2.packed_append_pitched` | bindings.cpp:3089 | apa_spo/packed_launcher.cuh:346 | k, v rows, codes, sc | k, v only (:343-344); codes, sc **not** bumped |
| `_spo2._session_append` | bindings.cpp:3177 | packed_launcher.cuh:353 | k, v, codes, scales | k, v only (same impl) |
| `_spo2.packed_append` | bindings.cpp:3097 | packed_launcher.cuh:230 | codes, sc | **none** |
| `Tensor.__dlpack__` (export) | bindings.cpp:1926 | | any, by the importing library | **none** (contract: caller calls `mark_modified()`) |
| `Tensor.data_ptr` | bindings.cpp:1943 | | any, by raw pointer | **none** (same contract) |
| `_from_dlpack_capsule` (import) | bindings.cpp:2818 | | producer memory | **none**; a re-import of an engine tensor gets its own Storage and revision |

- Listed and excluded as not in place: `splice_rows`, `evict_rows`, `export_*`, `swap_row_pairs_with_rope`,
  `evict_row_pairs` and `arena_row_pair_transaction` (they return fresh Tensors; `ops.cpp:492` and following); the
  terrain objects overlay (it writes only its own fresh outputs, `ops.cpp:438`); `kv_int4_pack` (`bindings.cpp:2436`);
  `gated_delta_step` (`bindings.cpp:2404`, which returns a new state); the `ApaInt4Workspace` methods (they write
  workspace NDArrays that have no Tensor handle).
- `Tensor.requires_grad` has a setter for every tensor, non-leaves included (`bindings.cpp:1918-1920`). It writes no
  storage.

**(c) Callers by role** (`CALLER_CENSUS.json`, counts given as files/lines)

| Pattern | product | test | harness | consumer-product | consumer-test |
|---|---|---|---|---|---|
| `.fill_(` | 0 | 10/51 | 70/77 | 0 | 0 |
| `mark_modified(` | 5/11 | 7/17 | 64/76 | Voice 2/8 | Voice 1/3 |
| `write_rows(` | 1/2 (`__init__.py:1038,1043`) | 4/18 | 94/181 | GRM 3/29 | 0 |
| optimizer `*_step(` | 1/6 (`optim.py:40,60,80,108,123,137`) | 1/2 | 60/360 | 0 | 0 |
| `scale_(` | 1/2 (`optim.py:173,198`, on `.grad`) | 0 | 61/121 | 0 (GRAPA passes `tc._C.scale_` as an argument, train.py:1270,1277, used on `.grad`) | 0 |
| `axpy_(` | 0 | 5/13 | 6/13 | 0 | 0 |
| `packed_append(` | 1/2 (`__init__.py:1749,1802`) | 3/6 | 29/43 | 0 | 0 |
| `_session_append(` | 1/1 | 0 | 0 | 0 | 0 |
| `__dlpack__(` | 1/3 | 8/53 | 80/207 | 0 | 0 |
| `from_dlpack(` | 1/3 | 6/67 | 84/211 | 0 | 0 |
| `data_ptr(` | 3/5 | 16/50 | 134/166 | Voice 1/1 (grad.py:239, identity check) | 0 |

- Modified-marking calls in product: `tc_signal/tc_signal/__init__.py:134,146`, `tc_signal/tc_signal/_conv_backward.py:244`,
  `tc_signal/_norms.py:69`, `tc_signal/_small.py:53,108`, and docstrings in `tensor_cuda/__init__.py`.
- Consumer-harness: none for these patterns in Voice, GRAPA or GRM.

### 2.3 Producing path

The defect needs an in-place write to saved storage between a forward and its backward.
- In-repo product:
  - `optim.py` steps write parameters, but a normal loop runs them after the backward;
  - `GradScaler` and `clip_grad_norm_` call `scale_` on `.grad` (`optim.py:173,198`), which no closure saves.
  - Found: none that writes between forward and backward.
- Voice:
  - `model.py:896-935` and `tail_vjp.py:5,237` write fresh `tc.empty` destinations and call `mark_modified()` before
    those tensors enter a graph;
  - `_weight_views` (`engine/kokoro_tc/grad.py:228-243`) makes `detach()` views that share the cached weights' Storage.
    A later write to a cached weight would bump the shared revision. None was found.
  - Found: none.
- GRAPA (`grapa/train.py:1228-1291`): the order is zero_grad, forward, backward, clip on `.grad`, step. Found: none.
- GRM:
  - `write_rows` runs under `tc.no_grad()` (`core/gemma4_tc.py:252-275`, `core/qwen38_tc.py:450-456`,
    `core/deepseek_v2_lite_tc.py:147-232`), as inference with no backward;
  - `scribe/train.py:42` and `scribe/functional.py:117` back-propagate with no in-place call in between.
  - Found: none.
- Conclusion: no current consumer call site produces the defect. It is reachable by any user code (the probes); this is
  reasoning plus grep, not a run of the consumers.

### 2.4 Witness design

**CPU, stand-in.** The fewest operations:
```
a = tc.tensor([1, 2, 3], requires_grad=True); b = tc.tensor([4, 5, 6], requires_grad=True)
y = a * b; b.mark_modified(); y.backward()        # fixed: RuntimeError naming mul's saved slot; base: completes
```
- `backward()` with no seed fills ones of the output's shape (`autograd.cpp:260`), so no `sum` is needed.
- Under the stand-in nothing executes, but the revision is host-side, so the refusal is observable. The base outcome is
  the same as probe `i1_external_write_then_mark_modified`.
- Paired control: `y = a + b; b.mark_modified(); y.backward()` must still complete, because `add` saves nothing. This
  keeps the scope at PyTorch's: no refusal where nothing was saved.
- GPU line (value evidence only, not the witness): on the base, after `b.fill_(7.)` the gradient `a.grad` equals 7
  everywhere, not the forward-time `b` (stale-value demonstration). On the fix, the same call raises.

### 2.5 Fix design

- **Counter:** keep `Storage::revision`, which views already share (`core.h:68-71`). Every engine in-place entry in
  2.2(b) already bumps it except the 4 marked "none" and the codes/scales half of the APA appends.
- **What is recorded:**
  - `Tensor::from_op` gains an optional list of saved NDArrays, `saved = {...}`. When it registers the backward
    (`autograd.cpp:115`), it stores `(NDArray, revision())` pairs on the Variable.
  - Each of the 40 closures in 2.2(a) passes the NDArrays its backward reads (operands, the output, aliases, aux
    tensors).
  - Closures that read nothing pass nothing.
- **Where it is checked:** in `backward_impl`, immediately before `node->grad_fn(node->grad)` (`autograd.cpp:264-270`),
  and only when that closure is about to run. A mismatch throws `std::runtime_error`, Python `RuntimeError`. The existing
  transactional unwind (`autograd.cpp:275-279`, ENG8H-F2 R-HG5) restores every leaf gradient.
- **Error text (proposed):** `"<op> backward: saved tensor <slot> was modified in place after the forward (revision
  <r0>, now <r1>)"`. Here `<slot>` is `input <i>` for a parent, `output` for `out`, or `aux <name>` for a non-parent.
  The phrasing follows `attach_vjp`'s and `checkpoint`'s existing texts.
- **Cost per op:**
  - forward: one `NDArray` copy (a `shared_ptr` refcount increment) and one `uint64_t` read per saved slot, at most 5
    (apa variant) and usually 1 or 2, with no device work;
  - backward: one compare per slot;
  - memory: about 32 bytes per slot (a 24-byte NDArray header plus 8), and no extra lifetime, because the closure already
    holds the same Storage.
  - Reasoning only; the draft adds a measurement line.

**Rulings needed** (C = changes a consumer-visible result):
- **R-S1 (C): scope of checked slots.** Option A, recommended: per-op saved lists, so a write to an unsaved parent stays
  legal (PyTorch's scope). Option B: check every parent and the output of every op. B is stricter, raises in more places
  (for example `add`) and is not recommended.
- **R-S2: error type and text** as above.
- **R-S3 (C):** the writes that do not bump the revision (`packed_append` codes/sc, the session codes/scales, DLPack
  foreign writes, raw `data_ptr` writes, tc_signal's untracked `out=` paths) stay outside the check, as the documented
  contract of `checkpoint` and `attach_vjp` already says (`tensor_cuda/__init__.py:1491-1499`; `bindings.cpp:2803-2806`).
  Recommended: no change in ENG9. No closure saves an APA codes buffer. Registered as a successor observation.
- **R-S4 (C): an in-place write to a leaf that requires grad** (PyTorch refuses it outside `no_grad`). Recommended: no
  new refusal. `optim.py` steps write such leaves without `no_grad` (`optim.py:35-40`), so a refusal would break every
  optimizer.
- **R-S5: `nan_to_num`** keeps its forward-time mask (ENG8A-F4 R-L1) and passes no saved slot. Its GPU row
  `test_gl3_nan_to_num_grad_after_inplace_write` (`tests/test_eng8a_gpu.py:464`) must still pass. It writes `x` after
  the forward, and the following `mul` saves `y` and the upstream, not `x`.
- **R-S6: checkpoint replays.** Inner graphs record revisions at replay time. The outer `checkpoint` guard
  (`bindings.cpp:202-205`) is unchanged.

### 2.6 Risk to consumers

- A new `RuntimeError` appears only where a saved tensor is written in place between forward and backward. 2.3 found no
  such site in Voice, GRAPA or GRM.
- No `.grad` or result changes on a passing call.
- The one shipped row that writes after a forward (`test_gl3`, R-S5) is unaffected by design and is gated.

## 3. ENG-FROZEN-ACCUM

### 3.1 Still live? Yes.

- `Variable::accumulate_grad` (`src/autograd.cpp:86-95`) has no `requires_grad` test.
- 60 op closures call it on every captured operand.
- ENG8H-F3's `parent_active` (`autograd.cpp:121`) governs traversal only (`autograd.cpp:228`). It is not consulted by
  the closure, which accumulates directly.
- **L55 instance.**
  - Entry: `ops::add` (`src/ops.cpp:58-64`).
  - Operand: `a` with `requires_grad=False`.
  - Where the defect acts: `ops.cpp:61`, `a.v->accumulate_grad(g)`.
  - Probe `i2_frozen_leaf_add`: `a_requires_grad: false`, `a_grad_defined: true`.
- Further probe rows, all on the base:
  - `i2_frozen_leaf_mul`: a frozen leaf gets `.grad`;
  - `i2_frozen_nonleaf`: `c = a * 2.0` under `no_grad` has `requires_grad False` and still gets `.grad`;
  - `i2_frozen_at_forward_unfrozen_before_backward`: gets `.grad`;
  - `i2_active_at_forward_frozen_before_backward`: gets `.grad`;
  - control `i2_control_attach_vjp_frozen_slot`: `needs_input_grad [false, true]`, frozen slot `.grad` None.

### 3.2 Census (`ITEM12_CLOSURE_CENSUS.json`, fields `accumulates_into` and `accumulate_guarded_by_requires_grad_or_active`)

- 62 accumulating closure bodies with 76 `accumulate_grad` call sites. The L82 grep
  `grep -n accumulate_grad tensor_cuda/src/*.cpp *.cu *.cuh` gives 82 lines: the 76 sites, the root seeding
  (`autograd.cpp:259-260`), the definition (`autograd.cpp:86`), a check label (`autograd.cpp:90`) and two comments
  (`ops.cpp:5`, `ops.cpp:904`).
- Checks before accumulating:
  - 2 closures check: `attach_vjp` (`autograd.cpp:181`, a frozen slot must return None, then `:187-188`); `checkpoint`
    (`bindings.cpp:235`, *live* `requires_grad`, at backward time).
  - 60 closures (74 sites) check nothing:
    - one operand name: 50 closures. They include `int4_grad` and `intn_grad`, which accumulate only into `x`; `pow`,
      which has two sites into `a` (`ops.cpp:1155,1158`); and `cat`, whose one site loops over every input (`ts[i]`,
      `ops.cpp:1354`);
    - two operands: 8 closures. These are add, sub, mul, div, maximum and minimum (`a`, `b`), matmul (`a` once, `b`
      twice: `ops.cpp:886,900,911`) and where (`x`, `y`);
    - three operands: 2 closures, apa_selective_train in both variants (`q`, `k`, `v`).
    - Check of the totals: 50 + 8 + 2 = 60.
- Every closure accumulates only into Tensors that are among its own `from_op` parents. This was checked by reading each
  row's `accumulates_into` against its `from_op` parent list.

### 3.3 Producing path and who reads `.grad` of a frozen tensor

**Trained operands of each consumer that trains through TensorCUDA** (L117):
- **Voice (Kokoro decoder).** Trained:
  - leaf views `w.detach()` with `requires_grad=True` of the selected initializers (`engine/kokoro_tc/grad.py:228-243`;
    at most the 315 trained names of the ranking list, 274 eligible, `grad.py:35-48`);
  - `s_d`, the style vector, `[1, 128]`, created with `requires_grad=tc.is_grad_enabled()` (`grad.py:284`);
  - intervention operands that require grad (`grad.py:289-290`).

  Frozen operands: every unselected cached weight `model._w[*]`, the decoder inputs `asr`, `F0`, `N` and `spec`
  (`grad.py:327-328`, built without `requires_grad`), and noise.
- **GRAPA.** Trained: `model.parameters()`, the nn.Module tensors registered with `requires_grad=True` (`nn.py:28-31`;
  `AdamW(model.parameters())`, `grapa/train.py:1067`). Frozen: codebook buffers (`grapa/codebooks.py:15`), targets and
  loss weights.
- **GRM (scribe).** Trained: the student's parameters (`scribe/train.py:22`; `scribe/functional.py:122`). Frozen: the
  reader LLM's weights, which run with the graph attached (`scribe/functional.py:104-113`).

**What changes if frozen operands stop receiving `.grad`:**
- Voice:
  - `grad.py:276` reads `.grad` of the cached (frozen) model weights before the forward, and `grad.py:299` compares after
    it.
  - Today a cached weight that was a frozen operand in an earlier backward carries a stale `.grad`, and line 276 sees
    `True`. After the fix it sees `False`.
  - The comparison at 299 sees the same state on both sides within one call, so its outcome is unchanged.
  - `collect_grads` (`grad.py:512-518`) reads only trained views and `s_d`, so it is unchanged.
- GRAPA: norms, clip and step iterate `opt.params` only (`train.py:1258-1287`; `grapa/grad_clip.py:27-56`). Frozen
  buffers are not in that list. Unchanged.
- GRM scribe: the trip check reads `st.parameters()` grads (`functional.py:122-123`). Unchanged. Today every reader
  weight on the graph receives a `.grad` the size of the weight, and matmul still computes the `dB` GEMM for it
  (`ops.cpp:907-911`). The fix removes the gradient buffers. Removing the wasted `dB` work needs the optional edge query
  in 3.5.
- TensorCUDA's own `optim.py`: it skips only `p.grad is None` (`optim.py:37-39`). A parameter frozen *after* the
  optimizer was built still gets a `.grad` today and is updated. After the fix it is not. No consumer freezes a
  parameter after construction: in GRAPA product, `requires_grad=False` appears only in a docstring (`codebooks.py:15`).

**Existing gates, tests and lines that consume `.grad` of an op's operands** (L118, before any rule change):
- All of them: 35 test files / 163 lines in this repo (`CALLER_CENSUS.json`, `grad.read`, role test); product
  `optim.py`; consumers Voice 2/10 (product) and 1/2 (test), GRAPA test 8/13, GRM product 1/2.
- Rows whose expectation the rule changes:
  - `tests/test_eng8h_host_guard.py::test_f3_op_edge_inactive_at_forward_passes_nothing` (`:751-756`) asserts
    `g["p"] is not None` for `p` frozen at the forward and thawed before backward (`:692-699`). Under either rule in 3.5,
    `p` gets no gradient. The row flips **by ruling**.
  - `test_f2_failed_backward_restores_every_leaf_grad[frozen_after_construction|initially_frozen]` (`:508-512`, `:604-610`)
    expects the call to raise and every leaf gradient to be unchanged. Probe rows `i2_eng8h_frozen_after_construction_host`
    and `i2_eng8h_initially_frozen_host` (r2, r3) reproduce both on the base. Each raises
    `reduce: out must be a CUDA tensor (got host storage)`, with `a.grad` and `b.grad` None.
    - The raise comes from `b`'s accumulation: its `reduce_to` from `[0]` to `[1]` reduces, while `a`'s is a same-shape
      clone (`kernels.cu:1684`).
    - So skipping `a` leaves the outcome as it is. This is reasoning from the message; the fix round re-runs the rows.
- Rows that must keep passing as they are: the attach_vjp rows in `test_bwd_r1_hook.py` and `test_bwd_r1_review.py`; the
  tc_signal `test_bwd_r4_norm_affine.py:181-183` (frozen `x` gets None).
- Source records (L81):
  - ENG8H-F3 `artifacts/eng8h_f3/GHH1_ROWS_H2.json` row `r3_02c_op_edge_frozen_at_forward` records, for the
    `p * b` backward, only each gradient's device and `data_ptr` (definedness). No dtype, values or shape.
  - ENG8A-F5 `artifacts/eng8a_f5/GRAD_MODE_CENSUS.json` records hit classes and counts, no tensor data.

### 3.4 Witness design

**CPU, stand-in**, two operations:
`a = tc.tensor([1,2,3]); b = tc.tensor([4,5,6], requires_grad=True); (a + b).backward()`, then assert `a.grad is None`.
The base gives a handle (probe `i2_frozen_leaf_add`).

Companion rows:
- the frozen non-leaf (`c` made under `no_grad`);
- `mul` (a reading closure);
- `matmul`, where `b` is frozen: this needs the cuBLAS stubs of `test_eng8a_stand_in.py` (`AUX_SRC`, `:464`), or a GPU
  line if they do not serve it;
- one row per flip direction, which settles R-F1.

### 3.5 Fix design

- **Rule (R-F1, C).**
  - Option A (the order's frame, "frozen at forward time"): an operand gets a gradient only if the edge was active when
    the op ran (`parent_active`, already stored at `autograd.cpp:121`).
  - Option B, **recommended**: the edge was active at the forward *and* the operand requires grad at backward. B is
    exactly the predicate traversal already uses (`autograd.cpp:228`), so one predicate governs traversal and
    accumulation.
  - The two differ only for a tensor frozen between forward and backward. Under A, a non-leaf frozen after its forward
    would still accumulate, and it is never cleared, because it is outside `order` (`autograd.cpp:261-274`). Under B it
    gets nothing.
- **Leaves:**
  - frozen at forward: no `.grad` (today: a `.grad`);
  - requiring grad: unchanged.
- **Non-leaves:**
  - requiring grad: unchanged (a temporary, cleared at `autograd.cpp:273`);
  - frozen (made under `no_grad` or from frozen inputs): no `.grad` (today one is retained forever).
- **Mechanism (R-F2).** Recommended: a central check, with no per-closure edits.
  - `backward_impl` publishes the running node in a `thread_local const Variable*`, set and restored by RAII around
    `grad_fn`. The checkpoint closure runs a nested backward (`bindings.cpp:227`), so restore matters.
  - `Variable::accumulate_grad` skips when a running node is set and `this` is not an active parent of it (rule A), or
    not active-and-`requires_grad` (rule B).
  - No running node means the root seeding (`autograd.cpp:259-260`), which is unchanged.
  - A target that is not among the running node's parents is an engine bug. Recommended: treat it as inactive and cover
    it with a test.
  - Alternative: pass an active mask into every GradFn (as `VjpFn` has) and edit the 60 closures. More edits, more
    mutation surface.
  - Optional, measured as a successor: an `edge_active(i)` query, so matmul and apa can skip computing a frozen
    operand's gradient.
- **Interplay:**
  - `attach_vjp` is unchanged (it already enforces its forward-time mask);
  - `checkpoint`'s live-`requires_grad` check (`bindings.cpp:235`) composes with the central check: it is rule B for
    checkpoint inputs;
  - R-HG5's snapshot set is unchanged (`autograd.cpp:246-257`).
- **Cost:** one thread-local read and a scan of the running node's parent list per accumulate. Usually 1 or 2 parents;
  `cat` scans n inputs, so it is O(n^2) over a cat of n. No device work. Removing frozen-operand accumulations *saves*
  one `ew_binary` add, or a clone via `reduce_to` (`kernels.cu:1684`), plus the gradient buffer, per frozen operand per
  op.

**Rulings needed:**
- R-F1 (C);
- R-F2;
- R-F3 (C): flip `test_f3_op_edge_inactive_at_forward_passes_nothing` to `g["p"] is None`;
- R-F4: whether root seeding of a tensor that does not require grad stays as it is. Recommended: out of scope, unchanged.

### 3.6 Risk to consumers

- No new errors.
- `.grad` becomes None on frozen tensors. Voice `grad.py:276` sees the new value, but its check's outcome is unchanged.
  GRM scribe and Voice no longer hold frozen-weight gradient buffers (a memory drop).
- A `.grad` that consumer code feeds onward changes nowhere in the census.
- Results of trained parameters are unchanged. The gradient flowing into trained operands does not depend on whether a
  frozen sibling accumulated.

## 4. ENG-GRADMODE-GLOBAL

### 4.1 Still live? Yes.

- The mode is a global `std::atomic<bool>` (`src/autograd.cpp:17`). The only thread-local is `callback_grad_mode`
  (`:18`), set only inside a VJP callback (`:51-54`).
- `set_grad_enabled` writes the global (`:22-25`). Python `no_grad` saves, sets and restores through it
  (`tensor_cuda/__init__.py:1538-1545`).
- **L55 instance.**
  - Entry: `tc.no_grad()` on thread A.
  - State: `g_grad_enabled`.
  - Where the defect acts: `autograd.cpp:108`. Thread B's `from_op` reads the global False and records no graph.
  - Probe `i3_no_grad_leaks_across_threads`: `observer_grad_enabled_while_other_thread_in_no_grad: false`,
    `observer_op_requires_grad: false`.
- Further probe rows:
  - `i3_lost_update`: thread B's own `set_grad_enabled(False)` is undone when A leaves `no_grad`
    (`setter_after_other_thread_exit: true`);
  - `i3_checkpoint_forward_leaks`: another thread sees False during `checkpoint`'s forward (`bindings.cpp:187`);
  - `i3_checkpoint_replay_leaks`: a thread inside its own `no_grad` sees **True** during another thread's checkpoint
    replay (`bindings.cpp:213-214`).
- All four rows are ordered by `threading.Barrier`/`Event`. Their timeouts (30 s) only detect a hang, not an ordering.

### 4.2 Census

**C++** (`ITEM13_ENGINE_TABLES.json`, `item3_cpp_reads`, 24 rows; the raw grep
`grad_enabled|NoGradGuard|GradGuard` over `src` and `include` gives 39 lines, with comments and declarations):

| Kind | Sites |
|---|---|
| state and accessors | autograd.cpp:17 (global), :18 (callback override), :20 (`grad_enabled`), :23 (`set_grad_enabled`); bindings.cpp:2751-2752 (exports) |
| decision, single read | autograd.cpp:108 (`from_op`); ops.cpp:486, 494, 503, 522, 531, 543, 560, 587, 613, 638 (10 inference-only refusals) |
| **decision read twice** | autograd.cpp:152 then :108 (`attach_vjp`); bindings.cpp:158 then autograd.cpp:108 (`checkpoint_py`, with `fn` run between them under `NoGradGuard`) |
| **global writes inside engine entries** | bindings.cpp:187 (`NoGradGuard` in checkpoint forward), :214 (`set_grad_enabled(true)` in checkpoint replay, restored at :221, :229, :232); autograd.h:100 (`NoGradGuard`); bwd_selftest.cpp:34-36 (self-test guard) |
| read at backward time | bindings.cpp:213 (save) |

**Python product** (`item3_py_product_reads`):
- `functional.py:167`: `_causal_pv`, read per group inside a loop. The `tc.cat`/`tc.matmul` `from_op` then read the mode
  again, so the decision is read more than once.
- `functional.py:194`: `_pv_hiding`, one read, then each op reads it again.
- `functional.py:313`, `:324`, `:345`: three separate SDPA route reads. They pick fused paths whose backward throws
  (`ops.cpp:447-470`).
- `tensor_cuda/__init__.py:1534-1545`: `is_grad_enabled` and `no_grad`.
- `tc_signal/tc_signal/__init__.py:62` (`_grad_context`): routes, and then `attach_vjp` reads twice more (152, 108), so
  this decision is read three times.

**Callers by role** (files/lines):

| Pattern | product | test | harness | Voice | GRAPA | GRM |
|---|---|---|---|---|---|---|
| `is_grad_enabled(` | 3/9 | 6/23 | 150/444 | product 1/2, test 1/3 | product 3/4, harness 88/132 | product 2/4, harness 1/1, test 1/1 |
| `no_grad(` | 1/1 | 31/76 | 153/237 | product 1/3, test 4/15 | product 2/4, test 1/2, harness 120/304 | product 11/29, test 47/87, harness 16/28 |
| `set_grad_enabled(` | 1/2 | 1/2 | 75/148 | 0 | 0 | 0 |

Consumer product reads, besides `no_grad`:
- Voice `grad.py:217` counts checkpoint replays by reading the mode, and so relies on the replay turning the mode on, on
  the *same* thread; `grad.py:284`.
- GRAPA `grapa/attention.py:69` and `:74`: two reads choose between the fused train path and the inference path. If the
  mode flips between them, it falls through to the composed path. `grapa/fwd_precision.py:461`, `grapa/model_mla.py:100`.
- GRM `core/gemma4_tc.py:458,534,732`, `core/mistral7b_tc.py:209`: these gate inference-only fusions.

**Threads that run autograd** (`threads` pattern):
- Engine: none. `tensor_cuda/src` starts no thread. The only `std::thread` is tc_signal's DLPack exit watchdog
  (`tc_signal/src/dlpack_operand.cpp:1252`), which does no autograd.
- Product: `apa_packed.py:80` (`threading.local` for routes, no autograd).
- Tests: `tests/test_bwd_r1_review.py:141-171` is the one in-repo site where autograd runs on two threads. A thread
  started inside a VJP callback records a graph, expects grad mode on, and expects the lane refusal. The other test hits
  are DLPack and APA threads.
- Consumers:
  - Voice `engine/kokoro_tc/tests/test_grad.py:211` and `test_tail_vjp.py:121`: GPU-memory sampler threads;
  - GRAPA `scripts/cc49_regen.py:410`: a lock;
  - GRM `scripts/apamq_e3_attrib.py:190`: an NVML sampler.

  None of them runs autograd.
- **Producing path in consumers: not found.** The defect is latent for any multi-threaded user. `write_rows` and the
  other refusals (`ops.cpp:486` and following) would also raise spuriously in an inference thread while another thread
  holds grad mode on, for example when it leaves `no_grad`.

### 4.3 Witness design

**CPU, no tensor operation, no device work** (the probe row `i3_no_grad_leaks_across_threads`):
```
bar = threading.Barrier(2)
A: with tc.no_grad(): bar.wait(); bar.wait()
B: bar.wait(); seen = tc.is_grad_enabled(); bar.wait()
```
- Assert `seen is True` after the fix; the base gives False.
- The interleaving is forced by the barrier, never by timing.
- Companion rows: the lost update, checkpoint forward, checkpoint replay (the four probe rows) and `test_bwd_r1_review.py:141`
  unchanged.
- One extra tensor row: in B, `(a * 2.0).requires_grad is True` while A is inside `no_grad`.

### 4.4 Fix design

- **Mode:** `static thread_local bool t_grad_enabled = true;`.
  - `grad_enabled()` returns the callback override if one is set, else `t_grad_enabled`.
  - `set_grad_enabled` writes the override if one is set, else `t_grad_enabled`.
  - The global atomic is removed.
  - Every new OS thread starts with grad mode on (PyTorch's semantics).
- **`NoGradGuard`, `checkpoint_py`'s guard and replay, and `SelfTestGradGuard`:** the code is unchanged; the guards now
  act on the calling thread only. Because of that, `checkpoint`'s two reads (158, 108) see one thread's mode, and `fn`'s
  own toggles are undone by the guard before 108. The `attach_vjp` double read likewise becomes a single-thread view.
- **`callback_grad_mode`:**
  - keep it as is: a VJP's `set_grad_enabled` cannot escape its callback;
  - or fold it into a save/set/restore of `t_grad_enabled`. The behaviour is the same, but nesting rules need a test.
- **Python:** `no_grad` (`__init__.py:1538-1545`) keeps its code and now saves, sets and restores the calling thread's
  mode. Asyncio tasks on one thread share it, as in PyTorch.
- **Unchanged:** the backward lane stays process-wide (`autograd.cpp:28-49`). It is a separate design and not this item.
- **Cost:** a TLS load replaces an atomic load on every `from_op`, which is cheaper or equal (reasoning). No device work.

**Rulings needed:**
- **R-G1 (C): the meaning of `set_grad_enabled`.** Option A, recommended: per calling thread, with new threads on (PyTorch).
  Option B: per thread, plus a process default that new threads inherit, through a new setter.

  A changes what a thread sees after *another* thread sets the mode. The census found 0 consumer `set_grad_enabled` calls
  and 0 consumer threads that run autograd. Every consumer `no_grad` is a same-thread context manager.
- R-G2: keep `callback_grad_mode` as a separate override, or fold it into the TLS. Recommended: keep it (smallest diff).
- R-G3: the Python surface stays as it is. Recommended: no `enable_grad` in ENG9.
- R-G4 (C): `checkpoint`'s replay mode change becomes invisible to other threads (probe `i3_checkpoint_replay_leaks`).
  Voice `grad.py:217` reads it on the same thread and keeps working.

### 4.5 Risk to consumers

- No new errors on a single-threaded caller.
- What changes: a second thread no longer sees a mode set by another thread. The census found no consumer that depends on
  this.
- Inference-only refusals (`write_rows` and others) stop raising spuriously in a `no_grad` thread while another thread
  trains. This is a positive change.

## 5. Draft orders

The items split cleanly by blast radius:
- **ENG9-A** covers items 2 and 3. Both change engine-core autograd state, about 30 lines in `autograd.cpp`/`autograd.h`.
- **ENG9-B** covers item 1. It edits 40 closures and the `from_op` signature.

ENG9-A goes first, and ENG9-B is cut from ENG9-A's merged base, because both touch `backward_impl`.

### 5.1 ENG9-A: frozen operands get no gradient; thread-local grad mode (draft)

- **Seat:** Claude Opus 5.5 high.
  - Barrier tests and the LD_PRELOAD stand-in are content the Codex filter has stopped on (house memory). Route the review
    to Gemini via agy, or keep `tests/support/*` and the stand-in rows out of a Codex read set.
- **Writable:**
  - `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`;
  - `tensor_cuda/src/bindings.cpp`, only if R-G2 folds the callback override;
  - new `tensor_cuda/tests/test_eng9a_autograd_state.py`;
  - the one ruled line in `tensor_cuda/tests/test_eng8h_host_guard.py:755`;
  - `artifacts/eng9a/`, `tensor_cuda/build-eng9a/`, `/tmp/eng9a_*`.
  - No Python product change is expected. If one is needed, it is a stop-and-report.
- **Lead rulings to fill in:** R-F1 (A or B), R-F2 (central check), R-F3 (flip `:755`), R-F4 (seed unchanged), R-G1
  (A or B), R-G2, R-G3, R-G4.
- **Lean code:** the why goes in `tensor_cuda/CHANGELOG.md` (the seat's report carries the entry), not in comments. The
  Prior Art code-site citation is the one exception.
- **Gates** (CPU unless marked):

| Gate | Pass condition |
|---|---|
| GA0 reproduce | On the base module, the GA1 rows fail with the base behaviour: frozen `.grad` defined; a cross-thread read of False |
| GA1 frozen rows | A frozen leaf under add, mul, matmul (stand-in plus cuBLAS stubs, else GPU), where and cat gets no `.grad`; trained siblings do; the frozen non-leaf gets none; both flip directions follow R-F1 |
| GA2 grad mode rows | The 4 barrier rows (4.3) give the fixed values; `test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane` passes unchanged |
| GA3 checkpoint | `test_checkpoint.py` and `test_bwd_r4_checkpoint_revision.py` pass (GPU lines on the GPU lane); a nested-backward row (checkpoint inside the graph) gives the inputs their gradients |
| GA4 suite, CPU lanes 99 and empty | 0 unexpected differences against base; the registered differences are the new IDs and `test_f3_op_edge_inactive_at_forward_passes_nothing` (ruled) |
| GA5 GPU suite (lead lease) | Same rule as GA4 on the GPU lane |
| GA6 consumers (GPU, lead lease) | Voice `wave_with_grad` plus `loss_and_backward` on one HP1 line: trained views' and `s_d` gradients equal the base bitwise; GRAPA one training step: parameter gradients equal the base bitwise; frozen weights' `.grad` None |

- **Mutants** (each with the assertion that kills it). A later round shows the killing test executed the mutated line with
  a marker printed from inside the mutated branch, as in ENG8-A.

| Mutant | Kill |
|---|---|
| mA1 accumulate_grad ignores the running node | GA1 add row: `a.grad is None` fails |
| mA2 running node not restored after the nested backward | GA3 nested row: checkpoint input `.grad is not None` fails |
| mA3 rule uses forward-time only (B ruled) or backward-time only (A ruled) | GA1 flip row of the ruled rule |
| mA4 `t_grad_enabled` declared `static` instead of `thread_local` | GA2 cross-thread row: `seen is True` fails |
| mA5 set_grad_enabled writes the TLS even inside a callback | `test_bwd_r1_review` callback row: grad mode after the VJP |
| mA6 new threads default to off | GA2 control: a fresh thread's `is_grad_enabled()` is True |

- **CPU vs GPU lines.**
  - CPU: GA0 to GA4.
  - GPU: GA3's GPU rows, GA5 and GA6, about 8 lines. Each is smoked first as a CPU dry run through
    `FORGE_GPU_DRY_RUN=1` (rc 78), with the lease case table checked before staging.
- **Cost forecast:**
  - two builds of about 4 minutes;
  - 6 mutant builds of about 4 minutes;
  - CPU suite, two lanes, about 1 hour;
  - seat about 2 to 3 hours;
  - GPU about 30 minutes of lease;
  - review: one cross-model pass.
- **Registration checklist (the lead finishes it):**
  - L01 instruments;
  - L16: the cheapest pass is `accumulate_grad` checking only live `requires_grad`, which passes the add row. It is
    excluded by the flip rows and the non-leaf row;
  - L19;
  - L40 (basetemp under `/tmp/eng9a_*`; do not run `test_terrain_render.py`);
  - L41: the mutants above, each with a marker;
  - L58: the GPU hidden for CPU rows;
  - L67/L164: floors 40 GB and 12 GB;
  - L81: the ENG8H-F3 row records definedness and device only;
  - L82: the writable set as listed;
  - L89: aliases, `detach` views, the `requires_grad` setter on non-leaves, `tc_signal` (the second module, which uses
    `attach_vjp` only);
  - L109;
  - L114 (scope);
  - L117: Voice views, `s_d` and the operands; GRAPA `model.parameters()`; GRM scribe student parameters;
  - L118: the 3.3 list;
  - L127/L56/L65.
- **Mechanism & scope:**
  - Measures: autograd correctness rows, no performance.
  - Mechanism doc: `tensor_cuda/CHANGELOG.md`.
  - Exercises: `Variable::accumulate_grad`, `backward_impl`, `grad_enabled`/`set_grad_enabled`, checkpoint replay.
  - Does not cover: saved-version checks (ENG9-B), the backward lane, skipping frozen-operand computation.

### 5.2 ENG9-B: saved-tensor revision check (draft)

- **Seat:** Claude Opus 5.5 high.
- **Writable:**
  - `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`, `tensor_cuda/src/ops.cpp` (the 40 closures
    plus their `from_op` calls only);
  - new `tensor_cuda/tests/test_eng9b_saved_revision.py`;
  - `artifacts/eng9b/`, `tensor_cuda/build-eng9b/`, `/tmp/eng9b_*`.
- **Lead rulings:** R-S1 to R-S6.
- **Gates:**

| Gate | Pass condition |
|---|---|
| GB0 reproduce | On the base, every GB1 row completes the backward with no error |
| GB1 per-closure rows (stand-in) | For each of the 40 closures: writing each saved slot (`mark_modified` on it or on an alias) makes backward raise with the ruled text naming the op and slot, with leaf gradients unchanged (R-HG5); writing a parent that is *not* saved still completes. Rows the stand-in cannot serve (embedding's index readback, the cuBLAS-only paths without stubs) move to GPU lines, decided by a recorded dry run |
| GB2 unsaved-op controls | The 20 non-reading closures complete after a write to any parent |
| GB3 shipped rows | `test_gl3_nan_to_num_grad_after_inplace_write` (GPU) and `test_bwd_r1_hook.py::test_gpu_actual_write_rejected` pass unchanged |
| GB4 suites | CPU lanes and GPU lane: 0 unexpected differences; registered differences = new IDs |
| GB5 consumers (GPU) | GA6's Voice and GRAPA lines on the ENG9-B module, bitwise gradients versus ENG9-A |
| GB6 cost | Host time of `from_op` plus backward over a 10,000-op elementwise chain, ENG9-A against ENG9-B, interleaved, 9 repeats; reported, with a bar the lead sets (no bar proposed here) |

- **Mutants:**

| Mutant | Kill |
|---|---|
| mB1 the check skipped in backward_impl | GB1 mul row raises: fails |
| mB2 the recorded revision is read at backward instead of at the forward (both sides of the compare equal) | GB1 mul row |
| mB3 mul passes only `a` as saved | GB1 mul row for slot `b` |
| mB4 exp passes no output slot | GB1 exp row |
| mB5 check compares `>` instead of `!=` | GB1 row with a fresh Storage whose revision differs downward. A later round must build this case, because revisions only grow; if it cannot be built, record mB5 as equivalent |
| mB6 the check runs for nodes whose grad is undefined | a GB2 row where a skipped node's saved slot is written: it must still complete |

- **Cost forecast:**
  - two builds;
  - 6 mutant builds;
  - CPU suites about 1 hour;
  - seat about 4 to 6 hours (40 closure edits, about 60 rows);
  - GPU about 45 minutes of lease;
  - review: one cross-model pass. The same Codex-filter note applies.
- **Registration checklist:** as 5.1, plus:
  - L16: the cheapest pass is checking every parent of every op, which passes GB1. It is excluded by GB2;
  - L81: `test_gl3`'s receipt (`artifacts/eng8a_f4/gpu/gl3_I/RESULT.json`) records per-row pass and exit only, no dtype,
    values, shape or device of the gradient;
  - L89: views share `Storage::revision`; a DLPack re-import has its own revision (R-S3).
- **Mechanism & scope:**
  - Measures: refusal rows and a host-time cost line.
  - Mechanism doc: `tensor_cuda/CHANGELOG.md`.
  - Exercises: `from_op` saved slots, `backward_impl` check, the 40 closures.
  - Does not cover: non-bumping writers (R-S3), an in-place refusal on leaves (R-S4).

## 6. Prior art

- **Item 1, saved-version check.**
  - PyTorch's saved-tensor version counters (Paszke et al., 2019, "PyTorch: An Imperative Style, High-Performance Deep
    Learning Library", NeurIPS). A `SavedVariable` stores the tensor's `_version` at save time. Unpacking at backward
    raises "one of the variables needed for gradient computation has been modified by an inplace operation". Views share
    one version counter.
  - Taken: version at save, compare at use, counter shared by views, per-op saved sets.
  - Ours:
    - reuse of TensorCUDA's per-`Storage` revision (BWD-R1/R4, already used by `attach_vjp` and `checkpoint`);
    - the saved list as a `from_op` argument;
    - one check site in `backward_impl` instead of per-unpack.
  - The alternative design, avoiding in-place writes altogether, is JAX's immutable arrays (Bradbury et al., 2018). Not
    taken, because TensorCUDA ships in-place optimizer and cache entries.
  - Unverified, lead to check: the exact PyTorch error text and the `SavedVariable::unpack` location. Search "SavedVariable
    unpack version_counter modified by an inplace operation".
- **Item 2, frozen operands.**
  - PyTorch's autograd builds a node's next edges only for inputs that require grad (`collect_next_edges`), and
    `AccumulateGrad` does not accumulate into a variable that no longer requires grad. That second point is unverified,
    lead to check: "accumulate_grad.cpp AccumulateGrad::apply requires_grad".
  - Taken: frozen at forward means no edge, which means no gradient.
  - Ours:
    - one predicate shared with traversal (ENG8H-F3's `parent_active`);
    - enforcement in `accumulate_grad` through a thread-local running node. PyTorch's engine keeps a thread-local current
      node for hooks and anomaly mode; unverified, lead to check: "torch autograd engine get_current_node thread_local".
- **Item 3, thread-local grad mode.**
  - PyTorch `GradMode`/`AutoGradMode` (c10, thread-local). `torch.no_grad` is documented as thread-local, and new threads
    start with grad enabled.
  - Taken: per-thread mode with new threads on.
  - Ours: keeping the VJP callback override (BWD-R1) on top of it. The existing comment at `autograd.cpp:15-16` already
    cites PyTorch GradMode.
  - Unverified, lead to check: "torch GradMode thread_local new thread default enabled".
- **Barrier-forced interleavings in tests:** ordinary practice. Systematic interleaving tools (CHESS, Musuvathi et al.,
  2008) are related but not used. Unverified, lead to check.
- **Censuses, cite checker, probes:** no prior art claimed. They use grep, regular expressions, and the repository's own
  LD_PRELOAD stand-in (ENG8 S0/ENG8-A).

## 7. Deviations

1. The order's consumer root `/mnt/ForgeRealm/GraftRepositoryMemory` does not exist. GRM's repository
   `/mnt/ForgeRealm/GraftRepository` was searched instead (recorded in `CALLER_CENSUS.json` `roots`).
2. L56(a) tool slip: probe r0 used `Tensor.fill_`, which needs `cudaPointerGetAttributes`, and the stand-in lacks it.
   Four item-1 rows exited 1 (`probes/PROBES_r0.json`). This was repair 1 of 3: `tc._C.scale_` plus a
   `data_ptr` + `mark_modified` row. r1 has all rows at exit 0.
3. Census logic corrections (not exceptions):
   - the closure census missed attach_vjp's unqualified `from_op` and the multi-line `intn_grad` factory, both fixed;
   - the caller census skip rule wrongly matched this worktree's own path, and tc_signal product files lack a
     `tensor_cuda` import line, both fixed;
   - the table checker caught 5 wrong line numbers in my own tables, corrected;
   - the prose cite checker caught 5 more, all corrected before this text was final: `bindings.cpp` 225 to 227,
     `ops.cpp` 1035 to 1034, Voice `grad.py` 345-346 to 327-328, GRAPA `train.py` 1276/1283 to 1270/1277.

   Final outputs are the ones listed below.

## 8. Receipts (all under `artifacts/eng9_s0a/` unless stated)

- `preflight_L01.txt`, `L58_CENSUS.txt`, `LEDGER.txt`;
- `build/` (`BUILD_LOG_HEAD.txt`, `configure.log`, `build.log`). Build tree: `tensor_cuda/build-eng9s0a/`. Module copy:
  `tensor_cuda/build-eng9s0a/module/`;
- `probe_autograd.py`, `run_probes.py`, `probes/PROBES_r0.json`, `probes/PROBES_r1.json`, `probes/PROBES_r2.json`, `probes/PROBES_r3.json` (final);
- `census_closures.py` and `ITEM12_CLOSURE_CENSUS.json`;
- `census_callers.py` and `CALLER_CENSUS.json`;
- `census_tables.py` and `ITEM13_ENGINE_TABLES.json`;
- `doc_cite_check.py` and `DOC_CITE_CHECK.json`.
