# ENG9C-REV1: Cross-Model Blind Review of ENG9-C (`903961130..5644b5df9`)

**Verdict:** **0 BLOCKING, 0 MAJOR, 2 MINOR, 2 NIT.**
ENG9-C implements rulings R-S1 through R-S10 cleanly across `autograd.h`, `autograd.cpp`, and the 42 `from_op` calls (40 closures) in `ops.cpp`, with zero stale reads completing on any covered route, zero false refusals on any consumer path (Voice, GRAPA, GRM), and zero changes to closure arithmetic or capture lists. Two minor issues were found: (1) `apa_selective_train` over-declares reader `2` (`v`) on its `input 2` (`vd`) and `output` (`out`) slots and declares `output` on `OUTPUT_DOT=false` variants `"b"` and `"f_pass_a"`, producing a false refusal in those non-consumer edge configurations; and (2) `test_reader_rule_decided_at_the_forward` does not mutate `requires_grad` after the forward (product C++ does decide at the forward, verified by CPU probe).

- **Reviewed range:** `903961130..5644b5df9` on branch `eng9c` (`tensor_fork_apa_wt_eng9c`)
- **Build B module SHA-256:** `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`
- **Build C module SHA-256:** `a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593`
- **Seat:** Gemini Carbon (High) via agy; read-only + CPU-only probes (`CUDA_VISIBLE_DEVICES=99`, `eng8h_fakert.c`).

---

## 1. Findings by Severity

| ID | Severity | File:Line | Summary |
|---|---|---|---|
| `ENG9CREV1-F01` | **MINOR** | `tensor_cuda/src/ops.cpp:1054` (`:1054-1055`, `:1065-1066`) | `apa_selective_train` gives `input 2` (`vd`) and `output` (`out`) readers `{0, 1, 2}` instead of `{0, 1}`, and declares `saved_output(out, ...)` on `OUTPUT_DOT=false` backward variants (`"b"`, `"f_pass_a"`), causing false refusals in those non-consumer configurations. |
| `ENG9CREV1-F02` | **MINOR** | `tensor_cuda/tests/test_eng9c_saved_revision.py:229` (`:229-240`, `:323-324`, `:355-364`) | `test_reader_rule_decided_at_the_forward` never mutates `requires_grad` between forward and backward, leaving R-S7's forward-time freeze/thaw invariant untested (product C++ at `autograd.cpp:217-224` is right). |
| `ENG9CREV1-F03` | **NIT** | `tensor_cuda/include/tc/autograd.h:68` (`:32-36`, `src/autograd.cpp:196-224`) | `SavedSlots` (`std::vector<SavedSlot>`) and `NDArray::shape` buffers are heap-allocated eagerly at the 42 `from_op` call sites before `req` is tested (including under `no_grad` or all-frozen inputs), and `v->saved.push_back` lacks `reserve()`. |
| `ENG9CREV1-F04` | **NIT** | `tensor_cuda/tests/test_eng9c_saved_revision.py:259` (`:259-268`, `:325`) | Dead `"dlpack_alias"` handler in `CHILD` is not listed in `OTHER` or any parametrized test. |

### Finding Details

1. **`ENG9CREV1-F01` (MINOR) — `tensor_cuda/src/ops.cpp:1054-1055, 1065-1066`**
   - **Mechanism & ruling:** R-S7 states that a saved slot is recorded only when at least one parent *whose gradient term reads it* has an active edge at the forward (`orders/ENG9C_SAVED_REVISION_CHECK.md:41-46`); R-S1 states that a write to storage no closure reads stays legal (`:23-26`). In APA selective attention $O = P(Q, K, K_q)V$, $P$ depends only on $Q, K, K_q$ and $O$ is linear in $V$, so $\partial L / \partial V = P^T dO$ (parent `2`) depends only on `qd`, `kd`, `kqd` (plus fresh `lse`, `thr`) and `dO`, never on `vd` (`input 2`) or `out` (`output`). Inspection of every fused backward kernel in `tensor_cuda/src/kernels.cu` (`apa_selective_bwd_kernel` at `:3822-3831`, `apa_selective_bwd_bk1_kernel` at `:4013-4053`, `apa_selective_bwd_bk2_kv_kernel` at `:4177-4179`, `bk3::backward` at `:4362, :4376`) confirms that `vd` and `out` feed only `dov` and `rowdot` $\to$ `dscore` $\to$ `dq` and `dk` (which `Variable::accumulate_grad` discards when `q` and `k` are frozen, identical to how `mul`, `div`, and `matmul` compute and discard frozen parents' terms), while `dv` accumulates purely from `p * dO`. In addition, `ops.cpp:1044` branches on `bp_kernel_2_get_variant() != "a"`, grouping `OUTPUT_DOT=false` variants `"b"` (`kernels.cu:4110`) and `"f_pass_a"` (`kernels.cu:4242`) with `OUTPUT_DOT=true` variants (`"d"`, `"f"`, `"g1"`, `"g2"`), even though `"b"` and `"f_pass_a"` (`kernels.cu:4013`) never load `out` at all.
   - **Producing paths (witnessed on Build C by CPU probes `P1` and `P2`):**
     - `q, k, kq` frozen (`requires_grad=False`), `v` active (`requires_grad=True`), `y = tc.apa_selective_train(q, k, kq, v, 0.4, 0.0, True)`, `tc._C.scale_(v, 2.0)`, `y.sum().backward()` $\to$ falsely raises `RuntimeError: apa_selective_train backward: saved tensor input 2 was modified in place after the forward (revision 0, now 1)`.
     - `tc._C.bp_kernel_2_set_variant("b")` (or `"f_pass_a"`), `q, k, v` active, `y = tc.apa_selective_train(q, k, kq, v, 0.4, 0.0, True)`, `tc._C.scale_(y, 2.0)`, `y.sum().backward()` $\to$ falsely raises `RuntimeError: apa_selective_train backward: saved tensor output was modified in place after the forward (revision 0, now 1)`.
   - **Consumer reach:** None. Voice and GRM `core` have 0 `apa_selective_train` calls; GRAPA (`grapa/attention.py:71`) trains with active `q, k, v` under variant `'g1'`/`'f'`/`'a'` and no in-place write between forward and backward (`GPU_VERDICT.json` `gc8_grapa`: PASS).

2. **`ENG9CREV1-F02` (MINOR) — `tensor_cuda/tests/test_eng9c_saved_revision.py:229-240, 323-324, 355-364`**
   - **Evidence:** Static reading + CPU probes `P3a`/`P3b`. `test_reader_rule_decided_at_the_forward` tests `RS7` (`a_active` `False`/`True` at construction) without ever mutating `a.requires_grad` after `y = a * b`. A mutant that evaluated `s.readers` against live `requires_grad` at backward time inside `check_saved` would pass the entire test file. Product C++ (`autograd.cpp:217-224`) does evaluate `active` at forward time; probes `P3a` (active $\to$ frozen before backward still raises) and `P3b` (frozen $\to$ thawed before backward completes with `a.grad is None`) verify the product invariant directly.

3. **`ENG9CREV1-F03` (NIT) — `tensor_cuda/include/tc/autograd.h:32-36, 67-68`; `tensor_cuda/src/autograd.cpp:196-224`**
   - **Evidence:** Static C++ reading. At each of the 42 `from_op` sites with $k \in \{1..5\}$ slots, `{saved_*(...), ...}` constructs `std::vector<SavedSlot>` before `from_op` tests `req` (`grad_enabled()` and any parent `requires_grad`), performing $1$ `SavedSlot[k]` allocation plus $2k$ `NDArray` copies ($2k$ `Shape` heap allocations for rank $\ge 1$ and $2k$ atomic `std::shared_ptr<Storage>` refcount pairs — once into `saved_*` and once copying out of `std::initializer_list<const SavedSlot>`) even when `req == false`. When `req == true`, `v->saved.push_back(std::move(s))` (`autograd.cpp:223`) grows without `reserve()`. No correctness or post-return lifetime impact; GC9 GPU launch-bound cost measured `median_C_over_B = 0.9769` vs A/A `1.0263` (`GPU_VERDICT.json:6398-6401`).

4. **`ENG9CREV1-F04` (NIT) — `tensor_cuda/tests/test_eng9c_saved_revision.py:259-268, 325`**
   - **Evidence:** Static reading + `GC1_GC2.json:10-13`. `CHILD` defines `if kind == "dlpack_alias":`, which is absent from `OTHER` (`:325`) and never executed.

---

## 2. Answers to Questions 1 to 7

### Question 1: The check
- **Does it run for every node whose closure runs, and only those?**
  **Yes** (evidence: static reading, `tensor_cuda/src/autograd.cpp:354-366`, plus mutant `mC6` in `artifacts/eng9c/GC10_MUTANTS.json:4455-4490`). The sole call sites of `node->grad_fn(node->grad)` in the entire engine are `autograd.cpp:361` (when `bp::enabled`) and `:363` (else), both inside `if (!node->grad_fn) continue; if (node->grad.defined()) { ... }`. `check_saved(*node)` is the first statement inside `if (node->grad.defined())` (`autograd.cpp:358`). Nodes not reached by the active-edge DFS (`:309-325`), leaf nodes (`!node->grad_fn`), and reached nodes whose `node->grad` is undefined (`!node->grad.defined()`, e.g. behind an `attach_vjp` callback returning `None`, tested by `undefined_grad_node`) neither run `check_saved` nor run `grad_fn`.
- **Is it before the closure and inside the `try`, so that every leaf gradient is restored on a refusal, including when an earlier closure in the same backward has already accumulated?**
  **Yes** (evidence: static reading, `tensor_cuda/src/autograd.cpp:118-128, 331-375`; GPU receipt `artifacts/eng9c/GPU_VERDICT.json:93-155`; CPU stand-in `REFUSE` rows in `test_eng9c_saved_revision.py:213-226, 336-344`; and multi-branch same-leaf probe `P4_multibranch_same_leaf_rollback`). `saved_grads` snapshots `(node, node->grad)` before `try` (`autograd.cpp:331-342`) for every reachable node with `!node->grad_fn || !visited.count(node)`. `check_saved(*node)` runs at `:358` inside `try` (`:343-367`) and before `node->grad_fn(node->grad)`. Because `Variable::accumulate_grad` (`:125-127`) allocates fresh `NDArray`s out of place (`grad = gr` or `grad = ew_binary(grad, gr, 0)`) rather than mutating existing `grad` storage in place, any earlier closure that already accumulated into a leaf (such as `c.sum()` in `loss = scalar(y) + c.sum()`, or `(a * 5.0).sum()` into `a` itself in probe `P4`) only rebinds `leaf->grad` to a new `NDArray`; `catch (...)` (`:368-373`) restores every `s.first->grad = s.second` to its exact pre-backward `Storage` pointer (or undefined `NDArray()`) and clears intermediate `node->grad` across `order`.
- **Is the compare on the storage the closure reads (views included), and can any route replace a `Variable`'s `data` after construction?**
  **Yes, and no route can replace `Variable::data` after construction** (evidence: static reading + grep census across `tensor_cuda/` and `tc_signal/`; `tensor_cuda/include/tc/core.h:71, 112-136`; `tensor_cuda/src/autograd.cpp:133-137, 150-174, 196-226`; `tensor_cuda/src/ops.cpp`; mutant `mC8` in `GC10_MUTANTS.json:5805-5845`).
  - Every `SavedSlot` stores a value copy of the `NDArray` (`s.data`) passed to `saved_input` / `saved_output` / `saved_aux` (all passed as lvalues or `.data()`, with no `std::move` hazard at any of the 42 sites). `s.data` shares the `std::shared_ptr<Storage>` that the closure reads (either via captured `Tensor` `t.data()`, which is `t.v->data`, or via captured `NDArray` `out`/`ad`/`qd`/`kd`/`kqd`/`vd`/`c`/`m`/`idx`/`idx_nd`). Metadata views (`reshape`, `squeeze`, `unsqueeze`, `flatten`, `detach`) copy that same `std::shared_ptr<Storage>`, so in-place writes on either the base tensor or a view increment the shared `Storage::revision` (`core.h:135`).
  - Across `tensor_cuda/{src,include}` and `tc_signal/{src,include}`, the only assignments to `Variable::data` are at construction inside `Tensor::make` (`autograd.cpp:134`) and `Tensor::from_op` (`autograd.cpp:203`). The only `.storage =` assignments in the codebase (`bindings.cpp:1301` in `_from_dlpack_capsule`, `apa_spo/packed_launcher.cuh:97` in `apa_session_empty`, and `bwd_selftest.cpp:45` on a local `NDArray`) construct fresh `NDArray` instances before wrapping them in a `Tensor`. No C++ or Python binding mutates `Variable::data` or `Variable::data.storage` after construction.

### Question 2: The reader rule (R-S7)
- **Is the active mask built from the same parent positions the slots' reader indices refer to, including when a parent handle is null or an op has more than 64 parents?**
  **Yes** (evidence: static reading, `tensor_cuda/src/autograd.cpp:140-147, 208-224`; CPU probe `P5d_self_alias_and_gt64_parents`).
  - While `v->parents` and `v->parent_active` (`autograd.cpp:208-212`) compact out null `p.v` handles, `uint64_t active` (`:217-219`) loops directly over `parents[i]` (`for (size_t i = 0; i < parents.size() && i < 64; ++i) if (parents[i].v && parents[i].v->requires_grad) active |= uint64_t{1} << i;`). Thus bit `i` of `active` always corresponds to `parents[i]` — the exact positional index used by the slot declarations — even if an earlier `parents[j].v` (`j < i`) were null (and a null handle contributes `0`, inactive).
  - For `parents.size() > 64`: `req` (`:199`) and `v->parents`/`v->parent_active` (`:208-212`) iterate over all `parents` without a 64-element cap (verified by probe `P5d` with a 70-input `tc.cat` where only `parents[68]` requires grad). The `i < 64` bound on `active` avoids C++ shift UB (`uint64_t{1} << 64`), and `reader_mask` (`:140-147`) throws `std::invalid_argument("saved slot: reader index out of range")` if any slot ever declares a reader index `< 0` or `>= 64`, so no reader index `>= 64` can silently drop out of `active`. All 42 reading `from_op` calls have 1, 2, or 3 parents.
- **Is each declared reader set right for its op's gradient formula? Check at least `mul`, `div`, `matmul`, `maximum` and `minimum`, `where`, `clamp`, `topk`, `embedding`, the int4 and intn factories, and `apa_selective_train`. Is giving every APA slot all three parents as readers right?**
  **38 of the 40 closures (40 of 42 `from_op` calls) have exact reader sets; the 2 `apa_selective_train` closures over-declare reader `2` on `input 2` (`vd`) and `output` (`out`), and declare `output` on non-`OUTPUT_DOT` variants (`ENG9CREV1-F01`, MINOR):**
  - `mul` (`ops.cpp:74-77`, parents `{a, b}`): $da = g \cdot b$ reads `input 1` (reader `{0}`); $db = g \cdot a$ reads `input 0` (reader `{1}`). Declared `{saved_input(0, a.data(), {1}), saved_input(1, b.data(), {0})}` — **right**.
  - `div` (`ops.cpp:81-86`, parents `{a, b}`): $da = g / b$ reads `input 1` (`{0}`); $db = -g \cdot a / b^2$ reads `input 0` and `input 1` (`{1}`). Declared `input 0 -> {1}`, `input 1 -> {0, 1}` — **right**.
  - `matmul` (`ops.cpp:864-914`, parents `{a, b}`): $dA = \alpha g \operatorname{op}(B)^T$ reads `b.data()` (`input 1 -> {0}`) and only `a`'s shape metadata; $dB$ reads `a.data()` (`input 0 -> {1}`) and only `b`'s shape/dtype/device metadata. Declared `input 0 -> {1}`, `input 1 -> {0}` — **right**.
  - `maximum` (`ops.cpp:284-288`) and `minimum` (`ops.cpp:292-295`, parents `{a, b}`): both $da$ (`compare(a, b, ...)`) and $db$ (`compare(b, a, ...)`) read both `a.data()` and `b.data()`. Declared `input 0 -> {0, 1}`, `input 1 -> {0, 1}` — **right**.
  - `where` (`ops.cpp:1187-1191`, parents `{x, y}`): `cond` is a non-parent aux tensor; both $dx = \text{where}(c, g, 0)$ (parent `0`) and $dy = \text{where}(c, 0, g)$ (parent `1`) read `c` (`cond.data()`) and neither reads `x` or `y`. Declared `{saved_aux("cond", c, {0, 1})}` — **right**.
  - `clamp` (`ops.cpp:276-280`, parents `{a}`): $da = g \cdot \mathbb{I}(\text{lo} \le a \le \text{hi})$ reads `ad = a.data()`. Declared `{saved_input(0, ad, {0})}` — **right**.
  - `topk` (`ops.cpp:1297-1299`, parents `{a}`): $da = \text{scatter\_add}(g, \text{idx})$ reads `idx` (which is returned to the caller as the second tuple element `Tensor::make(idx_nd, false)` at `:1300`, making it caller-writable) and does not read `a` or `vals_nd`. Declared `{saved_aux("idx", idx, {0})}` — **right**.
  - `embedding` (`ops.cpp:1451-1453`, parents `{weight}`): $dW = \text{embedding\_backward}(g, \text{idx\_nd}, \dots)$ reads `idx_nd = idx.data()` and does not read `weight`. Declared `{saved_aux("idx", idx_nd, {0})}` — **right**.
  - `int4_linear`, `int4_linear_fused` (`int4_grad`, `ops.cpp:922-948`, parents `{x}`) and `intn_linear`, `intn_linear_fused` (`intn_grad`, `ops.cpp:964-995`, parents `{x}`): $dx = g W_{kn}^T$ dequantizes `packed`, `scales`, `zeros` and does not read `x` or `out`. Declared `aux packed -> {0}`, `aux scales -> {0}`, `aux zeros -> {0}` — **right**.
  - All 25 remaining unary/reduction/aux closures (`exp`, `sqrt`, `sigmoid`, `tanh`, `tan`, `reciprocal` with `output -> {0}`; `log`, `relu`, `gelu`, `gelu_exact`, `silu`, `abs`, `sin`, `cos`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `log2`, `log10`, `pow`, `max`, `min`, `prod` with `input 0 -> {0}`; `masked_fill` with `aux mask -> {0}`; `gather` with `aux index -> {0}`) — **all right**.
  - **`apa_selective_train` (`ops.cpp:1047-1066`, parents `{q, k, v}`):** **Not completely right (`ENG9CREV1-F01`).** Giving `{0, 1, 2}` to `input 0` (`qd`), `input 1` (`kd`), and `aux kq` (`kqd`) **is** right because recomputing the selective probabilities $P(Q, K, K_q)$ from `(lse, thr)` is required for all three of $dQ$, $dK$, and $dV$. However, giving `{0, 1, 2}` to `input 2` (`vd`) and `output` (`out`) is **not** right under R-S7: $O = P V$ is linear in $V$, so $dV = P^T dO$ (parent `2`) neither mathematically depends on $V$ or $O$ nor uses `vd` or `out` in the `dv` accumulation of any fused kernel (`kernels.cu:3829, 4042, 4177, 4362, 4376` — `vd` and `out` feed only `dov`/`rowdot` $\to$ `dscore` $\to$ `dq, dk`). Furthermore, variants `"b"` and `"f_pass_a"` (`bp_kernel_2_get_variant() != "a"`) instantiate `OUTPUT_DOT=false` (`kernels.cu:4013, 4110, 4242`) and never read `out` for any parent.

### Question 3: Completeness
- **Does every closure that reads caller-writable storage declare every storage its body reads (aliases, aux tensors, and output storage included)? Is any closure missing?**
  **Yes; 0 closures and 0 readable caller-writable storages are missing** (evidence: full line-by-line audit of all 72 `from_op` calls across `tensor_cuda/src/ops.cpp` [70], `tensor_cuda/src/autograd.cpp:259` [1], and `tensor_cuda/src/bindings.cpp:198` [1], cross-checked against `artifacts/eng9_s0a/ITEM12_CLOSURE_CENSUS.json` and `artifacts/eng9c/GC3_CENSUS.json`; `tc_signal` has 0 `from_op` calls and uses `tc.attach_vjp`). All 42 unguarded reading `from_op` sites (40 distinct closures, since `int4_grad` and `intn_grad` each serve 2 `from_op` sites) declare every caller-writable storage their bodies read, including parent aliases (`clamp`'s `ad`, `apa_selective_train`'s `qd, kd, vd`), non-parent aux tensors (`where`'s `c`, `masked_fill`'s `m`, `gather`'s `idx`, `embedding`'s `idx_nd`, `apa_selective_train`'s `kqd`, `int4_grad`/`intn_grad`'s `packed, scales, zeros`), aux output returned to the caller (`topk`'s `idx_nd` / `idx`), and output storages (`exp`, `sqrt`, `sigmoid`, `tanh`, `tan`, `reciprocal`, `apa_selective_train` variant `out`). Internal forward-derived buffers that are never exposed to the caller (`max`'s `mxk`, `min`'s `mnk`, `prod`'s `pk`, `apa_selective_train`'s `lse` and `thr`) cannot be written by caller handles and are rightly omitted.
- **Did any closure's arithmetic or capture list change?**
  **No** (evidence: `git diff 903961130 5644b5df9 -- tensor_cuda/src/ops.cpp` and `GC3_CENSUS.json:20-24`). Every edit in `ops.cpp` strictly appends `, {saved_...}` as the 5th argument to `Tensor::from_op`; every lambda capture list `[...]` and closure body `{ ... }` is byte-for-byte identical to `903961130`.
- **Do the 20 non-reading closures in S0-A's census really read nothing a caller can write?**
  **Yes** (evidence: static reading of all 20 closures in `tensor_cuda/src/ops.cpp` + `kernels.cu`).
  - `add` (`:60`), `sub` (`:67`), `add_scalar` (`:90`), `mul_scalar` (`:94`), `neg` (`:98`), `slice` (`:302`), `sum` (`:1081`), `reshape` (`:1129`), `transpose_last` (`:1135`), `cumsum` (`:1270`), `flip` (`:1286`), `permute` (`:1308`), `expand` (`:1337`), `cat` (`:1365`), `cast` (`:1410`), `im2col` (`:1418`), `col2im` (`:1426`), and `avg_pool2d` (`:1433`) operate exclusively on upstream `g`, host scalar/shape metadata copied at forward (or immutable `a.dtype()`/`a.device()`/`data.shape`), and `this->grad`.
  - `nan_to_num` (`:259-264`) reads only `finite`, a fresh `NDArray` allocated at forward (`ew_unary(a.data(), U_ISFINITE)`) with no caller handle (R-S5).
  - `max_pool2d` (`:1441-1443`) reads only `g`, `xs`, and `argmax`, where `argmax` is freshly allocated inside `tc::maxpool2d` at forward and never returned to the caller (unlike `topk`, which returns `idx_nd`).

### Question 4: Lifetime and cost
- **Does a slot extend any storage's lifetime beyond what the closure already holds, or create a reference cycle?**
  **No to both** (evidence: static reading, `tensor_cuda/include/tc/autograd.h:22-57`, `tensor_cuda/include/tc/core.h:59-145`, `tensor_cuda/src/autograd.cpp:196-226`).
  - `SavedSlot` holds `NDArray data` (`std::shared_ptr<Storage>`), integers, and `const char*`. Neither `NDArray` nor `Storage` holds any `VarPtr` (`std::shared_ptr<Variable>`) or `Tensor`, so even `saved_output(out, ...)` stored on the output `Variable` `v->saved` points only `Variable -> NDArray -> Storage` and cannot form a reference cycle.
  - Slots are stored on `v->saved` only when `req == true` and `(s.readers & active) != 0` (`autograd.cpp:206, 220-224`), in which case `v->grad_fn` is also stored on the same `Variable` `v` and already captures the same `Storage` (via `Tensor` handle or `NDArray` value capture; for `saved_output`, `v->data` also holds it). `v->saved` and `v->grad_fn` are destroyed together in `Variable::~Variable()`. When `req == false`, the by-value `SavedSlots saved` parameter is destroyed before `from_op` returns.
- **Is there per-op work on the forward beyond the slot copies (for example, an allocation when no parent requires grad)?**
  **Yes (`ENG9CREV1-F03`, NIT)** (evidence: static reading, `tensor_cuda/include/tc/autograd.h:32-36, 67-68`, `tensor_cuda/src/autograd.cpp:196-224`, `ops.cpp`). Because `SavedSlots` is `std::vector<SavedSlot>` and each of the 42 call sites passes `{saved_*(...), ...}` by value, the call site eagerly constructs `std::vector<SavedSlot>` from `std::initializer_list<SavedSlot>` *before* `from_op` checks `grad_enabled()` or `p.v->requires_grad`. Even when `no_grad()` is active or no parent requires grad (`req == false`), an op with $k \in \{1..5\}$ declared slots performs $1$ heap allocation for `std::vector<SavedSlot>` plus $2k$ `NDArray` copies (once into `saved_*` and once copying out of `std::initializer_list<const SavedSlot>`, which cannot move), resulting in $2k$ heap allocations/frees of `NDArray::shape` (`std::vector<int64_t>`, for rank $\ge 1$) and $2k$ atomic `std::shared_ptr<Storage>` refcount increments/decrements that are discarded on return. When `req == true`, `v->saved.push_back(std::move(s))` (`autograd.cpp:223`) also grows `v->saved` without `reserve()`.

### Question 5: Behaviour outside the rulings
- **Can a call that completed before now raise where nothing stale is read? Check checkpoint replay, `attach_vjp`, a second backward over the same graph, `no_grad` forwards, and the optimizer steps.**
  **Only on the two narrow `apa_selective_train` configurations of `ENG9CREV1-F01`; on all five named mechanisms, no call raises unless stale saved storage would be read** (evidence: static reading + CPU probes `P5a`, `P5b`, `P5c`, `P5d` + `GPU_VERDICT.json`):
  - **Checkpoint replay (`bindings.cpp:155-240`):** Initial forward runs under `NoGradGuard` (`:187`), so inner ops see `req == false` and record no slots. `checkpoint` itself passes `saved = {}` (`:198`, R-S6), keeping its own pre/post-`fn` and backward input-revision checks unchanged. At backward replay (`:214-227`), inner ops record revisions at replay time; a normal replay completes (`P5b.normal_replay`, `gc4_C`), while an inner function that mutates a saved tensor *after* an op inside `fn` saved it is caught during `replay_out.backward(g)` with full outer leaf rollback (`P5b.inner_stale_replay`).
  - **`attach_vjp` (`autograd.cpp:234-291`):** Calls `from_op` with `saved = {}` (`:259`, R-S6), keeping its own pre- and post-callback `check_revisions()` unchanged (`gc4_C`). If an `attach_vjp` callback returns `None` for an upstream node whose saved storage was written, that upstream node has `!node->grad.defined()` and is skipped without raising (`undefined_grad_node`). If a callback mutates an upstream op's saved storage while returning a defined gradient, the upstream op's `check_saved` catches the mid-backward mutation and rolls back earlier leaf accumulations (`P5c`).
  - **Second backward over the same graph (`P5a`):** `Variable::accumulate_grad` writes `.grad` out of place and never bumps `Variable::data`'s `Storage::revision`; in-place scaling of `.grad` (`clip_grad_norm_`, `GradScaler`) bumps `.grad`'s revision, not parameter `data`'s revision. Thus a second `.backward()` over the same graph completes (`P5a.bwd2_after_grad_scale`), and only raises if a saved operand's `data` storage was actually modified in place (e.g. after `opt.step()` on the *old* graph, `P5a.bwd3_old_graph_after_step`, where re-running the old graph would genuinely read post-step weights).
  - **`no_grad` forwards (`autograd.cpp:198-205`):** `grad_enabled()` is `false` $\implies$ `req == false` $\implies$ `v->saved` and `v->grad_fn` remain empty; subsequent in-place writes never trigger checks.
  - **Optimizer steps (`tensor_cuda/tensor_cuda/optim.py:34-200`):** Run outside `no_grad` without refusal (R-S4). `opt.step()` bumps `param` and state buffer revisions *after* `backward()`; the next forward records the new revisions and completes (`P5a.bwd4_fresh_graph_after_step`, `after_backward`).
- **Can a stale read still complete without a refusal on a route the rulings cover?**
  **No** (evidence: static audit of all 42 reading `from_op` sites in `ops.cpp` and all revision-bumping in-place entries in `kernels.cu` [`fill_`, `mark_modified`, `write_rows`, `sgd_step`, `adam_step`, `rmsprop_step`, `lion_step`, `radam_step`, `adagrad_step`, `scale_`, `axpy_` when `bytes > 0`, and `k`/`v` of `packed_append_pitched`/`_session_append`] + probe `P5d.self_detach_alias`). Note that `axpy_` skips `mark_modified()` only when `bytes == 0` (`kernels.cu:6177`), where 0 bytes are written and nothing stale can be read; even self-aliased active/frozen pairs (`y = a * a.detach(); scale_(a, 2.0)`) record the shared `Storage` under the active parent's reader bit and refuse (`P5d.self_detach_alias`). Only the explicitly excluded R-S3 routes (raw `data_ptr` or foreign DLPack writes without `mark_modified()`, DLPack re-imports carrying their own `Storage`, `tc_signal` untracked `out=`, and APA `codes`/`scales` appends) bypass revision bumps, as ruled.

### Question 6: Tests
- **Do the rows check what their names say?**
  **Yes for 3 of the 4 CPU test functions and both GPU test functions; partially no for `test_reader_rule_decided_at_the_forward` (`ENG9CREV1-F02`, MINOR)** (evidence: `tensor_cuda/tests/test_eng9c_saved_revision.py:210-402`).
  - `test_write_to_a_saved_slot_refuses_with_the_ruled_text` (71 rows: all 62 declared slots across the 42 `from_op` calls plus 6 view rows and 3 `mark` rows) genuinely verifies `r1 != r0`, `RuntimeError`, exact R-S2 message equality, and leaf `.grad` rollback (including pre-populated `c.grad` after `c.sum()` has already accumulated in the same backward).
  - `test_write_to_storage_no_closure_reads_completes` (39 rows: 23 rows across all 20 non-reading ops + 16 unsaved-parent rows across all 15 reading ops that have an unsaved parent) verifies `r1 != r0`, completion, and defined `.grad` handles on all leaves.
  - `test_writes_outside_a_forward_backward_window_complete` (3 rows: `before_forward`, `after_backward`, `undefined_grad_node`) checks what its name says (note `dlpack_alias` at `:259-268` is unreferenced dead code, `ENG9CREV1-F04`).
  - `test_reader_rule_decided_at_the_forward` (3 rows) checks the static R-S7 reader rule (`a_active` `False` vs `True`), **not** whether the decision is fixed *at the forward* under a post-forward `requires_grad` change (`ENG9CREV1-F02`).
  - `test_eng9c_verdict_import.py` checks `ast.parse` and `python3 -B -P` import of `scripts/eng9c_*.py` and `forge-gpu-lease-check --require-held` enforcement before imports in `eng9c_gpu_step.py`.
- **Does any row pass trivially, or pass on Build B when it should fail?**
  **No row passes trivially, and no refusal row passes on Build B** (evidence: single-test runs of `refuse-mul-input_1-scale` and `rs7-a_frozen-input_0` on Build B [both failed with `AssertionError: assert 'completed' == 'raised'`, exit code 1] vs Build C [both passed, exit code 0], plus `arr()` enforcing L19 nonzero non-constant inputs and `assert rec["r1"] != rec["r0"]` proving the revision actually moved). Control rows (`CONTROLS`, `rs7-a_frozen-input_1`, `OTHER`) assert completion and therefore also pass on Build B by design; they guard against over-refusing implementations (and `rs7-a_frozen-input_1` and `undefined_grad_node` kill mutants `mC7` and `mC6` respectively, `GC10_MUTANTS.json:4455-5125`).
- **Is `mC5` really equivalent, and is the stand-in faithful for the calls these rows make?**
  - **Yes, `mC5` (`now > s.revision` vs `now != s.revision`) is genuinely equivalent** (evidence: grep census of `revision` across `tensor_cuda/` and `tc_signal/`, `include/tc/core.h:71, 133-136`). `SavedSlot::data` holds a `std::shared_ptr<Storage>` keeping the `Storage` alive from `from_op` through `check_saved`; `Storage::revision` is initialized to `0` at construction and its sole mutation anywhere in the codebase is `++storage->revision` in `NDArray::mark_modified()` (`core.h:135`). Barring unreachable $2^{64}$ `uint64_t` wrap-around (> 580 years at 1 increment/ns), `now >= s.revision` holds on every reachable state, so `now != s.revision` $\iff$ `now > s.revision`.
  - **Yes, `eng8h_fakert.c` is faithful for everything the 116 CPU rows assert** (evidence: `tensor_cuda/tests/support/eng8h_fakert.c:96-193`, `kernels.cu:5977-6131, 6353-6425`). Host `malloc`/`free`/`memmove`/`memset` back `cudaMalloc*`/`cudaFree*`/`cudaMemcpy*`/`cudaMemset*`, so `Storage` identity, `data_ptr()` uniqueness across allocations and sharing across views, host-to-device uploads (`ix = I([2, 0])`), `EmbedIndexRecord`'s `0xFF` sentinel memset/readback in `embedding`, cuBLAS getter invariants in `BackwardGemm`, `Storage::revision` bumps, `check_saved` error texts, and `saved_grads` pointer-identity rollback all execute faithfully on host memory. Because `cudaLaunchKernel` and `cublasGemm*` are recorded no-ops and `cudaPointerGetAttributes` (needed by `Tensor.fill_`) is not stubbed, CPU rows rightly assert only outcomes, error texts, and `.grad` pointer identities/shapes — while `fill_` and bitwise gradient values are verified on real GPU hardware by the 3 GPU rows in `test_eng9c_saved_revision.py` and `GC7`/`GC8` (`GPU_VERDICT.json:1-160`).

### Question 7: New defects anywhere in the diff
- **No wrong gradients, no missed refusals on covered routes, no false refusals on consumer paths, and no aborts, races, or use-after-free defects were found anywhere in `903961130..5644b5df9`** (evidence: complete line-by-line review of `autograd.h`, `autograd.cpp`, `ops.cpp`, `test_eng9c_saved_revision.py`, and `test_eng9c_verdict_import.py`; CPU probes `P1`–`P5d`; and receipts `GC1_GC2.json`, `GC3_CENSUS.json`, `GC5_COMPARE_cpu99.json`, `GC10_MUTANTS.json`, `GPU_VERDICT.json`). Aside from the two `MINOR` items (`ENG9CREV1-F01`, `ENG9CREV1-F02`) and two `NIT` items (`ENG9CREV1-F03`, `ENG9CREV1-F04`), all Prior Art code-site annotations and lean-code rules are respected, and `tc_signal` includes no `tensor_cuda` C++ headers (`R-S10`).

---

## 3. Operand Census

### 3.1 Callers of `Tensor::from_op` in `tensor_cuda/` and `tc_signal/`
- **`tc_signal/`:** **0 callers** (`tc_signal` includes no `tc/*.h` headers and attaches autograd exclusively from Python via `tc.attach_vjp` at `tc_signal/tc_signal/__init__.py:149`, `_norms.py:110`, `_small.py:67, 124`).
- **`tensor_cuda/`:** **72 call sites** (70 in `tensor_cuda/src/ops.cpp`, 1 in `tensor_cuda/src/autograd.cpp`, 1 in `tensor_cuda/src/bindings.cpp`):
  - **42 unguarded reading calls (40 closures, all in `tensor_cuda/src/ops.cpp`, all now declaring `SavedSlots`):**
    `mul:74`, `div:81`, `exp:104`, `log:109`, `sqrt:114`, `relu:120`, `sigmoid:126`, `tanh:132`, `gelu:138`, `gelu_exact:153`, `silu:168`, `abs:178`, `sin:185`, `cos:191`, `tan:197`, `asin:203`, `acos:210`, `atan:217`, `sinh:223`, `cosh:229`, `log2:235`, `log10:241`, `reciprocal:269`, `clamp:276`, `maximum:284`, `minimum:292`, `matmul:864`, `int4_linear:935` (`int4_grad`), `int4_linear_fused:945` (`int4_grad`), `intn_linear:979` (`intn_grad`), `intn_linear_fused:991` (`intn_grad`), `apa_selective_train:1047` (variant), `apa_selective_train:1057` (default), `pow_scalar ("pow"):1156`, `where:1187`, `masked_fill:1214`, `max:1226`, `min:1239`, `prod:1259`, `gather:1280`, `topk:1297`, `embedding:1451`.
  - **2 self-guarded calls (R-S6, `saved = {}`):**
    `Tensor::attach_vjp` (`tensor_cuda/src/autograd.cpp:259`), `checkpoint_py` (`tensor_cuda/src/bindings.cpp:198`).
  - **20 non-reading accumulating calls (all in `tensor_cuda/src/ops.cpp`, `saved = {}`):**
    `add:60`, `sub:67`, `add_scalar:90`, `mul_scalar:94`, `neg:98`, `nan_to_num:259` (R-S5), `slice:302`, `sum:1081`, `reshape:1129`, `transpose_last ("transpose"):1135`, `cumsum:1270`, `flip:1286`, `permute:1308`, `expand:1337`, `cat:1365`, `cast:1410`, `im2col:1418`, `col2im:1426`, `avg_pool2d:1433`, `max_pool2d:1441`.
  - **8 inference-only throw-only calls (all in `tensor_cuda/src/ops.cpp`, `saved = {}`):**
    `causal_softmax:449`, `fused_sdpa_noncausal:457`, `apa_int4_sdpa_noncausal:469`, `rms_norm:478`, `rope_apply:516`, `w8a16_matmul:955`, `mxfp4_linear:1001`, `mxfp4_linear_expert:1011`.

### 3.2 Consumer `.backward(` Paths (Grep-Only Census)
- **`/mnt/ForgeRealm/Project-Voice/engine`:**
  - Product: `kokoro_tc/grad.py:470` (`(wave * tc.tensor(g)).sum().backward()`), plus comment reference in `kokoro_tc/tail_vjp.py:108`.
  - Tests: `kokoro_tc/tests/test_tail_vjp.py:263` (`loss.backward()`), `kokoro_tc/tests/test_tail_vjp.py:504` (`(hooked * dy).sum().backward()`).
- **`/mnt/ForgeRealm/GRAPA-Native-LLM` (primary repo, excluding `WorkTree/` and `artifacts/`):**
  - Product: `grapa/train.py:1243` (`loss.backward()`), `grapa/cc5_screen.py:521` (`loss.backward();self.opt.step();self.opt.zero_grad()`), `grapa/copy_overfit_probe.py:585` (`loss.backward()`).
  - Tests: `tests/test_g0_parity.py:68`, `tests/test_cc36_flags.py:59`, `tests/cc41_engine_double.py:134, 313, 501`, `tests/test_cc46c.py:232`, `tests/test_cc39b_which_op.py:79, 131, 140`, `tests/cc42_tf32_double.py:136`, `tests/test_cc12_widening.py:240, 244, 298`, `tests/test_resume_kill.py:63`, `tests/test_cc38_counterfactual.py:158`, `tests/test_cc35_clip.py:139`.
  - Scripts: `scripts/cc36_adam_anatomy.py:175`, `scripts/cc34_probe.py:171`, `scripts/cc46_determinism.py:1270`, `scripts/cc39_anatomy.py:297`, `scripts/cc29_tiny.py:306`, `scripts/cc27_tiny.py:232`, `scripts/cc30_tiny.py:379`, `scripts/cc10_ablation.py:3317, 3460, 3705`, `scripts/cc38_counterfactual.py:259`, `scripts/cc39_grad_variants.py:489`, `scripts/cc28_tiny.py:278`, `scripts/bp_census_1.py:337`, `scripts/cc67_tiny.py:593`, `scripts/cc68_tiny.py:429`, `scripts/cc36_uclip_gpu_smoke.py:49`, `scripts/bp_census_1_cpu.py:36`, `scripts/cc49_blow_anatomy.py:464`, `scripts/cc46_grad_anatomy.py:581`.
- **`/mnt/ForgeRealm/GraftRepository/core`:**
  - **0 `.backward(` call sites** (all models in `GraftRepository/core` are inference-only under `tc.no_grad()`).

---

## 4. Probe Commands and Outputs

All commands ran with `TMPDIR=/tmp/eng9crev1_scratch` and `CUDA_VISIBLE_DEVICES=99` under `timeout` and `nice -n 19`, after confirming via the L58 census (`command grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests`) that `tensor_cuda/tensor_cuda` has **0** `CUDA_VISIBLE_DEVICES` hits.

### 4.1 Stand-in Compilation and Package Staging
```bash
export TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99
timeout 180 nice -n 19 gcc -O1 -fPIC -shared -I/usr/local/cuda-12.6/include \
  -o /tmp/eng9crev1_scratch/eng8h_fakert.so tensor_cuda/tests/support/eng8h_fakert.c
```
- **Exit code:** `0`

```bash
TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 timeout 60 nice -n 19 python3 -B -P -c '
import shutil
shutil.copytree("tensor_cuda/tensor_cuda", "/tmp/eng9crev1_scratch/pkg2_B/tensor_cuda",
                ignore=shutil.ignore_patterns("*.so", "__pycache__"))
shutil.copytree("tensor_cuda/tensor_cuda", "/tmp/eng9crev1_scratch/pkg2_C/tensor_cuda",
                ignore=shutil.ignore_patterns("*.so", "__pycache__"))
shutil.copy2("tensor_cuda/build-eng9c/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so",
             "/tmp/eng9crev1_scratch/pkg2_B/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so")
shutil.copy2("tensor_cuda/build-eng9c/C/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so",
             "/tmp/eng9crev1_scratch/pkg2_C/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so")
print("staged pkg2_B and pkg2_C")
'
```
- **Exit code:** `0` (`staged pkg2_B and pkg2_C`)

### 4.2 Red-Team CPU Probes (`probe_rev1.py`) on Build C and Build B
**Command (Build C, exit code `0`):**
```bash
TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 LD_PRELOAD=/tmp/eng9crev1_scratch/eng8h_fakert.so \
  timeout 120 nice -n 19 python3 -B -P /tmp/eng9crev1_scratch/probe_rev1.py /tmp/eng9crev1_scratch/pkg2_C C
```
**Output (Build C):**
```json
{
  "label": "C",
  "module": "/tmp/eng9crev1_scratch/pkg2_C/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so",
  "module_sha256": "a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593",
  "probes": {
    "P1_apa_q_k_frozen_v_active_write_v": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "apa_selective_train backward: saved tensor input 2 was modified in place after the forward (revision 0, now 1)",
      "v_grad": false
    },
    "P2_apa_variant_b_write_out": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "apa_selective_train backward: saved tensor output was modified in place after the forward (revision 0, now 1)"
    },
    "P2_apa_variant_f_pass_a_write_out": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "apa_selective_train backward: saved tensor output was modified in place after the forward (revision 0, now 1)"
    },
    "P2_apa_variant_d_write_out": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "apa_selective_train backward: saved tensor output was modified in place after the forward (revision 0, now 1)"
    },
    "P3a_active_at_fwd_frozen_before_bwd": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)",
      "grads": { "a": false, "b": false }
    },
    "P3b_frozen_at_fwd_thawed_before_bwd": {
      "outcome": "completed",
      "detail": null,
      "grads": { "a": false, "b": true }
    },
    "P4_multibranch_same_leaf_rollback": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)",
      "restored_exact_ptrs": true
    },
    "P5a_second_backward_and_optim": {
      "bwd1": { "outcome": "completed", "detail": null },
      "bwd2_after_grad_scale": { "outcome": "completed", "detail": null },
      "bwd3_old_graph_after_step": {
        "outcome": "raised",
        "error_type": "RuntimeError",
        "message": "mul backward: saved tensor input 0 was modified in place after the forward (revision 0, now 1)"
      },
      "bwd4_fresh_graph_after_step": { "outcome": "completed", "detail": null }
    },
    "P5b_checkpoint_replay": {
      "normal_replay": { "outcome": "completed", "detail": null },
      "inner_stale_replay": {
        "outcome": "raised",
        "error_type": "RuntimeError",
        "message": "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)",
        "outer_leaf_restored": true
      }
    },
    "P5c_attach_vjp_mid_backward_write": {
      "outcome": "raised",
      "error_type": "RuntimeError",
      "message": "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)",
      "c_restored": true
    },
    "P5d_self_alias_and_gt64_parents": {
      "self_detach_alias": {
        "outcome": "raised",
        "error_type": "RuntimeError",
        "message": "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)"
      },
      "gt64_parents_ok": { "outcome": "completed", "detail": null, "p68_grad": true },
      "gt64_parents_refuse": {
        "outcome": "raised",
        "error_type": "RuntimeError",
        "message": "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)"
      }
    }
  }
}
```

**Command (Build B, exit code `0`):**
```bash
TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 LD_PRELOAD=/tmp/eng9crev1_scratch/eng8h_fakert.so \
  timeout 120 nice -n 19 python3 -B -P /tmp/eng9crev1_scratch/probe_rev1.py /tmp/eng9crev1_scratch/pkg2_B B
```
**Output (Build B summary):** `module_sha256 = 6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`; every probe completed without raising (`outcome: "completed"`), confirming baseline isolation.

### 4.3 Single-Test Node Runs (Builds B and C)
1. `TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONPATH=/tmp/eng9crev1_scratch/pkg2_B timeout 120 nice -n 19 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9crev1_scratch/pt2_b1 "tensor_cuda/tests/test_eng9c_saved_revision.py::test_write_to_a_saved_slot_refuses_with_the_ruled_text[refuse-mul-input_1-scale]"`
   - **Exit code:** `1` (`FAILED ... assert 'completed' == 'raised'`)
2. `TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONPATH=/tmp/eng9crev1_scratch/pkg2_C timeout 120 nice -n 19 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9crev1_scratch/pt2_c1 "tensor_cuda/tests/test_eng9c_saved_revision.py::test_write_to_a_saved_slot_refuses_with_the_ruled_text[refuse-mul-input_1-scale]"`
   - **Exit code:** `0` (`1 passed in 5.28s`)
3. `TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONPATH=/tmp/eng9crev1_scratch/pkg2_B timeout 120 nice -n 19 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9crev1_scratch/pt2_b2 "tensor_cuda/tests/test_eng9c_saved_revision.py::test_reader_rule_decided_at_the_forward[rs7-a_frozen-input_0]"`
   - **Exit code:** `1` (`FAILED ... assert 'completed' == 'raised'`)
4. `TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONPATH=/tmp/eng9crev1_scratch/pkg2_C timeout 120 nice -n 19 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9crev1_scratch/pt2_c2 "tensor_cuda/tests/test_eng9c_saved_revision.py::test_reader_rule_decided_at_the_forward[rs7-a_frozen-input_0]"`
   - **Exit code:** `0` (`1 passed in 6.55s`)
5. `TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONPATH=/tmp/eng9crev1_scratch/pkg2_C timeout 120 nice -n 19 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9crev1_scratch/pt2_c3 "tensor_cuda/tests/test_eng9c_saved_revision.py::test_writes_outside_a_forward_backward_window_complete[undefined_grad_node]"`
   - **Exit code:** `0` (`1 passed in 7.44s`)
6. `TMPDIR=/tmp/eng9crev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONPATH=/tmp/eng9crev1_scratch/pkg_C timeout 120 nice -n 19 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9crev1_scratch/pt_c3 "tensor_cuda/tests/test_eng9c_verdict_import.py::test_import"`
   - **Exit code:** `0` (`1 passed in 13.14s`)

*(Note on Deviation / Initial Slip: an initial staging into `/tmp/eng9crev1_scratch/pkg_B` and `pkg_C` copied `tensor_cuda/*.py` without the `tensor_cuda/quantization/` subpackage directory, causing `probe_rev1.py` [exit 1] and the first four `pytest` calls [exit 4] to fail on `from . import quantization`; `pkg2_B` and `pkg2_C` copied the full Python package tree via `shutil.copytree` and all re-runs succeeded. Also, an initial un-scoped consumer grep timed out at 120s [exit 124] while scanning `GRAPA-Native-LLM/WorkTree/` copies and was re-run with `--include="*.py" --exclude-dir={WorkTree,Fork,artifacts,.git,__pycache__,logs}` [exit 0]. No excluded files were opened.)*

---

## 5. Files Read and Scratch Inventory

### 5.1 Files Read
- `/mnt/Shared/HOUSE_RULES.md`
- `AGENTS.md`
- `orders/ENG9C_SAVED_REVISION_CHECK.md`
- `docs/ENG9_S0_AUTOGRAD_SURVEY.md`
- `artifacts/eng9_s0a/ITEM12_CLOSURE_CENSUS.json`
- `tensor_cuda/include/tc/autograd.h`
- `tensor_cuda/include/tc/core.h`
- `tensor_cuda/src/autograd.cpp`
- `tensor_cuda/src/ops.cpp`
- `tensor_cuda/src/bindings.cpp` (lines 140–300, 1285–1315, 1880–2050)
- `tensor_cuda/src/kernels.cu` (lines 2175–2195, 3750–4460, 5340–5390, 5975–6240, 6350–6440)
- `tensor_cuda/src/apa_spo/packed_launcher.cuh` (lines 85–120)
- `tensor_cuda/tensor_cuda/__init__.py`
- `tensor_cuda/tensor_cuda/optim.py`
- `tensor_cuda/tensor_cuda/functional.py` (lines 1–450)
- `tc_signal/tc_signal/__init__.py` (lines 1–300)
- `tensor_cuda/tests/test_eng9c_saved_revision.py`
- `tensor_cuda/tests/test_eng9c_verdict_import.py`
- `tensor_cuda/tests/support/eng8h_fakert.c`
- `scripts/eng9c_census.py`
- `scripts/eng9c_mutants.py`
- `artifacts/eng9c/GC1_GC2.json` (lines 1–800)
- `artifacts/eng9c/GC3_CENSUS.json` (lines 1–1300)
- `artifacts/eng9c/GC5_COMPARE_cpu99.json`
- `artifacts/eng9c/GC10_MUTANTS.json` (lines 1–800, 2800–5853)
- `artifacts/eng9c/GPU_VERDICT.json` (lines 1–800, 5200–6515)
- `tensor_cuda/build-eng9c/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (binary, SHA-256 + probe load)
- `tensor_cuda/build-eng9c/C/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (binary, SHA-256 + probe load)
- Consumer roots (grep only, per L64): `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`, `/mnt/ForgeRealm/GraftRepository/core`
- **Excluded files confirmed unread:** `artifacts/eng9c/REPORT.md`, `artifacts/eng9c/LEDGER.txt`, all `LEDGER*` files, `CHANGELOG.md`, and `logs/`.

### 5.2 Scratch Left in `/tmp/eng9crev1_scratch/` (No Deletes Executed)
- `/tmp/eng9crev1_scratch/eng8h_fakert.so`
- `/tmp/eng9crev1_scratch/probe_rev1.py`
- `/tmp/eng9crev1_scratch/pkg_B/`, `/tmp/eng9crev1_scratch/pkg_C/`
- `/tmp/eng9crev1_scratch/pkg2_B/`, `/tmp/eng9crev1_scratch/pkg2_C/`
- `/tmp/eng9crev1_scratch/pt_b1/`, `pt_c1/`, `pt_b2/`, `pt_c2/`, `pt_c3/`, `pt2_b1/`, `pt2_c1/`, `pt2_b2/`, `pt2_c2/`, `pt2_c3/`

---

## 6. Prior art

No new algorithm, selection rule, data structure, proof technique, or optimization was implemented or proposed in this read-only review ("no prior art known to me" for the probe script beyond standard differential testing across builds, McKeeman 1998, and this repository's `LD_PRELOAD` runtime stand-in `eng8h_fakert.c`). Prior art already cited in the reviewed diff includes PyTorch's `SavedVariable` version counters and codegen `should_compute_output` saving rule (Paszke et al., 2019) and FlashAttention's output-dot identity $D_i = dO_i \cdot O_i$ (Dao et al., 2022).
