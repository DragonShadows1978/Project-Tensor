# ENG9A-REV1: Cross-Model Blind Review of ENG9-A (`f934e7061..87dbcca16`)

**Verdict:** **0 BLOCKING, 0 MAJOR, 2 MINOR, 1 NIT.**
ENG9-A implements rulings `R-F1 = B`, `R-F2`, `R-F3`, `R-F4`, and `R-G1` to `R-G4` cleanly and without dropping any gradient required by a trained operand in TensorCUDA, `tc_signal`, Voice, GRAPA, or GRM. Every one of the 62 accumulating closures (76 `accumulate_grad` call sites) in `ITEM12_CLOSURE_CENSUS.json` accumulates strictly into direct `from_op` parents of its own node (`0` non-parent accumulation targets).

- **Reviewed range:** `f934e7061..87dbcca16` on branch `eng9a` in `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`
- **Seat:** Gemini Carbon (High) via `agy` (blind cross-model review; CPU-only, `CUDA_VISIBLE_DEVICES=99`, no GPU)
- **Modules probed (CPU + stand-in):**
  - Build E (`tensor_cuda/build-eng9a/E/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`): sha256 `993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c`
  - Build B (`tensor_cuda/build-eng9a/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`): sha256 `227d57a567b148a9ba10fbc75dd8de38e98f6fb4a928a9d7011cbee96a4388c3`
- **Scope & limits of proof:** Static source audit of the diff, all engine files touching `accumulate_grad`, `grad_enabled`, `set_grad_enabled`, `from_op`, or `.grad`, the 74-row closure census, grep-only audit of Voice, GRAPA, and GRM trained-operand construction, comment-stripped C++ token comparison, single-node import test, and CPU-only probes under `CUDA_VISIBLE_DEVICES=99` (pure host tensors + `tests/support/eng8h_fakert.c` stand-in). Under the stand-in, device kernels and cuBLAS GEMMs are recorded and not executed, so stand-in probes verify control flow, refusal/exception paths, grad-mode isolation, and `.grad` definedness (`is None` vs `is not None`), not CUDA kernel numerics; staged GPU lines (`GA3` GPU rows, `GA5`, `GA6`) were not run by rule.

---

## 1. Findings by Severity

| ID | Severity | File:Line | Summary | Producing Path |
|---|---|---|---|---|
| — | **BLOCKING** | — | None (`0` findings). | — |
| — | **MAJOR** | — | None (`0` findings). | — |
| `ENG9A-REV1-F01` | **MINOR** | `tensor_cuda/src/autograd.cpp:102` | Mutating `.requires_grad` from inside a Python VJP (or checkpoint replay) callback mid-backward desynchronizes `Variable::accumulate_grad`'s live `requires_grad` check from `backward_impl`'s entry-time `visited`/`order` DFS (`autograd.cpp:229-243`, `:282`), producing a silent partial leaf gradient or a permanently retained `.grad` on an unvisited non-leaf. | (1) Host leaf `a` feeding two `attach_vjp` branches `n_lo` (`[1, 2]`) and `n_hi` (`[10, 20]`) with `n_flip` ordered between them: flipping `a.requires_grad` (`False -> True` or `True -> False`) inside `n_flip` exits `0` with partial `a.grad == [1.0, 2.0]` or `[10.0, 20.0]`. (2) Non-leaf `p = x * 2.0` frozen before `(y1 + y2).backward()` and set `p.requires_grad = True` inside `y2`'s VJP: `p` is outside `order`, `y1` writes `p.v->grad`, `x.grad` stays `None`, and `autograd.cpp:282` never clears `p.v->grad`. |
| `ENG9A-REV1-F02` | **MINOR** | `tensor_cuda/tests/test_eng9a_autograd_state.py:150` | `FLIPS` tests `checkpoint_input_frozen_after_forward` (which already passes on Base B via `bindings.cpp:209,235`) and omits `checkpoint_input_frozen_then_unfrozen` (where Base B leaked `.grad` and Build E fixes it). | `a = tc.tensor([1.,2.,3.], requires_grad=False); b = tc.tensor([4.,5.,6.], requires_grad=True); y = tc.checkpoint(lambda x, w: x * w, a, b); a.requires_grad = True; y.sum().backward()`. A regression resetting `running_node = nullptr` instead of `prev` after nested `replay_out.backward(g)` (`bindings.cpp:227`) leaks `a.grad` while passing both `checkpoint_input_frozen_after_forward` and `checkpoint_nested`. |
| `ENG9A-REV1-F03` | **NIT** | `tensor_cuda/include/tc/autograd.h:38` | Stale inline what-comment `// grad += unbroadcast(g, data.shape)` on `Variable::accumulate_grad` (plus inline what-comments at `autograd.h:29,31,32,67` and multi-paragraph docstring at `test_eng9a_autograd_state.py:1-12`) left after the lean-code pass. | Direct source inspection against the order's Lean code rule; no runtime effect. |

---

## 2. Answers to Questions 1–7

### Question 1 — R-F1 = B, which operands receive a gradient

1. **Exactness of `Variable::accumulate_grad` (`tensor_cuda/src/autograd.cpp:58-62`, `:101-110`):**
   - Yes, for all graphs whose `.requires_grad` flags are not mutated mid-backward from inside a callback. When `running_node != nullptr` (every `node->grad_fn(node->grad)` call at `autograd.cpp:274-280`), `accumulate_grad` executes:
     `if (running_node && !(edge_active(running_node, this) && requires_grad)) return;` (`autograd.cpp:102`).
   - `edge_active(running_node, this)` (`autograd.cpp:58-62`) scans `running_node->parents` and returns `true` iff there exists `i` with `running_node->parents[i].get() == this && running_node->parent_active[i]`, where `parent_active[i]` was recorded at forward time in `Tensor::from_op` (`autograd.cpp:134-137`). Combined with `this->requires_grad` at backward time, this matches the DFS traversal predicate at `autograd.cpp:236` (`p && top.first->parent_active[top.second - 1] && p->requires_grad`).
   - Caveat (`ENG9A-REV1-F01`, MINOR): if a custom Python VJP callback mutates `.requires_grad` mid-backward after `backward_impl` has built `order` (`autograd.cpp:229-243`), `accumulate_grad` evaluates the mutated `this->requires_grad` live while `order` remains frozen at entry time (probe evidence in §3).

2. **Closure census — does any closure accumulate into a Variable not among `running_node->parents`?**
   - **No (`0` closures).** Every single closure in `artifacts/eng9_s0a/ITEM12_CLOSURE_CENSUS.json` (74 entries: 8 throw-only inference closures, 4 `int4`/`intn` factory call sites, and **62 accumulating closure bodies with 76 `accumulate_grad` call sites**) was audited directly against `tensor_cuda/src/ops.cpp`, `tensor_cuda/src/autograd.cpp`, `tensor_cuda/src/bindings.cpp`, and `tc_signal/tc_signal/`:
     - **50 single-target `ops.cpp` closures (51 sites):** `add_scalar` (`:90`), `mul_scalar` (`:94`), `neg` (`:98`), `exp` (`:104`), `log` (`:108`), `sqrt` (`:112`), `relu` (`:118`), `sigmoid` (`:124`), `tanh` (`:130`), `gelu` (`:136`), `gelu_exact` (`:151`), `silu` (`:166`), `abs` (`:176`), `sin` (`:183`), `cos` (`:189`), `tan` (`:195`), `asin` (`:201`), `acos` (`:208`), `atan` (`:215`), `sinh` (`:221`), `cosh` (`:227`), `log2` (`:233`), `log10` (`:239`), `nan_to_num` (`:257`), `reciprocal` (`:267`), `clamp` (`:274`), `slice` (`:300`), `int4_grad` (`:923`, registered with `{x}` at `:933`, `:941`; `packed`, `scales`, `zeros` are frozen aux inputs with no VJP), `intn_grad` (`:960`, registered with `{x}` at `:973`, `:983`), `sum` (`:1067`), `reshape` (`:1115`), `transpose` (`:1121`), `pow` (`:1142`, two sites `:1155`, `:1158` both into `a`), `masked_fill` (`:1200`, `{a}`), `max` (`:1212`), `min` (`:1225`), `prod` (`:1245`), `cumsum` (`:1256`), `gather` (`:1266`, `{a}`), `flip` (`:1272`), `topk` (`:1283`, `{a}`), `permute` (`:1294`), `expand` (`:1323`), `cat` (`:1351`, `parents = ts`, loop accumulates into `ts[i].v` at `:1354`), `cast` (`:1396`), `im2col` (`:1404`), `col2im` (`:1412`), `avg_pool2d` (`:1419`), `max_pool2d` (`:1427`), `embedding` (`:1437`, `{weight}`). Every target is a direct `from_op` parent.
     - **8 two-target `ops.cpp` closures (17 sites):** `add` (`:60`), `sub` (`:67`), `mul` (`:74`), `div` (`:81`), `maximum` (`:282`), `minimum` (`:290`), `matmul` (`:862`, `parents = {a, b}`, sites `:886`, `:900`, `:911`), `where` (`:1173`, `parents = {x, y}`, sites `:1175`, `:1176`; `cond` is non-differentiable). Every target is a direct `from_op` parent.
     - **2 three-target `ops.cpp` closures (6 sites):** `apa_selective_train` variant (`:1037`) and default (`:1045`), both `parents = {q, k, v}`, accumulating into `q.v`, `k.v`, `v.v` (`:1040-1042`, `:1049-1051`; `kq` is stop-gradient). Every target is a direct `from_op` parent.
     - **`Tensor::attach_vjp` (`autograd.cpp:173-203`, 1 site):** `from_op(value.data(), inputs, ...)` registers `inputs` as direct parents (validated non-null at `:160`), and line `202` accumulates only into `inputs[i].v`. All `tc_signal` VJPs (`tc_signal/__init__.py:133,149`, `_norms.py:110`, `_small.py:67,124`) pass every differentiated operand in `inputs`.
     - **`checkpoint_py` (`bindings.cpp:198-239`, 1 site):**
       - Outer accumulation (`bindings.cpp:236`): `from_op(out_data, inputs, "checkpoint", ...)` registers `inputs` as direct parents, and line `236` accumulates `replay_inputs[i].grad()` into `inputs[i].v` while `running_node == checkpoint_node`.
       - Closure-captured tensors inside `fn` (not in `inputs`, e.g., `nn.Module` weights captured by `tc.checkpoint(run, h)`): during `replay_out.backward(g)` (`bindings.cpp:227`), inner `backward_impl` sets `RunningNode running(inner_node)` (`autograd.cpp:274`) for each replayed op `inner_node`, where the captured weight `w.v` **is** a direct active parent of `inner_node`. Confirmed empirically by probe `checkpoint_captured_param` (`{"x": true, "w": true}` on Build E).
     - **Views and aliases:** `y = a` shares `a.v` (`Variable*`), so `y` is the same parent `Variable*`. Differentiable views (`reshape`, `slice`, `permute`, `transpose`, `squeeze`, `unsqueeze`, `expand`, `flatten`) build a `from_op` child node whose parent is the source `Variable*`. `detach()` (`ops.cpp:1391`) builds a fresh leaf `Variable` via `Tensor::make(a.data(), false)`; if the caller sets `view.requires_grad = True` (as Voice `_weight_views` does at `kokoro_tc/grad.py:238-241`), `view.v` itself is passed into ops as a direct active parent and receives `.grad` on `view`.
     - **List of closures whose accumulate target is not a direct parent:** **none (`[]`).**

3. **Same `Variable` appearing twice among one node's parents with different active flags:**
   - In normal (non-racy) execution, **this state cannot be constructed**: `Tensor::from_op` (`autograd.cpp:134-137`) populates `v->parents` and `v->parent_active` in one synchronous loop under the GIL (`no` `from_op` path releases the GIL; the only `py::gil_scoped_release` sites in `bindings.cpp:3046,3062` are `#ifdef TC_APA_P1_TEST_HOOKS` inference entries). Two `Tensor` arguments share the same `Variable*` (`p1.v.get() == p2.v.get()`) iff they alias the exact same `Variable` instance (`y = a`), so reading `p.v->requires_grad` yields the same `bool` for both slots (`detach()` and views allocate distinct `Variable` objects).
   - Hypothetically, if `node->parents` ever held `{V, V}` with `node->parent_active == {true, false}` (reachable only via an unsynchronized C++ data race on non-atomic `bool Variable::requires_grad` or synthetic C++ mutation), `edge_active(node, V)` (`autograd.cpp:58-62`) returns `true` as soon as **any** slot `i` has `parents[i].get() == V && parent_active[i]` (matching DFS traversal at `autograd.cpp:236`). Because `accumulate_grad` takes no slot index, **both** slots' `V->accumulate_grad(...)` calls in an op like `add(a, a)` or `mul(a, a)` would accumulate into `V->grad` (whereas `attach_vjp` at `autograd.cpp:195` separately enforces per-slot `state->active[i]` before calling `accumulate_grad`).

4. **Does any code write `.grad` without going through `accumulate_grad`?**
   - **No code creates or populates a gradient outside `Variable::accumulate_grad` (`autograd.cpp:109-110`).**
   - Exhaustive list of all other writes to `Variable::grad` in the repository:
     1. `autograd.cpp:282`: `node->grad = NDArray();` (clears consumed intermediate non-leaf gradients during `backward_impl`).
     2. `autograd.cpp:285-287`: `for (auto& s : saved_grads) s.first->grad = s.second;` and `for (auto* node : order) if (node->grad_fn) node->grad = NDArray();` (ENG8H-F2 R-HG5 transactional rollback on exception).
     3. `autograd.cpp:292`: `void Tensor::zero_grad() { v->grad = NDArray(); }`.
   - In Python, `Tensor.grad` is bound via `.def_property_readonly("grad", &grad_of)` (`bindings.cpp:1921`, `:144-147`), so Python cannot assign `t.grad = ...`. (`optim.py:173,198` calls `_C.scale_(p.grad, ...)` in place on an already-defined `p.grad` storage after checking `p.grad is not None`).

---

### Question 2 — R-F2, the running node

1. **Set around every closure call and restored on every exit path:**
   - **Yes.** `node->grad_fn` is invoked only at `autograd.cpp:277` and `autograd.cpp:279`. Both sit inside `if (node->grad.defined()) { RunningNode running(node); ... }` (`autograd.cpp:273-281`), enclosed in `try { RunningNode root(nullptr); ... }` (`autograd.cpp:266-283`). `RunningNode` (`autograd.cpp:53-59`) is non-copyable RAII saving `prev(running_node)` and restoring `running_node = prev` in `~RunningNode()`:
     - **Normal return:** `~RunningNode()` on `running` restores `running_node` to `nullptr` at line `281`; `~RunningNode()` on `root` restores `running_node` to its pre-`backward_impl` value at line `283`.
     - **Exception:** Stack unwinding from `node->grad_fn` (or root seeding) destroys `running` and `root` before entering `catch (...)` (`autograd.cpp:284`), restoring `running_node` (confirmed by probe `checkpoint_exceptions_restore_mode_and_running_node`).
     - **Nested backward (checkpoint replay, `bindings.cpp:227`):** Outer `backward_impl` has `running_node == checkpoint_node`. Inner `replay_out.backward(g)` constructs inner `RunningNode root(nullptr)` (`prev = checkpoint_node`, `running_node = nullptr`), runs inner closures with `RunningNode running(inner_node)`, and on inner exit (normal or exception) `~RunningNode()` on inner `root` restores `running_node = checkpoint_node` before `bindings.cpp:236` calls `inputs[i].v->accumulate_grad(...)`.
     - **Backward started from inside a VJP callback:** On the **same thread**, `CallbackNoGrad` (`autograd.cpp:67-70`, `:175`) engages `callback_grad_mode = false` (and `set_grad_enabled` keeps `callback_grad_mode` engaged). `BackwardLane` at the top of `backward_impl` (`autograd.cpp:225`, `:32-33`) throws `"attach_vjp: re-entrant backward is not supported"` **before** `RunningNode root(nullptr)` at line `267` is reached, so `running_node` is untouched even if the Python VJP catches the `RuntimeError` and continues (confirmed by probe `vjp_reentrant_backward_caught`: `x.grad == [7.0, 8.0]`). On a **different thread**, `running_node` is `thread_local` (`nullptr` there) and `BackwardLane` (`autograd.cpp:35-36`) throws `"backward: only one host dispatch lane is supported"` before line `267`.

2. **Can `running_node` ever point at a freed `Variable` when `accumulate_grad` reads it?**
   - **No.** During `backward_impl`, the caller holds `this->v` (`std::shared_ptr<Variable>`) alive for the entire call (via pybind11's bound `Tensor&` self argument at `bindings.cpp:1985` or stack-local `Tensor replay_out` at `bindings.cpp:226`). Every `Variable*` in `order` is reachable from `this->v` via `Variable::parents` (`std::vector<std::shared_ptr<Variable>>`, `autograd.h:32`), and `Variable::parents` is **never** cleared or mutated anywhere after `Tensor::from_op` (`autograd.cpp:136`). CPython GC (`clear_attached_vjp_gc_ref`, `autograd.cpp:211-213`) only clears `AttachedVjp::callback` when `v.use_count() == 1` and never frees `Variable` or `parents`. On every exit from `backward_impl`, RAII restores `running_node` (`nullptr` at outermost exit) before `this->v` can drop.

3. **Is root seeding outside any running node (R-F4)?**
   - **Yes.** `RunningNode root(nullptr);` (`autograd.cpp:267`) explicitly sets `running_node = nullptr` immediately before `if (seed) v->accumulate_grad(*seed); else v->accumulate_grad(...)` (`autograd.cpp:268-269`). That ensures root seeding bypasses line `102` both for top-level `backward()` (including on a root tensor with `requires_grad=False`, confirmed by probe `rf4_root_seed_frozen`: `y_grad_defined = true` on B and E) and for nested `replay_out.backward(g)` inside `checkpoint` (where `running_node` was `checkpoint_node` prior to line `267`).

---

### Question 3 — R-G1 and R-G2, grad mode

1. **Every read and write thread-local, no global left:**
   - **Yes.** `static std::atomic<bool> g_grad_enabled{true};` is deleted and replaced by `static thread_local bool t_grad_enabled = true;` (`autograd.cpp:15`), alongside `static thread_local std::optional<bool> callback_grad_mode;` (`autograd.cpp:16`). Both have internal (`static`) linkage in `autograd.cpp` and are accessed solely through `grad_enabled()` (`autograd.cpp:17-19`), `set_grad_enabled(bool)` (`autograd.cpp:20-23`), and `CallbackNoGrad` (`autograd.cpp:67-70`). All 24 C++ sites and 7 Python product sites in `ITEM13_ENGINE_TABLES.json` route through `grad_enabled()` / `set_grad_enabled()`. No global grad-mode state remains.

2. **Every new OS thread starts with grad on:**
   - **Yes.** By C++11 `[basic.stc.thread]`, `static thread_local bool t_grad_enabled = true;` and `callback_grad_mode` (`std::nullopt`) initialize to `true` and `std::nullopt` on every new OS thread regardless of the parent thread's `t_grad_enabled` or `callback_grad_mode` (confirmed by `test_eng9a_autograd_state.py`'s `thread_fresh` row, including a thread spawned while main is inside `with tc.no_grad():`).

3. **Inside a VJP callback, `set_grad_enabled` changes only the callback override and preserves the thread's mode:**
   - **Yes.** `CallbackNoGrad` (`autograd.cpp:67-70`, instantiated at `:175`) sets `callback_grad_mode = false`. In C++17, `if (callback_grad_mode)` (`autograd.cpp:21`) tests `callback_grad_mode.has_value()`, which remains `true` even when `*callback_grad_mode == false`. Thus `set_grad_enabled(e)` assigns `callback_grad_mode = e` (keeping `has_value() == true`) without touching `t_grad_enabled`. When the VJP exits (normal return or exception), `~CallbackNoGrad()` calls `callback_grad_mode.reset()`, uncovering the unchanged `t_grad_enabled` whether `t_grad_enabled` was `true` or `false` beforehand (confirmed by probe `vjp_set_true_inside_outer_no_grad`, where `set_grad_enabled(True)` inside a VJP run under outer `with tc.no_grad():` flips mode to `True` inside the VJP and leaves outer mode `False` upon return). Re-entrant `backward()` inside a VJP is refused by `BackwardLane` (`autograd.cpp:32-33`), preventing nested `CallbackNoGrad` clobbering.

4. **Guards restore the calling thread's mode on every path:**
   - **`NoGradGuard` (`tensor_cuda/include/tc/autograd.h:80-84`):** Stack RAII saving `prev(grad_enabled())`, calling `set_grad_enabled(false)`, and calling `set_grad_enabled(prev)` in `~NoGradGuard()` on the same thread on normal exit and exception.
   - **`checkpoint_py` forward (`tensor_cuda/src/bindings.cpp:186-189`):** Uses scoped `NoGradGuard guard;` around `fn(*tensor_args(inputs))`; restores on return or Python exception.
   - **`checkpoint_py` replay (`tensor_cuda/src/bindings.cpp:213-232`):** Saves `bool prev = grad_enabled(); set_grad_enabled(true);` followed only by `noexcept` `py::object replay_obj;` and two contiguous `try { ... } catch (...) { set_grad_enabled(prev); throw; }` blocks covering `bp::Scope`, `fn(...)`, `replay_obj.cast<Tensor>()`, and `replay_out.backward(g)`, then `set_grad_enabled(prev);` at line `232`. Restores on every normal and exception path on the calling thread (confirmed by probe `checkpoint_exceptions_restore_mode_and_running_node`).
   - **`SelfTestGradGuard` (`tensor_cuda/src/bwd_selftest.cpp:33-37`, `:169`):** Member initializer `const bool previous = grad_enabled();` runs before constructor body `set_grad_enabled(true);`, and `~SelfTestGradGuard()` restores `set_grad_enabled(previous);` on every return (`:175`, `:186`) and exception (`:180`).

5. **Python `no_grad` (`tensor_cuda/tensor_cuda/__init__.py:1538-1545`):**
   - **Yes.** `@contextlib.contextmanager def no_grad():` saves `prev = _C.is_grad_enabled()`, calls `_C.set_grad_enabled(False)`, `yield`s inside `try:`, and calls `_C.set_grad_enabled(prev)` in `finally:`. In standard synchronous `with tc.no_grad():` blocks, `__enter__` and `__exit__` run on the same OS thread and pair cleanly. (As in PyTorch, `asyncio` coroutines multiplexing on a single thread share that thread's TLS across `await` points unless scoped per step, as noted in `docs/ENG9_S0_AUTOGRAD_SURVEY.md` §4.4.)

---

### Question 4 — R-F3 and the lean pass

1. **Is the one test change exactly the ruled assertion?**
   - **Yes.** `git diff f934e7061 87dbcca16 -- tensor_cuda/tests/test_eng8h_host_guard.py` changes only line `755` inside `test_f3_op_edge_inactive_at_forward_passes_nothing`:
     `assert g["x"] is None and g["p"] is not None and g["b"] is not None, rec` ->
     `assert g["x"] is None and g["p"] is None and g["b"] is not None, rec`.
   - No other existing test file or assertion was modified.

2. **Does the comment-removal pass change any token of code?**
   - **No.** Lexing `f934e7061` vs `87dbcca16` with C/C++ `//` and `/*...*/` comments stripped (preserving string/char/raw-string literals):
     - `tensor_cuda/include/tc/autograd.h`: **464 tokens vs 464 tokens (`identical=True`)** — zero code token changes.
     - `tensor_cuda/src/autograd.cpp`: **1928 tokens vs 2067 tokens** — the unified diff of comment-stripped lines contains **exclusively** the ENG9-A functional additions/edits (`t_grad_enabled` at `:15,18,22`, `running_node`/`RunningNode`/`edge_active` at `:51-65`, the 1-line guard at `:102`, and `RunningNode root(nullptr)` / `RunningNode running(node)` at `:267,274`), with zero accidental token changes in any comment-removal hunk.

3. **Are the Prior Art code-site citations kept?**
   - **Yes.** Every pre-existing Prior Art code-site citation in `autograd.cpp` is preserved (`:76` on `storage_overlaps`, `:103` on `bp::Scope`, `:132-133` on `from_op` `parent_active`, `:144-147` on `attach_vjp`, `:247` on preflight `Abrahams (1998)`, `:252-253` on `saved_grads` `Abrahams (1998)`), bare order tags (`ENG8H-F3 R-HH2`, `ENG8H-F2 R-HG4`, `ENG8H-F2 R-HG5`) are kept, and the two new ENG9-A mechanisms carry code-site Prior Art citations at `autograd.cpp:13-14` (R-G1, PyTorch `GradMode`, Paszke et al., 2019) and `autograd.cpp:48-50` (R-F1 B / R-F2, PyTorch autograd next edges, `AccumulateGrad`, thread-local current node, `unverified -- lead to check`). (`autograd.h` had no Prior Art comments at `f934e7061`; see `ENG9A-REV1-F03` NIT regarding a stale trailing what-comment kept at `autograd.h:38`.)

---

### Question 5 — Tests

1. **Do the new tests check what their names say?**
   - **Yes**, across both `tensor_cuda/tests/test_eng9a_autograd_state.py` and `tensor_cuda/tests/test_eng9a_verdict_import.py`:
     - `test_frozen_operand_gets_no_gradient` (`:305`) checks 10 frozen-operand cases (`add`, `mul`, `matmul_frozen_b`, `matmul_frozen_a`, `where`, `cat`, `nonleaf_no_grad`, `nonleaf_frozen_inputs`, `nonleaf_setter`, `detach_view`) plus 2 positive trained-alias/view controls (`alias_trained`, `view_trained`), asserting `outcome == "ok"` and exact per-tensor `.grad is not None` maps, with non-zero non-constant arrays (`T()` L19 check at `:38-40`).
     - `test_gradient_needs_active_edge_and_requires_grad_at_backward` (`:311`) checks forward-vs-backward `requires_grad` flips (`flip_frozen_then_unfrozen`, `flip_active_then_frozen`, `flip_nonleaf_active_then_frozen`, `attach_frozen_slot`, `attach_active_then_frozen`, `attach_frozen_then_unfrozen`, `checkpoint_input_frozen_after_forward`).
     - `test_checkpoint_inside_graph_gives_inputs_their_gradients` (`:323`) checks nested checkpoint backward (`fn_calls == 2`, active outer/inner inputs get `.grad`, frozen checkpoint input `d` does not).
     - The 6 thread/VJP tests (`:329-364`) each verify their named grad-mode isolation invariant.
     - `test_gpu_frozen_operand_gets_no_gradient_and_siblings_are_exact` (`:374`) checks exact sibling gradient values on the GPU lane.
     - `test_eng9a_verdict_import.py::test_import` (`:16`) checks `ast.parse` on all `scripts/eng9a_*.py`, verifies `REQUIRED` scripts exist, and imports every non-`PARSE_ONLY` script in a clean `python3 -B -P` child (allowing `eng9a_gpu_step.py` either to refuse with `"not inside a held forge-gpu-run lease"` outside a lease or exit `0` inside a held GPU lease).

2. **Are the barrier rows deterministic (no timing dependence)?**
   - **Yes.** All four multi-threaded rows (`thread_no_grad_cross` `:155-173`, `thread_lost_update` `:174-194`, `thread_checkpoint_forward` `:195-212`, `thread_checkpoint_replay` `:213-240`) enforce strict happens-before ordering via 2-party `threading.Barrier(2, timeout=30)` phases (2 phases for `cross`, `checkpoint_forward`, and `checkpoint_replay` + `entered = threading.Event()` ensuring `observer` enters `no_grad` before `runner` starts `y.backward()`; 3 phases for `lost_update` ordering enter-`no_grad` -> `setter` `set_grad_enabled(False)` -> exit-`no_grad` -> `setter` read). The 30s/60s timeouts act purely as deadlock circuit-breakers and never govern thread interleaving.

3. **Does any test pass trivially, or pass on the base build too when it should fail there?**
   - Nothing passes trivially (stand-in rows skip cleanly only when `not HIDDEN or cc is None or CUDA_INCLUDE is None`, `:276`; GPU rows skip when `HIDDEN`, `:373`).
   - Empirical run of all 25 stand-in scenarios against **Build B (`f934e7061`)** and **Build E (`87dbcca16`)**:
     - **18 of 25 rows FAIL on Build B and PASS on Build E:** `add`, `mul`, `matmul_frozen_b`, `matmul_frozen_a`, `where`, `cat`, `nonleaf_no_grad`, `nonleaf_frozen_inputs`, `nonleaf_setter`, `detach_view`, `flip_frozen_then_unfrozen`, `flip_active_then_frozen`, `flip_nonleaf_active_then_frozen`, `attach_active_then_frozen`, `thread_no_grad_cross`, `thread_lost_update`, `thread_checkpoint_forward`, `thread_checkpoint_replay`, and `thread_fresh` (`in_no_grad: False` on B vs `True` on E) — **19 of 25 failing on B**!
     - **6 of 25 rows PASS on both Build B and Build E:**
       - 5 are intentional positive/regression/mutant controls: `alias_trained` and `view_trained` (positive controls ensuring trained aliases/views still get `.grad`), `attach_frozen_slot` and `attach_frozen_then_unfrozen` (contract-preservation controls for `attach_vjp`'s existing forward-time `state->active` check), `checkpoint_nested` (GA3 / mutant `mA2` control ensuring `RunningNode` is restored after nested `backward_impl`), and `callback_no_grad_inside_vjp` (Amendment A1 / mutant `mA5` kill row ensuring `set_grad_enabled` inside a VJP does not overwrite `t_grad_enabled`).
       - **1 row (`checkpoint_input_frozen_after_forward`, `:150-154,301`) passes on Build B too** because `checkpoint_py` (`bindings.cpp:209,235`) already checked live `inputs[i].requires_grad()`, while the mirror row `checkpoint_input_frozen_then_unfrozen` (which **fails** on Build B with `a.grad` defined and **passes** on Build E) was omitted — filed as **`ENG9A-REV1-F02` (MINOR)**.

4. **Is the stand-in faithful for the calls these tests use?**
   - **Yes.** `tensor_cuda/tests/support/eng8h_fakert.c` intercepts `cudaMalloc*`/`cudaFree*` with real `malloc`/`free` host buffers, executes `cudaMemcpy*`/`cudaMemset*` on those buffers, tracks per-thread `g_dev` and CUDA error slots (`g_slot`), records `cudaLaunchKernel`, and stubs cuBLAS handle/config/GEMM calls (`cublasCreate_v2`, `cublasGetStream_v2` -> `cudaStreamLegacy`, `cublasSetMathMode`/`cublasGetMathMode`, `cublasSetAtomicsMode`/`cublasGetAtomicsMode`, `cublasGetPointerMode_v2` -> `CUBLAS_POINTER_MODE_HOST`, `cublasSetWorkspace_v2`, `cublasGemmEx`, `cublasGemmStridedBatchedEx`) matching `BackwardGemm::run`'s strict configuration check (`ops.cpp:756-760`). None of the ops in `test_eng9a_autograd_state.py` (`add`, `mul`, `matmul`, `where`, `cat`, `sum`, `reshape`, `detach`, `attach_vjp`, `checkpoint`) performs a device-to-host value readback for control flow, and every assertion in the stand-in rows inspects host-side autograd metadata (`grad is not None`, `requires_grad`, `is_grad_enabled()`, `fn_calls`).

---

### Question 6 — Consumers (grep-only audit of Voice, GRAPA, GRM)

**Result:** **No consumer loses a gradient on any trained operand (0 BLOCKING issues).**

1. **Voice (`/mnt/ForgeRealm/Project-Voice/engine`):**
   - **How trained tensors are built:**
     - Selected initializer views: `_weight_views` (`engine/kokoro_tc/grad.py:228-244`) takes fp32 cached weights `w = model._w[name]` (which remain frozen, `requires_grad=False`), creates `view = w.detach()` (`grad.py:238`, a fresh leaf `Variable` via `Tensor::make(a.data(), false)` aliasing `w`'s `Storage`), sets `view.requires_grad = True` (`grad.py:241`), and substitutes `view` into the forward graph (`grad.py:221-223`, `:305`), including passing `*unique.values()` explicitly into `tc.checkpoint(run, x, s, *unique.values())` (`grad.py:225`).
     - Style vector `s_d`: `s = tc.tensor(a, requires_grad=tc.is_grad_enabled())` (`grad.py:284`, or caller-supplied `tc.Tensor`), passed explicitly as `s` in `tc.checkpoint(run, x, s, ...)` (`grad.py:225`).
     - Intervention operands: caller-created `tc.tensor(..., requires_grad=True)` leaves (`grad.py:288-289`, `tests/test_intervene.py:508,656,812`), also passed in `*unique.values()` to `tc.checkpoint` (`grad.py:225`).
     - Custom VJP: `attach_tail_vjp` (`engine/kokoro_tc/tail_vjp.py:202-217`) calls `tc.attach_vjp(value, [x, post_w, post_b], vjp, name=name)`, listing all three differentiated inputs directly in `inputs`; `tc_signal` conv/norm/pad/upsample layers likewise pass `(x, w, b)`, `(x, *affine)`, or `(x,)` directly to `tc.attach_vjp`.
   - **Effect of ENG9-A:** Every trained view, `s_d`, and intervention leaf has `requires_grad=True` at forward and backward and is a direct parent of every op / `attach_vjp` / `checkpoint` node consuming it. Unselected cached weights `model._w[*]` no longer accumulate stale `.grad` buffers; in `wave_with_grad` (`grad.py:276`, `:299`), `prior = [(w.requires_grad, w.grad is not None) for w in weights]` is checked against `(w.grad is not None) != had_grad` at the end of `wave_with_grad` (before `backward()` runs at `grad.py:470`), and after `backward()` `w.grad` now stays `None` across calls, so `had_grad` is consistently `False` on both sides. `grad.py:217` (`if tc.is_grad_enabled():` replay counter) runs on the same thread as `checkpoint` replay and is unaffected by R-G1/R-G4.

2. **GRAPA (`/mnt/ForgeRealm/GRAPA-Native-LLM`):**
   - **How trained tensors are built:** Model parameters are constructed via `tensor_cuda.nn` (`grapa/model.py:16`, `grapa/model_mla.py:17`, `grapa/attention.py:24`, `grapa/attention_mla.py:31`), where `nn.parameter` (`tensor_cuda/tensor_cuda/nn.py:19-20`) creates `tc.tensor(..., requires_grad=True)` leaves auto-registered in `Module._params` (`nn.py:31-32`) and passed to `AdamW(model.parameters(), ...)` (`grapa/train.py:1067`, `grapa/checkpoint.py:53`). Frozen tables (`grapa/codebooks.py:15,21`) have `requires_grad=False` and auto-register in `_buffers`.
   - **Closure & checkpoint reachability:** In `grapa/model_mla.py:101-103` and `grapa/fwd_precision.py:462`, block checkpointing calls `h = tc.checkpoint(run, h)`, passing `h` as the explicit input while `block`'s trained parameters are captured in `run`. During `checkpoint_py` backward replay (`bindings.cpp:226-227`), `replay_out = fn(*replay_inputs)` records fresh inner op nodes whose direct parents are `block`'s `requires_grad=True` parameter `Variable`s, and `replay_out.backward(g)` sets `RunningNode running(inner_node)` for each inner op, so every block parameter is an active direct parent of `running_node` and receives its full gradient (confirmed by probe `checkpoint_captured_param`). Gradient clipping/norms (`grapa/grad_clip.py:31,55`, `grapa/grad_norm.py:83,118`, `grapa/tripwire.py:326,348`) iterate `model.parameters()` only.

3. **GRM (`/mnt/ForgeRealm/GraftRepository/core` and `/mnt/ForgeRealm/GraftRepository/scribe`):**
   - **How trained tensors are built:** All modules under `/mnt/ForgeRealm/GraftRepository/core/` (`minicpm3_tc.py`, `gpt_oss20b_tc.py`, `qwen3_1p7b_tc.py`, `gemma4_tc.py`, `deepseek_v2_lite_tc.py`, `qwen38_tc.py`, `qwen35_tc.py`, `mistral7b_tc.py`, `graft_arena.py`, `graft_repository.py`) construct weights via `tc.tensor(...)` with default `requires_grad=False` and run inference under `with tc.no_grad():`. Training in GRM lives in `scribe` (`scribe/student.py:19` using `tensor_cuda.nn`, optimized via `AdamW(student.parameters(), ...)` in `scribe/train.py:22` and `scribe/run_func.py:36`).
   - **Closure reachability & effect of ENG9-A:** In `scribe/functional.py:111-129`, student outputs pass through the frozen reader LLM (whose weights have `requires_grad=False`) to `loss.backward()` (`:117`). Active edges connect `loss` through the reader's activations back to `self.st.parameters()` (`requires_grad=True`), which are direct active parents of their consuming ops and retain full gradients (`:122-123`). Meanwhile, the frozen reader weights (`requires_grad=False`) stop accumulating unused `.grad` buffers, saving device memory.

---

### Question 7 — New defects anywhere in the diff

- **Checked for:** missing/wrong gradients, thread data races on TLS or `Variable`, use-after-free on `running_node`, exception-unwind leaks of `running_node` or `t_grad_enabled` or `callback_grad_mode`, re-entrant backward corruption, root-seeding regressions, and unintended behavior changes outside `R-F1..R-F4` / `R-G1..R-G4`.
- **Result:** No BLOCKING or MAJOR defects found. The only new code defect found in the diff is **`ENG9A-REV1-F01` (MINOR)** at `tensor_cuda/src/autograd.cpp:102`: mid-backward `.requires_grad` mutation from inside a Python `attach_vjp` (or `checkpoint` replay) callback can desynchronize `accumulate_grad`'s live `this->requires_grad` check from `backward_impl`'s entry-time `visited`/`order` set. No race or use-after-free exists on `t_grad_enabled`, `callback_grad_mode`, or `running_node`.

---

## 3. Probe Commands and Outputs

All commands were executed with `TMPDIR=/tmp/eng9arev1_scratch`, `CUDA_VISIBLE_DEVICES=99` (for all probes/tests), `PYTHONDONTWRITEBYTECODE=1`, `nice -n 19`, and `timeout`. Before the first probe, the L58 census was taken; no probe imported any file with a `CUDA_VISIBLE_DEVICES` hit (`tensor_cuda/tensor_cuda` had `0` hits; `tensor_cuda/tests/test_eng9a_verdict_import.py` had `0` hits).

### Command 1 — L58 `CUDA_VISIBLE_DEVICES` census (exit code `0`)
```
TMPDIR=/tmp/eng9arev1_scratch nice -n 19 timeout 60s /usr/bin/grep -rn "CUDA_VISIBLE_DEVICES" /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tensor_cuda /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tests
```
- **Exit code:** `0`
- **Output summary:** `0` hits in `tensor_cuda/tensor_cuda`; `56` hits across 22 files in `tensor_cuda/tests` (including `test_eng9a_autograd_state.py:25` and `test_eng8h_host_guard.py:26`; `0` hits in `test_eng9a_verdict_import.py`).

### Command 2 — Comment-stripped C++ token comparison & module sha256 check (exit code `0`)
```
TMPDIR=/tmp/eng9arev1_scratch PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s python3 -B -P -c '<comment-stripping tokenizer over f934e7061 vs 87dbcca16>' && TMPDIR=/tmp/eng9arev1_scratch nice -n 19 timeout 60s sha256sum /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/build-eng9a/E/module/*.so /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/build-eng9a/B/module/*.so
```
- **Exit code:** `0`
- **Key output:**
  ```
  === tensor_cuda/include/tc/autograd.h ===
  base tokens: 464, head tokens: 464, identical=True
  === tensor_cuda/src/autograd.cpp ===
  base tokens: 1928, head tokens: 2067, identical=False
  [diff contains exclusively t_grad_enabled, running_node/RunningNode/edge_active, accumulate_grad line 102, and RunningNode root/running in backward_impl]
  993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c  .../build-eng9a/E/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
  227d57a567b148a9ba10fbc75dd8de38e98f6fb4a928a9d7011cbee96a4388c3  .../build-eng9a/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
  ```

### Command 3 — Single-node test `test_eng9a_verdict_import.py::test_import` (exit code `0`)
*(Note: the first invocation bundled `rev1_probes.py` before subpackage `tensor_cuda/quantization/` was copied into `/tmp/eng9arev1_scratch/pkg_{B,E}`; `pytest` on `test_import` ran in that command and exited `0`, and `rev1_probes.py` was re-run cleanly in Command 4.)*
```
TMPDIR=/tmp/eng9arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 180s python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9arev1_scratch/pytest_tmp /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tests/test_eng9a_verdict_import.py::test_import
```
- **Exit code:** `0`
- **Output:** `. [100%] / 1 passed in 3.30s`

### Command 4 — CPU & stand-in probe battery on Build B vs Build E (exit code `0`)
```
TMPDIR=/tmp/eng9arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 180s python3 -B -P /tmp/eng9arev1_scratch/rev1_probes.py
```
- **Exit code:** `0`
- **Key outputs (`B` -> `E`):**
  - `import_no_preload` (no `LD_PRELOAD`, `CUDA_VISIBLE_DEVICES=99`): `B: exit 0, grad_enabled=true` | `E: exit 0, grad_enabled=true`
  - `rf4_root_seed_frozen`: `B: y_grad_defined=true` | `E: y_grad_defined=true`
  - `add_frozen`: `B: {a: true, b: true}` | `E: {a: false, b: true}`
  - `mul_frozen`: `B: {a: true, b: true}` | `E: {a: false, b: true}`
  - `matmul_frozen_b`: `B: {a: true, b: true}` | `E: {a: true, b: false}`
  - `matmul_frozen_a`: `B: {a: true, b: true}` | `E: {a: false, b: true}`
  - `where_frozen`: `B: {c: false, x: true, y: true}` | `E: {c: false, x: false, y: true}`
  - `cat_frozen`: `B: {a: true, b: true, c: true}` | `E: {a: false, b: true, c: true}`
  - `nonleaf_no_grad`: `B: {a: false, b: true, c: true}` | `E: {a: false, b: true, c: false}`
  - `flip_frozen_then_unfrozen`: `B: {a: true, b: true}` | `E: {a: false, b: true}`
  - `flip_active_then_frozen`: `B: {a: true, b: true}` | `E: {a: false, b: true}`
  - `flip_nonleaf_active_then_frozen`: `B: {x: false, p: true, b: true}` | `E: {x: false, p: false, b: true}`
  - `attach_active_then_frozen`: `B: {a: true, b: true}` | `E: {a: false, b: true}`
  - `checkpoint_input_frozen_after_forward`: `B: {a: false, b: true}` | `E: {a: false, b: true}`
  - `checkpoint_input_frozen_then_unfrozen`: `B: {a: true, b: true}` | `E: {a: false, b: true}` (`ENG9A-REV1-F02`)
  - `checkpoint_captured_param`: `B: {x: true, w: true}` | `E: {x: true, w: true}`
  - `vjp_set_true_inside_outer_no_grad`: `E: {outer_before_bwd: false, vjp_entry: false, vjp_after_set_true: true, outer_after_bwd: false, outer_after_with: true}`
  - `vjp_reentrant_backward_caught`: `E: {reentrant: "attach_vjp: re-entrant backward is not supported", x_grad: [7.0, 8.0]}`
  - `checkpoint_exceptions_restore_mode_and_running_node`: `E: {mode_after_replay_exc_in_no_grad: false, mode_after_with: true, subsequent_b_grad: true}`
  - `thread_barriers`: `B: {cross_no_grad_observer: false}` | `E: {cross_no_grad_observer: true}`
  - `mid_bwd_nonleaf_thawed_in_vjp`: `E: {p_is_nonleaf_grad_defined: true, x_grad_defined: false, b_grad_defined: true}` (`ENG9A-REV1-F01`)

### Command 5 — Host-tensor exact-value probe for mid-backward `requires_grad` flip (`ENG9A-REV1-F01`, exit code `0`)
```
TMPDIR=/tmp/eng9arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s python3 -B -P -c '<mid-backward thaw/freeze host-tensor probe on pkg_B and pkg_E>'
```
- **Exit code:** `0`
- **Output:**
  ```json
  {
    "B": {
      "exit": 1,
      "out": null,
      "stderr": "... RuntimeError: accumulate_grad: grad must be a CUDA tensor (got host storage)\n"
    },
    "E": {
      "exit": 0,
      "out": {
        "thaw_mid_bwd": { "a_rg_after": true, "a_grad": [1.0, 2.0] },
        "freeze_mid_bwd": { "a_rg_after": false, "a_grad": [10.0, 20.0] }
      },
      "stderr": ""
    }
  }
  ```

### Command 6 — Remaining 13 stand-in test scenarios on Build B vs Build E (exit code `0`)
```
TMPDIR=/tmp/eng9arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 LD_PRELOAD=/tmp/eng9arev1_scratch/eng8h_fakert.so nice -n 19 timeout 120s python3 -B -P -c '<remaining 13 test_eng9a_autograd_state.py stand-in rows on pkg_B and pkg_E>'
```
- **Exit code:** `0`
- **Key outputs (`B` -> `E`):**
  - `nonleaf_frozen_inputs`: `B: {a: false, b: true, c: true}` | `E: {a: false, b: true, c: false}`
  - `nonleaf_setter`: `B: {x: false, p: true, b: true}` | `E: {x: false, p: false, b: true}`
  - `detach_view`: `B: {x: false, d: true, b: true}` | `E: {x: false, d: false, b: true}`
  - `alias_trained`: `B: {a: true}` | `E: {a: true}`
  - `view_trained`: `B: {x: true, p: false, b: true}` | `E: {x: true, p: false, b: true}`
  - `attach_frozen_slot`: `B: {a: false, b: true}` | `E: {a: false, b: true}`
  - `attach_frozen_then_unfrozen`: `B: {a: false, b: true}` | `E: {a: false, b: true}`
  - `checkpoint_nested`: `B: {a: true, d: false, c: true}` | `E: {a: true, d: false, c: true}`
  - `thread_lost_update`: `B: {own: false, after: true}` | `E: {own: false, after: false}`
  - `thread_checkpoint_forward`: `B: {obs: false, out_rg: true}` | `E: {obs: true, out_rg: true}`
  - `thread_checkpoint_replay`: `B: {obs: true}` | `E: {obs: false}`
  - `thread_fresh`: `B: {plain: true, in_no_grad: false}` | `E: {plain: true, in_no_grad: true}`
  - `callback_no_grad_inside_vjp`: `B: {in: false, after_blk: false, after_vjp: true}` | `E: {in: false, after_blk: false, after_vjp: true}`

### Checks not run (by rule)
- **GPU tests and staged GPU lines (`GA3` GPU rows, `GA5`, `GA6`, `compute-sanitizer`, `forge-gpu-run`):** Not run — prohibited by order (`read-only; no GPU`).
- **Pytest invocation directly on `test_eng9a_autograd_state.py` or `test_eng8h_host_guard.py`:** Not invoked via `pytest` because both files appear in the L58 `CUDA_VISIBLE_DEVICES` grep census (`:25` and `:26`), and L58 specifies `Guard: no probe imports a file with a hit`; their child cases were instead verified through standalone probes importing only `tensor_cuda` (`0` L58 hits) under `CUDA_VISIBLE_DEVICES=99`.

---

## 4. Files Read

### Shared standing rules
- `/mnt/Shared/HOUSE_RULES.md`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/AGENTS.md`

### Worktree files read (`tensor_fork_apa_wt_s0y`)
- `orders/ENG9A_AUTOGRAD_FROZEN_AND_GRADMODE.md`
- `orders/ENG9A_A1_MA5_KILL_ROW.md`
- `docs/ENG9_S0_AUTOGRAD_SURVEY.md`
- `artifacts/eng9_s0a/ITEM12_CLOSURE_CENSUS.json`
- `artifacts/eng9_s0a/ITEM13_ENGINE_TABLES.json`
- `tensor_cuda/include/tc/autograd.h` (at `87dbcca16` and `git show f934e7061:...`)
- `tensor_cuda/src/autograd.cpp` (at `87dbcca16` and `git show f934e7061:...`)
- `tensor_cuda/src/ops.cpp`
- `tensor_cuda/src/bindings.cpp` (lines 1–300, 1890–2010, 2740–2820, 3035–3080)
- `tensor_cuda/src/bwd_selftest.cpp`
- `tensor_cuda/tensor_cuda/__init__.py` (lines 1450–1580)
- `tensor_cuda/tensor_cuda/nn.py` (lines 1–90)
- `tc_signal/tc_signal/__init__.py` (lines 50–180)
- `tc_signal/tc_signal/_norms.py` (lines 50–140)
- `tc_signal/tc_signal/_small.py` (lines 35–140)
- `tensor_cuda/tests/test_eng8h_host_guard.py` (lines 480–910)
- `tensor_cuda/tests/test_eng9a_autograd_state.py`
- `tensor_cuda/tests/test_eng9a_verdict_import.py`
- `tensor_cuda/tests/test_bwd_r1_review.py` (lines 1–50, 135–185; read only, not imported)
- `tensor_cuda/tests/support/eng8h_fakert.c`
- `scripts/eng9a_gpu_step.py`
- Binary modules loaded in scratch copies: `tensor_cuda/build-eng9a/E/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` and `tensor_cuda/build-eng9a/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`

### Consumer roots (grep only; no direct file reads)
- `/mnt/ForgeRealm/Project-Voice/engine` (`kokoro_tc/grad.py`, `kokoro_tc/tail_vjp.py`, `kokoro_tc/model.py`, `kokoro_tc/tests/*`)
- `/mnt/ForgeRealm/GRAPA-Native-LLM` (`grapa/train.py`, `grapa/model_mla.py`, `grapa/fwd_precision.py`, `grapa/grad_clip.py`, `grapa/grad_norm.py`, `grapa/tripwire.py`, `grapa/codebooks.py`, `grapa/checkpoint.py`, `grapa/attention*.py`, `grapa/model.py`)
- `/mnt/ForgeRealm/GraftRepository/core` and `/mnt/ForgeRealm/GraftRepository/scribe` (`core/*_tc.py`, `core/graft_arena.py`, `core/graft_repository.py`, `scribe/train.py`, `scribe/functional.py`, `scribe/student.py`, `scribe/checkpoint.py`, `scribe/run_func.py`)

### Excluded files check
- None of `artifacts/eng9a/REPORT.md`, `LEDGER*`, `CHANGELOG.md`, or `logs/` was read.

### Scratch left in `/tmp` (exempt, listed per House Rules §3)
- `/tmp/eng9arev1_scratch/` (`eng8h_fakert.so`, `pkg_B/`, `pkg_E/`, `pytest_tmp/`, `rev1_probes.py`, `probe_results.json`)

---

## 5. Prior Art

- This read-only review introduces no product algorithm, data structure, or optimization.
- Verification techniques used in our CPU probes reuse:
  1. **Differential baseline-vs-candidate testing** (`Build B` vs `Build E` on identical probe inputs): McKeeman (1998), *"Differential Testing for Software"*, Digital Technical Journal (taken: paired A/B oracle comparison across builds; unverified — lead to check: `"McKeeman 1998 Differential Testing for Software"`).
  2. **LD_PRELOAD CUDA/cuBLAS runtime stand-in:** this repository's `tensor_cuda/tests/support/eng8h_fakert.c` (ENG8-S0 / ENG8-A / ENG8-H).
  3. **Comment-stripped token equivalence check:** House Rules §3 & §8 (`2026-11-28`, parse/token identity with comments stripped). No other prior art known to me.
