# ENG9A-REV2: Narrow Confirm Review of ENG9A-F1 (`ad0920d45..06bb2a16f -- tensor_cuda`)

**Verdict:** **ALL 3 REV1 FINDINGS FIXED (`ENG9A-REV1-F01`: FIXED, `ENG9A-REV1-F02`: FIXED, `ENG9A-REV1-F03`: FIXED). 0 NEW FINDINGS (`0` BLOCKING, `0` MAJOR, `0` MINOR, `0` NIT).**

- **Reviewed diff:** `git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y diff ad0920d45 06bb2a16f -- tensor_cuda` (identical to `HEAD` `8186d6293` under `tensor_cuda`)
- **Seat:** Gemini Carbon (High) via `agy` (narrow confirm review; read-only outside `artifacts/eng9a_rev2/` and `/tmp/eng9arev2_scratch/`; CPU-only, `CUDA_VISIBLE_DEVICES=99`, no GPU)
- **Modules probed (loaded from `/tmp/eng9arev2_scratch/pkg_{B,E,F}`):**
  - Build B (`tensor_cuda/build-eng9a/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`): sha256 `227d57a567b148a9ba10fbc75dd8de38e98f6fb4a928a9d7011cbee96a4388c3`
  - Build E (`tensor_cuda/build-eng9a/E/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`): sha256 `993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c`
  - Build F (`tensor_cuda/build-eng9a-f1/F/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`): sha256 `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`
- **Scope & limits of proof:** Static source audit of `ad0920d45..06bb2a16f -- tensor_cuda` against `artifacts/eng9a_rev1/findings.json`, `orders/ENG9A_F1_REV1_FIXES.md` (`R-F5` to `R-F8`), and `orders/ENG9A_F1_A1_CHECKPOINT_SNAPSHOT.md` (`A1-1` to `A1-6`); comment-stripped C++ and Python token-equivalence checks; single-node pytest runs on `test_eng9a_f1_verdict_import.py`; and CPU-only differential probes (pure host tensors + `tests/support/eng8h_fakert.c` `LD_PRELOAD` stand-in) under `CUDA_VISIBLE_DEVICES=99` across Builds B, E, and F. Under the stand-in, device kernels are stubbed, so stand-in probes verify control flow, refusal/exception paths, and `.grad` definedness (`is None` vs `is not None`), while exact numerical values on CPU are verified via single-accumulation host-tensor probes; GPU lines (lead-run in T29, PASS) and ENG9-A outside the fix diff were out of scope by rule.

---

## 1. REV1 Finding Statuses

| REV1 Finding | Ruling | Status | Evidence |
|---|---|---|---|
| `ENG9A-REV1-F01` (MINOR) | `R-F5` + `A1-1..A1-4` | **FIXED** | `autograd.cpp:64-74,101-103,121,286` introduces `thread_local const std::unordered_set<Variable*>* running_backward = nullptr`, RAII `RunningBackward snapshot(&visited)` in `Tensor::backward_impl`, and `in_running_backward(const Variable*)` (`autograd.h:75`), replacing the live `requires_grad` check in `Variable::accumulate_grad` (`autograd.cpp:121`) and at both `checkpoint_py` sites (`bindings.cpp:210,235`). Re-running REV1-F01's producing paths on Build F (`6220d493…`) under `CUDA_VISIBLE_DEVICES=99`: (1a) `rev1_f01_host_thaw_mid_bwd` changes from `a_grad == [1.0, 2.0]` on Build E to `a_grad is None` (`b_grad == [1.0, 1.0]`) on Build F; (1b) `rev1_f01_host_freeze_mid_bwd` changes from silent partial `a_grad == [10.0, 20.0]` on Build E to entering `accumulate_grad` on both branches on Build F (hitting host 2nd-accumulation guard as on Build B, while single-branch host rows `f1_h_vjp_freeze_single_branch` and `f1_h_ckpt_freeze_single_branch` change from `None` on Build E to `[10.0, 20.0]` on Build F and stand-in `f1_s_leaf_freeze_three_branch` exits `0` with `a.grad` defined); (2) `rev1_f01_standin_nonleaf_thaw` changes from `grad == {x: False, p: True, b: True}` on Build E to `{x: False, p: False, b: True}` on Build F. |
| `ENG9A-REV1-F02` (MINOR) | `R-F6` | **FIXED** | `test_eng9a_autograd_state.py:149-154,317` adds `checkpoint_input_frozen_then_unfrozen` (`a` frozen at `tc.checkpoint` forward, unfrozen before backward with active zero-grad branch `z` so `a.v` enters `running_backward` and exercises `edge_active(running_node, this)` at `bindings.cpp:236`, expecting `{"a": False, "b": True}`). Stand-in probe `f02_mirror_with_active_branch` (and bare `f02_mirror_bare`, matching GPU row `mirror` at `test_eng9a_f1_snapshot.py:256-263`) gives `{"a": True, "b": True}` on Build B (**FAILS** assertion) and `{"a": False, "b": True}` on Build F (**PASSES**). |
| `ENG9A-REV1-F03` (NIT) | `R-F7` | **FIXED** | `autograd.h` removes only the stale/what comments (4 standalone comment lines and 5 trailing inline comments, including `// grad += unbroadcast(g, data.shape)`), preserving the order tag `// ENG8H-F3 R-HH2` at `autograd.h:31` (`autograd.h` had no Prior Art citations; C++ comment-stripped token count excluding the 9-token `A1-1` declaration `bool in_running_backward(const Variable* v);` at `:75` is `541` vs `541`, `equal=True`). `test_eng9a_autograd_state.py:1-3` cuts the module docstring to one line and preserves the `CHESS, Musuvathi et al., 2008` Prior Art citation verbatim in `# Prior art:` comments (`2153` vs `2153` code tokens outside the docstring and new `R-F6` row, `equal=True`). |

---

## 2. New Findings by Severity

- **BLOCKING:** None (`0`).
- **MAJOR:** None (`0`).
- **MINOR:** None (`0`).
- **NIT:** None (`0`).

---

## 3. Answers to Questions 1 to 5

### Question 1 — F01 under R-F5

1. **Every route that adds a gradient uses the entry snapshot of the running `backward_impl`:**
   - **Yes.** As established in REV1 and re-verified via full-source grep over `tensor_cuda/src` and `tensor_cuda/include`, the only code in the engine that writes a gradient is `Variable::accumulate_grad` (`tensor_cuda/src/autograd.cpp:120-130`).
   - At `autograd.cpp:247-264`, `Tensor::backward_impl` computes `std::unordered_set<Variable*> visited` from the root `v.get()` and all ancestors reachable via edges with `parent_active[i] == true` (fixed at forward in `Tensor::from_op`, `autograd.cpp:158`) and `p->requires_grad == true` at the entry of `backward_impl`.
   - Inside `try { ... }`, `RunningBackward snapshot(&visited);` (`autograd.cpp:286`) binds `running_backward` (`autograd.cpp:64`) to `&visited` before root seeding (`:287-289`) and closure dispatch (`:290-303`).
   - Every closure invocation runs under `RunningNode running(node);` (`autograd.cpp:294`, `running_node != nullptr`), so `Variable::accumulate_grad` (`autograd.cpp:121`) enforces:
     `if (running_node && !(edge_active(running_node, this) && in_running_backward(this))) return;`
     where `in_running_backward(this)` (`autograd.cpp:101-103`) tests `running_backward && running_backward->count(const_cast<Variable*>(v))`. (Root seeding runs under `RunningNode root(nullptr);` at `:287`, preserving `R-F4`.)
   - At `checkpoint_py`'s two sites (`tensor_cuda/src/bindings.cpp:210` and `:235`), `t.requires_grad()` / `inputs[i].requires_grad()` are replaced by `in_running_backward(t.v.get())` and `in_running_backward(inputs[i].v.get())`, matching `A1-3`. When an input was frozen at `checkpoint` forward (`parent_active[i] == false`) and later unfrozen and included in `visited` through another active branch `z`, `inputs[i].v->accumulate_grad(...)` at `bindings.cpp:236` still runs with `running_node == checkpoint_node` and returns early at `autograd.cpp:121` because `edge_active(checkpoint_node, inputs[i].v)` is `false`.

2. **Nested backward calls and exit-path restoration:**
   - **Checkpoint replay (`bindings.cpp:227`, `replay_out.backward(g)`) and any auxiliary backward inside `fn` during replay:** `RunningBackward` (`autograd.cpp:66-74`) saves `prev(running_backward)` on construction and restores `running_backward = prev` in `~RunningBackward()`. Thus the nested `backward_impl` installs its own `&inner_visited` for the duration of the inner traversal (governing tensors captured by `fn` per `R-F5` and `A1-3`), and restores the outer `&visited` on both normal return and exception unwind before `bindings.cpp:235` executes. Confirmed on Build F by `f1_h_nested_snapshot` (`a: [10.0, 20.0], w: [3.0, 4.0], b: [1.0, 1.0]`), `adv_double_nested_checkpoint_host` (3 stacked `RunningBackward` frames: `a: [10.0, 20.0], w1: [3.0, 4.0], w2: [30.0, 40.0]`), and `adv_aux_backward_inside_checkpoint_replay_host` (`a: [10.0, 20.0]` after both a normal and a throwing auxiliary `.backward()` inside `fn`).
   - **Backward started inside a VJP callback (`autograd.cpp:197`, `CallbackNoGrad`):** `BackwardLane lane;` at the top of `backward_impl` (`autograd.cpp:245`, `:31-32`) sees `callback_grad_mode` engaged and throws `"attach_vjp: re-entrant backward is not supported"` **before** `RunningBackward snapshot(&visited)` at line `286` is reached. If the Python callback catches the `RuntimeError` and continues, `running_backward` is untouched (`adv_reentrant_vjp_backward_caught_host`: `a_grad == [10.0, 20.0], b_grad == [1.0, 1.0]`).

3. **REV1-F01 producing paths re-run on Build F (`6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`, CPU, `CUDA_VISIBLE_DEVICES=99`):**
   - **Path (1a) `rev1_f01_host_thaw_mid_bwd` (leaf frozen before `backward()`, thawed in `n_flip` between `n_hi` and `n_lo`):**
     - Build E: `outcome="ok"`, `a_rg_after=True`, `a_grad=[1.0, 2.0]`, `b_grad=[1.0, 1.0]` (partial leaf gradient).
     - Build F: `outcome="ok"`, `a_rg_after=True`, `a_grad=None`, `b_grad=[1.0, 1.0]`.
   - **Path (1b) `rev1_f01_host_freeze_mid_bwd` (leaf trainable at `backward()`, frozen in `n_flip` between `n_hi` and `n_lo`):**
     - Build E: `outcome="ok"`, `a_rg_after=False`, `a_grad=[10.0, 20.0]`, `b_grad=[1.0, 1.0]` (`n_lo` skipped -> silent partial gradient).
     - Build F: `n_hi` accumulates `[10.0, 20.0]` and `n_lo` also passes `in_running_backward(a)` and enters `accumulate_grad`, raising `RuntimeError: accumulate_grad: grad must be a CUDA tensor (got host storage)` (identical to Build B). On single-branch host rows (`f1_h_vjp_freeze_single_branch` and `f1_h_ckpt_freeze_single_branch`), Build E gives `a_grad=None` while Build F gives `a_grad=[10.0, 20.0]`; on stand-in 3-branch/2-branch rows (`f1_s_leaf_freeze_three_branch` and `f1_s_ckpt_freeze_two_branch`), Build F exits `0` with `grad={"a": True, "b": True}`.
   - **Path (2) `rev1_f01_standin_nonleaf_thaw` (non-leaf `p = x * 2.0` frozen before `(y1 + y2).backward()` and thawed inside `y2`'s VJP):**
     - Build E: `outcome="ok"`, `grad={"x": False, "p": True, "b": True}` (permanent `.grad` retained on excluded non-leaf `p`).
     - Build F: `outcome="ok"`, `grad={"x": False, "p": False, "b": True}` (`p.grad` is `None`).

---

### Question 2 — Lifetime of `running_backward`

**Answer:** **No.** `running_backward` can never be read after the owning `backward_impl` call returns or throws, nor can any `Variable*` key inside `*running_backward` dangle or suffer ABA reuse while that call is running.

- **Scope & destruction order (`autograd.cpp:247,285-310`):** `visited` is a local `std::unordered_set<Variable*>` in `backward_impl`'s outer block (`:247`), populated at `:250-264` and never mutated thereafter. `RunningBackward snapshot(&visited)` is declared inside the inner `try { ... }` block (`:286`). On normal completion (`:303`), `~RunningNode()` (`:287`) and `~RunningBackward()` (`:286`, `:71`) run at the closing brace of `try`, restoring `running_backward = prev` (`nullptr` for an outermost call, `&outer_visited` for a nested call) **before** `backward_impl` reaches `:310` where `visited` is destroyed. On any exception thrown inside `try` (`:286-303`), C++ stack unwinding destroys `running`, `root`, and `snapshot` **before** entering `catch (...)` (`:304-309`), so `running_backward` is already restored to `prev` before `saved_grads` rollback runs and before `visited` is destroyed on rethrow.
- **Element lifetime (no ABA reuse inside `visited`):** The caller holds `this->v` (`std::shared_ptr<Variable>`) alive throughout `backward_impl` (`bindings.cpp:1987` pybind11 `Tensor&` self wrapper; `bindings.cpp:226-227` stack local `Tensor replay_out`). Every `Variable*` in `visited` is reachable from `this->v` through `Variable::parents` (`std::vector<std::shared_ptr<Variable>>`, `autograd.h:30`), which is never cleared or mutated after `Tensor::from_op` (`autograd.cpp:157`). Every `Variable` in `visited` therefore maintains `use_count() >= 1` until after `backward_impl` exits.
- **Callbacks, destructors, and subsequent backwards on the same thread:**
  - *Callbacks:* VJP callbacks (`autograd.cpp:209`) and `checkpoint_py` replay (`bindings.cpp:219`) execute strictly inside `node->grad_fn(node->grad)` (`:297,299`) while `visited` is live on the stack. Same-thread re-entrant `backward()` inside a VJP is rejected at `autograd.cpp:245` (`BackwardLane`) before `:286`; cross-thread `backward()` uses distinct `thread_local` storage (`nullptr`) and is rejected by `backward_lane.test_and_set()` at `:34-35` before `:286`.
  - *Destructors:* When `AttachedVjp::take_callback()` (`autograd.cpp:198`) releases a Python VJP closure at the end of the lambda (`:222`), `CallbackNoGrad` (`:197`, constructed before `callback`) is still active and `visited` is still live (`adv_destructor_during_and_after_backward_host` confirms a `__del__` attempting `u.backward()` mid-backward is refused by `BackwardLane` without disturbing `running_backward`). Destructors running during `saved_grads` cleanup (`:305-307`), function-scope teardown (`:310`), or post-return Python GC see `running_backward == nullptr` (or the enclosing active `backward_impl`'s live `visited`). Neither `~Variable`, `~NDArray`, nor `~Storage` calls `in_running_backward` or `accumulate_grad`.
  - *Later backward on the same thread:* Starts with `running_backward == nullptr`, constructs its own fresh `visited`, and observes any `requires_grad` mutations performed during the previous backward (`adv_next_backward_takes_effect_host` and `adv_exception_unwind_and_subsequent_backward_standin`).

---

### Question 3 — F02 under R-F6

**Answer:** **Yes to both.**

- **Tests what R-F6 says:** In `tensor_cuda/tests/test_eng9a_autograd_state.py:149-154` and `FLIPS` at `:317`, `checkpoint_input_frozen_then_unfrozen` creates `a = T(A3)` (`requires_grad=False`) and `b = T(B3, True)` (`requires_grad=True`), runs `y = tc.checkpoint(lambda x, w: x * w, a, b)` while `a` is frozen (`y.v->parent_active == {false, true}`), sets `a.requires_grad = True` before backward, attaches a zero-contribution active branch `z = tc.attach_vjp(T(C3), [a], lambda dy, need: (None,), name="eng9a")` (so `a.v` enters `running_backward` and forces `checkpoint_py:235-236` to call `a.v->accumulate_grad(...)`, thereby testing `edge_active(running_node, this)` and killing mutant `mF3`), runs `(y + z).sum().backward()`, and asserts `rec["grad"] == {"a": False, "b": True}` (`a.grad is None`, `b.grad is not None`). The bare single-branch variant without `z` (`y.sum().backward()`) is also present in `tensor_cuda/tests/test_eng9a_f1_snapshot.py:256-263` (`mirror`).
- **Fails on Build B:** Confirmed empirically under `CUDA_VISIBLE_DEVICES=99` + `eng8h_fakert.so` (`f02_mirror_with_active_branch` and `f02_mirror_bare`):
  - **Build B (`227d57a5…`):** `outcome="ok"`, `grad={"a": True, "b": True}` -> **FAILS** the test assertion `want == {"a": False, "b": True}` (`a.grad` leaks on Build B).
  - **Build E (`993b2a06…`) and Build F (`6220d493…`):** `outcome="ok"`, `grad={"a": False, "b": True}` -> **PASSES**.

---

### Question 4 — F03 under R-F7

**Answer:** **Yes.**

- **`tensor_cuda/include/tc/autograd.h`:** All 9 removed/shortened comment sites (`ad0920d45` lines `17`, `19`, `29`, `31`, `32`, `38`, `49`, `54`, `69`) were pure standalone or trailing what-comments (including the stale `// grad += unbroadcast(g, data.shape)`). Removing the one `A1-1` declaration added at `autograd.h:75` (`bool in_running_backward(const Variable* v);`), the comment-stripped C++ token stream of `autograd.h` is **541 tokens at `ad0920d45` vs 541 tokens at `06bb2a16f` (`equal=True`)**. The order tag `// ENG8H-F3 R-HH2` (`autograd.h:31`) and `// namespace tc` (`:83`) are preserved (`autograd.h` had no Prior Art citations at `ad0920d45`).
- **`tensor_cuda/tests/test_eng9a_autograd_state.py`:** Lines `1-13` at `ad0920d45` (multi-paragraph docstring) were replaced by a single-line docstring at line `1` (`"""ENG9-A rows: gradients of frozen and flipped operands, and per-thread grad mode."""`) plus `# Prior art:` lines `2-3` keeping the `LD_PRELOAD` and `CHESS, Musuvathi et al., 2008` citation verbatim. Excluding the docstring token and the added `R-F6` row (`:149-154`, `:317`), Python `tokenize` yields **2153 vs 2153 code tokens (`equal=True`)**.
- **Other touched files:** `autograd.cpp` removes zero comments, preserves all prior order tags and Prior Art citations, and annotates the new `R-F5` mechanism at `autograd.cpp:61-63` (`// ENG9A-F1 R-F5. Prior art: PyTorch's engine ...`). `bindings.cpp` changes only lines `210` and `235` (`A1-1`). Both new test files (`test_eng9a_f1_snapshot.py:1-3`, `test_eng9a_f1_verdict_import.py:1-2`) use a one-line docstring plus `# Prior art:` annotation and zero extraneous comments.

---

### Question 5 — New defects in the fix diff

**Answer:** **None found (`0` BLOCKING, `0` MAJOR, `0` MINOR, `0` NIT).**

Checked across all 6 files in `git diff ad0920d45 06bb2a16f -- tensor_cuda`:
- **Wrong or missing gradients:** None. `in_running_backward` matches `visited` (`autograd.cpp:247-264`), which contains `v.get()` plus every ancestor reachable via forward-active edges whose `requires_grad` was `true` at `backward_impl` entry. Combining `edge_active(running_node, this) && in_running_backward(this)` at `autograd.cpp:121` enforces both forward-edge activity on the specific accumulating edge (preventing diamond-graph leaks when `a` is inactive on `y = checkpoint(...)` and active on `z`, verified by `f1_s_mirror_also_used` and `f02_mirror_with_active_branch`) and entry-time `requires_grad` snapshot membership (verified across VJP self-flip, 2-branch/3-branch leaf freeze/thaw, non-leaf freeze/thaw, and 1-level/2-level nested checkpoints).
- **Data races:** None. `running_backward` is `thread_local` (`autograd.cpp:64`), pointing solely to the calling thread's stack-local `visited`, while concurrent host backward dispatch across threads remains serialized by `std::atomic_flag backward_lane` (`autograd.cpp:25,34`).
- **Use-after-free / exception-safety defects:** None (see Question 2; verified under uncaught nested replay exceptions and mid-backward/post-backward Python `__del__` destructors).
- **Behaviour outside R-F5 to R-F8 / Amendment A1:** None. `git diff 06bb2a16f HEAD -- tensor_cuda` is empty; `bindings.cpp` changes exclusively the two `A1-1` lines (`:210`, `:235`); `R-F8` concerns the GF7 GPU consumer verdict scripts outside `tensor_cuda` (lead-run in T29, PASS).

---

## 4. Probe Commands and Exit Codes

All commands ran with `TMPDIR=/tmp/eng9arev2_scratch`, `CUDA_VISIBLE_DEVICES=99`, `nice -n 19`, and `timeout` (`<= 180s`). Per L58, the `CUDA_VISIBLE_DEVICES` census was taken before any probe, and no probe or pytest command imported a file with an L58 hit (`tensor_cuda/tensor_cuda`: `0` hits; `test_eng9a_f1_verdict_import.py`: `0` hits; `test_eng9a_autograd_state.py:18` and `test_eng9a_f1_snapshot.py:18` had hits and were not imported via pytest).

1. **Preflight & L58 `CUDA_VISIBLE_DEVICES` census** — **exit code `0`**
   ```
   nice -n 19 timeout 120 bash -c 'mkdir -p /tmp/eng9arev2_scratch && export TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 && echo "=== L58 CENSUS ===" && grep -rn "CUDA_VISIBLE_DEVICES" /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tensor_cuda /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tests || true'
   ```
2. **Fix diff & HEAD parity check** — **exit code `0`**
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120 git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y diff ad0920d45 06bb2a16f -- tensor_cuda
   ```
3. **Module sha256 verification, scratch package setup & `eng8h_fakert.so` build** — **exit code `0`**
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120 bash -c 'set -euo pipefail; WT=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y; SCR=/tmp/eng9arev2_scratch; for arm in B E F; do mkdir -p "$SCR/pkg_${arm}/tensor_cuda/quantization"; cp "$WT"/tensor_cuda/tensor_cuda/*.py "$SCR/pkg_${arm}/tensor_cuda/"; cp "$WT"/tensor_cuda/tensor_cuda/quantization/*.py "$SCR/pkg_${arm}/tensor_cuda/quantization/"; done; cp "$WT/tensor_cuda/build-eng9a/B/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so" "$SCR/pkg_B/tensor_cuda/"; cp "$WT/tensor_cuda/build-eng9a/E/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so" "$SCR/pkg_E/tensor_cuda/"; cp "$WT/tensor_cuda/build-eng9a-f1/F/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so" "$SCR/pkg_F/tensor_cuda/"; sha256sum "$SCR"/pkg_{B,E,F}/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so; gcc -O1 -fPIC -shared -I/usr/local/cuda-12.6/include -o "$SCR/eng8h_fakert.so" "$WT/tensor_cuda/tests/support/eng8h_fakert.c"'
   ```
4. **R-F7 comment-stripped C++ & Python token-equivalence check (`ad0920d45` vs `06bb2a16f`)** — **exit code `0`**
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120 python3 -B -P -c '<comment-stripping C++ and Python token comparison on autograd.h and test_eng9a_autograd_state.py>'
   ```
5. **Single-node test `test_eng9a_f1_verdict_import.py::test_import`** — **exit code `0`** (`1 passed in 2.30s`)
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/eng9arev2_scratch/pkg_F nice -n 19 timeout 180 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9arev2_scratch/pytest_t1 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tests/test_eng9a_f1_verdict_import.py::test_import
   ```
6. **Single-node test `test_eng9a_f1_verdict_import.py::test_step_checks_the_lease_before_anything_else`** — **exit code `0`** (`1 passed in 0.19s`)
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/eng9arev2_scratch/pkg_F nice -n 19 timeout 180 python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9arev2_scratch/pytest_t2 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/tests/test_eng9a_f1_verdict_import.py::test_step_checks_the_lease_before_anything_else
   ```
7. **CPU & stand-in probe battery on Builds B, E, and F (`rev2_probes.py`)** — **exit code `0`**
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 180 python3 -B -P /tmp/eng9arev2_scratch/rev2_probes.py
   ```
8. **Part-2 multi-backward & doubly-nested checkpoint host probes (`rev2_probes_part2.py`)** — **exit code `0`**
   ```
   TMPDIR=/tmp/eng9arev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60 python3 -B -P /tmp/eng9arev2_scratch/rev2_probes_part2.py
   ```

### Checks not run (by rule)
- **GPU tests and staged GPU lines (`ga3_F`, `ga6_voice_F`, `ga6_grapa_F`, `gpu_F`, `forge-gpu-run`, `compute-sanitizer`):** Not run — prohibited by order (`read-only; no GPU`; lead-run in T29, PASS).
- **Direct pytest invocation on `test_eng9a_autograd_state.py` or `test_eng9a_f1_snapshot.py`:** Not run via `pytest` because both files hit the L58 `CUDA_VISIBLE_DEVICES` census (`:18` in each) and L58 specifies `Guard: no probe imports a file with a hit`; all new and modified rows were executed directly through `/tmp/eng9arev2_scratch/rev2_probes.py` importing only `tensor_cuda` (`0` L58 hits).

### Excluded files & scratch inventory
- **Excluded files check:** None of `artifacts/eng9a_f1/REPORT.md`, `LEDGER*`, `CHANGELOG.md`, or `logs/` was read.
- **Worktree deliverables written:** `artifacts/eng9a_rev2/REPORT.md`, `artifacts/eng9a_rev2/findings.json`.
- **Scratch left in `/tmp/eng9arev2_scratch/` (no deletes performed):** `eng8h_fakert.so`, `pkg_B/`, `pkg_E/`, `pkg_F/`, `pytest_t1/`, `pytest_t2/`, `rev2_probes.py`, `rev2_probes_part2.py`, `probe_results.json`, `probe_results_part2.json`.

---

## 5. Prior art

- This read-only confirm review introduces no product algorithm, selection rule, data structure, or optimization.
- Verification methods used in our probes rely on:
  1. **Differential testing across baseline/prior/fix builds (`B` vs `E` vs `F`):** McKeeman (1998), *"Differential Testing for Software"*, Digital Technical Journal (taken: identical probe inputs compared across engine builds; unverified — lead to check: `"McKeeman 1998 Differential Testing for Software"`).
  2. **`LD_PRELOAD` CUDA/cuBLAS runtime stand-in:** this repository's `tensor_cuda/tests/support/eng8h_fakert.c` (ENG8-S0 / ENG8-A / ENG8-H).
  3. **Comment-stripped lexer equivalence:** House Rules §3 & §8 (`2026-11-28`, token identity with comments stripped). No other prior art known to me.
