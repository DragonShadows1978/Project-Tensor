#include "tc/autograd.h"
#include "tc/bp_op_timing.h"

#include <atomic>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tc {

// ENG9-A R-G1. Prior art: PyTorch GradMode (Paszke et al., 2019), a thread-local mode that starts enabled on every
// thread (taken); ours: the VJP callback override kept on top of it.
static thread_local bool t_grad_enabled = true;
static thread_local std::optional<bool> callback_grad_mode;
bool grad_enabled() {
  return callback_grad_mode.value_or(t_grad_enabled);
}
void set_grad_enabled(bool e) {
  if (callback_grad_mode) callback_grad_mode = e;
  else t_grad_enabled = e;
}

namespace {
std::atomic_flag backward_lane = ATOMIC_FLAG_INIT;
thread_local bool backward_in_progress = false;

struct BackwardLane {
  const bool outermost = !backward_in_progress;
  BackwardLane() {
    if (callback_grad_mode)
      throw std::runtime_error("attach_vjp: re-entrant backward is not supported");
    if (outermost) {
      if (backward_lane.test_and_set())
        throw std::runtime_error("backward: only one host dispatch lane is supported");
      backward_in_progress = true;
    }
  }
  ~BackwardLane() {
    if (outermost) {
      backward_in_progress = false;
      backward_lane.clear();
    }
  }
};

// ENG9-A R-F1 B, R-F2. Prior art: PyTorch autograd (Paszke et al., 2019): next edges fixed at forward, AccumulateGrad
// returning early for a leaf that no longer requires grad, and the engine's thread-local current node (taken; all
// unverified -- lead to check); ours: one edge-and-requires_grad test at accumulate_grad for every closure.
thread_local const Variable* running_node = nullptr;

struct RunningNode {
  const Variable* prev;
  explicit RunningNode(const Variable* node) : prev(running_node) { running_node = node; }
  ~RunningNode() { running_node = prev; }
  RunningNode(const RunningNode&) = delete;
  RunningNode& operator=(const RunningNode&) = delete;
};

// ENG9A-F1 R-F5. Prior art: PyTorch's engine fixes per backward call which nodes run (GraphTask exec_info) and keeps
// the current GraphTask thread-local, saved and restored around reentrant backward (taken; unverified -- lead to
// check); ours: the traversal's entry set as the accumulate_grad filter.
thread_local const std::unordered_set<Variable*>* running_backward = nullptr;

struct RunningBackward {
  const std::unordered_set<Variable*>* prev;
  explicit RunningBackward(const std::unordered_set<Variable*>* set) : prev(running_backward) {
    running_backward = set;
  }
  ~RunningBackward() { running_backward = prev; }
  RunningBackward(const RunningBackward&) = delete;
  RunningBackward& operator=(const RunningBackward&) = delete;
};

bool edge_active(const Variable* node, const Variable* target) {
  for (size_t i = 0; i < node->parents.size(); ++i)
    if (node->parents[i].get() == target && node->parent_active[i]) return true;
  return false;
}

struct CallbackNoGrad {
  CallbackNoGrad() { callback_grad_mode = false; }
  ~CallbackNoGrad() { callback_grad_mode.reset(); }
};

bool same_device(Device a, Device b) {
  return a.type == b.type && a.index == b.index;
}

// No specific prior art known to me for this TensorCUDA check.
bool storage_overlaps(const Storage& a, const Storage& b) {
  if (&a == &b) return true;
  if (!a.ptr || !b.ptr || !a.nbytes || !b.nbytes) return false;
  const auto ap = reinterpret_cast<uintptr_t>(a.ptr);
  const auto bp = reinterpret_cast<uintptr_t>(b.ptr);
  return ap <= bp ? bp - ap < a.nbytes : ap - bp < b.nbytes;
}
}  // namespace

bool in_running_backward(const Variable* v) {
  return running_backward && running_backward->count(const_cast<Variable*>(v));
}

struct AttachedVjp {
  std::string name;
  VjpFn callback;
  void* callback_gc_ref = nullptr;
  std::vector<bool> active;
  std::vector<uint64_t> revisions;
  uint64_t value_revision;

  std::string prefix() const { return "attach_vjp(" + name + "): "; }
  VjpFn take_callback() noexcept {
    callback_gc_ref = nullptr;
    return std::exchange(callback, {});
  }
};

void Variable::accumulate_grad(const NDArray& g) {
  if (running_node && !(edge_active(running_node, this) && in_running_backward(this))) return;
  // Prior art: CUDA event scopes / gprof exclusive accounting (see header).
  bp::Scope scope(bp::enabled ? (op == "leaf" ? "dense_leaf_gradient_accumulation"
                                                   : "intermediate_gradient_accumulation") : "");
  DeferredStorageCheck pending("accumulate_grad", {{"grad", &grad}, {"g", &g}},  // ENG8H-F2 R-HG4
                               grad.defined() && grad.numel() > 0);
  NDArray gr = reduce_to(g, data.shape);
  if (!grad.defined()) grad = gr;
  else grad = ew_binary(grad, gr, /*add=*/0);
}

Tensor Tensor::make(NDArray data, bool requires_grad) {
  auto v = std::make_shared<Variable>();
  v->data = std::move(data);
  v->requires_grad = requires_grad;
  v->op = "leaf";
  return Tensor(v);
}

namespace {
uint64_t reader_mask(std::initializer_list<int> readers) {
  uint64_t mask = 0;
  for (int r : readers) {
    if (r < 0 || r >= 64) throw std::invalid_argument("saved slot: reader index out of range");
    mask |= uint64_t{1} << r;
  }
  return mask;
}

SavedSlot make_slot(SavedSlot::Kind kind, int index, const char* name, NDArray data,
                    std::initializer_list<int> readers) {
  SavedSlot s;
  s.kind = kind;
  s.index = index;
  s.name = name;
  s.data = std::move(data);
  s.readers = reader_mask(readers);
  return s;
}

// ENG9-C R-S1, R-S2, R-S9. Prior art: PyTorch's SavedVariable (Paszke et al., 2019) records the tensor's version at
// save and refuses at unpack when the shared version counter moved (taken: version at save, compare at use, counter
// shared by views, per-op saved sets); ours: Storage::revision as the counter, the slots passed to from_op, one check
// in backward_impl before the closure runs (unverified -- lead to check: "SavedVariable unpack version_counter").
void check_saved(const Variable& node) {
  for (const auto& s : node.saved) {
    const uint64_t now = s.data.revision();
    if (now != s.revision)
      throw std::runtime_error(std::string(node.op) + " backward: saved tensor " + s.label() +
                               " was modified in place after the forward (revision " + std::to_string(s.revision) +
                               ", now " + std::to_string(now) + ")");
  }
}
}  // namespace

std::string SavedSlot::label() const {
  switch (kind) {
    case Kind::Input: return "input " + std::to_string(index);
    case Kind::Output: return "output";
    default: return std::string("aux ") + name;
  }
}

SavedSlot saved_input(int index, NDArray data, std::initializer_list<int> readers) {
  return make_slot(SavedSlot::Kind::Input, index, "", std::move(data), readers);
}

SavedSlot saved_output(NDArray data, std::initializer_list<int> readers) {
  return make_slot(SavedSlot::Kind::Output, 0, "", std::move(data), readers);
}

SavedSlot saved_aux(const char* name, NDArray data, std::initializer_list<int> readers) {
  return make_slot(SavedSlot::Kind::Aux, 0, name, std::move(data), readers);
}

Tensor Tensor::from_op(NDArray data, std::vector<Tensor> parents,
                       const char* op, GradFn grad_fn, SavedSlots saved) {
  bool req = false;
  if (grad_enabled())
    for (auto& p : parents) if (p.v && p.v->requires_grad) { req = true; break; }

  auto v = std::make_shared<Variable>();
  v->data = std::move(data);
  v->requires_grad = req;
  v->op = op;
  if (req) {
    // ENG8H-F3 R-HH2. Prior art: PyTorch autograd fixes a node's next edges at forward (collect_next_edges;
    // unverified -- lead to check).
    for (auto& p : parents)
      if (p.v) {
        v->parents.push_back(p.v);  // ENG8H-F2 R-HG5
        v->parent_active.push_back(p.v->requires_grad);  // ENG8H-F3 R-HH2
      }
    // ENG9-C R-S7. Prior art: PyTorch's generated autograd code saves an input only when another input's gradient
    // needs it (unverified -- lead to check: "autograd codegen should_compute_output SavedVariable"); ours: the
    // reader mask tested against the parents active at the forward.
    uint64_t active = 0;
    for (size_t i = 0; i < parents.size() && i < 64; ++i)
      if (parents[i].v && parents[i].v->requires_grad) active |= uint64_t{1} << i;
    v->saved.reserve(saved.size());
    for (auto& s : saved)
      if (s.readers & active) {
        s.revision = s.data.revision();
        v->saved.push_back(std::move(s));
      }
    v->grad_fn = std::move(grad_fn);
  }
  return Tensor(v);
}

// Prior art: Linnainmaa (1970) reverse accumulation, PyTorch autograd.Function
// (2019) and JAX custom_vjp (Bradbury et al., 2018) custom reverse rules and
// saved state. Ours: explicit saved slots, Storage revisions and one-shot
// callback ownership on the existing TensorCUDA DAG.
Tensor Tensor::attach_vjp(const Tensor& value, const std::vector<Tensor>& inputs,
                          VjpFn vjp, std::string name, void* callback_gc_ref) {
  auto state = std::make_shared<AttachedVjp>();
  state->name = std::move(name);
  if (!value.defined() || !value.data().defined() || value.requires_grad() ||
      value.v->grad_fn || value.grad().defined())
    throw std::invalid_argument(state->prefix() + "value must be a fresh detached output");

  bool any_active = false;
  for (const auto& input : inputs) {
    const auto slot = state->active.size();
    if (!input.defined() || !input.data().defined() || !same_device(input.device(), value.device()))
      throw std::invalid_argument(state->prefix() + "input slot " + std::to_string(slot) +
                                  " must be defined on the value's device");
    if (storage_overlaps(*input.data().storage, *value.data().storage))
      throw std::invalid_argument(state->prefix() + "value must have storage separate from its inputs");
    state->active.push_back(input.requires_grad());
    state->revisions.push_back(input.data().revision());
    any_active |= input.requires_grad();
  }
  if (!grad_enabled() || !any_active) return value;

  state->callback = std::move(vjp);
  state->callback_gc_ref = callback_gc_ref;
  state->value_revision = value.data().revision();
  auto result = from_op(value.data(), inputs, state->name.c_str(),
      [state, inputs, saved_value = value.data()](const NDArray& dy) {
        CallbackNoGrad no_grad;
        auto callback = state->take_callback();
        if (!callback)
          throw std::runtime_error(state->prefix() + "callback already consumed");
        auto check_revisions = [&] {
          for (size_t i = 0; i < inputs.size(); ++i)
            if (inputs[i].data().revision() != state->revisions[i])
              throw std::runtime_error(state->prefix() + "saved input slot " + std::to_string(i) +
                                       " was modified after attachment");
          if (saved_value.revision() != state->value_revision)
            throw std::runtime_error(state->prefix() + "saved value was modified after attachment");
        };
        check_revisions();
        auto grads = callback(dy, state->active);
        if (grads.size() != inputs.size())
          throw std::invalid_argument(state->prefix() + "wrong gradient count");
        for (size_t i = 0; i < inputs.size(); ++i) {
          const auto& g = grads[i];
          if (!g.defined()) continue;
          const auto slot = state->prefix() + "gradient slot " + std::to_string(i) + ": ";
          if (!state->active[i]) throw std::invalid_argument(slot + "frozen input needs None");
          if (g.shape != inputs[i].shape()) throw std::invalid_argument(slot + "shape mismatch");
          if (g.dtype != inputs[i].dtype()) throw std::invalid_argument(slot + "dtype mismatch");
          if (!same_device(g.device, inputs[i].device())) throw std::invalid_argument(slot + "device mismatch");
        }
        check_revisions();
        for (size_t i = 0; i < inputs.size(); ++i)
          if (grads[i].defined()) inputs[i].v->accumulate_grad(grads[i]);
      });
  if (result.v->grad_fn) result.v->attached_vjp = std::move(state);
  return result;
}

void* Tensor::attached_vjp_gc_ref() const noexcept {
  return v && v.use_count() == 1 && v->attached_vjp
      ? v->attached_vjp->callback_gc_ref : nullptr;
}

void Tensor::clear_attached_vjp_gc_ref() noexcept {
  if (attached_vjp_gc_ref()) v->attached_vjp->take_callback();
}

void Tensor::backward() {
  backward_impl(nullptr);
}

void Tensor::backward(const NDArray& seed) {
  backward_impl(&seed);
}

void Tensor::backward_impl(const NDArray* seed) {
  BackwardLane lane;
  std::vector<Variable*> order;
  std::unordered_set<Variable*> visited;
  std::vector<std::pair<Variable*, size_t>> stack;
  stack.push_back({v.get(), 0});
  visited.insert(v.get());
  while (!stack.empty()) {
    auto& top = stack.back();
    if (top.second < top.first->parents.size()) {
      Variable* p = top.first->parents[top.second].get();
      top.second++;
      if (p && top.first->parent_active[top.second - 1] && p->requires_grad && !visited.count(p)) {
        visited.insert(p);
        stack.push_back({p, 0});
      }
    } else {
      order.push_back(top.first);
      stack.pop_back();
    }
  }

  // Prior art: Abrahams (1998), exception safety.
  for (const auto* node : order)
    if (node->attached_vjp && !node->attached_vjp->callback)
      throw std::runtime_error(node->attached_vjp->prefix() + "callback already consumed");

  // ENG8H-F2 R-HG5. Prior art: exception safety, the strong guarantee (Abrahams, 1998); snapshot and restore on
  // unwind. Ours: the snapshot set.
  std::vector<std::pair<Variable*, NDArray>> saved_grads;
  {
    std::unordered_set<Variable*> reached{v.get()};
    std::vector<Variable*> todo{v.get()};
    while (!todo.empty()) {
      Variable* node = todo.back();
      todo.pop_back();
      if (!node->grad_fn || !visited.count(node)) saved_grads.emplace_back(node, node->grad);
      for (const auto& p : node->parents)
        if (p && reached.insert(p.get()).second) todo.push_back(p.get());
    }
  }
  try {
    RunningBackward snapshot(&visited);
    RunningNode root(nullptr);
    if (seed) v->accumulate_grad(*seed);
    else v->accumulate_grad(NDArray::full(v->data.shape, 1.0, v->data.dtype, v->data.device));
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
      Variable* node = *it;
      if (!node->grad_fn) continue;
      if (node->grad.defined()) {
        check_saved(*node);
        RunningNode running(node);
        if (bp::enabled) {
          bp::Scope scope(std::string("vjp:") + node->op);
          node->grad_fn(node->grad);
        } else {
          node->grad_fn(node->grad);
        }
      }
      node->grad = NDArray();
    }
  } catch (...) {
    for (auto& s : saved_grads) s.first->grad = s.second;
    for (auto* node : order)
      if (node->grad_fn) node->grad = NDArray();
    throw;
  }
}

void Tensor::zero_grad() { v->grad = NDArray(); }

}  // namespace tc
