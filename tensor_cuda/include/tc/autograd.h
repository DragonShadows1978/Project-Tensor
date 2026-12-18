// autograd.h: reverse-mode automatic differentiation.
//
// Mirrors the reference Python design (each op output stores a `_backward`
// closure and its parents), but with a cycle-free ownership model:
//
//   * A Variable owns its data/grad NDArrays, a list of parent Variables
//     (shared_ptr, forming a DAG: outputs -> inputs), and a grad_fn closure.
//   * grad_fn takes the output gradient as an argument (it does NOT capture the
//     output Variable), so closures only ever capture inputs / saved tensors.
//     That keeps the graph an acyclic shared_ptr DAG with no leaks.
//   * Tensor is a thin value-semantics handle around shared_ptr<Variable>.

#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "tc/core.h"

namespace tc {

struct Variable;
struct AttachedVjp;
using VarPtr = std::shared_ptr<Variable>;

// grad_fn receives the gradient flowing into this node's output.
using GradFn = std::function<void(const NDArray& grad_out)>;
// Undefined NDArrays represent frozen slots and structural zeros.
using VjpFn = std::function<std::vector<NDArray>(const NDArray&, const std::vector<bool>&)>;

struct Variable {
  struct TerrainDensityCacheEntry {
    NDArray field;
    uint64_t source_revision = std::numeric_limits<uint64_t>::max();
  };

  NDArray data;
  NDArray grad;                 // accumulated; undefined until first contribution
  bool requires_grad = false;
  GradFn grad_fn;               // null for leaves
  std::vector<VarPtr> parents;  // inputs that this node depends on
  std::vector<bool> parent_active;  // ENG8H-F3 R-HH2
  std::shared_ptr<AttachedVjp> attached_vjp;
  const char* op = "leaf";
  // Render-only derived state.  Entries are level-specific so an A/B switch
  // does not rebuild either field; Storage::revision invalidates both after a
  // source mutation.  Mutable because terrain_render is logically const with
  // respect to the material tensor's public value.
  mutable TerrainDensityCacheEntry terrain_density_cache[2];

  void accumulate_grad(const NDArray& g);  // grad += unbroadcast(g, data.shape)
};

class Tensor {
 public:
  VarPtr v;

  Tensor() = default;
  explicit Tensor(VarPtr v) : v(std::move(v)) {}

  static Tensor make(NDArray data, bool requires_grad);
  // Build an op output with its backward closure and parents.
  static Tensor from_op(NDArray data, std::vector<Tensor> parents,
                        const char* op, GradFn grad_fn);
  static Tensor attach_vjp(const Tensor& value, const std::vector<Tensor>& inputs,
                           VjpFn vjp, std::string name, void* callback_gc_ref = nullptr);
  // Borrowed GC edge, available only when this wrapper owns the native node.
  void* attached_vjp_gc_ref() const noexcept;
  void clear_attached_vjp_gc_ref() noexcept;

  // accessors
  const NDArray& data() const { return v->data; }
  NDArray& data() { return v->data; }
  const NDArray& grad() const { return v->grad; }
  bool requires_grad() const { return v->requires_grad; }
  void set_requires_grad(bool r) { v->requires_grad = r; }
  const Shape& shape() const { return v->data.shape; }
  int ndim() const { return v->data.ndim(); }
  DType dtype() const { return v->data.dtype; }
  Device device() const { return v->data.device; }
  bool defined() const { return v != nullptr; }

  void backward();                 // seed grad = ones, run engine
  void backward(const NDArray& seed);
  void zero_grad();

 private:
  void backward_impl(const NDArray* seed);
};

// Global no_grad flag (mirrors is_grad_enabled / no_grad).
bool grad_enabled();
void set_grad_enabled(bool enabled);

struct NoGradGuard {
  bool prev;
  NoGradGuard() : prev(grad_enabled()) { set_grad_enabled(false); }
  ~NoGradGuard() { set_grad_enabled(prev); }
};

}  // namespace tc
