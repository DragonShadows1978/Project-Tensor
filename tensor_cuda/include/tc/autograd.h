#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "tc/core.h"

namespace tc {

struct Variable;
struct AttachedVjp;
using VarPtr = std::shared_ptr<Variable>;

using GradFn = std::function<void(const NDArray& grad_out)>;
using VjpFn = std::function<std::vector<NDArray>(const NDArray&, const std::vector<bool>&)>;

struct SavedSlot {
  enum class Kind : uint8_t { Input, Output, Aux };
  Kind kind = Kind::Input;
  int index = 0;
  const char* name = "";
  NDArray data;
  uint64_t readers = 0;
  uint64_t revision = 0;

  std::string label() const;
};
using SavedSlots = std::vector<SavedSlot>;

SavedSlot saved_input(int index, NDArray data, std::initializer_list<int> readers);
SavedSlot saved_output(NDArray data, std::initializer_list<int> readers);
SavedSlot saved_aux(const char* name, NDArray data, std::initializer_list<int> readers);

struct Variable {
  struct TerrainDensityCacheEntry {
    NDArray field;
    uint64_t source_revision = std::numeric_limits<uint64_t>::max();
  };

  NDArray data;
  NDArray grad;
  bool requires_grad = false;
  GradFn grad_fn;
  std::vector<VarPtr> parents;
  std::vector<bool> parent_active;  // ENG8H-F3 R-HH2
  SavedSlots saved;
  std::shared_ptr<AttachedVjp> attached_vjp;
  const char* op = "leaf";
  mutable TerrainDensityCacheEntry terrain_density_cache[2];

  void accumulate_grad(const NDArray& g);
};

class Tensor {
 public:
  VarPtr v;

  Tensor() = default;
  explicit Tensor(VarPtr v) : v(std::move(v)) {}

  static Tensor make(NDArray data, bool requires_grad);
  static Tensor from_op(NDArray data, std::vector<Tensor> parents,
                        const char* op, GradFn grad_fn, SavedSlots saved = {});
  static Tensor attach_vjp(const Tensor& value, const std::vector<Tensor>& inputs,
                           VjpFn vjp, std::string name, void* callback_gc_ref = nullptr);
  void* attached_vjp_gc_ref() const noexcept;
  void clear_attached_vjp_gc_ref() noexcept;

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

  void backward();
  void backward(const NDArray& seed);
  void zero_grad();

 private:
  void backward_impl(const NDArray* seed);
};

bool grad_enabled();
void set_grad_enabled(bool enabled);
bool in_running_backward(const Variable* v);

struct NoGradGuard {
  bool prev;
  NoGradGuard() : prev(grad_enabled()) { set_grad_enabled(false); }
  ~NoGradGuard() { set_grad_enabled(prev); }
};

}  // namespace tc
