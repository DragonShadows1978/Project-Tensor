// ops.cpp: differentiable ops. Forward builds an NDArray result; the grad_fn
// implements the vector-Jacobian product, pushing gradients into the inputs.
//
// Closure capture rule (keeps the autograd graph acyclic): capture INPUT
// Tensors (to call accumulate_grad) and any saved-forward NDArrays by value —
// NEVER the output Tensor.

#include "tc/ops.h"
#include "tc/bp_op_timing.h"

#include <cublas_v2.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tc {
// BP-KERNEL-2 explicit engine control; default a does not capture saved O.
// Prior art: Project-Tensor opt-in variant dispatch (2026), taken; ours:
// capture dispatch choice per forward graph so replay uses the selected arm.
static thread_local std::string bk2_variant = "a";
void bp_kernel_2_set_variant(const std::string& v) {
  if (v!="a" && v!="b" && v!="d" && v!="f" && v!="f_pass_a" && v!="g1" && v!="g2")
    throw std::runtime_error("BP-KERNEL-2: invalid training variant");
  bk2_variant=v;
}
std::string bp_kernel_2_get_variant() { return bk2_variant; }
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_variant(
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    float, bool, const std::string&);
// Prior art: BP-KERNEL-2 (2026) thread-local opt-in dispatch, taken; independent forward switch ours.
static thread_local std::string bk4_variant="a";
void bp_kernel_4_set_variant(const std::string& v) {
  if(v!="a" && v!="h")throw std::runtime_error("BP-KERNEL-4: expected a/h");
  bk4_variant=v;
}
std::string bp_kernel_4_get_variant(){return bk4_variant;}
std::tuple<NDArray,NDArray,NDArray> apa_selective_fwd_train_variant(
    const NDArray&,const NDArray&,const NDArray&,const NDArray&,float,float,bool,const std::string&);
namespace ops {

// NDArray-level helpers used inside backward closures.
static NDArray nadd(const NDArray& a, const NDArray& b) { return ew_binary(a, b, 0); }
static NDArray nsub(const NDArray& a, const NDArray& b) { return ew_binary(a, b, 1); }
static NDArray nmul(const NDArray& a, const NDArray& b) { return ew_binary(a, b, 2); }
static NDArray ndiv(const NDArray& a, const NDArray& b) { return ew_binary(a, b, 3); }
static NDArray nmuls(const NDArray& a, double s) { return ew_scalar(a, s, 2, false); }
static NDArray nadds(const NDArray& a, double s) { return ew_scalar(a, s, 0, false); }
static NDArray nsubsl(double s, const NDArray& a) { return ew_scalar(a, s, 1, true); }  // s - a

// ------------------------------------------------------------- arithmetic
Tensor add(const Tensor& a, const Tensor& b) {
  NDArray out = ew_binary(a.data(), b.data(), 0);
  return Tensor::from_op(out, {a, b}, "add", [a, b](const NDArray& g) {
    a.v->accumulate_grad(g);
    b.v->accumulate_grad(g);
  });
}
Tensor sub(const Tensor& a, const Tensor& b) {
  NDArray out = ew_binary(a.data(), b.data(), 1);
  return Tensor::from_op(out, {a, b}, "sub", [a, b](const NDArray& g) {
    a.v->accumulate_grad(g);
    b.v->accumulate_grad(ew_unary(g, U_NEG));
  });
}
Tensor mul(const Tensor& a, const Tensor& b) {
  NDArray out = ew_binary(a.data(), b.data(), 2);
  return Tensor::from_op(out, {a, b}, "mul", [a, b](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, b.data()));
    b.v->accumulate_grad(nmul(g, a.data()));
  }, {saved_input(0, a.data(), {1}), saved_input(1, b.data(), {0})});
}
Tensor div(const Tensor& a, const Tensor& b) {
  NDArray out = ew_binary(a.data(), b.data(), 3);
  return Tensor::from_op(out, {a, b}, "div", [a, b](const NDArray& g) {
    a.v->accumulate_grad(ndiv(g, b.data()));
    // db = -g * a / b^2
    NDArray b2 = nmul(b.data(), b.data());
    b.v->accumulate_grad(ew_unary(ndiv(nmul(g, a.data()), b2), U_NEG));
  }, {saved_input(0, a.data(), {1}), saved_input(1, b.data(), {0, 1})});
}
Tensor add_scalar(const Tensor& a, double s) {
  NDArray out = ew_scalar(a.data(), s, 0, false);
  return Tensor::from_op(out, {a}, "add_scalar", [a](const NDArray& g) { a.v->accumulate_grad(g); });
}
Tensor mul_scalar(const Tensor& a, double s) {
  NDArray out = ew_scalar(a.data(), s, 2, false);
  return Tensor::from_op(out, {a}, "mul_scalar", [a, s](const NDArray& g) { a.v->accumulate_grad(nmuls(g, s)); });
}
Tensor neg(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_NEG);
  return Tensor::from_op(out, {a}, "neg", [a](const NDArray& g) { a.v->accumulate_grad(ew_unary(g, U_NEG)); });
}

// ------------------------------------------------------------- math / acts
Tensor exp(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_EXP);
  return Tensor::from_op(out, {a}, "exp", [a, out](const NDArray& g) { a.v->accumulate_grad(nmul(g, out)); },
                         {saved_output(out, {0})});
}
Tensor log(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_LOG);
  return Tensor::from_op(out, {a}, "log", [a](const NDArray& g) { a.v->accumulate_grad(ndiv(g, a.data())); },
                         {saved_input(0, a.data(), {0})});
}
Tensor sqrt(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_SQRT);
  return Tensor::from_op(out, {a}, "sqrt", [a, out](const NDArray& g) {
    a.v->accumulate_grad(ndiv(g, nmuls(out, 2.0)));
  }, {saved_output(out, {0})});
}
Tensor relu(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_RELU);
  return Tensor::from_op(out, {a}, "relu", [a](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ge_scalar(a.data(), 0.0)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor sigmoid(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_SIGMOID);
  return Tensor::from_op(out, {a}, "sigmoid", [a, out](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, nmul(out, nsubsl(1.0, out))));  // g*out*(1-out)
  }, {saved_output(out, {0})});
}
Tensor tanh(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_TANH);
  return Tensor::from_op(out, {a}, "tanh", [a, out](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, nsubsl(1.0, nmul(out, out))));  // g*(1-out^2)
  }, {saved_output(out, {0})});
}
Tensor gelu(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_GELU);
  return Tensor::from_op(out, {a}, "gelu", [a](const NDArray& g) {
    const double c = 0.7978845608028654, a3 = 0.044715;
    NDArray x = a.data();
    NDArray x2 = nmul(x, x), x3 = nmul(x2, x);
    NDArray u = nmuls(nadd(x, nmuls(x3, a3)), c);
    NDArray t = ew_unary(u, U_TANH);
    NDArray left = nmuls(nadds(t, 1.0), 0.5);                       // 0.5(1+t)
    NDArray sech2 = nsubsl(1.0, nmul(t, t));                        // 1 - t^2
    NDArray inner = nmuls(nadds(nmuls(x2, 3.0 * a3), 1.0), c);      // c(1+3a3 x^2)
    NDArray right = nmuls(nmul(nmul(x, sech2), inner), 0.5);        // 0.5 x sech2 inner
    a.v->accumulate_grad(nmul(g, nadd(left, right)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor gelu_exact(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_GELU_EXACT);
  return Tensor::from_op(out, {a}, "gelu_exact", [a](const NDArray& g) {
    // d/dx [x * Phi(x)] = Phi(x) + x * phi(x). Keep the backward in the
    // engine's normal differentiable-op style; U_ERF is internal plumbing
    // for the exact GELU derivative and is intentionally not a public op.
    const double inv_sqrt_2 = 0.70710678118654752440;
    const double inv_sqrt_2pi = 0.39894228040143267794;
    NDArray x = a.data();
    NDArray cdf = nmuls(nadds(ew_unary(nmuls(x, inv_sqrt_2), U_ERF), 1.0), 0.5);
    NDArray density = nmuls(
        ew_unary(nmuls(nmul(x, x), -0.5), U_EXP), inv_sqrt_2pi);
    a.v->accumulate_grad(nmul(g, nadd(cdf, nmul(x, density))));
  }, {saved_input(0, a.data(), {0})});
}
Tensor silu(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_SILU);
  return Tensor::from_op(out, {a}, "silu", [a](const NDArray& g) {
    NDArray sig = ew_unary(a.data(), U_SIGMOID);
    // d = sig * (1 + x*(1-sig))
    NDArray d = nmul(sig, nadds(nmul(a.data(), nsubsl(1.0, sig)), 1.0));
    a.v->accumulate_grad(nmul(g, d));
  }, {saved_input(0, a.data(), {0})});
}

Tensor abs(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_ABS);
  return Tensor::from_op(out, {a}, "abs", [a](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ew_unary(a.data(), U_SIGN)));
  }, {saved_input(0, a.data(), {0})});
}

Tensor sin(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_SIN);
  return Tensor::from_op(out, {a}, "sin", [a](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ew_unary(a.data(), U_COS)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor cos(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_COS);
  return Tensor::from_op(out, {a}, "cos", [a](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ew_unary(ew_unary(a.data(), U_SIN), U_NEG)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor tan(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_TAN);
  return Tensor::from_op(out, {a}, "tan", [a, out](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, nadds(nmul(out, out), 1.0)));  // 1+tan^2
  }, {saved_output(out, {0})});
}
Tensor asin(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_ASIN);
  return Tensor::from_op(out, {a}, "asin", [a](const NDArray& g) {
    NDArray denom = ew_unary(nsubsl(1.0, nmul(a.data(), a.data())), U_SQRT);
    a.v->accumulate_grad(ndiv(g, denom));
  }, {saved_input(0, a.data(), {0})});
}
Tensor acos(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_ACOS);
  return Tensor::from_op(out, {a}, "acos", [a](const NDArray& g) {
    NDArray denom = ew_unary(nsubsl(1.0, nmul(a.data(), a.data())), U_SQRT);
    a.v->accumulate_grad(ew_unary(ndiv(g, denom), U_NEG));
  }, {saved_input(0, a.data(), {0})});
}
Tensor atan(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_ATAN);
  return Tensor::from_op(out, {a}, "atan", [a](const NDArray& g) {
    a.v->accumulate_grad(ndiv(g, nadds(nmul(a.data(), a.data()), 1.0)));  // 1/(1+x^2)
  }, {saved_input(0, a.data(), {0})});
}
Tensor sinh(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_SINH);
  return Tensor::from_op(out, {a}, "sinh", [a](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ew_unary(a.data(), U_COSH)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor cosh(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_COSH);
  return Tensor::from_op(out, {a}, "cosh", [a](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ew_unary(a.data(), U_SINH)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor log2(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_LOG2);
  return Tensor::from_op(out, {a}, "log2", [a](const NDArray& g) {
    a.v->accumulate_grad(ndiv(g, nmuls(a.data(), 0.6931471805599453)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor log10(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_LOG10);
  return Tensor::from_op(out, {a}, "log10", [a](const NDArray& g) {
    a.v->accumulate_grad(ndiv(g, nmuls(a.data(), 2.302585092994046)));
  }, {saved_input(0, a.data(), {0})});
}
// Non-differentiable (piecewise-constant / predicate) ops -> detached results.
Tensor sign(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_SIGN), false); }
Tensor floor(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_FLOOR), false); }
Tensor ceil(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_CEIL), false); }
Tensor round(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_ROUND), false); }
Tensor isnan(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_ISNAN), false); }
Tensor isinf(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_ISINF), false); }
Tensor isfinite(const Tensor& a) { return Tensor::make(ew_unary(a.data(), U_ISFINITE), false); }
// ENG8A-F3 R-K1, ENG8A-F4 R-L1, ENG8A-F5 R-M1. Prior art: PyTorch's nan_to_num derivative, grad * isfinite(self)
// (derivatives.yaml), which saves self under a version counter, and PyTorch's GradMode; ours: the forward-time mask in a
// holder filled only when from_op registered the backward (no prior art known to me).
Tensor nan_to_num(const Tensor& a, double nan, double pinf, double ninf) {
  NDArray out = ew_nan_to_num(a.data(), nan, pinf, ninf);
  auto finite = std::make_shared<NDArray>();
  Tensor r = Tensor::from_op(out, {a}, "nan_to_num", [a, finite](const NDArray& g) {
    const Shape flat{g.numel()};
    NDArray z = NDArray::zeros(flat, g.dtype, g.device);
    a.v->accumulate_grad(where_nd(finite->reshape({finite->numel()}), g.reshape(flat), z).reshape(g.shape));
  });
  if (r.v->grad_fn) *finite = ew_unary(a.data(), U_ISFINITE);
  return r;
}
Tensor reciprocal(const Tensor& a) {
  NDArray out = ew_unary(a.data(), U_RECIP);
  return Tensor::from_op(out, {a}, "reciprocal", [a, out](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, ew_unary(nmul(out, out), U_NEG)));  // -1/x^2
  }, {saved_output(out, {0})});
}
Tensor clamp(const Tensor& a, double lo, double hi) {
  NDArray out = ew_clamp(a.data(), lo, hi);
  NDArray ad = a.data();
  return Tensor::from_op(out, {a}, "clamp", [a, ad, lo, hi](const NDArray& g) {
    // grad passes through where lo <= x <= hi
    NDArray inb = nmul(compare_scalar(ad, lo, 1), compare_scalar(ad, hi, 3));  // (x>=lo)*(x<=hi)
    a.v->accumulate_grad(nmul(g, inb));
  }, {saved_input(0, ad, {0})});
}
Tensor maximum(const Tensor& a, const Tensor& b) {
  NDArray out = ew_binary(a.data(), b.data(), 4);
  return Tensor::from_op(out, {a, b}, "maximum", [a, b](const NDArray& g) {
    NDArray amask = tc::compare(a.data(), b.data(), 1);  // a>=b -> a
    a.v->accumulate_grad(nmul(g, amask));
    b.v->accumulate_grad(nmul(g, tc::compare(b.data(), a.data(), 0)));  // b>a
  }, {saved_input(0, a.data(), {0, 1}), saved_input(1, b.data(), {0, 1})});
}
Tensor minimum(const Tensor& a, const Tensor& b) {
  NDArray out = ew_binary(a.data(), b.data(), 5);
  return Tensor::from_op(out, {a, b}, "minimum", [a, b](const NDArray& g) {
    a.v->accumulate_grad(nmul(g, tc::compare(a.data(), b.data(), 3)));   // a<=b
    b.v->accumulate_grad(nmul(g, tc::compare(b.data(), a.data(), 2)));   // b<a
  }, {saved_input(0, a.data(), {0, 1}), saved_input(1, b.data(), {0, 1})});
}
Tensor slice(const Tensor& a, int dim, int64_t start, int64_t len) {
  NDArray out = slice_nd(a.data(), dim, start, len);
  Shape in_shape = a.shape();
  int nd = a.ndim();
  int d = dim < 0 ? dim + nd : dim;
  return Tensor::from_op(out, {a}, "slice", [a, in_shape, d, start](const NDArray& g) {
    a.v->accumulate_grad(pad_into(g, in_shape, d, start));
  });
}

// ------------------------------------------------------------- linalg
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> dda_raycast(
    const Tensor& grid, const Tensor& origins, const Tensor& directions,
    int max_steps) {
  auto out = tc::dda_raycast(grid.data(), origins.data(), directions.data(),
                             max_steps);
  return std::make_tuple(
      Tensor::make(std::get<0>(out), false),
      Tensor::make(std::get<1>(out), false),
      Tensor::make(std::get<2>(out), false),
      Tensor::make(std::get<3>(out), false),
      Tensor::make(std::get<4>(out), false),
      Tensor::make(std::get<5>(out), false));
}

std::tuple<Tensor, Tensor> raster_winner_scatter_min(
    const Tensor& pixel_indices, const Tensor& depth_keys,
    const Tensor& face_ids, int64_t pixel_count, int threads) {
  auto out = tc::raster_winner_scatter_min(
      pixel_indices.data(), depth_keys.data(), face_ids.data(), pixel_count,
      threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false));
}

std::tuple<Tensor, Tensor> raster_triangle_winners(
    const Tensor& clip_positions, const Tensor& faces, int height, int width,
    int face_threads) {
  auto out = tc::raster_triangle_winners(
      clip_positions.data(), faces.data(), height, width, face_threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false));
}

std::tuple<Tensor, Tensor> raster_winner_resolve(
    const Tensor& clip_positions, const Tensor& faces,
    const Tensor& winner_face_ids, int pixel_threads) {
  auto out = tc::raster_winner_resolve(
      clip_positions.data(), faces.data(), winner_face_ids.data(),
      pixel_threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false));
}

std::tuple<Tensor, Tensor, Tensor> rasterize_clip(
    const Tensor& clip_positions, const Tensor& faces, int height, int width,
    int face_threads, int pixel_threads) {
  auto out = tc::rasterize_clip(clip_positions.data(), faces.data(), height,
                                width, face_threads, pixel_threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false),
                         Tensor::make(std::get<2>(out), false));
}

std::tuple<Tensor, Tensor, Tensor, Tensor> bake_back_project(
    const Tensor& atlas_positions_h, const Tensor& view,
    const Tensor& view_depth, const Tensor& view_reliable,
    const Tensor& view_cosine, const Tensor& world_to_camera,
    const Tensor& image_projection, float depth_threshold, int threads) {
  auto out = tc::bake_back_project(
      atlas_positions_h.data(), view.data(), view_depth.data(),
      view_reliable.data(), view_cosine.data(), world_to_camera.data(),
      image_projection.data(), depth_threshold, threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false),
                         Tensor::make(std::get<2>(out), false),
                         Tensor::make(std::get<3>(out), false));
}

std::tuple<Tensor, Tensor, Tensor> bake_cosine_blend(
    const Tensor& view_colors, const Tensor& view_cosine,
    const Tensor& view_valid, const Tensor& view_weights,
    const Tensor& view_enabled, int threads) {
  auto out = tc::bake_cosine_blend(
      view_colors.data(), view_cosine.data(), view_valid.data(),
      view_weights.data(), view_enabled.data(), threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false),
                         Tensor::make(std::get<2>(out), false));
}

std::tuple<Tensor, Tensor, Tensor> inpaint_island_passes(
    const Tensor& positions, const Tensor& vertex_colors,
    const Tensor& vertex_mask, const Tensor& neighbor_offsets,
    const Tensor& neighbors, const Tensor& island_offsets,
    const Tensor& island_occurrences, int pass_count_cap, int threads) {
  auto out = tc::inpaint_island_passes(
      positions.data(), vertex_colors.data(), vertex_mask.data(),
      neighbor_offsets.data(), neighbors.data(), island_offsets.data(),
      island_occurrences.data(), pass_count_cap, threads);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false),
                         Tensor::make(std::get<2>(out), false));
}

std::tuple<Tensor, Tensor> terrain_render(
    const Tensor& materials, const TerrainRenderCamera& camera,
    const TerrainRenderLight& light, const Tensor& palette,
    const TerrainRenderConstants& constants) {
  const NDArray* filtered_density = nullptr;
  if (constants.density_filter != 0) {
    if (constants.density_filter < 1 || constants.density_filter > 2) {
      throw std::runtime_error(
          "terrain_render: density_filter must be 0, 1, or 2");
    }
    auto& cache =
        materials.v->terrain_density_cache[constants.density_filter - 1];
    const uint64_t source_revision = materials.data().revision();
    if (!cache.field.defined() || cache.source_revision != source_revision) {
      NDArray rebuilt =
          tc::terrain_filter_density(materials.data(), constants.density_filter);
      cache.field = std::move(rebuilt);
      cache.source_revision = source_revision;
    }
    filtered_density = &cache.field;
  }
  auto out = tc::terrain_render(materials.data(), camera, light,
                                palette.data(), constants, filtered_density);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false));
}

std::tuple<Tensor, Tensor> terrain_render(
    const Tensor& materials, const TerrainRenderCamera& camera,
    const TerrainRenderLight& light, const Tensor& palette,
    const TerrainRenderConstants& constants,
    const std::vector<TerrainRenderObject>& objects) {
  // Keep terrain selection/cache behavior centralized in the established
  // overload.  A non-empty object list adds exactly one overlay launch.
  auto out = terrain_render(materials, camera, light, palette, constants);
  if (!objects.empty()) {
    const int max_steps = constants.max_steps < 0 ? -constants.max_steps
                                                   : constants.max_steps;
    tc::terrain_render_objects_overlay(
        std::get<0>(out).data(), std::get<1>(out).data(), camera, light,
        objects, max_steps);
  }
  return out;
}

Tensor causal_softmax(const Tensor& scores) {
  NDArray out = tc::causal_softmax(scores.data());
  return Tensor::from_op(out, {scores}, "causal_softmax", [](const NDArray&) -> void {
    throw std::runtime_error("causal_softmax: no backward — use the eager chain for training");
  });
}

Tensor fused_sdpa_noncausal(const Tensor& q, const Tensor& k,
                            const Tensor& v, float scale) {
  NDArray out = tc::fused_sdpa_noncausal(q.data(), k.data(), v.data(), scale);
  return Tensor::from_op(out, {q, k, v}, "fused_sdpa_noncausal",
                         [](const NDArray&) -> void {
    throw std::runtime_error(
        "fused_sdpa_noncausal: no backward — use the composed path for training");
  });
}

Tensor apa_int4_sdpa_noncausal(const Tensor& q, const Tensor& k,
                               const Tensor& v, float scale, float zthr,
                               bool refine_all) {
  NDArray out = tc::apa_int4_sdpa_noncausal(q.data(), k.data(), v.data(),
                                            scale, zthr, refine_all);
  return Tensor::from_op(out, {q, k, v}, "apa_int4_sdpa_noncausal",
                         [](const NDArray&) -> void {
    throw std::runtime_error(
        "apa_int4_sdpa_noncausal: no backward — use the composed path for training");
  });
}

Tensor rms_norm(const Tensor& x, const Tensor& w, double eps) {
  NDArray out = tc::rms_norm(x.data(), w.data(), eps, x.data().dtype);
  return Tensor::from_op(out, {x, w}, "rms_norm", [](const NDArray&) -> void {
    // Inference-only fusion: training paths must use the unfused chain
    // (RMSNormTC guards on is_grad_enabled). Loud failure > silent wrong grad.
    throw std::runtime_error("rms_norm: no backward — use the unfused chain for training");
  });
}

void write_rows(Tensor& buf, const Tensor& src, int64_t start) {
  // In-place mutation: forbidden under autograd (would silently corrupt
  // any graph that captured buf). Inference-only by construction.
  if (tc::grad_enabled())
    throw std::runtime_error("write_rows: in-place op is inference-only");
  NDArray b = buf.data();
  tc::write_rows(b, src.data(), start);
}

Tensor splice_rows(const Tensor& old_cache, const Tensor& insert,
                   int dim, int64_t head_tokens, int64_t tail_start) {
  if (tc::grad_enabled())
    throw std::runtime_error("splice_rows: cache surgery is inference-only");
  return Tensor::make(tc::splice_rows(old_cache.data(), insert.data(), dim,
                                      head_tokens, tail_start),
                      false);
}

Tensor evict_rows(const Tensor& old_cache, int dim, int64_t head_tokens,
                  int64_t drop_tokens) {
  if (tc::grad_enabled())
    throw std::runtime_error("evict_rows: cache surgery is inference-only");
  return Tensor::make(tc::evict_rows(old_cache.data(), dim, head_tokens,
                                     drop_tokens),
                      false);
}

Tensor rope_apply(const Tensor& x, const Tensor& cs, const Tensor& sn,
                  int64_t pos0, bool inverse, bool pair_swap) {
  NDArray out = tc::rope_apply(x.data(), cs.data(), sn.data(), pos0, inverse,
                               pair_swap);
  return Tensor::from_op(out, {x}, "rope_apply", [](const NDArray&) -> void {
    // Inference-only fusion (callers guard on is_grad_enabled and fall
    // back to the composed slice/cat/mul chain for training).
    throw std::runtime_error("rope_apply: no backward — use the composed chain");
  });
}

Tensor export_rows(const Tensor& cache, int dim, int64_t start, int64_t len) {
  if (tc::grad_enabled())
    throw std::runtime_error("export_rows: cache export is inference-only");
  return Tensor::make(tc::export_rows(cache.data(), dim, start, len), false);
}

Tensor export_rope_rows(const Tensor& cache, const Tensor& cs,
                        const Tensor& sn, int dim, int64_t start,
                        int64_t len, int64_t pos0, bool inverse,
                        bool pair_swap) {
  if (tc::grad_enabled())
    throw std::runtime_error("export_rope_rows: cache export is inference-only");
  return Tensor::make(tc::export_rope_rows(
      cache.data(), cs.data(), sn.data(), dim, start, len, pos0, inverse,
      pair_swap), false);
}

std::tuple<Tensor, Tensor> export_row_pair(
    const Tensor& raw_cache, const Tensor& rope_cache, const Tensor& cs,
    const Tensor& sn, int raw_dim, int rope_dim, int64_t raw_start,
    int64_t rope_start, int64_t len, int64_t pos0, bool inverse,
    bool pair_swap) {
  if (tc::grad_enabled())
    throw std::runtime_error("export_row_pair: cache export is inference-only");
  auto out = tc::export_row_pair(raw_cache.data(), rope_cache.data(),
                                 cs.data(), sn.data(), raw_dim, rope_dim,
                                 raw_start, rope_start, len, pos0, inverse,
                                 pair_swap);
  return std::make_tuple(Tensor::make(std::get<0>(out), false),
                         Tensor::make(std::get<1>(out), false));
}

std::tuple<std::vector<Tensor>, std::vector<Tensor>> export_row_pairs(
    const std::vector<Tensor>& raw_caches,
    const std::vector<Tensor>& rope_caches, const Tensor& cs,
    const Tensor& sn, int raw_dim, int rope_dim,
    const std::vector<int64_t>& raw_starts,
    const std::vector<int64_t>& rope_starts, int64_t len, int64_t pos0,
    bool inverse, bool pair_swap) {
  if (tc::grad_enabled())
    throw std::runtime_error("export_row_pairs: cache export is inference-only");
  std::vector<NDArray> raw_nd;
  std::vector<NDArray> rope_nd;
  raw_nd.reserve(raw_caches.size());
  rope_nd.reserve(rope_caches.size());
  for (const auto& t : raw_caches) raw_nd.push_back(t.data());
  for (const auto& t : rope_caches) rope_nd.push_back(t.data());
  auto out = tc::export_row_pairs(raw_nd, rope_nd, cs.data(), sn.data(),
                                  raw_dim, rope_dim, raw_starts, rope_starts,
                                  len, pos0, inverse, pair_swap);
  std::vector<Tensor> raw_out;
  std::vector<Tensor> rope_out;
  raw_out.reserve(std::get<0>(out).size());
  rope_out.reserve(std::get<1>(out).size());
  for (const auto& a : std::get<0>(out)) raw_out.push_back(Tensor::make(a, false));
  for (const auto& a : std::get<1>(out)) rope_out.push_back(Tensor::make(a, false));
  return std::make_tuple(raw_out, rope_out);
}

std::tuple<std::vector<Tensor>, std::vector<Tensor>> swap_row_pairs_with_rope(
    const std::vector<Tensor>& raw_caches,
    const std::vector<Tensor>& rope_caches,
    const std::vector<Tensor>& raw_inserts,
    const std::vector<Tensor>& rope_inserts, const Tensor& cs,
    const Tensor& sn, int raw_dim, int rope_dim, int64_t head_tokens,
    int64_t tail_start, int64_t pos0, bool pair_swap) {
  if (tc::grad_enabled())
    throw std::runtime_error("swap_row_pairs_with_rope: cache surgery is inference-only");
  std::vector<NDArray> raw_cache_nd, rope_cache_nd, raw_insert_nd, rope_insert_nd;
  raw_cache_nd.reserve(raw_caches.size());
  rope_cache_nd.reserve(rope_caches.size());
  raw_insert_nd.reserve(raw_inserts.size());
  rope_insert_nd.reserve(rope_inserts.size());
  for (const auto& t : raw_caches) raw_cache_nd.push_back(t.data());
  for (const auto& t : rope_caches) rope_cache_nd.push_back(t.data());
  for (const auto& t : raw_inserts) raw_insert_nd.push_back(t.data());
  for (const auto& t : rope_inserts) rope_insert_nd.push_back(t.data());
  auto out = tc::swap_row_pairs_with_rope(
      raw_cache_nd, rope_cache_nd, raw_insert_nd, rope_insert_nd, cs.data(),
      sn.data(), raw_dim, rope_dim, head_tokens, tail_start, pos0, pair_swap);
  std::vector<Tensor> raw_out, rope_out;
  raw_out.reserve(std::get<0>(out).size());
  rope_out.reserve(std::get<1>(out).size());
  for (const auto& a : std::get<0>(out)) raw_out.push_back(Tensor::make(a, false));
  for (const auto& a : std::get<1>(out)) rope_out.push_back(Tensor::make(a, false));
  return std::make_tuple(raw_out, rope_out);
}

std::tuple<std::vector<Tensor>, std::vector<Tensor>> evict_row_pairs(
    const std::vector<Tensor>& raw_caches,
    const std::vector<Tensor>& rope_caches, int raw_dim, int rope_dim,
    int64_t head_tokens, int64_t drop_tokens) {
  if (tc::grad_enabled())
    throw std::runtime_error("evict_row_pairs: cache surgery is inference-only");
  std::vector<NDArray> raw_nd, rope_nd;
  raw_nd.reserve(raw_caches.size());
  rope_nd.reserve(rope_caches.size());
  for (const auto& t : raw_caches) raw_nd.push_back(t.data());
  for (const auto& t : rope_caches) rope_nd.push_back(t.data());
  auto out = tc::evict_row_pairs(raw_nd, rope_nd, raw_dim, rope_dim,
                                 head_tokens, drop_tokens);
  std::vector<Tensor> raw_out, rope_out;
  raw_out.reserve(std::get<0>(out).size());
  rope_out.reserve(std::get<1>(out).size());
  for (const auto& a : std::get<0>(out)) raw_out.push_back(Tensor::make(a, false));
  for (const auto& a : std::get<1>(out)) rope_out.push_back(Tensor::make(a, false));
  return std::make_tuple(raw_out, rope_out);
}

std::tuple<std::vector<Tensor>, std::vector<Tensor>, int64_t>
arena_row_pair_transaction(
    const std::vector<Tensor>& raw_caches,
    const std::vector<Tensor>& rope_caches,
    const std::vector<Tensor>& raw_inserts,
    const std::vector<Tensor>& rope_inserts, const Tensor& cs,
    const Tensor& sn, int raw_dim, int rope_dim, int64_t sink_tokens,
    int64_t current_mount_tokens, int64_t arena_width, bool pair_swap) {
  if (tc::grad_enabled())
    throw std::runtime_error("arena_row_pair_transaction: cache surgery is inference-only");
  std::vector<NDArray> raw_cache_nd, rope_cache_nd, raw_insert_nd, rope_insert_nd;
  raw_cache_nd.reserve(raw_caches.size());
  rope_cache_nd.reserve(rope_caches.size());
  raw_insert_nd.reserve(raw_inserts.size());
  rope_insert_nd.reserve(rope_inserts.size());
  for (const auto& t : raw_caches) raw_cache_nd.push_back(t.data());
  for (const auto& t : rope_caches) rope_cache_nd.push_back(t.data());
  for (const auto& t : raw_inserts) raw_insert_nd.push_back(t.data());
  for (const auto& t : rope_inserts) rope_insert_nd.push_back(t.data());
  auto out = tc::arena_row_pair_transaction(
      raw_cache_nd, rope_cache_nd, raw_insert_nd, rope_insert_nd, cs.data(),
      sn.data(), raw_dim, rope_dim, sink_tokens, current_mount_tokens,
      arena_width, pair_swap);
  std::vector<Tensor> raw_out, rope_out;
  raw_out.reserve(std::get<0>(out).size());
  rope_out.reserve(std::get<1>(out).size());
  for (const auto& a : std::get<0>(out)) raw_out.push_back(Tensor::make(a, false));
  for (const auto& a : std::get<1>(out)) rope_out.push_back(Tensor::make(a, false));
  return std::make_tuple(raw_out, rope_out, std::get<2>(out));
}

namespace {
// Prior art: NVIDIA cuBLAS 12.6 (2024) pedantic compute and reproducibility,
// and Harris, Optimizing Parallel Reduction in CUDA (2007), fixed ordering.
// Ours: one private backward handle and workspace per current device, with
// checked settings shared with dispatch. Strided batches use one heuristic
// pick, following cuBLAS strided-batched GEMM (CUDA 8, 2016).
void check_backward_blas(cublasStatus_t status, const char* call) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("matmul backward: ") + call + ": " +
                             cublasGetStatusString(status));
}

void check_backward_cuda(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    std::runtime_error report(std::string("matmul backward: ") + call + ": " + cudaGetErrorString(status));
    cudaGetLastError();
    throw report;
  }
}

class BackwardGemm {
 public:
  explicit BackwardGemm(int device)
      : device_(device), log_config_(std::getenv("TC_MATMUL_BWD_LOG_CONFIG") != nullptr) {}
  BackwardGemm(const BackwardGemm&) = delete;
  BackwardGemm& operator=(const BackwardGemm&) = delete;

  void initialize() {
    check_backward_blas(cublasCreate(&handle_), "cublasCreate");
    set_legacy_stream();
    check_backward_blas(cublasSetAtomicsMode(handle_, atomics_), "cublasSetAtomicsMode");
    check_backward_blas(cublasSetMathMode(handle_, math_), "cublasSetMathMode");
    check_backward_cuda(cudaMalloc(&workspace_, workspace_bytes), "workspace cudaMalloc");
    check_backward_blas(cublasSetWorkspace(handle_, workspace_, workspace_bytes), "cublasSetWorkspace");
    installed_workspace_ = workspace_;
    installed_bytes_ = workspace_bytes;
  }

  // ENG8A-F1 R-F3. Prior art: the CUDA Runtime error model (cudaGetLastError returns and resets); ENG8-A R-A3.
  ~BackwardGemm() {
    // Best-effort release. CUDA may already be shutting down during static
    // destruction, and a destructor cannot propagate CUDA cleanup errors.
    if (!handle_ && !workspace_) return;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    if (device_ != previous && cudaSetDevice(device_) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    if (handle_) cublasDestroy(handle_);
    if (workspace_ && cudaFree(workspace_) != cudaSuccess) cudaGetLastError();
    if (device_ != previous && cudaSetDevice(previous) != cudaSuccess) cudaGetLastError();
  }

  void run(cublasOperation_t op_b, int n, int m, int k, float alpha, const float* b,
           int ldb, int64_t stride_b, const float* a, float* out, int batches) {
    // With a private handle all stream/workspace changes go through this
    // class. cuBLAS has getters for the other settings but none for workspace.
    cudaStream_t stream;
    cublasAtomicsMode_t atomics;
    cublasMath_t math;
    cublasPointerMode_t pointer;
    check_backward_blas(cublasGetStream(handle_, &stream), "cublasGetStream");
    check_backward_blas(cublasGetAtomicsMode(handle_, &atomics), "cublasGetAtomicsMode");
    check_backward_blas(cublasGetMathMode(handle_, &math), "cublasGetMathMode");
    check_backward_blas(cublasGetPointerMode(handle_, &pointer), "cublasGetPointerMode");
    if (log_config_) {
      int version, sm_count;
      check_backward_blas(cublasGetVersion(handle_, &version), "cublasGetVersion");
      check_backward_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_),
                          "cudaDeviceGetAttribute(MultiProcessorCount)");
      std::fprintf(stderr, "bwd_r1_gemm device=%d stream_legacy=%d atomics_disabled=%d pedantic_math=%d "
                   "host_pointer=%d workspace_bytes=%zu pedantic_compute=%d default_algo=%d "
                   "cublas_version=%d sm_count=%d batches=%d\n",
                   device_, stream == cudaStreamLegacy, atomics == CUBLAS_ATOMICS_NOT_ALLOWED,
                   math == CUBLAS_PEDANTIC_MATH, pointer == CUBLAS_POINTER_MODE_HOST, installed_bytes_,
                   compute_ == CUBLAS_COMPUTE_32F_PEDANTIC, algo_ == CUBLAS_GEMM_DEFAULT,
                   version, sm_count, batches);
    }
    if (stream != cudaStreamLegacy || atomics != atomics_ || atomics_ != CUBLAS_ATOMICS_NOT_ALLOWED ||
        math != math_ || math_ != CUBLAS_PEDANTIC_MATH || pointer != CUBLAS_POINTER_MODE_HOST ||
        !workspace_ || installed_workspace_ != workspace_ || installed_bytes_ != workspace_bytes ||
        compute_ != CUBLAS_COMPUTE_32F_PEDANTIC || algo_ != CUBLAS_GEMM_DEFAULT)
      throw std::runtime_error("matmul backward: strict fp32 GEMM configuration mismatch");

    const float beta = 0.0f;
    if (batches == 1) {
      check_backward_blas(cublasGemmEx(handle_, op_b, CUBLAS_OP_N, n, m, k,
        &alpha, b, CUDA_R_32F, ldb, a, CUDA_R_32F, k,
        &beta, out, CUDA_R_32F, n, compute_, algo_), "cublasGemmEx");
      return;
    }
    const int64_t stride_a = static_cast<int64_t>(m) * k;
    const int64_t stride_c = static_cast<int64_t>(m) * n;
    check_backward_blas(cublasGemmStridedBatchedEx(handle_, op_b, CUBLAS_OP_N, n, m, k,
        &alpha, b, CUDA_R_32F, ldb, stride_b, a, CUDA_R_32F, k, stride_a,
        &beta, out, CUDA_R_32F, n, stride_c, batches, compute_, algo_),
        "cublasGemmStridedBatchedEx");
  }

 private:
  void set_legacy_stream() {
    check_backward_blas(cublasSetStream(handle_, cudaStreamLegacy), "cublasSetStream");
    // cublasSetStream resets the workspace association, even on the same stream.
    installed_workspace_ = nullptr;
    installed_bytes_ = 0;
  }

  static constexpr size_t workspace_bytes = 32 * 1024 * 1024;
  const int device_;
  const bool log_config_;
  const cublasComputeType_t compute_ = CUBLAS_COMPUTE_32F_PEDANTIC;
  const cublasGemmAlgo_t algo_ = CUBLAS_GEMM_DEFAULT;
  const cublasMath_t math_ = CUBLAS_PEDANTIC_MATH;
  const cublasAtomicsMode_t atomics_ = CUBLAS_ATOMICS_NOT_ALLOWED;
  cublasHandle_t handle_ = nullptr;
  void* workspace_ = nullptr;
  void* installed_workspace_ = nullptr;
  size_t installed_bytes_ = 0;
};

BackwardGemm& backward_gemm(int device) {
  static std::mutex handles_mutex;
  static std::map<int, std::unique_ptr<BackwardGemm>> handles;
  std::lock_guard<std::mutex> lock(handles_mutex);
  auto& handle = handles[device];
  if (!handle) {
    auto created = std::make_unique<BackwardGemm>(device);
    created->initialize();
    handle = std::move(created);
  }
  return *handle;
}
}  // namespace

// The private build-integrated self-test calls this exact backward helper.
NDArray matmul_backward(const NDArray& a, const NDArray& b, float alpha, bool trans_b) {
  // Preserve the engine's existing lower-precision behavior.
  if (a.dtype != DType::Float32) return tc::matmul(a, b, alpha, trans_b);
  const int na = a.ndim(), nb = b.ndim();
  // BWD-F1 H3 (audit BWDA-F08): the messages below name both GEMM operands (left = the first argument, right = the
  // second) with shape, dtype and device; the old text stays as each message's prefix. Messages only.
  const auto operands = [&] {
    const auto describe = [](const NDArray& x) {
      std::string t = "[";
      for (size_t i = 0; i < x.shape.size(); ++i) t += (i ? ", " : "") + std::to_string(x.shape[i]);
      return t + "] " + dtype_name(x.dtype) + " on " + x.device.str();
    };
    return " (left operand " + describe(a) + ", right operand " + describe(b) + ")";
  };
  if (na < 2 || nb < 2 || b.dtype != a.dtype || !a.device.is_cuda() ||
      !b.device.is_cuda() || a.device.index != b.device.index)
    throw std::runtime_error("matmul backward: expected same-device CUDA fp32 matrices" + operands());

  // ENG4 (M5): one operand predicate with the forward (tc::matmul_operand_plan, matmul.cu). The count-based batch
  // check this replaced accepted equal counts with different batch shapes; the predicate requires equal shapes at
  // equal ranks (M2(b)) and every leading B extent 1 at unequal ranks (M2(c)). The messages keep their BWD text.
  // Prior art: as matmul.cu (cuBLAS strided-batched contract; NumPy matmul); ours: sharing one predicate.
  const MatmulOperandPlan plan = matmul_operand_plan(a, b, trans_b);
  switch (plan.issue) {
    case MatmulOperandIssue::None: break;
    case MatmulOperandIssue::InnerDim:
    case MatmulOperandIssue::Dim: throw std::runtime_error("matmul backward: invalid GEMM dimensions: " + plan.detail);
    case MatmulOperandIssue::BatchCount:
      throw std::runtime_error("matmul backward: invalid GEMM batch count: " + plan.detail);
    case MatmulOperandIssue::BatchShape:
      throw std::runtime_error("matmul backward: batch size mismatch: " + plan.detail);
    default:  // rank, dtype and device were refused above; kept so no issue can pass silently
      throw std::runtime_error("matmul backward: expected same-device CUDA fp32 matrices: " + plan.detail);
  }
  const int64_t m = plan.m, k = plan.k, n = plan.n;
  const auto batches = plan.batch;
  const bool batched_b = plan.batched_b;  // == (na == nb) for every accepted pair, as before
  Shape out_shape = plan.out_shape;

  int device;
  check_backward_cuda(cudaGetDevice(&device), "cudaGetDevice");
  if (device != a.device.index)
    throw std::runtime_error("matmul backward: operands must be on the current CUDA device (current device " +
                             std::to_string(device) + ")" + operands());
  if (!k) return NDArray::zeros(out_shape, a.dtype, a.device);
  NDArray out(out_shape, a.dtype, a.device);
  if (!out.numel()) return out;

  const auto* ap = static_cast<const float*>(a.data_ptr());
  const auto* bp = static_cast<const float*>(b.data_ptr());
  auto* cp = static_cast<float*>(out.data_ptr());
  const auto op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const auto ldb = trans_b ? k : n;
  const auto stride_b = batched_b ? k * n : 0;
  require_cuda_storage("matmul backward", {{"a", &a}, {"b", &b}, {"out", &out}});
  backward_gemm(device).run(op_b, n, m, k, alpha, bp, ldb, stride_b, ap, cp, batches);
  cuda_check_last("matmul backward");
  return out;
}

Tensor matmul(const Tensor& a, const Tensor& b, float alpha, bool trans_b) {
  NDArray out = tc::matmul(a.data(), b.data(), alpha, trans_b);
  return Tensor::from_op(out, {a, b}, "matmul", [a, b, alpha, trans_b](const NDArray& g) {
    auto weight = b.data();
    if (a.ndim() != b.ndim() && b.ndim() > 2) {
      // Forward's rank-mismatch stride 0 selects the first stored B matrix.
      // It is true broadcasting only if every leading B extent is one.
      // ENG4 (M5): since the forward's operand predicate (tc::matmul_operand_plan) refuses unequal ranks with a
      // non-singleton B batch before any CUDA call, this refusal is unreachable through the forward. It stays as a
      // guard in case the forward's contract ever changes.
      if (std::any_of(weight.shape.begin(), weight.shape.end() - 2,
                      [](int64_t dim) { return dim != 1; })) {
        // BWD-F1 H3 (audit BWDA-F08): name both operands' shapes; the old text stays as the prefix.
        const auto text = [](const Shape& x) {
          std::string t = "[";
          for (size_t i = 0; i < x.size(); ++i) t += (i ? ", " : "") + std::to_string(x[i]);
          return t + "]";
        };
        throw std::runtime_error("matmul backward: forward uses stride 0 and only the first B matrix "
                                 "for unequal ranks with non-singleton B batch dimensions (A " +
                                 text(a.data().shape) + ", B " + text(weight.shape) + ")");
      }
      weight = weight.reshape(Shape(weight.shape.end() - 2, weight.shape.end()));
    }
    // C = alpha * A @ op(B).  dA = alpha * g @ op(B)^T: trans_b flips, reusing
    // the no-copy OP_T read.  dB: non-trans alpha*A^T@g, trans alpha*g^T@A.
    a.v->accumulate_grad(matmul_backward(g, weight, alpha, !trans_b));
    // ENG4-F2 Y2 (ENG4R2-F02): a shared B (classes a and c: unequal ranks) under an empty A batch (a zero leading
    // extent) gets the gradient its forward implies, the empty sum over the batch, i.e. zeros of B's own shape and
    // dtype. Before, the zero-batch dB intermediate reached reduce_to, whose reshape to B's nonempty shape raised.
    // A's (empty) gradient is accumulated above as before; reduce_to is unchanged. The zero fill is checked like the
    // forward's K = 0 fill. Prior art: the gradient of a broadcast operand is the sum over the broadcast axes, zero
    // over an empty axis (reverse-mode autodiff; PyTorch's sum_to_size); NumPy's empty sum is 0. Ours: the placement.
    const auto& a_shape = a.data().shape;
    if (a.ndim() != b.ndim() &&
        std::any_of(a_shape.begin(), a_shape.end() - 2, [](int64_t dim) { return dim == 0; })) {
      const NDArray& b_data = b.data();
      // ENG4-F3 Z2: the fill's own status is checked (zeros_checked, matmul.cu); the last-error slot is not read,
      // and an empty B makes no fill and no CUDA call.
      NDArray zero_b = zeros_checked(b_data.shape, b_data.dtype, b_data.device, "matmul backward zero gradient");
      b.v->accumulate_grad(zero_b);
      return;
    }
    // Shared B contributes one dB per A batch. The existing reduce_to path in
    // accumulate_grad sums these in the engine's fixed reduction order.
    // Reduce against the rank-2 view before restoring any singleton B axes.
    auto grad_b = trans_b
        ? matmul_backward(transpose2d_last(g), a.data(), alpha, false)
        : matmul_backward(transpose2d_last(a.data()), g, alpha, false);
    if (weight.ndim() != b.ndim())
      grad_b = reduce_to(grad_b, weight.shape).reshape(b.shape());
    b.v->accumulate_grad(grad_b);
  }, {saved_input(0, a.data(), {1}), saved_input(1, b.data(), {0})});
}

// Shared VJP for both int4 linear variants: forward is y = x @ W_kn with
// W_kn = dequant(W) laid out (K, N), so dx = g @ W_kn^T. The dequantized
// weight is rebuilt inside the closure at backward time and freed on
// return — only the packed/scales/zeros handles (already resident for
// inference) are captured. Weights are frozen: no VJP for them exists.
static GradFn int4_grad(const Tensor& x, const Tensor& packed,
                        const Tensor& scales, const Tensor& zeros,
                        int group_size) {
  return [x, packed, scales, zeros, group_size](const NDArray& g) {
    NDArray w_kn = tc::int4_dequant(packed.data(), scales.data(),
                                    zeros.data(), group_size, g.dtype);
    x.v->accumulate_grad(tc::matmul(g, w_kn, 1.f, /*trans_b=*/true));
  };
}
Tensor int4_linear(const Tensor& x, const Tensor& packed, const Tensor& scales,
                   const Tensor& zeros, int group_size) {
  NDArray out = tc::int4_linear(x.data(), packed.data(), scales.data(),
                                zeros.data(), group_size);
  return Tensor::from_op(out, {x}, "int4_linear",
                         int4_grad(x, packed, scales, zeros, group_size),
                         {saved_aux("packed", packed.data(), {0}), saved_aux("scales", scales.data(), {0}),
                          saved_aux("zeros", zeros.data(), {0})});
}
Tensor int4_linear_fused(const Tensor& x, const Tensor& packed,
                         const Tensor& scales, const Tensor& zeros,
                         int group_size) {
  NDArray out = tc::int4_linear_fused(x.data(), packed.data(), scales.data(),
                                      zeros.data(), group_size);
  return Tensor::from_op(out, {x}, "int4_linear_fused",
                         int4_grad(x, packed, scales, zeros, group_size),
                         {saved_aux("packed", packed.data(), {0}), saved_aux("scales", scales.data(), {0}),
                          saved_aux("zeros", zeros.data(), {0})});
}

Tensor w8a16_matmul(const Tensor& x, const Tensor& codes,
                    const Tensor& scales, int launch_config) {
  NDArray out = tc::w8a16_matmul(x.data(), codes.data(), scales.data(),
                                 launch_config);
  return Tensor::from_op(out, {x}, "w8a16_matmul",
                         [](const NDArray&) -> void {
                           throw std::runtime_error(
                               "w8a16_matmul backward is not implemented; "
                               "the fused primitive is frozen-weight inference only");
                         });
}

static GradFn intn_grad(const Tensor& x, const Tensor& packed,
                        const Tensor& scales, const Tensor& zeros, int bits,
                        int64_t in_features, int group_size) {
  return [x, packed, scales, zeros, bits, in_features, group_size](
             const NDArray& g) {
    NDArray w_kn = tc::intn_dequant(packed.data(), scales.data(),
                                    zeros.data(), bits, in_features,
                                    group_size, g.dtype);
    x.v->accumulate_grad(tc::matmul(g, w_kn, 1.f, /*trans_b=*/true));
  };
}
Tensor intn_linear(const Tensor& x, const Tensor& packed, const Tensor& scales,
                   const Tensor& zeros, int bits, int64_t in_features,
                   int group_size) {
  NDArray out = tc::intn_linear(x.data(), packed.data(), scales.data(),
                                zeros.data(), bits, in_features, group_size);
  return Tensor::from_op(
      out, {x}, "intn_linear",
      intn_grad(x, packed, scales, zeros, bits, in_features, group_size),
      {saved_aux("packed", packed.data(), {0}), saved_aux("scales", scales.data(), {0}),
       saved_aux("zeros", zeros.data(), {0})});
}
Tensor intn_linear_fused(const Tensor& x, const Tensor& packed,
                         const Tensor& scales, const Tensor& zeros, int bits,
                         int64_t in_features, int group_size) {
  NDArray out = tc::intn_linear_fused(x.data(), packed.data(), scales.data(),
                                      zeros.data(), bits, in_features,
                                      group_size);
  return Tensor::from_op(
      out, {x}, "intn_linear_fused",
      intn_grad(x, packed, scales, zeros, bits, in_features, group_size),
      {saved_aux("packed", packed.data(), {0}), saved_aux("scales", scales.data(), {0}),
       saved_aux("zeros", zeros.data(), {0})});
}

Tensor mxfp4_linear(const Tensor& x, const Tensor& blocks,
                    const Tensor& scales) {
  NDArray out = tc::mxfp4_linear(x.data(), blocks.data(), scales.data());
  return Tensor::from_op(out, {x}, "mxfp4_linear",
                         [](const NDArray&) -> void {
                           throw std::runtime_error(
                               "mxfp4_linear backward is not implemented");
                         });
}
Tensor mxfp4_linear_expert(const Tensor& x, const Tensor& blocks,
                           const Tensor& scales, int64_t expert_idx) {
  NDArray out = tc::mxfp4_linear_expert(x.data(), blocks.data(), scales.data(),
                                        expert_idx);
  return Tensor::from_op(out, {x}, "mxfp4_linear_expert",
                         [](const NDArray&) -> void {
                           throw std::runtime_error(
                               "mxfp4_linear_expert backward is not implemented");
                         });
}

// APA selective attention, DIFFERENTIABLE + O(L) memory (the graft-native
// training path). Forward runs the fused training kernel (saves per-row lse +
// thr); backward streams dq/dk/dv from the saved state. Selection is a
// stop-gradient: kq (the quantized keys) is detached — no grad to it; dk is
// nonzero only on selected keys. q,k,v get gradient. Inference-time grad-free
// callers should use tc::apa_selective_attention instead.
Tensor apa_selective_train(const Tensor& q, const Tensor& k, const Tensor& kq,
                           const Tensor& v, float scale, float zthr,
                           bool is_causal) {
  auto r = [&]() {
    // Prior art: CUDA events/gprof nested scopes (2007+/1982), taken via bp.
    // Ours: isolate APA forward inside initial forward and checkpoint replay.
    bool replay=false;
    if(tc::bp::enabled)for(auto i:tc::bp::stack)
      if(tc::bp::rows[i].name=="checkpoint_replay")replay=true;
    tc::bp::Scope scope(replay?"bk4_apa_replay":"bk4_apa_initial");
    if(tc::bp_kernel_4_get_variant()!="a")
      return tc::apa_selective_fwd_train_variant(q.data(),k.data(),kq.data(),v.data(),scale,zthr,is_causal,tc::bp_kernel_4_get_variant());
  auto r = tc::apa_selective_fwd_train(q.data(), k.data(), kq.data(), v.data(),
                                       scale, zthr, is_causal);
    return r;
  }();
  NDArray out = std::get<0>(r);
  NDArray lse = std::get<1>(r);
  NDArray thr = std::get<2>(r);
  // capture detached NDArrays (q/k/kq/v data + saved stats) for the backward.
  NDArray qd = q.data(), kd = k.data(), kqd = kq.data(), vd = v.data();
  if (tc::bp_kernel_2_get_variant() != "a") {
    const std::string variant=tc::bp_kernel_2_get_variant();
    return Tensor::from_op(out, {q,k,v}, "apa_selective_train",
        [q,k,v,qd,kd,kqd,vd,lse,thr,out,scale,is_causal,variant](const NDArray& g) {
          auto d=tc::apa_selective_bwd_variant(qd,kd,kqd,vd,g,lse,thr,out,scale,is_causal,variant);
          q.v->accumulate_grad(std::get<0>(d));
          k.v->accumulate_grad(std::get<1>(d));
          v.v->accumulate_grad(std::get<2>(d));
        },
        // ENG9C-F1 R-C1. Prior art: dV = P^T dO, the attention backward (Dao et al., FlashAttention, 2022), taken.
        variant == "b" || variant == "f_pass_a"
            ? SavedSlots{saved_input(0, qd, {0, 1, 2}), saved_input(1, kd, {0, 1, 2}),
                         saved_aux("kq", kqd, {0, 1, 2}), saved_input(2, vd, {0, 1})}
            : SavedSlots{saved_input(0, qd, {0, 1, 2}), saved_input(1, kd, {0, 1, 2}),
                         saved_aux("kq", kqd, {0, 1, 2}), saved_input(2, vd, {0, 1}), saved_output(out, {0, 1})});
  }
  return Tensor::from_op(out, {q, k, v}, "apa_selective_train",
      [q, k, v, qd, kd, kqd, vd, lse, thr, scale, is_causal](const NDArray& g) {
        auto d = tc::apa_selective_bwd(qd, kd, kqd, vd, g, lse, thr,
                                       scale, is_causal);
        q.v->accumulate_grad(std::get<0>(d));
        k.v->accumulate_grad(std::get<1>(d));
        v.v->accumulate_grad(std::get<2>(d));
      },
      {saved_input(0, qd, {0, 1, 2}), saved_input(1, kd, {0, 1, 2}), saved_aux("kq", kqd, {0, 1, 2}),
       saved_input(2, vd, {0, 1})});
}

// ------------------------------------------------------------- reductions
static Shape keepdim_shape(const Shape& in, const std::vector<int>& axes) {
  Shape s = in;
  int nd = (int)in.size();
  if (axes.empty()) { for (auto& x : s) x = 1; return s; }
  for (int ax : axes) { int d = ax < 0 ? ax + nd : ax; s[d] = 1; }
  return s;
}
Tensor sum(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  NDArray out = reduce_sum(a.data(), axes, keepdim);
  Shape in_shape = a.shape();
  Shape kshape = keepdim_shape(in_shape, axes);
  return Tensor::from_op(out, {a}, "sum", [a, in_shape, kshape](const NDArray& g) {
    NDArray gk = g.reshape(kshape);  // restore reduced dims as size 1
    NDArray bcast = nadd(NDArray::zeros(in_shape, a.dtype(), a.device()), gk);
    a.v->accumulate_grad(bcast);
  });
}
Tensor mean(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  int64_t cnt = 1;
  // BWD-F3 E3 (review BWDF1R2-F06 and its successor "mean computes unchecked geometry"): the axes are normalized,
  // range-checked and refused when repeated (NumPy's rule, tc::normalize_reduce_axes) before the count below reads
  // a.shape()[d]. Before, mean([5]) on a rank-1 tensor read the shape vector past its end, and mean([0, 0]) counted
  // the axis twice, before sum's own checks ran. Valid, distinct axes give the same normalized values, so the count
  // and the result are unchanged. Prior art: NumPy's normalize_axis_tuple ("duplicate value in axis").
  const std::vector<int> nax = tc::normalize_reduce_axes("mean", axes, a.shape());
  // BWD-F4 H1 (review BWDF1R3-F01): the count is computed without signed overflow. Before, the selected extents were
  // multiplied in axis order in int64, so an empty tensor reshaped to [2^32, 2^32, 0, 0] made mean([0, 1, 2])
  // multiply 2^32 by 2^32 (2^64, signed overflow) before the 0 was reached. Now: decide emptiness first (any
  // selected extent 0 gives count 0, the value the old product gave whenever it did not overflow), then multiply
  // with a checked product and refuse an overflowing one before any work (sum below has not run). Every input
  // whose product does not overflow gets the same count as before. Prior art: GCC's __builtin_mul_overflow (2015);
  // NumPy's rule that an empty reduction axis gives count 0; the same decide-emptiness-first rule in the reducer
  // (kernels.cu, BWD-F2 R7) and in P1T-FIX2's numel_of. No other prior art known to me.
  if (axes.empty()) {
    cnt = a.data().numel();
  } else {
    bool selected_empty = false;
    for (int d : nax) selected_empty = selected_empty || a.shape()[d] == 0;
    if (selected_empty) {
      cnt = 0;
    } else {
      for (int d : nax) {
        if (__builtin_mul_overflow(cnt, a.shape()[d], &cnt)) {
          std::string st = "[", at = "[";
          for (size_t i = 0; i < a.shape().size(); ++i) st += (i ? ", " : "") + std::to_string(a.shape()[i]);
          for (size_t i = 0; i < nax.size(); ++i) at += (i ? ", " : "") + std::to_string(axes[i]);
          throw std::overflow_error("mean: the reduced element count of " + st + "] overflows int64 (axes " + at +
                                    "]); refused before any allocation");
        }
      }
    }
  }
  return mul_scalar(sum(a, axes, keepdim), 1.0 / (double)cnt);
}

// ------------------------------------------------------------- shape
Tensor reshape(const Tensor& a, const Shape& shape) {
  NDArray out = a.data().reshape(shape);
  Shape in_shape = a.shape();
  return Tensor::from_op(out, {a}, "reshape", [a, in_shape](const NDArray& g) {
    a.v->accumulate_grad(g.reshape(in_shape));
  });
}
Tensor transpose_last(const Tensor& a) {
  NDArray out = transpose2d_last(a.data());
  return Tensor::from_op(out, {a}, "transpose", [a](const NDArray& g) {
    a.v->accumulate_grad(transpose2d_last(g));
  });
}

// ------------------------------------------------------------- composite
Tensor softmax(const Tensor& a, int axis) {
  NDArray mx = reduce_max(a.data(), {axis}, /*keepdim=*/true);  // constant (stop-grad)
  Tensor shifted = sub(a, Tensor::make(mx, false));
  Tensor e = exp(shifted);
  Tensor s = sum(e, {axis}, /*keepdim=*/true);
  return div(e, s);
}
Tensor mse_loss(const Tensor& pred, const Tensor& target) {
  Tensor d = sub(pred, target);
  return mean(mul(d, d), {}, false);
}

// ------------------------------------------------------------- Phase 2
Tensor pow_scalar(const Tensor& a, double p) {
  NDArray out = ew_pow(a.data(), p);
  return Tensor::from_op(out, {a}, "pow", [a, p](const NDArray& g) {
    // d/dx x^p = p * x^(p-1)
    // ENG1 E2 (FP16-POW1): for float16/bfloat16 inputs, x^(p-1) overflowed in the input dtype (p = -0.5, x = 1e-5:
    // 3.2e7 > 65504). Those inputs now compute g * p * x^(p-1) in float32 per element, with the same operations in
    // the same order as below, and cast the product to the input dtype once. float32 runs the unchanged line below.
    // Prior art: mixed-precision training's float32 math for half-precision tensors (Micikevicius et al., 2018,
    // "Mixed Precision Training", ICLR; unverified -- lead to check) and PyTorch's opmath_type upcast in its pow
    // backward kernels (unverified -- lead to check: "pow_tensor_scalar_backward opmath"). Taken: compute wide, round
    // once. Ours: the choice of the engine's existing astype/ew_pow/nmuls/nmul ops for it.
    const DType dt = a.data().dtype;
    if (dt == DType::Float16 || dt == DType::BFloat16) {
      NDArray x32 = a.data().astype(DType::Float32);
      NDArray g32 = g.astype(DType::Float32);
      a.v->accumulate_grad(nmul(g32, nmuls(ew_pow(x32, p - 1.0), p)).astype(dt));
      return;
    }
    a.v->accumulate_grad(nmul(g, nmuls(ew_pow(a.data(), p - 1.0), p)));
  }, {saved_input(0, a.data(), {0})});
}
Tensor sub_scalar(const Tensor& a, double s) { return add_scalar(a, -s); }

Tensor compare(const Tensor& a, const Tensor& b, int op) {
  return Tensor::make(tc::compare(a.data(), b.data(), op), false);
}
Tensor compare_scalar(const Tensor& a, double s, int op) {
  return Tensor::make(tc::compare_scalar(a.data(), s, op), false);
}

Tensor where(const Tensor& cond, const Tensor& x, const Tensor& y) {
  NDArray out = where_nd(cond.data(), x.data(), y.data());
  NDArray c = cond.data();  // constant
  return Tensor::from_op(out, {x, y}, "where", [x, y, c](const NDArray& g) {
    NDArray z = NDArray::zeros(g.shape, g.dtype, g.device);
    x.v->accumulate_grad(where_nd(c, g, z));
    y.v->accumulate_grad(where_nd(c, z, g));
  }, {saved_aux("cond", c, {0, 1})});
}
Tensor masked_fill(const Tensor& a, const Tensor& mask, double value) {
  // BWD-F1 Z2: the where below broadcasts mask against a; check it with NumPy's rule before the fill's allocation (a
  // CUDA call), so a refusal comes first. Prior art: NumPy's broadcasting rule (kernels.cu broadcast_shape).
  (void)tc::broadcast_shapes(mask.data().shape, a.data().shape);
  // BWD-F2 R2: where_nd's Dim3Spec rank, checked before the fill's allocation too. R5 needs nothing here: where_nd
  // loads the mask in its own dtype (a bool mask is no longer read as a's dtype), and fill and a share a's dtype.
  {
    auto text = [](const Shape& s) {
      std::string t = "[";
      for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
      return t + "]";
    };
    tc::check_meta_rank("masked_fill", std::max(mask.data().ndim(), a.data().ndim()),
                        "mask " + text(mask.data().shape) + ", a " + text(a.data().shape));
  }
  if (a.device().is_cuda() && a.data().numel() > 0 &&  // ENG8H-F1 R-HF3
      (a.dtype() == DType::Float32 || a.dtype() == DType::Float16 || a.dtype() == DType::BFloat16))
    tc::require_cuda_storage("where", {{"c", &mask.data()}});
  NDArray fill = NDArray::full(a.shape(), value, a.dtype(), a.device());
  NDArray out = where_nd(mask.data(), fill, a.data());
  NDArray m = mask.data();
  return Tensor::from_op(out, {a}, "masked_fill", [a, m](const NDArray& g) {
    NDArray z = NDArray::zeros(g.shape, g.dtype, g.device);
    a.v->accumulate_grad(where_nd(m, z, g));  // grad only where not filled
  }, {saved_aux("mask", m, {0})});
}

Tensor max(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  NDArray out = reduce_max(a.data(), axes, keepdim);
  NDArray mxk = reduce_max(a.data(), axes, true);  // keepdim for broadcasting
  Shape in_shape = a.shape();
  Shape kshape = keepdim_shape(in_shape, axes);
  std::vector<int> ax = axes;
  return Tensor::from_op(out, {a}, "max", [a, mxk, in_shape, kshape, ax](const NDArray& g) {
    NDArray mask = tc::compare(a.data(), broadcast_to(mxk, in_shape), 4);  // ==max
    NDArray cnt = broadcast_to(reduce_sum(mask, ax, true), in_shape);
    NDArray gk = broadcast_to(g.reshape(kshape), in_shape);
    a.v->accumulate_grad(ndiv(nmul(gk, mask), cnt));
  }, {saved_input(0, a.data(), {0})});
}
Tensor min(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  NDArray out = reduce_min(a.data(), axes, keepdim);
  NDArray mnk = reduce_min(a.data(), axes, true);
  Shape in_shape = a.shape();
  Shape kshape = keepdim_shape(in_shape, axes);
  std::vector<int> ax = axes;
  return Tensor::from_op(out, {a}, "min", [a, mnk, in_shape, kshape, ax](const NDArray& g) {
    NDArray mask = tc::compare(a.data(), broadcast_to(mnk, in_shape), 4);
    NDArray cnt = broadcast_to(reduce_sum(mask, ax, true), in_shape);
    NDArray gk = broadcast_to(g.reshape(kshape), in_shape);
    a.v->accumulate_grad(ndiv(nmul(gk, mask), cnt));
  }, {saved_input(0, a.data(), {0})});
}
Tensor var(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  Tensor m = mean(a, axes, /*keepdim=*/true);
  Tensor d = sub(a, m);
  return mean(mul(d, d), axes, keepdim);  // population variance (ddof=0)
}
Tensor std(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  return sqrt(var(a, axes, keepdim));
}
Tensor prod(const Tensor& a, const std::vector<int>& axes, bool keepdim) {
  NDArray out = reduce_prod(a.data(), axes, keepdim);
  NDArray pk = reduce_prod(a.data(), axes, true);
  Shape in_shape = a.shape();
  Shape kshape = keepdim_shape(in_shape, axes);
  return Tensor::from_op(out, {a}, "prod", [a, pk, in_shape, kshape](const NDArray& g) {
    NDArray gk = broadcast_to(g.reshape(kshape), in_shape);
    NDArray pb = broadcast_to(pk.reshape(kshape), in_shape);
    a.v->accumulate_grad(ndiv(nmul(gk, pb), a.data()));  // g * prod / x
  }, {saved_input(0, a.data(), {0})});
}
Tensor argmax(const Tensor& a, int axis) { return Tensor::make(reduce_arg(a.data(), axis, true), false); }
Tensor argmin(const Tensor& a, int axis) { return Tensor::make(reduce_arg(a.data(), axis, false), false); }
Tensor argmax_last_axis(const Tensor& a) { return Tensor::make(tc::argmax_last_axis(a.data()), false); }
Tensor cumsum(const Tensor& a, int axis) {
  NDArray out = cumsum_nd(a.data(), axis);
  return Tensor::from_op(out, {a}, "cumsum", [a, axis](const NDArray& g) {
    // grad_i = sum_{j>=i} g_j = flip(cumsum(flip(g)))
    a.v->accumulate_grad(flip_nd(cumsum_nd(flip_nd(g, {axis}), axis), {axis}));
  });
}
Tensor gather(const Tensor& a, int dim, const Tensor& index) {
  NDArray out = gather_nd(a.data(), dim, index.data());
  NDArray idx = index.data();
  Shape in_shape = a.shape();
  DType dt = a.dtype();
  return Tensor::from_op(out, {a}, "gather", [a, idx, in_shape, dt, dim](const NDArray& g) {
    a.v->accumulate_grad(scatter_add_nd(in_shape, dt, dim, idx, g));
  }, {saved_aux("index", idx, {0})});
}
Tensor flip(const Tensor& a, const std::vector<int>& dims) {
  NDArray out = flip_nd(a.data(), dims);
  return Tensor::from_op(out, {a}, "flip", [a, dims](const NDArray& g) {
    a.v->accumulate_grad(flip_nd(g, dims));
  });
}
std::tuple<Tensor, Tensor> topk(const Tensor& a, int k, bool largest) {
  NDArray vals_nd, idx_nd;
  std::tie(vals_nd, idx_nd) = tc::topk_nd(a.data(), k, largest);
  Shape in_shape = a.shape();
  NDArray idx = idx_nd;
  DType dt = a.dtype();
  int dim = a.ndim() - 1;
  Tensor values = Tensor::from_op(vals_nd, {a}, "topk", [a, idx, in_shape, dt, dim](const NDArray& g) {
    a.v->accumulate_grad(scatter_add_nd(in_shape, dt, dim, idx, g));
  }, {saved_aux("idx", idx, {0})});
  return {values, Tensor::make(idx_nd, false)};
}

Tensor permute(const Tensor& a, const std::vector<int>& dims) {
  NDArray out = tc::permute(a.data(), dims);
  std::vector<int> inv(dims.size());
  int nd = (int)dims.size();
  for (int d = 0; d < nd; ++d) { int sd = dims[d] < 0 ? dims[d] + nd : dims[d]; inv[sd] = d; }
  return Tensor::from_op(out, {a}, "permute", [a, inv](const NDArray& g) {
    a.v->accumulate_grad(tc::permute(g, inv));
  });
}
Tensor transpose(const Tensor& a, int dim0, int dim1) {
  int nd = a.ndim();
  std::vector<int> dims(nd);
  for (int d = 0; d < nd; ++d) dims[d] = d;
  int i = dim0 < 0 ? dim0 + nd : dim0, j = dim1 < 0 ? dim1 + nd : dim1;
  int tmp = dims[i]; dims[i] = dims[j]; dims[j] = tmp;
  return permute(a, dims);
}
Tensor squeeze(const Tensor& a, int dim) {
  int nd = a.ndim();
  int d = dim < 0 ? dim + nd : dim;
  Shape s;
  for (int i = 0; i < nd; ++i) if (i != d || a.shape()[i] != 1) s.push_back(a.shape()[i]);
  return reshape(a, s);
}
Tensor unsqueeze(const Tensor& a, int dim) {
  int nd = a.ndim();
  int d = dim < 0 ? dim + nd + 1 : dim;
  Shape s = a.shape();
  s.insert(s.begin() + d, 1);
  return reshape(a, s);
}
Tensor expand(const Tensor& a, const Shape& shape) {
  NDArray out = broadcast_to(a.data(), shape);
  Shape in_shape = a.shape();
  return Tensor::from_op(out, {a}, "expand", [a, in_shape](const NDArray& g) {
    a.v->accumulate_grad(reduce_to(g, in_shape));
  });
}
Tensor flatten(const Tensor& a, int start_dim, int end_dim) {
  int nd = a.ndim();
  int s = start_dim < 0 ? start_dim + nd : start_dim;
  int e = end_dim < 0 ? end_dim + nd : end_dim;
  Shape out;
  for (int d = 0; d < s; ++d) out.push_back(a.shape()[d]);
  int64_t merged = 1;
  for (int d = s; d <= e; ++d)
    if (a.shape()[d] == 0) merged = 0;
  for (int d = s; d <= e && merged != 0; ++d)
    if (__builtin_mul_overflow(merged, a.shape()[d], &merged))
      throw std::overflow_error("flatten: the merged extent product overflows int64; refused");
  out.push_back(merged);
  for (int d = e + 1; d < nd; ++d) out.push_back(a.shape()[d]);
  return reshape(a, out);
}
Tensor cat(const std::vector<Tensor>& ts, int dim) {
  std::vector<NDArray> datas;
  for (auto& t : ts) datas.push_back(t.data());
  NDArray out = cat_nd(datas, dim);
  int nd = ts[0].ndim();
  int d = dim < 0 ? dim + nd : dim;
  std::vector<int64_t> sizes;
  for (auto& t : ts) sizes.push_back(t.shape()[d]);
  return Tensor::from_op(out, ts, "cat", [ts, d, sizes](const NDArray& g) {
    int64_t start = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
      ts[i].v->accumulate_grad(slice_nd(g, d, start, sizes[i]));
      start += sizes[i];
    }
  });
}
Tensor stack(const std::vector<Tensor>& ts, int dim) {
  // BWD-F1 Amendment 1 C2: NumPy's stack rule (every shape equal; dim in [-(ndim+1), ndim]), dtype and device, checked
  // on the host before any unsqueeze or allocation. Before, an empty list read ts[0] (in cat) and a dim out of range
  // reached unsqueeze's insert past the end of the shape vector; a mismatch reached cat_nd unchecked.
  // Prior art: numpy.stack's rules (taken as the reference); ours: the placement.
  {
    std::vector<NDArray> datas;
    datas.reserve(ts.size());
    for (auto& t : ts) datas.push_back(t.data());
    (void)tc::check_copy_operands("stack", datas, dim, /*all_extents=*/true);
  }
  std::vector<Tensor> expanded;
  for (auto& t : ts) expanded.push_back(unsqueeze(t, dim));
  return cat(expanded, dim);
}

Tensor log_softmax(const Tensor& a, int axis) {
  NDArray mx = reduce_max(a.data(), {axis}, true);  // constant
  Tensor shifted = sub(a, Tensor::make(mx, false));
  Tensor s = sum(exp(shifted), {axis}, true);
  return sub(shifted, log(s));
}
Tensor cross_entropy(const Tensor& logits, const Tensor& onehot) {
  const NDArray& lg = logits.data();
  tc::DeferredStorageCheck pending("ew_binary", {{"a", &onehot.data()}},  // ENG8H-F2 R-HG2 R-HG3
                                   lg.device.is_cuda(), true);  // ENG8H-F4 R-HI1
  Tensor ls = log_softmax(logits, -1);
  Tensor per = sum(mul(onehot, ls), {-1}, false);
  return mul_scalar(mean(per, {}, false), -1.0);
}

Tensor detach(const Tensor& a) { return Tensor::make(a.data(), false); }

Tensor cast(const Tensor& a, DType dt) {
  if (dt == a.dtype()) return a;
  NDArray out = a.data().astype(dt);
  DType src = a.dtype();
  return Tensor::from_op(out, {a}, "cast", [a, src](const NDArray& g) {
    a.v->accumulate_grad(g.astype(src));
  });
}

Tensor im2col(const Tensor& a, int kh, int kw, int sh, int sw, int ph, int pw) {
  NDArray out = tc::im2col(a.data(), kh, kw, sh, sw, ph, pw);
  Shape xs = a.shape();
  return Tensor::from_op(out, {a}, "im2col", [a, xs, kh, kw, sh, sw, ph, pw](const NDArray& g) {
    a.v->accumulate_grad(tc::col2im(g, xs, kh, kw, sh, sw, ph, pw));
  });
}
Tensor col2im(const Tensor& cols, int64_t N, int64_t C, int64_t OH, int64_t OW,
              int kh, int kw, int sh, int sw, int ph, int pw) {
  Shape xs = {N, C, OH, OW};
  NDArray out = tc::col2im(cols.data(), xs, kh, kw, sh, sw, ph, pw);
  return Tensor::from_op(out, {cols}, "col2im", [cols, kh, kw, sh, sw, ph, pw](const NDArray& g) {
    cols.v->accumulate_grad(tc::im2col(g, kh, kw, sh, sw, ph, pw));
  });
}
Tensor avg_pool2d(const Tensor& a, int kh, int kw, int sh, int sw, int ph, int pw) {
  NDArray out = tc::avgpool2d(a.data(), kh, kw, sh, sw, ph, pw);
  Shape xs = a.shape();
  return Tensor::from_op(out, {a}, "avg_pool2d", [a, xs, kh, kw, sh, sw, ph, pw](const NDArray& g) {
    a.v->accumulate_grad(tc::avgpool2d_bwd(g, xs, kh, kw, sh, sw, ph, pw));
  });
}
Tensor max_pool2d(const Tensor& a, int kh, int kw, int sh, int sw, int ph, int pw) {
  NDArray argmax;
  NDArray out = tc::maxpool2d(a.data(), kh, kw, sh, sw, ph, pw, argmax);
  Shape xs = a.shape();
  return Tensor::from_op(out, {a}, "max_pool2d", [a, argmax, xs](const NDArray& g) {
    a.v->accumulate_grad(tc::maxpool2d_bwd(g, argmax, xs));
  });
}

Tensor embedding(const Tensor& weight, const Tensor& idx) {
  NDArray out = embedding_forward(weight.data(), idx.data());
  NDArray idx_nd = idx.data();
  Shape wshape = weight.shape();
  DType wdt = weight.dtype();
  return Tensor::from_op(out, {weight}, "embedding", [weight, idx_nd, wshape, wdt](const NDArray& g) {
    weight.v->accumulate_grad(embedding_backward(g, idx_nd, wshape, wdt));
  }, {saved_aux("idx", idx_nd, {0})});
}

}  // namespace ops
}  // namespace tc

// BP-KERNEL-1 opt-in validation; no default autograd closure is changed.
// Prior art: existing Project-Tensor NDArray dispatch (2026); ours: explicit
// micro-census variant selection and input guards. No new gradient algorithm.
namespace tc {
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_bk3_cuda(
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    float, bool, const std::string&);
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_bk2_cuda(
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    float, bool, const std::string&);
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_bk1_cuda(
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    float, bool, const std::string&);
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_variant(
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    const NDArray&, const NDArray&, const NDArray&, const NDArray&,
    float, bool, const std::string&);
}

namespace tc {
std::tuple<NDArray, NDArray, NDArray> apa_selective_bwd_variant(
    const NDArray& q, const NDArray& k, const NDArray& kq, const NDArray& v,
    const NDArray& dO, const NDArray& lse, const NDArray& thr, const NDArray& out,
    float scale, bool is_causal, const std::string& variant) {
  if (variant!="a" && variant!="b" && variant!="c" && variant!="d" && variant!="f" && variant!="f_pass_a" && variant!="g1" && variant!="g2")
    throw std::runtime_error("BP-KERNEL-1: expected explicit variant a/b/c/d/f/f_pass_a");
  if (q.ndim()!=4 || k.ndim()!=4 || v.ndim()!=4 || kq.shape!=k.shape)
    throw std::runtime_error("BP-KERNEL-1: invalid q/k/kq/v rank or shape");
  const auto B=q.shape[0], H=q.shape[1], L=q.shape[2], D=q.shape[3];
  const auto KVH=k.shape[1], S=k.shape[2], VD=v.shape[3];
  if (B<=0 || H<=0 || L<=0 || S<L || D<=0 || VD<=0 || KVH<=0 || H%KVH ||
      D>512 || VD>512 || B*H*L>2147483647 || S>2147483647 ||
      k.shape!=Shape{B,KVH,S,D} || v.shape!=Shape{B,KVH,S,VD} ||
      dO.shape!=Shape{B,H,L,VD} || out.shape!=dO.shape ||
      lse.shape!=Shape{B,H,L} || thr.shape!=lse.shape)
    throw std::runtime_error("BP-KERNEL-1: invalid attention geometry");
  if (q.dtype!=DType::Float32 && q.dtype!=DType::Float16 && q.dtype!=DType::BFloat16)
    throw std::runtime_error("BP-KERNEL-1: expected floating dtype");
  for (const NDArray* x : {&q,&k,&kq,&v,&dO,&out,&lse,&thr}) {
    if (!x->device.is_cuda() || x->device.index!=q.device.index || !x->defined())
      throw std::runtime_error("BP-KERNEL-1: expected same CUDA device");
    const DType expected=(x==&lse || x==&thr)?DType::Float32:q.dtype;
    if (x->dtype!=expected) throw std::runtime_error("BP-KERNEL-1: dtype mismatch");
  }
  if (variant=="a") return apa_selective_bwd(q,k,kq,v,dO,lse,thr,scale,is_causal);
  // Prior art: Project-Tensor explicit dispatch (2026), taken; g opt-in ours.
  if (variant=="g1" || variant=="g2")
    return apa_selective_bwd_bk3_cuda(q,k,kq,v,dO,lse,thr,out,scale,is_causal,variant);
  if (variant=="f" || variant=="f_pass_a")
    return apa_selective_bwd_bk2_cuda(q,k,kq,v,dO,lse,thr,out,scale,is_causal,variant);
  return apa_selective_bwd_bk1_cuda(q,k,kq,v,dO,lse,thr,out,scale,is_causal,variant);
}
}
