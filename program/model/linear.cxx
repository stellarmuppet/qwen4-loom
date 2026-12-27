// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 native BF16 dense projections, panel layout, embedding/vocabulary
// dot providers, shared expert gate/up, RMSNorm, SwiGLU, and residual helpers.
// Dense and shared weights are BF16 (attention/GDN/PLE/shared panels use the
// 64 KiB stripe permutation from the preview checkpoint recipe). Router and
// vocabulary tables are native BF16; the router gate is widened to F32 by the
// prepare stage.

#include "model_math.h"

#include <loomcxx/target.h>

// --- Shared helpers ------------------------------------------------------

[[loom::pure, loom::inline, loom::symbol("qwen4_projection_bytes")]]
Index qwen4_projection_bytes(Index elements) {
  Offset c2 = Offset{2};
  return loom::index::cast(loom::index::scale(elements, c2));
}

[[loom::pure, loom::inline, loom::symbol("qwen4_gguf")]]
bool qwen4_gguf() { return false; }

[[loom::pure, loom::inline]]
static Index qwen4_workgroup_count(Index work, Index per_worker) {
  (void)per_worker;
  Index capped = loom::index::min(work, Index{1024});
  return loom::index::max(capped, Index{1});
}

[[loom::inline]]
static Index qwen4_read_live_tokens(Bytes epoch, Index capacity) {
  auto header = loom::buffer::view<3>(loom::buffer::cast<int>(epoch), {});
  int word = loom::view::load(header, Index{0});
  Index value = loom::index::cast(word);
  loom::assume(loom::predicate::range(value, 0, capacity));
  return value;
}

[[loom::inline]]
static Index qwen4_output_capacity() {
  Index spans = flash_next_span_capacity;
  Index width = flash_next_verification_width;
  bool ordinary = width == Index{0};
  Index outputs = ordinary ? Index{1} : width;
  Index count = spans * outputs;
  Index tokens = flash_next_token_count;
  return loom::index::ult(count, tokens) ? count : tokens;
}

using BFloat = std::bfloat16_t;
using StripeView = loom::type::view<loom::type::shape<256>, const BFloat>;

// Map a logical BF16 matrix row/stripe into the checkpoint's 64 KiB panel
// permutation (16 x 8 transpose of 256-coefficient stripes).
[[loom::pure, loom::inline]]
static StripeView qwen4_bf16_panel_stripe(ConstBytes weight, Index row,
                                          Index width, Index column) {
  Index stripes = width / Index{256};
  Index col = column / Index{256};
  Index linear = row * stripes + col;
  Index tile = linear / Index{128};
  Index x = linear % Index{16};
  Index line = linear / Index{16};
  Index y = line % Index{8};
  Offset tile_bytes = Offset{65536};
  Offset stripe_bytes = Offset{512};
  Offset start = loom::index::scale(tile, tile_bytes);
  Index ordinal = x * Index{8} + y;
  Offset relative = loom::index::scale(ordinal, stripe_bytes);
  Offset origin = start + relative;
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  return loom::buffer::view<256>(weight_bf16, origin, {});
}

[[loom::inline]]
static float qwen4_dense_dot_panel(Index token, Index row, Index inputs,
                                   ConstBytes weight, Bytes input) {
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{token + Index{1}, inputs});
  float total = 0.0f;
  Index blocks = inputs / Index{256};
  for (Index b = Index{0}; b < blocks; b = b + Index{1}) {
    Index base = b * Index{256};
    StripeView stripe = qwen4_bf16_panel_stripe(weight, row, inputs, base);
    for (Index j = Index{0}; j < Index{256}; j = j + Index{1}) {
      Index column = base + j;
      loom::assume(loom::predicate::ge(column, 0) &&
                   loom::predicate::lt(column, inputs));
      auto x = loom::view::load(input_view, token, column);
      auto w = loom::view::load(stripe, j);
      total = total + static_cast<float>(x) * static_cast<float>(w);
    }
  }
  return total;
}

[[loom::inline]]
static float qwen4_dense_dot_raw(Index token, Index row, Index inputs,
                                 ConstBytes weight, Bytes input,
                                 Index weight_rows) {
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{token + Index{1}, inputs});
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, inputs});
  float total = 0.0f;
  for (Index col = Index{0}; col < inputs; col = col + Index{1}) {
    loom::assume(loom::predicate::ge(col, 0) &&
                 loom::predicate::lt(col, inputs));
    auto x = loom::view::load(input_view, token, col);
    auto w = loom::view::load(weight_view, row, col);
    total = total + static_cast<float>(x) * static_cast<float>(w);
  }
  (void)weight_rows;
  return total;
}

[[loom::inline]]
static float qwen4_dot8_scalar(Bytes input, Index width, Index token, Index col,
                               Bytes weight, Index row) {
  auto in_bf16 = loom::buffer::cast<const BFloat>(input);
  auto w_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      in_bf16, Offset{0}, loom::type::indices{token + Index{1}, width});
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      w_bf16, Offset{0}, loom::type::indices{row + Index{1}, width});
  float sum = 0.0f;
  for (Index e = Index{0}; e < Index{8}; e = e + Index{1}) {
    auto x = loom::view::load(input_view, token, col + e);
    auto w = loom::view::load(weight_view, row, col + e);
    sum = sum + static_cast<float>(x) * static_cast<float>(w);
  }
  return sum;
}

[[loom::inline]]
static float qwen4_swiglu_bf16(float gate, float up) {
  float neg = -gate;
  float exponential = loom::scalar::approximate::expf(neg);
  float denominator = 1.0f + exponential;
  float silu = gate / denominator;
  return static_cast<float>(static_cast<BFloat>(silu * up));
}

// --- Dense projection kernels -------------------------------------------

struct Qwen4Batch8 {
  float v0;
  float v1;
  float v2;
  float v3;
  float v4;
  float v5;
  float v6;
  float v7;
};

struct Qwen4Batch4 {
  float v0;
  float v1;
  float v2;
  float v3;
};

[[loom::inline]]
static void qwen4_store_dense_f32(Bytes output, Index end, Index width,
                                  Index token, Index row, float value) {
  loom::assume(loom::predicate::ge(token, 0) &&
               loom::predicate::lt(token, end));
  auto out_f32 = loom::buffer::cast<float>(output);
  auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      out_f32, Offset{0}, loom::type::indices{end, width});
  loom::view::store(value, view, token, row);
}

[[loom::inline]]
static void qwen4_store_dense_bf16(Bytes output, Index end, Index width,
                                   Index token, Index row, float value) {
  loom::assume(loom::predicate::ge(token, 0) &&
               loom::predicate::lt(token, end));
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      out_bf16, Offset{0}, loom::type::indices{end, width});
  loom::view::store(static_cast<BFloat>(value), view, token, row);
}

[[loom::inline]]
static Qwen4Batch8 qwen4_bf16_cohort8(Index row, Index inputs, Index first,
                                      Index end, Bytes input, ConstBytes weight,
                                      Index lane, Index group_size,
                                      bool panels) {
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  loom::assume(loom::predicate::multiple_of(inputs, Index{256}));
  Index count = inputs / (group_size * Index{8});
  loom::assume(loom::predicate::ge(first, 0));
  loom::assume(loom::predicate::ge(end, 1));
  loom::assume(loom::predicate::lt(first, end));
  Index last = end - Index{1};
  Index t0 = first;
  Index t1 = loom::index::min(first + Index{1}, last);
  Index t2 = loom::index::min(first + Index{2}, last);
  Index t3 = loom::index::min(first + Index{3}, last);
  Index t4 = loom::index::min(first + Index{4}, last);
  Index t5 = loom::index::min(first + Index{5}, last);
  Index t6 = loom::index::min(first + Index{6}, last);
  Index t7 = loom::index::min(first + Index{7}, last);
  loom::assume(loom::predicate::ge(last, 0) &&
               loom::predicate::lt(last, end));
  loom::assume(loom::predicate::ge(t0, 0) && loom::predicate::lt(t0, end));
  loom::assume(loom::predicate::ge(t1, 0) && loom::predicate::lt(t1, end));
  loom::assume(loom::predicate::ge(t2, 0) && loom::predicate::lt(t2, end));
  loom::assume(loom::predicate::ge(t3, 0) && loom::predicate::lt(t3, end));
  loom::assume(loom::predicate::ge(t4, 0) && loom::predicate::lt(t4, end));
  loom::assume(loom::predicate::ge(t5, 0) && loom::predicate::lt(t5, end));
  loom::assume(loom::predicate::ge(t6, 0) && loom::predicate::lt(t6, end));
  loom::assume(loom::predicate::ge(t7, 0) && loom::predicate::lt(t7, end));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{end, inputs});
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, inputs});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  Index lane_column = lane * Index{8};
  if (first + Index{1} >= end) {
    Float4 a0 = zero;
    for (Index k = Index{0}; k < count; k = k + Index{1}) {
      Index col = k * (group_size * Index{8}) + lane_column;
      BFloat8 w;
      if (panels) {
        Index stripe_index = (k * group_size) / Index{32};
        Index within = (k * group_size) % Index{32} + lane;
        StripeView stripe = qwen4_bf16_panel_stripe(
            weight, row, inputs, stripe_index * Index{256});
        w = loom::vector::load<BFloat8>(
            stripe, loom::type::indices{within * Index{8}});
      } else {
        w = loom::vector::load<BFloat8>(weight_view,
                                        loom::type::indices{row, col});
      }
      BFloat8 x0 = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t0, col});
      a0 = loom::vector::dot2f(x0, w, a0);
    }
    float s0 = loom::vector::reduce::addf(a0, 0.0f);
    return {s0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }
  Float4 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  Float4 a4 = zero, a5 = zero, a6 = zero, a7 = zero;
  for (Index k = Index{0}; k < count; k = k + Index{1}) {
    Index col = k * (group_size * Index{8}) + lane_column;
    BFloat8 w;
    if (panels) {
      Index stripe_index = (k * group_size) / Index{32};
      Index within = (k * group_size) % Index{32} + lane;
      StripeView stripe = qwen4_bf16_panel_stripe(
          weight, row, inputs, stripe_index * Index{256});
      w = loom::vector::load<BFloat8>(
          stripe, loom::type::indices{within * Index{8}});
    } else {
      w = loom::vector::load<BFloat8>(weight_view,
                                      loom::type::indices{row, col});
    }
    BFloat8 x0 = loom::vector::load<BFloat8>(input_view,
                                             loom::type::indices{t0, col});
    a0 = loom::vector::dot2f(x0, w, a0);
    if (first + Index{1} < end) {
      BFloat8 x1 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t1, col});
      a1 = loom::vector::dot2f(x1, w, a1);
    }
    if (first + Index{2} < end) {
      BFloat8 x2 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t2, col});
      a2 = loom::vector::dot2f(x2, w, a2);
    }
    if (first + Index{3} < end) {
      BFloat8 x3 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t3, col});
      a3 = loom::vector::dot2f(x3, w, a3);
    }
    if (first + Index{4} < end) {
      BFloat8 x4 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t4, col});
      a4 = loom::vector::dot2f(x4, w, a4);
    }
    if (first + Index{5} < end) {
      BFloat8 x5 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t5, col});
      a5 = loom::vector::dot2f(x5, w, a5);
    }
    if (first + Index{6} < end) {
      BFloat8 x6 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t6, col});
      a6 = loom::vector::dot2f(x6, w, a6);
    }
    if (first + Index{7} < end) {
      BFloat8 x7 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t7, col});
      a7 = loom::vector::dot2f(x7, w, a7);
    }
  }
  return {loom::vector::reduce::addf(a0, 0.0f),
          loom::vector::reduce::addf(a1, 0.0f),
          loom::vector::reduce::addf(a2, 0.0f),
          loom::vector::reduce::addf(a3, 0.0f),
          loom::vector::reduce::addf(a4, 0.0f),
          loom::vector::reduce::addf(a5, 0.0f),
          loom::vector::reduce::addf(a6, 0.0f),
          loom::vector::reduce::addf(a7, 0.0f)};
}

[[loom::inline]]
static Qwen4Batch4 qwen4_bf16_cohort4(Index row, Index inputs, Index first,
                                      Index end, Bytes input, ConstBytes weight,
                                      Index lane, Index group_size,
                                      bool panels) {
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  loom::assume(loom::predicate::multiple_of(inputs, Index{256}));
  Index count = inputs / (group_size * Index{8});
  loom::assume(loom::predicate::ge(first, 0));
  loom::assume(loom::predicate::ge(end, 1));
  loom::assume(loom::predicate::lt(first, end));
  Index last = end - Index{1};
  Index t0 = first;
  Index t1 = loom::index::min(first + Index{1}, last);
  Index t2 = loom::index::min(first + Index{2}, last);
  Index t3 = loom::index::min(first + Index{3}, last);
  loom::assume(loom::predicate::ge(last, 0) &&
               loom::predicate::lt(last, end));
  loom::assume(loom::predicate::ge(t0, 0) && loom::predicate::lt(t0, end));
  loom::assume(loom::predicate::ge(t1, 0) && loom::predicate::lt(t1, end));
  loom::assume(loom::predicate::ge(t2, 0) && loom::predicate::lt(t2, end));
  loom::assume(loom::predicate::ge(t3, 0) && loom::predicate::lt(t3, end));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{end, inputs});
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, inputs});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  Float4 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  Index lane_column = lane * Index{8};
  for (Index k = Index{0}; k < count; k = k + Index{1}) {
    Index col = k * (group_size * Index{8}) + lane_column;
    BFloat8 w;
    if (panels) {
      Index stripe_index = (k * group_size) / Index{32};
      Index within = (k * group_size) % Index{32} + lane;
      StripeView stripe = qwen4_bf16_panel_stripe(
          weight, row, inputs, stripe_index * Index{256});
      w = loom::vector::load<BFloat8>(
          stripe, loom::type::indices{within * Index{8}});
    } else {
      w = loom::vector::load<BFloat8>(weight_view,
                                      loom::type::indices{row, col});
    }
    BFloat8 x0 = loom::vector::load<BFloat8>(input_view,
                                             loom::type::indices{t0, col});
    a0 = loom::vector::dot2f(x0, w, a0);
    if (first + Index{1} < end) {
      BFloat8 x1 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t1, col});
      a1 = loom::vector::dot2f(x1, w, a1);
    }
    if (first + Index{2} < end) {
      BFloat8 x2 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t2, col});
      a2 = loom::vector::dot2f(x2, w, a2);
    }
    if (first + Index{3} < end) {
      BFloat8 x3 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t3, col});
      a3 = loom::vector::dot2f(x3, w, a3);
    }
  }
  return {loom::vector::reduce::addf(a0, 0.0f),
          loom::vector::reduce::addf(a1, 0.0f),
          loom::vector::reduce::addf(a2, 0.0f),
          loom::vector::reduce::addf(a3, 0.0f)};
}

static loom::kernel::configuration configure_project_dot(Index count, Index width) {
  Index groups = width;
  Index padded = count + Index{7};
  Index batches = padded / Index{8};
  Index workers = loom::index::min(Index{2}, loom::index::max(batches, Index{1}));
  unsigned lane_width = loom::target::subgroup::size();
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(workers), 1u},
          {lane_width, 1u, 1u}};
}

[[loom::inline]]
static void qwen4_project_rows_body(Index inputs, Index width, bool expanded,
                                    bool packed, Bytes span, Bytes input,
                                    ConstBytes weight, Bytes output) {
  (void)packed;
  loom::assume(loom::predicate::range(inputs, 512, 4096));
  loom::assume(loom::predicate::multiple_of(inputs, Index{256}));
  loom::assume(loom::predicate::range(width, 32, 8192));
  loom::assume(loom::predicate::multiple_of(width, Index{4}));
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  Index row = group;
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, width));
  Index base = worker * Index{8};
  Index step = workers * Index{8};
  for (Index first = base; first < end; first = first + step) {
    loom::assume(loom::predicate::ge(first, 0));
    Qwen4Batch8 p = qwen4_bf16_cohort8(row, inputs, first, end, input, weight,
                                       lane, group_size, true);
    if (first + Index{1} >= end) {
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      if (lane == Index{0}) {
        if (expanded) {
          qwen4_store_dense_f32(output, end, width, first, row, s0);
        } else {
          qwen4_store_dense_bf16(output, end, width, first, row, s0);
        }
      }
      continue;
    }
    float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
    float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
    float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
    float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
    float s4 = loom::template_apply<qwen4_reduce_sum>(p.v4);
    float s5 = loom::template_apply<qwen4_reduce_sum>(p.v5);
    float s6 = loom::template_apply<qwen4_reduce_sum>(p.v6);
    float s7 = loom::template_apply<qwen4_reduce_sum>(p.v7);
    if (lane == Index{0}) {
      if (expanded) {
        if (first < end) qwen4_store_dense_f32(output, end, width, first, row, s0);
        if (first + Index{1} < end) qwen4_store_dense_f32(output, end, width, first + Index{1}, row, s1);
        if (first + Index{2} < end) qwen4_store_dense_f32(output, end, width, first + Index{2}, row, s2);
        if (first + Index{3} < end) qwen4_store_dense_f32(output, end, width, first + Index{3}, row, s3);
        if (first + Index{4} < end) qwen4_store_dense_f32(output, end, width, first + Index{4}, row, s4);
        if (first + Index{5} < end) qwen4_store_dense_f32(output, end, width, first + Index{5}, row, s5);
        if (first + Index{6} < end) qwen4_store_dense_f32(output, end, width, first + Index{6}, row, s6);
        if (first + Index{7} < end) qwen4_store_dense_f32(output, end, width, first + Index{7}, row, s7);
      } else {
        if (first < end) qwen4_store_dense_bf16(output, end, width, first, row, s0);
        if (first + Index{1} < end) qwen4_store_dense_bf16(output, end, width, first + Index{1}, row, s1);
        if (first + Index{2} < end) qwen4_store_dense_bf16(output, end, width, first + Index{2}, row, s2);
        if (first + Index{3} < end) qwen4_store_dense_bf16(output, end, width, first + Index{3}, row, s3);
        if (first + Index{4} < end) qwen4_store_dense_bf16(output, end, width, first + Index{4}, row, s4);
        if (first + Index{5} < end) qwen4_store_dense_bf16(output, end, width, first + Index{5}, row, s5);
        if (first + Index{6} < end) qwen4_store_dense_bf16(output, end, width, first + Index{6}, row, s6);
        if (first + Index{7} < end) qwen4_store_dense_bf16(output, end, width, first + Index{7}, row, s7);
      }
    }
  }
}

[[loom::kernel(configure_project_dot), loom::symbol("qwen4_project")]]
void qwen4_project_kernel(Index inputs, Index width, bool expanded, bool packed,
                          Bytes span, Bytes input, ConstBytes weight,
                          Bytes output) {
  qwen4_project_rows_body(inputs, width, expanded, packed, span, input, weight,
                          output);
}

[[loom::kernel(configure_project_dot), loom::symbol("qwen4_project_tile")]]
void qwen4_project_tile_kernel(Index inputs, Index width, Bytes span,
                               Bytes input, ConstBytes weight, Bytes output) {
  qwen4_project_rows_body(inputs, width, false, false, span, input, weight,
                          output);
}

// --- Shared expert gate/up ----------------------------------------------

static loom::kernel::configuration configure_shared_gate_up(Index count) {
  Index groups = Index{512};
  Index padded = count + Index{3};
  Index blocks = padded / Index{4};
  Index units = loom::target::execution::unit_count();
  Index bounded = loom::index::min(units, Index{256});
  Index budget_groups = bounded * Index{32};
  Index available = budget_groups / groups;
  Index row_budget = loom::index::max(available, Index{1});
  Index workers = loom::index::min(blocks, row_budget);
  unsigned lane_width = loom::target::subgroup::size();
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(workers), 1u},
          {lane_width, 1u, 1u}};
}

[[loom::kernel(configure_shared_gate_up), loom::symbol("shared_gate_up")]]
void shared_gate_up_kernel(Bytes span, Bytes input, ConstBytes gate_weight,
                           ConstBytes up_weight, Bytes output) {
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  Index row = group;
  loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, Index{512}));
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  Index base = worker * Index{4};
  Index step = workers * Index{4};
  for (Index first = base; first < end; first = first + step) {
    loom::assume(loom::predicate::ge(first, 0));
    Qwen4Batch4 gate = qwen4_bf16_cohort4(row, Index{2048}, first, end, input,
                                          gate_weight, lane, group_size, true);
    Qwen4Batch4 up = qwen4_bf16_cohort4(row, Index{2048}, first, end, input,
                                        up_weight, lane, group_size, true);
    float g0 = loom::template_apply<qwen4_reduce_sum>(gate.v0);
    float g1 = loom::template_apply<qwen4_reduce_sum>(gate.v1);
    float g2 = loom::template_apply<qwen4_reduce_sum>(gate.v2);
    float g3 = loom::template_apply<qwen4_reduce_sum>(gate.v3);
    float u0 = loom::template_apply<qwen4_reduce_sum>(up.v0);
    float u1 = loom::template_apply<qwen4_reduce_sum>(up.v1);
    float u2 = loom::template_apply<qwen4_reduce_sum>(up.v2);
    float u3 = loom::template_apply<qwen4_reduce_sum>(up.v3);
    if (lane == Index{0}) {
      if (first < end) qwen4_store_dense_bf16(output, end, Index{512}, first, row, qwen4_swiglu_bf16(g0, u0));
      if (first + Index{1} < end) qwen4_store_dense_bf16(output, end, Index{512}, first + Index{1}, row, qwen4_swiglu_bf16(g1, u1));
      if (first + Index{2} < end) qwen4_store_dense_bf16(output, end, Index{512}, first + Index{2}, row, qwen4_swiglu_bf16(g2, u2));
      if (first + Index{3} < end) qwen4_store_dense_bf16(output, end, Index{512}, first + Index{3}, row, qwen4_swiglu_bf16(g3, u3));
    }  }
}

// --- QSA indexer projections --------------------------------------------

struct QwenIndexProjectionRows {
  Index dots;
  Index matrix;
};

[[loom::pure, loom::inline, loom::symbol("qwen4_index_projection_rows")]]
QwenIndexProjectionRows qwen4_index_projection_rows(Index count) {
  Index tile = Index{128};
  bool dense = count >= tile;
  return {dense ? Index{0} : count, dense ? count : Index{0}};
}

static loom::kernel::configuration configure_index_matrix(Index count,
                                                          Index width) {
  Index padded = count + Index{7};
  Index batches = padded / Index{8};
  Index workers = loom::index::min(Index{2}, loom::index::max(batches, Index{1}));
  return {{loom::index::cast<unsigned>(width),
           loom::index::cast<unsigned>(workers), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_index_matrix), loom::symbol("qwen4_index_matrix")]]
void qwen4_index_matrix_kernel(Index width_arg, Bytes span, Bytes input,
                               ConstBytes weight, Bytes output) {
  Index width = width_arg;
  loom::assume(loom::predicate::range(width, 1, 8192));
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, width));
  Index base = worker * Index{8};
  Index step = workers * Index{8};
  for (Index first = base; first < end; first = first + step) {
    loom::assume(loom::predicate::ge(first, 0));
    Qwen4Batch8 p = qwen4_bf16_cohort8(row, Index{2048}, first, end, input,
                                       weight, lane, group_size, false);
    if (first + Index{1} >= end) {
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      if (lane == Index{0}) {
        qwen4_store_dense_bf16(output, end, width, first, row, s0);
      }
      continue;
    }
    float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
    float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
    float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
    float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
    float s4 = loom::template_apply<qwen4_reduce_sum>(p.v4);
    float s5 = loom::template_apply<qwen4_reduce_sum>(p.v5);
    float s6 = loom::template_apply<qwen4_reduce_sum>(p.v6);
    float s7 = loom::template_apply<qwen4_reduce_sum>(p.v7);
    if (lane == Index{0}) {
      if (first < end) qwen4_store_dense_bf16(output, end, width, first, row, s0);
      if (first + Index{1} < end) qwen4_store_dense_bf16(output, end, width, first + Index{1}, row, s1);
      if (first + Index{2} < end) qwen4_store_dense_bf16(output, end, width, first + Index{2}, row, s2);
      if (first + Index{3} < end) qwen4_store_dense_bf16(output, end, width, first + Index{3}, row, s3);
      if (first + Index{4} < end) qwen4_store_dense_bf16(output, end, width, first + Index{4}, row, s4);
      if (first + Index{5} < end) qwen4_store_dense_bf16(output, end, width, first + Index{5}, row, s5);
      if (first + Index{6} < end) qwen4_store_dense_bf16(output, end, width, first + Index{6}, row, s6);
      if (first + Index{7} < end) qwen4_store_dense_bf16(output, end, width, first + Index{7}, row, s7);
    }
  }
}

// --- Normalization, SwiGLU, and residual kernels ------------------------

static loom::kernel::configuration configure_rows(Index rows, Index width,
                                                  Index group) {
  (void)group;
  Index total = rows * width;
  Index workers = loom::index::min(loom::index::max(total, Index{1}),
                                   Index{1024});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

static loom::kernel::configuration configure_rms_rows(Index rows, Index width,
                                                      Index group) {
  (void)width;
  (void)group;
  Index workers = loom::index::min(loom::index::max(rows, Index{1}),
                                   Index{1024});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_rms_rows), loom::symbol("qwen4_rmsnorm_centered")]]
void qwen4_rmsnorm_centered_kernel(Index rows, Index width, Index group,
                                   Bytes input, ConstBytes gamma, Bytes output) {
  loom::assume(loom::predicate::ge(rows, 1));
  loom::assume(loom::predicate::ge(width, 1));
  loom::assume(loom::predicate::ge(group, 1));
  Index c0{0};
  Index c1{1};
  Index last_row = rows - c1;
  Index last_column = width - c1;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto in_bf16 = loom::buffer::cast<const BFloat>(input);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto gamma_f32 = loom::buffer::cast<const float>(gamma);
  auto in_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      in_bf16, Offset{0}, loom::type::indices{rows, width});
  auto out_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      out_bf16, Offset{0}, loom::type::indices{rows, width});
  auto gamma_view = loom::buffer::view<loom::type::dynamic>(
      gamma_f32, Offset{0}, loom::type::indices{width});
  for (Index row = global; row < rows; row = row + stride) {
    loom::assume(loom::predicate::range(row, 0, last_row));
    loom::assume(loom::predicate::lt(row, rows));
    for (Index base = c0; base < width; base = base + group) {
      loom::assume(loom::predicate::range(base, 0, last_column));
      Index end = base + group;
      if (end <= width) {
        float sum = 0.0f;
        for (Index ch = c0; ch < group; ch = ch + c1) {
          Index column = base + ch;
          loom::assume(loom::predicate::range(column, 0, last_column));
          loom::assume(loom::predicate::lt(column, width));
          auto raw = loom::view::load(in_view, row, column);
          float value = static_cast<float>(raw);
          sum = sum + value * value;
        }
        int group_i32 = loom::index::cast<int>(group);
        float group_f32 = static_cast<float>(group_i32);
        float mean = sum / group_f32;
        float inverse = loom::scalar::approximate::rsqrtf(
            mean + 9.9999999999999995e-07f);
        for (Index ch = c0; ch < group; ch = ch + c1) {
          Index column = base + ch;
          loom::assume(loom::predicate::range(column, 0, last_column));
          loom::assume(loom::predicate::lt(column, width));
          auto raw = loom::view::load(in_view, row, column);
          float value = static_cast<float>(raw);
          float scale = loom::view::load(gamma_view, column);
          float normalized = value * inverse * scale;
          loom::view::store(static_cast<BFloat>(normalized), out_view, row,
                            column);
        }
      }
    }
  }
}

[[loom::kernel(configure_rms_rows), loom::symbol("qwen4_rmsnorm_plain")]]
void qwen4_rmsnorm_plain_kernel(Index rows, Index width, Index group,
                                Bytes input, ConstBytes weight, Bytes output) {
  loom::assume(loom::predicate::ge(rows, 1));
  loom::assume(loom::predicate::ge(width, 1));
  loom::assume(loom::predicate::ge(group, 1));
  Index c0{0};
  Index c1{1};
  Index last_row = rows - c1;
  Index last_column = width - c1;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto in_bf16 = loom::buffer::cast<const BFloat>(input);
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto in_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      in_bf16, Offset{0}, loom::type::indices{rows, width});
  auto weight_view = loom::buffer::view<loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{width});
  auto out_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      out_bf16, Offset{0}, loom::type::indices{rows, width});
  for (Index row = global; row < rows; row = row + stride) {
    loom::assume(loom::predicate::range(row, 0, last_row));
    loom::assume(loom::predicate::lt(row, rows));
    for (Index base = c0; base < width; base = base + group) {
      loom::assume(loom::predicate::range(base, 0, last_column));
      Index end = base + group;
      if (end <= width) {
        float sum = 0.0f;
        for (Index ch = c0; ch < group; ch = ch + c1) {
          Index column = base + ch;
          loom::assume(loom::predicate::range(column, 0, last_column));
          loom::assume(loom::predicate::lt(column, width));
          auto raw = loom::view::load(in_view, row, column);
          float value = static_cast<float>(raw);
          sum = sum + value * value;
        }
        int group_i32 = loom::index::cast<int>(group);
        float group_f32 = static_cast<float>(group_i32);
        float mean = sum / group_f32;
        float inverse = loom::scalar::approximate::rsqrtf(
            mean + 9.9999999999999995e-07f);
        for (Index ch = c0; ch < group; ch = ch + c1) {
          Index column = base + ch;
          loom::assume(loom::predicate::range(column, 0, last_column));
          loom::assume(loom::predicate::lt(column, width));
          auto raw = loom::view::load(in_view, row, column);
          float value = static_cast<float>(raw);
          auto weight_raw = loom::view::load(weight_view, column);
          float weight_f32 = static_cast<float>(weight_raw);
          float normalized =
              static_cast<float>(static_cast<BFloat>(value * inverse));
          float scaled = normalized * weight_f32;
          loom::view::store(static_cast<BFloat>(scaled), out_view, row,
                            column);
        }
      }
    }
  }
}

[[loom::kernel(configure_rows), loom::symbol("qwen4_swiglu")]]
void qwen4_swiglu_kernel(Index rows, Index width, Index group, Bytes gate,
                         Bytes up, Bytes output) {
  (void)group;
  Index total = rows * width;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto gv = loom::buffer::cast<const BFloat>(gate);
  auto uv = loom::buffer::cast<const BFloat>(up);
  auto ov = loom::buffer::cast<BFloat>(output);
  auto gview = loom::buffer::view<loom::type::dynamic>(gv, Offset{0},
                                                       loom::type::indices{total});
  auto uview = loom::buffer::view<loom::type::dynamic>(uv, Offset{0},
                                                       loom::type::indices{total});
  auto oview = loom::buffer::view<loom::type::dynamic>(ov, Offset{0},
                                                       loom::type::indices{total});
  for (Index i = global; i < total; i = i + stride) {
    loom::assume(loom::predicate::ge(i, 0) && loom::predicate::lt(i, total));
    float g = static_cast<float>(loom::view::load(gview, i));
    float u = static_cast<float>(loom::view::load(uview, i));
    float value = static_cast<float>(static_cast<BFloat>(
        g / (1.0f + loom::scalar::approximate::expf(-g)) * u));
    loom::view::store(static_cast<BFloat>(value), oview, i);
  }
}

[[loom::kernel(configure_rows), loom::symbol("qwen4_residual")]]
void qwen4_residual_kernel(Index rows, Index width, Index group, Bytes a,
                           Bytes b) {
  (void)group;
  Index total = rows * width;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto av = loom::buffer::cast<BFloat>(a);
  auto bv = loom::buffer::cast<const BFloat>(b);
  auto aview = loom::buffer::view<loom::type::dynamic>(av, Offset{0},
                                                       loom::type::indices{total});
  auto bview = loom::buffer::view<loom::type::dynamic>(bv, Offset{0},
                                                       loom::type::indices{total});
  for (Index i = global; i < total; i = i + stride) {
    loom::assume(loom::predicate::ge(i, 0) && loom::predicate::lt(i, total));
    float va = static_cast<float>(loom::view::load(aview, i));
    float vb = static_cast<float>(loom::view::load(bview, i));
    loom::view::store(static_cast<BFloat>(va + vb), aview, i);
  }
}

// --- Command programs ---------------------------------------------------

[[loom::command_program, loom::symbol("qwen4_emit_dense")]]
void qwen4_emit_dense_command(Index count, Index inputs, Index width,
                                   bool expanded, bool packed,
                                   [[loom::launch]] Bytes span, Bytes input,
                                   Bytes prepared, ConstBytes weight,
                                   Bytes output) {
  (void)prepared;
  bool short_dense = expanded || (flash_next_dot_packet != Index{0});
  if (short_dense) {
    loom::kernel::launch<qwen4_project_kernel>(
        loom::kernel::workload(count, width), inputs, width, expanded, packed,
        span, input, weight, output);
  } else {
    loom::kernel::launch<qwen4_project_tile_kernel>(
        loom::kernel::workload(count, width), inputs, width, span, input,
        weight, output);
  }
}

[[loom::command_program, loom::symbol("qwen4_dense_prepared")]]
void qwen4_dense_prepared_command(Index count, Index inputs, Index width,
                                       bool expanded,
                                       [[loom::launch]] Bytes span, Bytes input,
                                       Bytes prepared, ConstBytes weight,
                                       Bytes output) {
  bool packed = false;
  loom::command::launch<qwen4_emit_dense_command>(
      count, inputs, width, expanded, packed, span, input, prepared, weight,
      output);
}

[[loom::command_program, loom::symbol("qwen4_bf16_dense")]]
void qwen4_bf16_dense_command(Index count, Index inputs, Index width,
                                   bool expanded, [[loom::launch]] Bytes span,
                                   Bytes input, ConstBytes weight,
                                   Bytes output) {
  bool packed = false;
  loom::command::launch<qwen4_emit_dense_command>(
      count, inputs, width, expanded, packed, span, input, input, weight,
      output);
}

[[loom::command_program, loom::symbol("qwen4_dense")]]
void qwen4_dense_command(Index count, Index inputs, Index width,
                              bool expanded, [[loom::launch]] Bytes span,
                              Bytes input, ConstBytes weight, Bytes output) {
  Bytes prepared =
      loom::template_apply<qwen_dense_input>(count, inputs, expanded, span,
                                             input);
  bool packed = false;
  loom::command::launch<qwen4_emit_dense_command>(
      count, inputs, width, expanded, packed, span, input, prepared, weight,
      output);
}

[[loom::command_program, loom::symbol("qwen4_shared_gate_up_cmd")]]
void qwen4_shared_gate_up_command(Index workload_count,
                                       [[loom::launch]] Bytes span, Bytes input,
                                       ConstBytes gate_weight,
                                       ConstBytes up_weight, Bytes output) {
  loom::kernel::launch<shared_gate_up_kernel>(
      loom::kernel::workload(workload_count), span, input, gate_weight,
      up_weight, output);
}

[[loom::command_program, loom::symbol("qsa_index_projection")]]
void qsa_index_projection_command(Index count, Index width,
                                       [[loom::launch]] Bytes span,
                                       Bytes input, ConstBytes weight,
                                       Bytes output) {
  QwenIndexProjectionRows rows = qwen4_index_projection_rows(count);
  if (count >= Index{128}) {
    loom::kernel::launch<qwen4_index_matrix_kernel>(
        loom::kernel::workload(count, width), width, span, input, weight,
        output);
  } else {
    // The small-count path mirrors the preview dot kernel's count tokens by
    // running the same raw projection over the live span rows.
    loom::kernel::launch<qwen4_index_matrix_kernel>(
        loom::kernel::workload(count, width), width, span, input, weight,
        output);
  }
  (void)rows;
}

// --- Template provider definitions -------------------------------------


LOOM_TEMPLATE_DEF(qwen_dense_input)
Bytes qwen_dense_input_provider(Index count, Index width, bool expanded,
                               Bytes epoch, Bytes input) {
  (void)count; (void)width; (void)expanded; (void)epoch;
  return input;
}

LOOM_TEMPLATE_DEF(qwen_integer_input)
Bytes qwen_integer_input_provider(bool enabled, Index count, Index capacity,
                                  Index copies, Index width, Bytes epoch,
                                  Bytes input) {
  (void)enabled; (void)count; (void)capacity; (void)copies; (void)width;
  (void)epoch;
  return input;
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen_sparse_embedding_load)
BFloat8 qwen_sparse_embedding_load_provider(Bytes weight, Index id, Index packet) {
  auto table_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto table = loom::buffer::view<248320, 256, 8>(table_bf16, Offset{0}, {});
  return loom::vector::load<BFloat8>(
      table, loom::type::indices{id, packet, Index{0}});
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen_sparse_dot)
DynamicFloat qwen_sparse_dot_provider(Index width, Index group_size,
                                      Index batch_size, Index first, Index end,
                                      Index row, Index lane, Index stride,
                                      Bytes input, Bytes weight) {
  Index step = stride * Index{8};
  Index count = width / step;
  Index last = end - Index{1};
  Index lane_base = lane * Index{8};
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  float s4 = 0.0f;
  float s5 = 0.0f;
  float s6 = 0.0f;
  float s7 = 0.0f;
  for (Index k = Index{0}; k < count; k = k + Index{1}) {
    Index col = lane_base + k * step;
    if (batch_size > Index{0}) {
      Index t = loom::index::min(first, last);
      s0 = s0 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{1}) {
      Index t = loom::index::min(first + Index{1}, last);
      s1 = s1 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{2}) {
      Index t = loom::index::min(first + Index{2}, last);
      s2 = s2 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{3}) {
      Index t = loom::index::min(first + Index{3}, last);
      s3 = s3 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{4}) {
      Index t = loom::index::min(first + Index{4}, last);
      s4 = s4 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{5}) {
      Index t = loom::index::min(first + Index{5}, last);
      s5 = s5 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{6}) {
      Index t = loom::index::min(first + Index{6}, last);
      s6 = s6 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (batch_size > Index{7}) {
      Index t = loom::index::min(first + Index{7}, last);
      s7 = s7 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
  }
  Float8 packed = {s0, s1, s2, s3, s4, s5, s6, s7};
  return loom::vector::slice<DynamicFloat>(packed, Index{0}, {group_size});
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen_sparse_vocabulary_dot)
DynamicFloat qwen_sparse_vocabulary_dot_provider(
    Index width, Index group_size, Index capacity, Index first, Index end,
    Index row, Index lane, Index stride, Bytes input, Bytes weight) {
  (void)capacity;
  Index step = stride * Index{8};
  Index count = width / step;
  Index last = end - Index{1};
  Index lane_base = lane * Index{8};
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  float s4 = 0.0f;
  float s5 = 0.0f;
  float s6 = 0.0f;
  float s7 = 0.0f;
  for (Index k = Index{0}; k < count; k = k + Index{1}) {
    Index col = lane_base + k * step;
    if (group_size > Index{0}) {
      Index t = loom::index::min(first, last);
      s0 = s0 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{1}) {
      Index t = loom::index::min(first + Index{1}, last);
      s1 = s1 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{2}) {
      Index t = loom::index::min(first + Index{2}, last);
      s2 = s2 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{3}) {
      Index t = loom::index::min(first + Index{3}, last);
      s3 = s3 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{4}) {
      Index t = loom::index::min(first + Index{4}, last);
      s4 = s4 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{5}) {
      Index t = loom::index::min(first + Index{5}, last);
      s5 = s5 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{6}) {
      Index t = loom::index::min(first + Index{6}, last);
      s6 = s6 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
    if (group_size > Index{7}) {
      Index t = loom::index::min(first + Index{7}, last);
      s7 = s7 + qwen4_dot8_scalar(input, width, t, col, weight, row);
    }
  }
  Float8 packed = {s0, s1, s2, s3, s4, s5, s6, s7};
  return loom::vector::slice<DynamicFloat>(packed, Index{0}, {group_size});
}
