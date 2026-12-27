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

static loom::kernel::configuration configure_dense(Index count, Index width) {
  Index total = count * width;
  Index workers = qwen4_workgroup_count(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

// Short/dot-packet projection: uint8 workload parameters (count, width).
[[loom::kernel(configure_dense), loom::symbol("qwen4_project")]]
void qwen4_project_kernel(Index inputs, Index width, bool expanded, bool packed,
                          Bytes span, Bytes input, ConstBytes weight,
                          Bytes output) {
  (void)packed;
  loom::assume(loom::predicate::ge(width, 1));
  loom::assume(loom::predicate::ge(inputs, 1));
  loom::assume(loom::predicate::multiple_of(inputs, Index{256}));
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index total = end * width;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto out_f32 = loom::buffer::cast<float>(output);
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / width;
    Index row = task % width;
    float dot = qwen4_dense_dot_panel(token, row, inputs, weight, input);
    if (expanded) {
      auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          out_f32, Offset{0}, loom::type::indices{token + Index{1}, width});
      loom::view::store(dot, view, token, row);
    } else {
      auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          out_bf16, Offset{0}, loom::type::indices{token + Index{1}, width});
      loom::view::store(static_cast<BFloat>(dot), view, token, row);
    }
  }
}

// Matrix-packet projection for compact BF16 output over live rows.
[[loom::kernel(configure_dense), loom::symbol("qwen4_project_tile")]]
void qwen4_project_tile_kernel(Index inputs, Index width, Bytes span,
                               Bytes input, ConstBytes weight, Bytes output) {
  loom::assume(loom::predicate::ge(width, 1));
  loom::assume(loom::predicate::ge(inputs, 1));
  loom::assume(loom::predicate::multiple_of(inputs, Index{256}));
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index total = end * width;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / width;
    Index row = task % width;
    float dot = qwen4_dense_dot_panel(token, row, inputs, weight, input);
    auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
        out_bf16, Offset{0}, loom::type::indices{token + Index{1}, width});
    loom::view::store(static_cast<BFloat>(dot), view, token, row);
  }
}

// --- Shared expert gate/up ----------------------------------------------

static loom::kernel::configuration configure_shared_gate_up(Index count) {
  Index workers = qwen4_workgroup_count(count * Index{512}, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_shared_gate_up), loom::symbol("shared_gate_up")]]
void shared_gate_up_kernel(Bytes span, Bytes input, ConstBytes gate_weight,
                           ConstBytes up_weight, Bytes output) {
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index total = end * Index{512};
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / Index{512};
    Index row = task % Index{512};
    float gate = qwen4_dense_dot_panel(token, row, Index{2048}, gate_weight,
                                       input);
    float up = qwen4_dense_dot_panel(token, row, Index{2048}, up_weight, input);
    auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
        out_bf16, Offset{0}, loom::type::indices{token + Index{1}, Index{512}});
    loom::view::store(static_cast<BFloat>(qwen4_swiglu_bf16(gate, up)), view,
                      token, row);
  }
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

[[loom::kernel(configure_dense), loom::symbol("qwen4_index_matrix")]]
void qwen4_index_matrix_kernel(Index width_arg, Bytes span, Bytes input,
                               ConstBytes weight, Bytes output) {
  loom::assume(loom::predicate::ge(width_arg, 1));
  Index capacity = flash_next_token_count;
  Index end = qwen4_read_live_tokens(span, capacity);
  Index width = width_arg;
  Index total = end * width;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / width;
    Index row = task % width;
    float dot = qwen4_dense_dot_raw(token, row, Index{2048}, weight, input,
                                    width);
    auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
        out_bf16, Offset{0}, loom::type::indices{token + Index{1}, width});
    loom::view::store(static_cast<BFloat>(dot), view, token, row);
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
