// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 Gated DeltaNet convolution, recurrence, output gating, and replay
// commit.  The exported kernel names and launch signatures match the preview
// program/text/qwen_sparse/gdn.loom.  The kernels use portable scalar loops in
// single-invocation workgroups so the CPU task target can verify exact math
// and state/guard behavior; the state layout and BF16 rounding boundaries
// follow docs/porting-notes.md.

#include "../service.h"

#include "../../model/model_math.h"
#include "../../model/qwen4_recurrent.h"

#include <loomcxx/buffer.h>
#include <loomcxx/command.h>
#include <loomcxx/kernel.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/view.h>

#include <stdfloat>

struct GdnDimensions {
  Index value_heads;
  Index value_channels;
  Index qkv_channels;
  Index groups;
};

[[loom::pure]] static LOOM_INLINE GdnDimensions gdn_dimensions() {
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index qk_heads{32};
  Index width{128};
  Index waves{4};
  Index all_heads = heads + qk_heads;
  Index value_channels = heads * width;
  Index qkv_channels = all_heads * width;
  Index groups = all_heads / waves;
  return {heads, value_channels, qkv_channels, groups};
}

static LOOM_INLINE Index gdn_groups(Index tasks) {
  Index one{1};
  Index cap{1024};
  return loom::index::min(loom::index::max(tasks, one), cap);
}

// --- Convolution ---------------------------------------------------------

LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.gdn_convolve.body")
void gdn_convolve_apply(Index capacity, Index verification, Bytes span_arg,
                        Bytes origins_arg, Offset layer_origin,
                        ConstBytes qkv_arg, ConstBytes weight_arg,
                        Bytes history_arg, Bytes convolved_arg, Bytes norm_arg);

LOOM_TEMPLATE_DEF(gdn_convolve_apply)
LOOM_DEVICE void gdn_convolve_body(Index capacity, Index verification,
                                   Bytes span_arg, Bytes origins_arg,
                                   Offset layer_origin, ConstBytes qkv_arg,
                                   ConstBytes weight_arg, Bytes history_arg,
                                   Bytes convolved_arg, Bytes norm_arg) {
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes origins = loom::buffer::assume::noalias(origins_arg);
  ConstBytes qkv = loom::buffer::assume::noalias(qkv_arg);
  ConstBytes weight = loom::buffer::assume::noalias(weight_arg);
  Bytes history = loom::buffer::assume::noalias(history_arg);
  Bytes convolved = loom::buffer::assume::noalias(convolved_arg);
  Bytes norm = loom::buffer::assume::noalias(norm_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index qkv_channels = dims.qkv_channels;
  Index qk_heads{32};
  Index all_heads = qk_heads + value_heads;
  Index width{128};
  Index c0{0};
  Index c1{1};
  Index c32{32};
  auto qkv_bf16 = loom::buffer::cast<const std::bfloat16_t>(qkv);
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  auto history_bf16 = loom::buffer::cast<std::bfloat16_t>(history);
  auto convolved_bf16 = loom::buffer::cast<std::bfloat16_t>(convolved);
  auto norm_f32 = loom::buffer::cast<float>(norm);
  auto input_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
      qkv_bf16, Offset{0}, loom::type::indices{capacity, qkv_channels});
  auto weight_view = loom::buffer::view<loom::type::dynamic, 4>(
      weight_f32, Offset{0}, loom::type::indices{qkv_channels});
  auto output_view = loom::buffer::view<loom::type::dynamic,
                                        loom::type::dynamic>(
      convolved_bf16, Offset{0}, loom::type::indices{capacity, qkv_channels});
  auto norm_view = loom::buffer::view<loom::type::dynamic, 32>(
      norm_f32, Offset{0}, loom::type::indices{capacity});
  auto* scratch_ptr = loom::buffer::alloca<loom::memory_space::private_, 16>(
      Offset{768});
  Bytes scratch_root = loom::buffer::root(scratch_ptr);
  auto scratch = loom::buffer::view<3, 128>(
      loom::buffer::cast<std::bfloat16_t>(scratch_root), {});
  Index span_count = read_epoch_span_count(span);
  Index total = span_count * all_heads;
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  std::bfloat16_t zero = static_cast<std::bfloat16_t>(0.0f);
  for (Index task = first; task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index span_index = task / all_heads;
    Index head = task % all_heads;
    loom::assume(loom::predicate::range(span_index, 0, span_count));
    loom::assume(loom::predicate::ge(head, 0) && loom::predicate::lt(head, all_heads));
    SpanState st =
        load_span_state(span, origins, span_index, layer_origin, capacity);
    Index begin = st.begin;
    Index end = st.end;
    bool fresh = st.fresh;
    Offset reader = st.reader;
    Offset writer = st.writer;
    auto read_history = loom::buffer::view<3, loom::type::dynamic>(
        history_bf16, reader, loom::type::indices{qkv_channels});
    auto write_history = loom::buffer::view<3, loom::type::dynamic>(
        history_bf16, writer, loom::type::indices{qkv_channels});
    Index head_base = head * width;
    loom::assume(loom::predicate::ge(head_base, 0) && loom::predicate::lt(head_base, qkv_channels));
    for (Index component = c0; component < width; component = component + c1) {
      Index channel = head_base + component;
      loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, qkv_channels));
      if (fresh) {
        loom::view::store(zero, scratch, Index{0}, component);
        loom::view::store(zero, scratch, Index{1}, component);
        loom::view::store(zero, scratch, Index{2}, component);
      } else {
        for (Index row = c0; row < Index{3}; row = row + c1) {
          auto stored =
              loom::view::load(read_history, row, channel);
          loom::view::store(stored, scratch, row, component);
        }
      }
    }
    bool is_qk = loom::index::ult(head, c32);
    float epsilon = 9.9999999999999995e-07f;
    for (Index token = begin; token < end; token = token + c1) {
      loom::assume(loom::predicate::ge(token, 0) &&
                   loom::predicate::lt(token, capacity));
      float norm_sum = 0.0f;
      for (Index component = c0; component < width; component = component + c1) {
        Index channel = head_base + component;
        loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, qkv_channels));
        auto h0 = loom::view::load(scratch, Index{0}, component);
        auto h1 = loom::view::load(scratch, Index{1}, component);
        auto h2 = loom::view::load(scratch, Index{2}, component);
        auto current = loom::view::load(input_view, token, channel);
        float w0 = loom::view::load(weight_view, channel, Index{0});
        float w1 = loom::view::load(weight_view, channel, Index{1});
        float w2 = loom::view::load(weight_view, channel, Index{2});
        float w3 = loom::view::load(weight_view, channel, Index{3});
        float sum = static_cast<float>(h0) * w0;
        sum = loom::scalar::fmaf(static_cast<float>(h1), w1, sum);
        sum = loom::scalar::fmaf(static_cast<float>(h2), w2, sum);
        sum = loom::scalar::fmaf(static_cast<float>(current), w3, sum);
        float exponential = loom::scalar::approximate::expf(-sum);
        float activated = sum / (1.0f + exponential);
        auto packed = static_cast<std::bfloat16_t>(activated);
        loom::view::store(packed, output_view, token, channel);
        if (is_qk) {
          float published = static_cast<float>(packed);
          norm_sum = norm_sum + published * published;
        }
        loom::view::store(h1, scratch, Index{0}, component);
        loom::view::store(h2, scratch, Index{1}, component);
        loom::view::store(current, scratch, Index{2}, component);
      }
      if (is_qk) {
        float inverse = loom::scalar::approximate::rsqrtf(norm_sum + epsilon);
        loom::view::store(inverse, norm_view, token, head);
      }
    }
    bool publish = span_publishes(verification, span, span_index);
    if (publish) {
      for (Index component = c0; component < width; component = component + c1) {
        Index channel = head_base + component;
        loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, qkv_channels));
        for (Index row = c0; row < Index{3}; row = row + c1) {
          auto value = loom::view::load(scratch, row, component);
          loom::view::store(value, write_history, row, channel);
        }
      }
    }
  }
}

static loom::kernel::configuration configure_gdn_convolve(Index active_spans) {
  GdnDimensions dims = gdn_dimensions();
  Index qk_heads{32};
  Index all_heads = qk_heads + dims.value_heads;
  Index tasks = active_spans * all_heads;
  Index groups = gdn_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_convolve), loom::symbol("gdn_convolve")]]
void gdn_convolve(Index row_capacity, Bytes span_arg, Bytes origins_arg,
                  Offset layer_origin, ConstBytes qkv_arg, ConstBytes weight_arg,
                  Bytes history_arg, Bytes convolved_arg, Bytes norm_arg) {
  loom::assume(loom::predicate::range(row_capacity, 1, 32768));
  Index capacity = row_capacity;
  Index verification = flash_next_verification_width;
  gdn_convolve_apply(capacity, verification, span_arg, origins_arg,
                     layer_origin, qkv_arg, weight_arg, history_arg,
                     convolved_arg, norm_arg);
}

static loom::kernel::configuration configure_gdn_convolve_commit() {
  GdnDimensions dims = gdn_dimensions();
  Index qk_heads{32};
  Index all_heads = qk_heads + dims.value_heads;
  Index span_capacity = flash_next_span_capacity;
  Index tasks = span_capacity * all_heads;
  Index groups = gdn_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_convolve_commit),
  loom::symbol("gdn_convolve_commit")]]
void gdn_convolve_commit(Bytes span_arg, Bytes origins_arg,
                         Offset layer_origin, ConstBytes qkv_arg,
                         ConstBytes weight_arg, Bytes history_arg,
                         Bytes convolved_arg, Bytes norm_arg) {
  Index capacity = flash_next_token_count;
  Index verification{0};
  gdn_convolve_apply(capacity, verification, span_arg, origins_arg,
                     layer_origin, qkv_arg, weight_arg, history_arg,
                     convolved_arg, norm_arg);
}

// A persistent state repeatedly multiplies by decay. Native approximate exp
// loses the retained-state envelope near one; the five-FMA polynomial has
// truncation error below 9e-11 for |x| <= 1/16.
[[loom::inline, loom::symbol("flash_next_gdn_decay")]]
float gdn_decay(float log_decay) {
  float c1_f32 = 1.0f;
  float magnitude = loom::scalar::absf(log_decay);
  float radius = 0.0625f;
  bool near_zero = magnitude <= radius;
  float decay;
  if (near_zero) {
    float half = 0.5f;
    float sixth = 0.16666666666666666f;
    float twenty_fourth = 0.041666666666666664f;
    float one_hundred_twentieth = 0.0083333333333333332f;
    float p4 = loom::scalar::fmaf(log_decay, one_hundred_twentieth,
                                  twenty_fourth);
    float p3 = loom::scalar::fmaf(log_decay, p4, sixth);
    float p2 = loom::scalar::fmaf(log_decay, p3, half);
    float p1 = loom::scalar::fmaf(log_decay, p2, c1_f32);
    decay = loom::scalar::fmaf(log_decay, p1, c1_f32);
  } else {
    decay = loom::scalar::approximate::expf(log_decay);
  }
  return decay;
}

// --- Recurrence ----------------------------------------------------------

LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.gdn_recur.body")
void gdn_recur_apply(Index capacity, Index verification, bool readout,
                     Bytes span_arg, Bytes origins_arg, Offset layer_origin,
                     ConstBytes qkv_arg, ConstBytes norm_arg,
                     ConstBytes alpha_arg, ConstBytes beta_arg,
                     ConstBytes a_arg, ConstBytes bias_arg, Bytes state_arg,
                     Bytes output_arg);

LOOM_TEMPLATE_DEF(gdn_recur_apply)
LOOM_DEVICE void gdn_recur_body(Index capacity, Index verification,
                                bool readout, Bytes span_arg,
                                Bytes origins_arg, Offset layer_origin,
                                ConstBytes qkv_arg, ConstBytes norm_arg,
                                ConstBytes alpha_arg, ConstBytes beta_arg,
                                ConstBytes a_arg, ConstBytes bias_arg,
                                Bytes state_arg, Bytes output_arg) {
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes origins = loom::buffer::assume::noalias(origins_arg);
  ConstBytes qkv = loom::buffer::assume::noalias(qkv_arg);
  ConstBytes norm = loom::buffer::assume::noalias(norm_arg);
  ConstBytes alpha = loom::buffer::assume::noalias(alpha_arg);
  ConstBytes beta = loom::buffer::assume::noalias(beta_arg);
  ConstBytes a = loom::buffer::assume::noalias(a_arg);
  ConstBytes bias = loom::buffer::assume::noalias(bias_arg);
  Bytes state = loom::buffer::assume::noalias(state_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index value_channels = dims.value_channels;
  Index qkv_channels = dims.qkv_channels;
  Index width{128};
  Index key_origin{2048};
  Index value_origin{4096};
  Index c0{0};
  Index c1{1};
  Index c16{16};
  auto qkv_bf16 = loom::buffer::cast<const std::bfloat16_t>(qkv);
  auto norm_f32 = loom::buffer::cast<const float>(norm);
  auto alpha_f32 = loom::buffer::cast<const float>(alpha);
  auto beta_f32 = loom::buffer::cast<const float>(beta);
  auto a_f32 = loom::buffer::cast<const float>(a);
  auto bias_f32 = loom::buffer::cast<const float>(bias);
  auto state_f32 = loom::buffer::cast<float>(state);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto qkv_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      qkv_bf16, Offset{0}, loom::type::indices{capacity, qkv_channels});
  auto norm_view = loom::buffer::view<loom::type::dynamic, 32>(
      norm_f32, Offset{0}, loom::type::indices{capacity});
  auto alpha_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
      alpha_f32, Offset{0}, loom::type::indices{capacity, value_heads});
  auto beta_view = loom::buffer::view<loom::type::dynamic,
                                      loom::type::dynamic>(
      beta_f32, Offset{0}, loom::type::indices{capacity, value_heads});
  auto a_view = loom::buffer::view<loom::type::dynamic>(
      a_f32, Offset{0}, loom::type::indices{value_heads});
  auto bias_view = loom::buffer::view<loom::type::dynamic>(
      bias_f32, Offset{0}, loom::type::indices{value_heads});
  auto* scratch_ptr = loom::buffer::alloca<loom::memory_space::private_, 16>(
      Offset{512});
  Bytes scratch_root = loom::buffer::root(scratch_ptr);
  auto scratch =
      loom::buffer::view<128>(loom::buffer::cast<float>(scratch_root), {});
  Index tasks_per_span = value_heads * width;
  Index span_count = read_epoch_span_count(span);
  Index total = span_count * tasks_per_span;
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  for (Index task = first; task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index span_index = task / tasks_per_span;
    Index within = task % tasks_per_span;
    Index head = within / width;
    Index column = within % width;
    loom::assume(loom::predicate::range(span_index, 0, span_count));
    loom::assume(loom::predicate::ge(head, 0) && loom::predicate::lt(head, value_heads));
    loom::assume(loom::predicate::ge(column, 0) && loom::predicate::lt(column, width));
    SpanState st =
        load_span_state(span, origins, span_index, layer_origin, capacity);
    Index begin = st.begin;
    Index end = st.end;
    bool fresh = st.fresh;
    Offset reader = st.reader;
    Offset writer = st.writer;
    auto state_view = loom::buffer::view<loom::type::dynamic, 128, 128>(
        state_f32, reader, loom::type::indices{value_heads});
    auto write_state = loom::buffer::view<loom::type::dynamic, 128, 128>(
        state_f32, writer, loom::type::indices{value_heads});
    for (Index key = c0; key < width; key = key + c1) {
      float initial = 0.0f;
      if (!fresh) {
        initial = loom::view::load(state_view, head, column, key);
      }
      loom::view::store(initial, scratch, key);
    }
    Index key_head = qwen_key_head(head);
    Index key_norm_index = key_head + c16;
    loom::assume(loom::predicate::range(key_head, 0, 15));
    Index query_base = key_head * width;
    Index key_base = key_origin + query_base;
    Index value_column = head * width + column;
    Index value_channel = value_origin + value_column;
    loom::assume(loom::predicate::ge(query_base, 0) && loom::predicate::lt(query_base, qkv_channels));
    loom::assume(loom::predicate::ge(key_base, 0) && loom::predicate::lt(key_base, qkv_channels));
    loom::assume(loom::predicate::ge(value_channel, 0) && loom::predicate::lt(value_channel, qkv_channels));
    loom::assume(loom::predicate::ge(value_column, 0) && loom::predicate::lt(value_column, value_channels));
    auto output_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic>(
        output_bf16, Offset{0}, loom::type::indices{capacity, value_channels});
    float query_factor = 0.088388347648318447f;
    float epsilon = 9.9999999999999995e-07f;
    (void)epsilon;
    for (Index token = begin; token < end; token = token + c1) {
      loom::assume(loom::predicate::ge(token, 0) &&
                   loom::predicate::lt(token, capacity));
      float alpha_value = loom::view::load(alpha_view, token, head);
      float beta_value = loom::view::load(beta_view, token, head);
      float stored_a = loom::view::load(a_view, head);
      float stored_bias = loom::view::load(bias_view, head);
      float positive = loom::scalar::approximate::softplusf(
          alpha_value + stored_bias);
      float log_decay = positive * stored_a;
      float decay = gdn_decay(log_decay);
      float beta_gate =
          1.0f / (1.0f + loom::scalar::approximate::expf(-beta_value));
      float query_inverse = loom::view::load(norm_view, token, key_head);
      float key_inverse = loom::view::load(norm_view, token, key_norm_index);
      float query_scale = query_inverse * query_factor;
      auto packed_value = loom::view::load(qkv_view, token, value_channel);
      float value = static_cast<float>(packed_value);
      for (Index key = c0; key < width; key = key + c1) {
        float old = loom::view::load(scratch, key);
        loom::view::store(old * decay, scratch, key);
      }
      float kv_mem = 0.0f;
      for (Index key = c0; key < width; key = key + c1) {
        Index channel = key_base + key;
        loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, qkv_channels));
        auto packed_key = loom::view::load(qkv_view, token, channel);
        float key_value = static_cast<float>(packed_key) * key_inverse;
        float state_value = loom::view::load(scratch, key);
        kv_mem = loom::scalar::fmaf(state_value, key_value, kv_mem);
      }
      float delta = (value - kv_mem) * beta_gate;
      float result = 0.0f;
      for (Index key = c0; key < width; key = key + c1) {
        Index key_channel = key_base + key;
        Index query_channel = query_base + key;
        loom::assume(loom::predicate::ge(key_channel, 0) && loom::predicate::lt(key_channel, qkv_channels));
        loom::assume(loom::predicate::ge(query_channel, 0) && loom::predicate::lt(query_channel, qkv_channels));
        auto packed_key = loom::view::load(qkv_view, token, key_channel);
        auto packed_query = loom::view::load(qkv_view, token, query_channel);
        float key_value = static_cast<float>(packed_key) * key_inverse;
        float query_value = static_cast<float>(packed_query) * query_scale;
        float old = loom::view::load(scratch, key);
        float updated = loom::scalar::fmaf(key_value, delta, old);
        loom::view::store(updated, scratch, key);
        result = loom::scalar::fmaf(updated, query_value, result);
      }
      if (readout) {
        auto packed_output = static_cast<std::bfloat16_t>(result);
        loom::view::store(packed_output, output_view, token, value_column);
      }
    }
    bool publish = span_publishes(verification, span, span_index);
    if (publish) {
      for (Index key = c0; key < width; key = key + c1) {
        float final_value = loom::view::load(scratch, key);
        loom::view::store(final_value, write_state, head, column, key);
      }
    }
  }
}

static loom::kernel::configuration configure_gdn_recur(Index span_count) {
  GdnDimensions dims = gdn_dimensions();
  Index width{128};
  Index tasks = span_count * dims.value_heads * width;
  Index groups = gdn_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_recur), loom::symbol("gdn_recur")]]
void gdn_recur(Bytes span_arg, Bytes origins_arg, Offset layer_origin,
               ConstBytes qkv_arg, ConstBytes norm_arg, ConstBytes alpha_arg,
               ConstBytes beta_arg, ConstBytes a_arg, ConstBytes bias_arg,
               Bytes state_arg, Bytes output_arg) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  bool readout = true;
  gdn_recur_apply(capacity, verification, readout, span_arg, origins_arg,
                  layer_origin, qkv_arg, norm_arg, alpha_arg, beta_arg, a_arg,
                  bias_arg, state_arg, output_arg);
}

static loom::kernel::configuration configure_gdn_recur_commit() {
  GdnDimensions dims = gdn_dimensions();
  Index width{128};
  Index span_capacity = flash_next_span_capacity;
  Index tasks = span_capacity * dims.value_heads * width;
  Index groups = gdn_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_recur_commit),
  loom::symbol("gdn_recur_commit")]]
void gdn_recur_commit(Bytes span_arg, Bytes origins_arg, Offset layer_origin,
                      ConstBytes qkv_arg, ConstBytes norm_arg,
                      ConstBytes alpha_arg, ConstBytes beta_arg,
                      ConstBytes a_arg, ConstBytes bias_arg, Bytes state_arg) {
  Index capacity = flash_next_token_count;
  Index verification{0};
  Bytes unused = loom::buffer::null<unsigned char>();
  bool readout = false;
  gdn_recur_apply(capacity, verification, readout, span_arg, origins_arg,
                  layer_origin, qkv_arg, norm_arg, alpha_arg, beta_arg, a_arg,
                  bias_arg, state_arg, unused);
}

// --- Gated RMSNorm -------------------------------------------------------

static loom::kernel::configuration configure_gdn_gate(Index live_rows) {
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index tasks = live_rows * heads;
  Index groups = gdn_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_gate), loom::symbol("gdn_gate")]]
void gdn_gate(Bytes span_arg, ConstBytes raw_arg, ConstBytes z_arg,
              ConstBytes weight_arg, Bytes output_arg) {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  ConstBytes raw = loom::buffer::assume::noalias(raw_arg);
  ConstBytes z = loom::buffer::assume::noalias(z_arg);
  ConstBytes weight = loom::buffer::assume::noalias(weight_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index value_channels = dims.value_channels;
  Index capacity = flash_next_token_count;
  Index end = read_epoch_token_count(span, capacity);
  auto raw_bf16 = loom::buffer::cast<const std::bfloat16_t>(raw);
  auto z_bf16 = loom::buffer::cast<const std::bfloat16_t>(z);
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto raw_view = loom::buffer::view<loom::type::dynamic,
                                     loom::type::dynamic>(
      raw_bf16, Offset{0}, loom::type::indices{capacity, value_channels});
  auto z_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      z_bf16, Offset{0}, loom::type::indices{capacity, value_channels});
  auto weight_view =
      loom::buffer::view<128>(weight_f32, Offset{0}, {});
  auto output_view = loom::buffer::view<loom::type::dynamic,
                                        loom::type::dynamic>(
      output_bf16, Offset{0}, loom::type::indices{capacity, value_channels});
  Index width{128};
  Index total = end * value_heads;
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  for (Index task = first; task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / value_heads;
    Index head = task % value_heads;
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    loom::assume(loom::predicate::ge(head, 0) && loom::predicate::lt(head, value_heads));
    Index base = head * width;
    loom::assume(loom::predicate::ge(base, 0) && loom::predicate::lt(base, value_channels));
    float sum = 0.0f;
    for (Index component = Index{0}; component < width;
         component = component + Index{1}) {
      Index channel = base + component;
      loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, value_channels));
      float value = static_cast<float>(
          loom::view::load(raw_view, token, channel));
      sum = sum + value * value;
    }
    float mean = sum * 0.0078125f;
    float epsilon = 9.9999999999999995e-07f;
    float inverse = loom::scalar::approximate::rsqrtf(mean + epsilon);
    for (Index component = Index{0}; component < width;
         component = component + Index{1}) {
      Index channel = base + component;
      loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, value_channels));
      float raw_value = static_cast<float>(
          loom::view::load(raw_view, token, channel));
      float unit = raw_value * inverse;
      auto unit_packed = static_cast<std::bfloat16_t>(unit);
      float unit_rounded = static_cast<float>(unit_packed);
      float scale = loom::view::load(weight_view, component);
      float scaled = unit_rounded * scale;
      float z_value =
          static_cast<float>(loom::view::load(z_view, token, channel));
      float exponential = loom::scalar::approximate::expf(-z_value);
      float gate = 1.0f / (1.0f + exponential);
      float gated = scaled * gate;
      auto packed = static_cast<std::bfloat16_t>(gated);
      loom::view::store(packed, output_view, token, channel);
    }
  }
}

// --- Copy helper and replay commit command -------------------------------

static loom::kernel::configuration configure_copy_bytes() {
  return {{1024u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_copy_bytes), loom::symbol("qwen4_copy_bytes_kernel")]]
void qwen4_copy_bytes_kernel(Bytes src, Bytes dst, Offset src_origin,
                             Offset dst_origin, Offset length) {
  long long total = loom::offset::cast<long long>(length);
  Index count = loom::index::cast(total);
  auto source = loom::buffer::view<loom::type::dynamic>(
      src, src_origin, loom::type::indices{count});
  auto target = loom::buffer::view<loom::type::dynamic>(
      dst, dst_origin, loom::type::indices{count});
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index i = first; i < count; i = i + stride) {
    loom::assume(loom::predicate::ge(i, 0) && loom::predicate::lt(i, count));
    unsigned char value = loom::view::load(source, i);
    loom::view::store(value, target, i);
  }
}

[[loom::command_program, loom::symbol("qwen4_copy_bytes_op")]]
void qwen4_copy_bytes_op(Offset src_origin, Offset dst_origin, Offset length,
                         [[loom::launch]] Bytes src, Bytes dst) {
  loom::kernel::launch<qwen4_copy_bytes_kernel>(src, dst, src_origin,
                                                dst_origin, length);
}

struct Qwen4GdnLayoutValue {
  Offset matrix_bytes;
  Offset stride_bytes;
};

[[loom::pure]] static LOOM_INLINE Qwen4GdnLayoutValue
qwen4_gdn_layout_value() {
  QwenStack stack = qwen_stack();
  Index value_heads = stack.value_heads;
  Index qk_heads{32};
  Offset head_matrix{65536};
  Offset head_history{768};
  Index qkv_heads = qk_heads + value_heads;
  Offset matrix = loom::index::scale(value_heads, head_matrix);
  Offset history = loom::index::scale(qkv_heads, head_history);
  return {matrix, matrix + history};
}

[[loom::pure]] static LOOM_INLINE Offset qwen4_capture_transition() {
  QwenStack stack = qwen_stack();
  Index value_heads = stack.value_heads;
  Index qk_heads{32};
  Index qkv_heads = qk_heads + value_heads;
  Offset channel_bytes{256};
  Offset gate_bytes{8};
  Offset qkv = loom::index::scale(qkv_heads, channel_bytes);
  Offset gates = loom::index::scale(value_heads, gate_bytes);
  return qkv + gates;
}

[[loom::command_program, loom::symbol("qwen_sparse_commit_gdn")]]
void qwen_sparse_commit_gdn(Index ordinal,
                            [[loom::launch]] ConstBytes conv_weight,
                            ConstBytes a, ConstBytes bias, Bytes capture,
                            Bytes replay, Bytes rows, Bytes state) {
  CaptureShape shape = capture_shape();
  Index capacity = shape.capacity;
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index qk_heads{32};
  Index qkv_heads = qk_heads + heads;
  Offset transition = qwen4_capture_transition();
  Offset word{4};
  Offset head_bytes{256};
  Offset qkv_stride = loom::index::scale(qkv_heads, head_bytes);
  Offset gate_stride = loom::index::scale(heads, word);
  Offset norm_stride{128};
  Offset layer_bytes = loom::index::scale(capacity, transition);
  Offset qkv_bytes = loom::index::scale(capacity, qkv_stride);
  Offset gate_bytes = loom::index::scale(capacity, gate_stride);
  Offset norm_bytes = loom::index::scale(capacity, norm_stride);
  Offset qkv_origin = loom::index::scale(ordinal, layer_bytes);
  Offset alpha_origin = qkv_origin + qkv_bytes;
  Offset beta_origin = alpha_origin + gate_bytes;
  auto* qkv_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(qkv_bytes);
  Bytes qkv = loom::buffer::root(qkv_scratch);
  auto* alpha_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(gate_bytes);
  Bytes alpha = loom::buffer::root(alpha_scratch);
  auto* beta_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(gate_bytes);
  Bytes beta = loom::buffer::root(beta_scratch);
  [[loom::serial]] {
    loom::command::launch<qwen4_copy_bytes_op>(qkv_origin, Offset{0}, qkv_bytes,
                                               capture, qkv);
    loom::command::launch<qwen4_copy_bytes_op>(alpha_origin, Offset{0},
                                               gate_bytes, capture, alpha);
    loom::command::launch<qwen4_copy_bytes_op>(beta_origin, Offset{0},
                                               gate_bytes, capture, beta);
  }
  auto* convolved_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(qkv_bytes);
  Bytes convolved = loom::buffer::root(convolved_scratch);
  auto* norm_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(norm_bytes);
  Bytes inverse_norm = loom::buffer::root(norm_scratch);
  Qwen4GdnLayoutValue layout = qwen4_gdn_layout_value();
  Offset state_origin = loom::index::scale(ordinal, layout.stride_bytes);
  Offset history_origin = state_origin + layout.matrix_bytes;
  ConstBytes qkv_const = loom::buffer::cast<const unsigned char>(qkv);
  ConstBytes alpha_const = loom::buffer::cast<const unsigned char>(alpha);
  ConstBytes beta_const = loom::buffer::cast<const unsigned char>(beta);
  ConstBytes convolved_const =
      loom::buffer::cast<const unsigned char>(convolved);
  ConstBytes inverse_norm_const =
      loom::buffer::cast<const unsigned char>(inverse_norm);
  [[loom::serial]] {
    loom::kernel::launch<gdn_convolve_commit>(
        replay, rows, history_origin, qkv_const, conv_weight, state,
        convolved, inverse_norm);
    loom::kernel::launch<gdn_recur_commit>(
        replay, rows, state_origin, convolved_const, inverse_norm_const,
        alpha_const, beta_const, a, bias, state);
  }
}

// --- Cross-translation-unit command wrappers -----------------------------

[[loom::command_program, loom::symbol("qwen4_gdn_convolve_op")]]
void qwen4_gdn_convolve_op(Index active_spans, Index row_capacity,
                           Offset layer_origin,
                           [[loom::launch]] Bytes span_arg, Bytes origins_arg,
                           ConstBytes qkv_arg, ConstBytes weight_arg,
                           Bytes history_arg, Bytes convolved_arg,
                           Bytes norm_arg) {
  loom::kernel::launch<gdn_convolve>(
      loom::kernel::workload(active_spans), row_capacity, span_arg,
      origins_arg, layer_origin, qkv_arg, weight_arg, history_arg,
      convolved_arg, norm_arg);
}

[[loom::command_program, loom::symbol("qwen4_gdn_recur_op")]]
void qwen4_gdn_recur_op(Index span_count, Offset layer_origin,
                        [[loom::launch]] Bytes span_arg, Bytes origins_arg,
                        ConstBytes qkv_arg, ConstBytes norm_arg,
                        ConstBytes alpha_arg, ConstBytes beta_arg,
                        ConstBytes a_arg, ConstBytes bias_arg,
                        Bytes state_arg, Bytes output_arg) {
  loom::kernel::launch<gdn_recur>(
      loom::kernel::workload(span_count), span_arg, origins_arg, layer_origin,
      qkv_arg, norm_arg, alpha_arg, beta_arg, a_arg, bias_arg, state_arg,
      output_arg);
}

[[loom::command_program, loom::symbol("qwen4_gdn_gate_op")]]
void qwen4_gdn_gate_op(Index live_rows, [[loom::launch]] Bytes span_arg,
                       ConstBytes raw_arg, ConstBytes z_arg,
                       ConstBytes weight_arg, Bytes output_arg) {
  loom::kernel::launch<gdn_gate>(loom::kernel::workload(live_rows), span_arg,
                                 raw_arg, z_arg, weight_arg, output_arg);
}
