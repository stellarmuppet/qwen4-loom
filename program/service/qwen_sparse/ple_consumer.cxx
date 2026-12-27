// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 PLE n-gram feature gating, grouped centered RMSNorm, and retained
// dilated convolution. Translated from the Qwen4 preview
// program/text/qwen_sparse/ple_consumer.loom
// (Copyright 2026 AMD ROCm Software, MIT). Portable single-invocation
// workgroups keep the CPU task target as the reference oracle while
// preserving the BF16 rounding boundaries and F32 accumulation contract.

#include <loomcxx/numeric.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>

#include "../service.h"
#include "../../model/ple.h"

[[loom::inline, loom::symbol("flash_next_ple_gate")]]
float flash_next_ple_gate(float dot) {
  float c0 = 0.0f;
  float c1 = 1.0f;
  float epsilon = 9.9999999999999995e-07f;
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  int i = loom::index::cast<int>(hidden);
  float width = static_cast<float>(static_cast<unsigned int>(i));
  float inverse_width = loom::scalar::rsqrtf(width);
  float scaled = dot * inverse_width;
  float absolute = loom::scalar::absf(scaled);
  float clamped = loom::scalar::maxnumf(absolute, epsilon);
  float root = loom::scalar::approximate::sqrtf(clamped);
  float signed_value = loom::scalar::copysignf(root, scaled);
  bool is_zero = scaled == c0;
  float value = is_zero ? c0 : signed_value;
  float negative = -value;
  float exponential = loom::scalar::approximate::expf(negative);
  float denominator = c1 + exponential;
  return c1 / denominator;
}

[[loom::inline, loom::symbol("qwen4_ple_gate_normalize_body")]]
void qwen4_ple_gate_normalize_body(
    Bytes span_arg, Bytes key_arg, Bytes value_arg, Bytes residual_arg,
    loom::type::buffer<const float> key_gamma_arg,
    loom::type::buffer<const float> query_gamma_arg,
    loom::type::buffer<const float> conv_gamma_arg, Bytes gated_arg,
    Bytes normalized_arg) {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes key = loom::buffer::assume::noalias(key_arg);
  Bytes value = loom::buffer::assume::noalias(value_arg);
  Bytes residual = loom::buffer::assume::noalias(residual_arg);
  auto key_gamma = loom::buffer::assume::noalias(key_gamma_arg);
  auto query_gamma = loom::buffer::assume::noalias(query_gamma_arg);
  auto conv_gamma = loom::buffer::assume::noalias(conv_gamma_arg);
  Bytes gated = loom::buffer::assume::noalias(gated_arg);
  Bytes normalized = loom::buffer::assume::noalias(normalized_arg);
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index capacity = flash_next_token_count;
  Index end = read_epoch_token_count(span, capacity);
  Index streams{4};
  Index c0{0};
  Index c1{1};
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index total = capacity * streams;
  Index last_token = capacity - c1;
  Index last_stream = streams - c1;
  int count_i32 = loom::index::cast<int>(hidden);
  float count = static_cast<float>(static_cast<unsigned int>(count_i32));
  float one = 1.0f;
  float reciprocal_width = one / count;
  float epsilon = 9.9999999999999995e-07f;
  Offset origin{0};
  auto key_bf16 = loom::buffer::cast<std::bfloat16_t>(key);
  auto value_bf16 = loom::buffer::cast<std::bfloat16_t>(value);
  auto residual_bf16 = loom::buffer::cast<std::bfloat16_t>(residual);
  auto gated_bf16 = loom::buffer::cast<std::bfloat16_t>(gated);
  auto normalized_bf16 = loom::buffer::cast<std::bfloat16_t>(normalized);
  auto key_view = loom::buffer::view<loom::type::dynamic, 4,
                                     loom::type::dynamic>(
      key_bf16, origin, loom::type::indices{capacity, hidden});
  auto value_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
      value_bf16, origin, loom::type::indices{capacity, hidden});
  auto residual_view = loom::buffer::view<loom::type::dynamic, 4,
                                          loom::type::dynamic>(
      residual_bf16, origin, loom::type::indices{capacity, hidden});
  auto key_gamma_view = loom::buffer::view<4, loom::type::dynamic>(
      key_gamma, origin, loom::type::indices{hidden});
  auto query_gamma_view = loom::buffer::view<4, loom::type::dynamic>(
      query_gamma, origin, loom::type::indices{hidden});
  auto conv_gamma_view = loom::buffer::view<4, loom::type::dynamic>(
      conv_gamma, origin, loom::type::indices{hidden});
  auto gated_view = loom::buffer::view<loom::type::dynamic, 4,
                                       loom::type::dynamic>(
      gated_bf16, origin, loom::type::indices{capacity, hidden});
  auto normalized_view = loom::buffer::view<loom::type::dynamic, 4,
                                            loom::type::dynamic>(
      normalized_bf16, origin, loom::type::indices{capacity, hidden});
  for (Index task = first; task < total; task = task + stride) {
    Index token = task / streams;
    Index stream = task % streams;
    if (token < end) {
      loom::assume(loom::predicate::range(token, 0, last_token));
      loom::assume(loom::predicate::range(stream, 0, last_stream));
      float key_total = 0.0f;
      float query_total = 0.0f;
      for (Index channel = c0; channel < hidden; channel = channel + c1) {
        loom::assume(loom::predicate::ge(channel, 0) &&
                     loom::predicate::lt(channel, hidden));
        auto key_value = loom::view::load(key_view, token, stream, channel);
        auto query_value =
            loom::view::load(residual_view, token, stream, channel);
        float kv = static_cast<float>(key_value);
        float qv = static_cast<float>(query_value);
        key_total = key_total + kv * kv;
        query_total = query_total + qv * qv;
      }
      float key_inverse = loom::scalar::approximate::rsqrtf(
          key_total * reciprocal_width + epsilon);
      float query_inverse = loom::scalar::approximate::rsqrtf(
          query_total * reciprocal_width + epsilon);
      float dot = 0.0f;
      for (Index channel = c0; channel < hidden; channel = channel + c1) {
        loom::assume(loom::predicate::ge(channel, 0) &&
                     loom::predicate::lt(channel, hidden));
        float kv = static_cast<float>(
            loom::view::load(key_view, token, stream, channel));
        float qv = static_cast<float>(
            loom::view::load(residual_view, token, stream, channel));
        float kw = loom::view::load(key_gamma_view, stream, channel);
        float qw = loom::view::load(query_gamma_view, stream, channel);
        auto key_norm = static_cast<std::bfloat16_t>(
            (kv * key_inverse) * kw);
        auto query_norm = static_cast<std::bfloat16_t>(
            (qv * query_inverse) * qw);
        dot = dot + static_cast<float>(key_norm) *
                        static_cast<float>(query_norm);
      }
      float gate = flash_next_ple_gate(dot);
      float gated_total = 0.0f;
      for (Index channel = c0; channel < hidden; channel = channel + c1) {
        loom::assume(loom::predicate::ge(channel, 0) &&
                     loom::predicate::lt(channel, hidden));
        float val = static_cast<float>(
            loom::view::load(value_view, token, channel));
        auto gated_value = static_cast<std::bfloat16_t>(val * gate);
        loom::view::store(gated_value, gated_view, token, stream, channel);
        float rounded = static_cast<float>(gated_value);
        gated_total = gated_total + rounded * rounded;
      }
      float gated_inverse = loom::scalar::approximate::rsqrtf(
          gated_total * reciprocal_width + epsilon);
      for (Index channel = c0; channel < hidden; channel = channel + c1) {
        loom::assume(loom::predicate::ge(channel, 0) &&
                     loom::predicate::lt(channel, hidden));
        float rounded = static_cast<float>(
            loom::view::load(gated_view, token, stream, channel));
        float cw = loom::view::load(conv_gamma_view, stream, channel);
        auto normalized_value = static_cast<std::bfloat16_t>(
            (rounded * gated_inverse) * cw);
        loom::view::store(normalized_value, normalized_view, token, stream,
                          channel);
      }
    }
  }
}

static loom::kernel::configuration configure_ple_gate_normalize() {
  Index tokens = flash_next_token_count;
  Index streams{4};
  Index tasks = tokens * streams;
  Index groups = loom::index::min(tasks, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_gate_normalize),
  loom::symbol("flash_next_ple_gate_normalize")]]
void flash_next_ple_gate_normalize(
    Bytes span_arg, Bytes key_arg, Bytes value_arg, Bytes residual_arg,
    loom::type::buffer<const float> key_gamma_arg,
    loom::type::buffer<const float> query_gamma_arg,
    loom::type::buffer<const float> conv_gamma_arg, Bytes gated_arg,
    Bytes normalized_arg) {
  qwen4_ple_gate_normalize_body(span_arg, key_arg, value_arg, residual_arg,
                                key_gamma_arg, query_gamma_arg,
                                conv_gamma_arg, gated_arg, normalized_arg);
}

[[loom::inline, loom::symbol("qwen4_ple_convolve_body")]]
void qwen4_ple_convolve_body(
    Index capacity, Index verification, Offset history_origin,
    Bytes origins_arg, Bytes span_arg, Bytes gated_arg, Bytes normalized_arg,
    loom::type::buffer<const std::bfloat16_t> weight_arg, Bytes history_arg,
    Bytes residual_arg, Bytes output_arg) {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes gated = loom::buffer::assume::noalias(gated_arg);
  Bytes normalized = loom::buffer::assume::noalias(normalized_arg);
  auto weight = loom::buffer::assume::noalias(weight_arg);
  Bytes history = loom::buffer::assume::noalias(history_arg);
  Bytes residual = loom::buffer::assume::noalias(residual_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index streams{4};
  Index channels = hidden * streams;
  Index span_count = read_epoch_span_count(span);
  Index c0{0};
  Index c1{1};
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index tasks = span_count * channels;
  Index last_token = capacity - c1;
  Index last_channel = channels - c1;
  Index last_task = tasks - c1;
  Index last_span_count = span_count;
  Offset origin{0};
  auto gated_bf16 = loom::buffer::cast<std::bfloat16_t>(gated);
  auto normalized_bf16 = loom::buffer::cast<std::bfloat16_t>(normalized);
  auto history_bf16 = loom::buffer::cast<std::bfloat16_t>(history);
  auto residual_bf16 = loom::buffer::cast<std::bfloat16_t>(residual);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto gated_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
      gated_bf16, origin, loom::type::indices{capacity, channels});
  auto normalized_view = loom::buffer::view<loom::type::dynamic,
                                            loom::type::dynamic>(
      normalized_bf16, origin, loom::type::indices{capacity, channels});
  auto residual_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic>(
      residual_bf16, origin, loom::type::indices{capacity, channels});
  auto output_view = loom::buffer::view<loom::type::dynamic,
                                        loom::type::dynamic>(
      output_bf16, origin, loom::type::indices{capacity, channels});
  auto weight_view = loom::buffer::view<loom::type::dynamic, 4>(
      weight, origin, loom::type::indices{channels});
  for (Index task = first; task < tasks; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, last_task));
    Index span_index = task / channels;
    Index channel = task % channels;
    loom::assume(loom::predicate::range(span_index, 0, span_count));
    loom::assume(loom::predicate::range(channel, 0, last_channel));
    SpanState state =
        load_span_state(span, origins_arg, span_index, history_origin,
                        capacity);
    Index begin = state.begin;
    Index end = state.end;
    bool fresh = state.fresh;
    Offset reader = state.reader;
    Offset writer = state.writer;
    auto history_view = loom::buffer::view<9, loom::type::dynamic>(
        history_bf16, reader, loom::type::indices{channels});
    auto history_output = loom::buffer::view<9, loom::type::dynamic>(
        history_bf16, writer, loom::type::indices{channels});
    float w0 = static_cast<float>(loom::view::load(weight_view, channel,
                                                   Index{0}));
    float w1 = static_cast<float>(loom::view::load(weight_view, channel,
                                                   Index{1}));
    float w2 = static_cast<float>(loom::view::load(weight_view, channel,
                                                   Index{2}));
    float w3 = static_cast<float>(loom::view::load(weight_view, channel,
                                                   Index{3}));
    std::bfloat16_t zero = static_cast<std::bfloat16_t>(0.0f);
    std::bfloat16_t h0 = zero;
    std::bfloat16_t h1 = zero;
    std::bfloat16_t h2 = zero;
    std::bfloat16_t h3 = zero;
    std::bfloat16_t h4 = zero;
    std::bfloat16_t h5 = zero;
    std::bfloat16_t h6 = zero;
    std::bfloat16_t h7 = zero;
    std::bfloat16_t h8 = zero;
    if (!fresh) {
      h0 = loom::view::load(history_view, Index{0}, channel);
      h1 = loom::view::load(history_view, Index{1}, channel);
      h2 = loom::view::load(history_view, Index{2}, channel);
      h3 = loom::view::load(history_view, Index{3}, channel);
      h4 = loom::view::load(history_view, Index{4}, channel);
      h5 = loom::view::load(history_view, Index{5}, channel);
      h6 = loom::view::load(history_view, Index{6}, channel);
      h7 = loom::view::load(history_view, Index{7}, channel);
      h8 = loom::view::load(history_view, Index{8}, channel);
    }
    for (Index token = begin; token < end; token = token + c1) {
      loom::assume(loom::predicate::range(token, 0, last_token));
      auto packed3 =
          loom::view::load(normalized_view, token, channel);
      float value0 = static_cast<float>(h0);
      float value1 = static_cast<float>(h3);
      float value2 = static_cast<float>(h6);
      float value3 = static_cast<float>(packed3);
      float sum = value0 * w0;
      sum = loom::scalar::fmaf(value1, w1, sum);
      sum = loom::scalar::fmaf(value2, w2, sum);
      sum = loom::scalar::fmaf(value3, w3, sum);
      float activated = loom::scalar::approximate::siluf(sum);
      auto activated_packed = static_cast<std::bfloat16_t>(activated);
      float activated_rounded = static_cast<float>(activated_packed);
      auto gated_packed = loom::view::load(gated_view, token, channel);
      float combined = static_cast<float>(gated_packed) + activated_rounded;
      auto combined_packed = static_cast<std::bfloat16_t>(combined);
      float combined_rounded = static_cast<float>(combined_packed);
      auto residual_packed = loom::view::load(residual_view, token, channel);
      float result = static_cast<float>(residual_packed) + combined_rounded;
      auto result_packed = static_cast<std::bfloat16_t>(result);
      loom::view::store(result_packed, output_view, token, channel);
      h0 = h1;
      h1 = h2;
      h2 = h3;
      h3 = h4;
      h4 = h5;
      h5 = h6;
      h6 = h7;
      h7 = h8;
      h8 = packed3;
    }
    bool publish = span_publishes(verification, span, span_index);
    if (publish) {
      loom::view::store(h0, history_output, Index{0}, channel);
      loom::view::store(h1, history_output, Index{1}, channel);
      loom::view::store(h2, history_output, Index{2}, channel);
      loom::view::store(h3, history_output, Index{3}, channel);
      loom::view::store(h4, history_output, Index{4}, channel);
      loom::view::store(h5, history_output, Index{5}, channel);
      loom::view::store(h6, history_output, Index{6}, channel);
      loom::view::store(h7, history_output, Index{7}, channel);
      loom::view::store(h8, history_output, Index{8}, channel);
    }
  }
}

// Preview-compatible template family forwarding to the shared body helper.
LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.ple_convolve.body")
void qwen4_ple_convolve_template(
    Index capacity, Index verification, Offset history_origin,
    Bytes origins_arg, Bytes span_arg, Bytes gated_arg, Bytes normalized_arg,
    Bytes weight_arg, Bytes history_arg, Bytes residual_arg, Bytes output_arg);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen4_ple_convolve_template)
void qwen4_ple_convolve_template_body(
    Index capacity, Index verification, Offset history_origin,
    Bytes origins_arg, Bytes span_arg, Bytes gated_arg, Bytes normalized_arg,
    Bytes weight_arg, Bytes history_arg, Bytes residual_arg, Bytes output_arg) {
  auto weight =
      loom::buffer::cast<const std::bfloat16_t>(weight_arg);
  qwen4_ple_convolve_body(capacity, verification, history_origin, origins_arg,
                          span_arg, gated_arg, normalized_arg, weight,
                          history_arg, residual_arg, output_arg);
}

static loom::kernel::configuration configure_ple_convolve() {
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index channels = hidden * Index{4};
  Index span_capacity = flash_next_span_capacity;
  Index tasks = span_capacity * channels;
  Index groups = loom::index::min(tasks, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_convolve),
  loom::symbol("flash_next_ple_convolve")]]
void flash_next_ple_convolve(
    Offset history_origin, Bytes origins_arg, Bytes span_arg, Bytes gated_arg,
    Bytes normalized_arg, loom::type::buffer<const std::bfloat16_t> weight_arg,
    Bytes history_arg, Bytes residual_arg, Bytes output_arg) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  qwen4_ple_convolve_body(capacity, verification, history_origin, origins_arg,
                          span_arg, gated_arg, normalized_arg, weight_arg,
                          history_arg, residual_arg, output_arg);
}
