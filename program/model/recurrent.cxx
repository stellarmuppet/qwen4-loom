// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 Gated DeltaNet decode and accepted-prefix commit commands.  The
// projections use the shared BF16 dense command family; the convolution,
// recurrence, and gated RMSNorm kernels live in service/qwen_sparse/gdn.cxx
// and are invoked through the command wrappers declared in qwen4_recurrent.h.
// The state layout matches program/text/qwen_sparse/layout.loom (per-layer
// F32 recurrence followed by three BF16 convolution rows per channel).

#include "qwen4_recurrent.h"

#include <loomcxx/command.h>
#include <loomcxx/view.h>

#include <stdfloat>

static constexpr long long kRecurrentHidden = 2048;
static constexpr long long kRecurrentQkvWidth = 8192;
static constexpr long long kRecurrentValueWidth = 4096;
static constexpr long long kRecurrentHeads = 32;
static constexpr long long kRecurrentQkHeads = 32;
static constexpr long long kRecurrentQkvHeads = 64;
static constexpr long long kRecurrentWidth = 128;
static constexpr long long kRecurrentQkvElements = 16777216;
static constexpr long long kRecurrentValueElements = 8388608;
static constexpr long long kRecurrentTransitionElements = 65536;

struct RecurrentGdnLayout {
  Offset matrix_bytes;
  Offset stride_bytes;
};

[[loom::pure]] static LOOM_INLINE RecurrentGdnLayout recurrent_gdn_layout() {
  QwenStack stack = qwen_stack();
  Index value_heads = stack.value_heads;
  Index qk_heads{kRecurrentQkHeads};
  Offset head_matrix{65536};
  Offset head_history{768};
  Index qkv_heads = qk_heads + value_heads;
  Offset matrix = loom::index::scale(value_heads, head_matrix);
  Offset history = loom::index::scale(qkv_heads, head_history);
  return {matrix, matrix + history};
}

[[loom::pure]] static LOOM_INLINE Offset recurrent_capture_transition() {
  QwenStack stack = qwen_stack();
  Index value_heads = stack.value_heads;
  Index qk_heads{kRecurrentQkHeads};
  Index qkv_heads = qk_heads + value_heads;
  Offset channel_bytes{256};
  Offset gate_bytes{8};
  Offset qkv = loom::index::scale(qkv_heads, channel_bytes);
  Offset gates = loom::index::scale(value_heads, gate_bytes);
  return qkv + gates;
}

[[loom::command_program, loom::symbol("qwen4_decode_recurrent")]]
void qwen4_decode_recurrent(Index workload_count, Index span_count,
                            Index layer, Offset state_origin,
                            [[loom::launch]] Bytes parameters, Bytes span,
                            Bytes input, Bytes rows, Bytes arena, Bytes output,
                            Bytes capture) {
  Index hidden{kRecurrentHidden};
  Index qkv_width{kRecurrentQkvWidth};
  Index value_width{kRecurrentValueWidth};
  Index heads{kRecurrentHeads};
  Index qkv_matrix_bytes =
      qwen4_projection_bytes(Index{kRecurrentQkvElements});
  Index value_matrix_bytes =
      qwen4_projection_bytes(Index{kRecurrentValueElements});
  Index transition_bytes =
      qwen4_projection_bytes(Index{kRecurrentTransitionElements});
  auto qkv_weight = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, qkv_matrix_bytes,
      "panels/model.language_model.layers.{}.linear_attn.in_proj_qkv.weight",
      layer);
  auto z_weight = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, value_matrix_bytes,
      "panels/model.language_model.layers.{}.linear_attn.in_proj_z.weight",
      layer);
  auto beta_weight = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, transition_bytes,
      "panels/model.language_model.layers.{}.linear_attn.in_proj_b.weight",
      layer);
  auto alpha_weight = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, transition_bytes,
      "panels/model.language_model.layers.{}.linear_attn.in_proj_a.weight",
      layer);
  auto conv = loom::command::parameter<loom::type::shape<8192, 4>,
                                       const float>(
      parameters,
      "widen/model.language_model.layers.{}.linear_attn.conv1d.weight", layer);
  auto decay =
      loom::command::parameter<loom::type::shape<32>, const float>(
          parameters,
          "decay/model.language_model.layers.{}.linear_attn.A_log", layer);
  auto bias =
      loom::command::parameter<loom::type::shape<32>, const float>(
          parameters,
          "widen/model.language_model.layers.{}.linear_attn.dt_bias", layer);
  auto weight =
      loom::command::parameter<loom::type::shape<128>, const float>(
          parameters,
          "widen/model.language_model.layers.{}.linear_attn.norm.weight",
          layer);
  auto output_weight = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, value_matrix_bytes,
      "panels/model.language_model.layers.{}.linear_attn.out_proj.weight",
      layer);
  ConstBytes qkv_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(qkv_weight));
  ConstBytes z_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(z_weight));
  ConstBytes beta_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(beta_weight));
  ConstBytes alpha_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(alpha_weight));
  ConstBytes conv_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(conv));
  ConstBytes decay_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(decay));
  ConstBytes bias_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(bias));
  ConstBytes norm_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(weight));
  ConstBytes output_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(output_weight));

  Offset transition = recurrent_capture_transition();
  Index four{4};
  Index group = layer / four;
  Index ordinal = layer - group;
  Offset prefix = loom::index::scale(ordinal, transition);
  CaptureShape capture_layout_value = capture_shape();
  Index verification_width = flash_next_verification_width;
  Index zero_index{0};
  bool ordinary = verification_width == zero_index;
  bool compact = capture_layout_value.compact;
  bool temporary = ordinary || compact;
  Index packet_capacity = flash_next_token_count;
  Index capture_rows = packet_capacity;
  Offset capture_origin{0};
  bool copy = false;
  if (temporary) {
    capture_rows = packet_capacity;
    capture_origin = Offset{0};
    bool verify = verification_width != zero_index;
    copy = verify;
  } else {
    capture_rows = capture_layout_value.capacity;
    capture_origin =
        loom::index::scale(capture_layout_value.capacity, prefix);
    copy = false;
  }
  Offset qkv_stride{kRecurrentQkvWidth * 2};
  Offset value_stride{kRecurrentValueWidth * 2};
  Offset head_stride{128};
  Offset qkv_bytes = loom::index::scale(capture_rows, qkv_stride);
  Offset value_bytes = loom::index::scale(capture_rows, value_stride);
  Offset head_bytes = loom::index::scale(capture_rows, head_stride);

  auto* qkv_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(qkv_bytes);
  Bytes qkv = loom::buffer::root(qkv_scratch);
  auto* z_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(value_bytes);
  Bytes z = loom::buffer::root(z_scratch);
  auto* alpha_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(head_bytes);
  Bytes alpha = loom::buffer::root(alpha_scratch);
  auto* beta_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(head_bytes);
  Bytes beta = loom::buffer::root(beta_scratch);
  auto* normalized_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(qkv_bytes);
  Bytes normalized = loom::buffer::root(normalized_scratch);
  auto* inverse_norm_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(head_bytes);
  Bytes inverse_norm = loom::buffer::root(inverse_norm_scratch);
  auto* raw_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(value_bytes);
  Bytes raw = loom::buffer::root(raw_scratch);
  auto* gated_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(value_bytes);
  Bytes gated = loom::buffer::root(gated_scratch);

  bool wide_output = true;
  bool compact_output = false;
  Bytes prepared =
      qwen_dense_input(workload_count, hidden, wide_output, span, input);
  [[loom::concurrent]] {
    loom::command::launch<qwen4_dense_prepared_command>(
        workload_count, hidden, qkv_width, compact_output, span, input,
        prepared, qkv_base, qkv);
    loom::command::launch<qwen4_dense_prepared_command>(
        workload_count, hidden, value_width, compact_output, span, input,
        prepared, z_base, z);
    loom::command::launch<qwen4_dense_prepared_command>(
        workload_count, hidden, heads, wide_output, span, input, prepared,
        alpha_base, alpha);
    loom::command::launch<qwen4_dense_prepared_command>(
        workload_count, hidden, heads, wide_output, span, input, prepared,
        beta_base, beta);
  }
  if (copy) {
    Offset alpha_prefix = prefix + qkv_stride;
    Offset beta_prefix = alpha_prefix + head_stride;
    [[loom::concurrent]] {
      loom::command::launch<flash_next_capture_inputs>(
          copy, prefix, qkv_stride, span, qkv, capture);
      loom::command::launch<flash_next_capture_inputs>(
          copy, alpha_prefix, head_stride, span, alpha, capture);
      loom::command::launch<flash_next_capture_inputs>(
          copy, beta_prefix, head_stride, span, beta, capture);
    }
  }
  if (!temporary) {
    Offset origin = capture_origin;
    Offset alpha_origin = origin + qkv_bytes;
    Offset beta_origin = alpha_origin + head_bytes;
    [[loom::serial]] {
      loom::command::launch<qwen4_copy_bytes_op>(Offset{0}, origin, qkv_bytes,
                                                 qkv, capture);
      loom::command::launch<qwen4_copy_bytes_op>(Offset{0}, alpha_origin,
                                                 head_bytes, alpha, capture);
      loom::command::launch<qwen4_copy_bytes_op>(Offset{0}, beta_origin,
                                                 head_bytes, beta, capture);
    }
  }

  RecurrentGdnLayout layout = recurrent_gdn_layout();
  Offset history = state_origin + layout.matrix_bytes;
  ConstBytes qkv_const = loom::buffer::cast<const unsigned char>(qkv);
  ConstBytes normalized_const =
      loom::buffer::cast<const unsigned char>(normalized);
  ConstBytes inverse_norm_const =
      loom::buffer::cast<const unsigned char>(inverse_norm);
  ConstBytes alpha_const = loom::buffer::cast<const unsigned char>(alpha);
  ConstBytes beta_const = loom::buffer::cast<const unsigned char>(beta);
  ConstBytes raw_const = loom::buffer::cast<const unsigned char>(raw);
  ConstBytes z_const = loom::buffer::cast<const unsigned char>(z);

  [[loom::serial]] {
    loom::command::launch<qwen4_gdn_convolve_op>(
        span_count, capture_rows, history, span, rows, qkv_const, conv_base,
        arena, normalized, inverse_norm);
    loom::command::launch<qwen4_gdn_recur_op>(
        span_count, state_origin, span, rows, normalized_const,
        inverse_norm_const, alpha_const, beta_const, decay_base, bias_base,
        arena, raw);
    loom::command::launch<qwen4_gdn_gate_op>(
        workload_count, span, raw_const, z_const, norm_base, gated);
    loom::command::launch<qwen4_dense_command>(workload_count, value_width, hidden,
                                       compact_output, span, gated, output_base,
                                       output);
  }
}

[[loom::command_program, loom::symbol("qwen4_commit_gdn")]]
void qwen4_commit_gdn(Index layer, Index ordinal,
                      [[loom::launch]] Bytes parameters, Bytes capture,
                      Bytes replay, Bytes rows, Bytes state) {
  auto conv = loom::command::parameter<loom::type::shape<8192, 4>,
                                       const float>(
      parameters,
      "widen/model.language_model.layers.{}.linear_attn.conv1d.weight", layer);
  auto decay =
      loom::command::parameter<loom::type::shape<32>, const float>(
          parameters,
          "decay/model.language_model.layers.{}.linear_attn.A_log", layer);
  auto bias =
      loom::command::parameter<loom::type::shape<32>, const float>(
          parameters,
          "widen/model.language_model.layers.{}.linear_attn.dt_bias", layer);
  ConstBytes conv_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(conv));
  ConstBytes decay_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(decay));
  ConstBytes bias_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(bias));
  (void)state;
  loom::command::launch<qwen_sparse_commit_gdn>(
      ordinal, conv_base, decay_base, bias_base, capture, replay, rows, state);
}
