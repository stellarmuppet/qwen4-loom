// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_attention.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// QSA paged KV cache append. Keys are centered-RMS-normalized and rotated into
// a four-token panel layout [channel/16, member, channel%16]; values use
// [channel, member]. Four-token panels stay within each 64-token cache page.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

#include <loomcxx/vector.h>

void qsa_normalize_rotate_axes(Index width_arg, Index position0,
                               Index position1, Index position2, Bytes input,
                               Offset input_origin, ConstBytes weight, Bytes output,
                               Offset output_origin, Index output_group_stride) {
  Index width = width_arg;
  loom::assume(loom::predicate::range(width, 128, 256));
  loom::assume(loom::predicate::multiple_of(width, 32));
  Offset origin{0};
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  auto weights = loom::buffer::view<loom::type::dynamic>(
      weight_f32, origin, loom::type::indices{width});
  qsa_normalize_rotate_axes_weighted(width, position0, position1, position2,
                                     input, input_origin, weights, output,
                                     output_origin, output_group_stride);
}

void qsa_normalize_rotate(Index width_arg, Index position, Bytes input,
                          Offset input_origin, ConstBytes weight, Bytes output,
                          Offset output_origin, Index output_group_stride) {
  qsa_normalize_rotate_axes(width_arg, position, position, position, input,
                            input_origin, weight, output, output_origin,
                            output_group_stride);
}

namespace {

template <class WeightView>
[[loom::inline]] void qsa_normalize_rotate_axes_vector_attn(
    Index width_arg, Index position0, Index position1, Index position2,
    Bytes input, Offset input_origin, WeightView weight, Bytes output,
    Offset output_origin, Index output_group_stride, Index lane,
    Index lane_width) {
  Index width = width_arg;
  loom::assume(loom::predicate::range(width, 128, 256));
  loom::assume(loom::predicate::multiple_of(width, 32));
  Index c0{0};
  Index c16{16};
  Index c32{32};
  auto input_bf16 = loom::buffer::cast<const std::bfloat16_t>(input);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto inputs = loom::buffer::view<loom::type::dynamic>(
      input_bf16, input_origin, loom::type::indices{width});
  Index groups = width / c16;
  Index output_extent = groups * output_group_stride;
  auto outputs = loom::buffer::view<loom::type::dynamic>(
      output_bf16, output_origin, loom::type::indices{output_extent});
  Index slots = width / c32;
  float partial = 0.0f;
  for (Index vlane = lane; vlane < c32; vlane = vlane + lane_width) {
    loom::assume(loom::predicate::ge(vlane, 0) &&
                 loom::predicate::lt(vlane, c32));
    for (Index slot = c0; slot < slots; slot = slot + Index{1}) {
      Index channel = slot * c32 + vlane;
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::lt(channel, width));
      auto packed = loom::view::load(inputs, channel);
      float value = static_cast<float>(packed);
      partial = loom::scalar::fmaf(value, value, partial);
    }
  }
  float sum = loom::template_apply<qwen4_reduce_sum>(partial);
  float width_f32 =
      static_cast<float>(loom::index::cast<unsigned int>(width));
  float mean = sum / width_f32;
  float epsilon = 9.9999999999999995e-07f;
  float biased = mean + epsilon;
  float inverse = loom::scalar::approximate::rsqrtf(biased);
  for (Index vlane = lane; vlane < c32; vlane = vlane + lane_width) {
    loom::assume(loom::predicate::ge(vlane, 0) &&
                 loom::predicate::lt(vlane, c32));
    float low = 0.0f;
    float high = 0.0f;
    for (Index slot = c0; slot < slots; slot = slot + Index{1}) {
      Index channel = slot * c32 + vlane;
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::lt(channel, width));
      auto packed = loom::view::load(inputs, channel);
      float value = static_cast<float>(packed);
      float gamma = static_cast<float>(loom::view::load(weight, channel));
      float scaled = (value * inverse) * gamma;
      std::bfloat16_t normalized = static_cast<std::bfloat16_t>(scaled);
      if (slot == c0) {
        low = static_cast<float>(normalized);
      } else {
        if (slot == Index{1}) {
          high = static_cast<float>(normalized);
        }
        Index group_index = channel / c16;
        Index component = channel % c16;
        Index destination = group_index * output_group_stride + component;
        loom::assume(loom::predicate::ge(destination, 0) &&
                     loom::predicate::lt(destination, output_extent));
        loom::view::store(normalized, outputs, destination);
      }
    }
    Index group_index = vlane / c16;
    Index component = vlane % c16;
    Index low_dest = group_index * output_group_stride + component;
    Index high_channel = vlane + c32;
    Index high_group = high_channel / c16;
    Index high_component = high_channel % c16;
    Index high_dest = high_group * output_group_stride + high_component;
    Index axis = vlane % Index{3};
    Index axis_position = position0;
    if (axis == Index{1}) {
      axis_position = position1;
    } else if (axis == Index{2}) {
      axis_position = position2;
    }
    QsaRotaryCoefficients coefficients =
        qsa_rotary_coefficients(axis_position, vlane);
    float sine = static_cast<float>(coefficients.sine);
    float cosine = static_cast<float>(coefficients.cosine);
    float rotated_low = low * cosine - high * sine;
    float rotated_high = high * cosine + low * sine;
    std::bfloat16_t low_packed = static_cast<std::bfloat16_t>(rotated_low);
    std::bfloat16_t high_packed = static_cast<std::bfloat16_t>(rotated_high);
    loom::assume(loom::predicate::ge(low_dest, 0) &&
                 loom::predicate::lt(low_dest, output_extent));
    loom::assume(loom::predicate::ge(high_dest, 0) &&
                 loom::predicate::lt(high_dest, output_extent));
    loom::view::store(low_packed, outputs, low_dest);
    loom::view::store(high_packed, outputs, high_dest);
  }
}

template <class WeightView>
[[loom::inline]] void qsa_append_kv_body(
    Index mixed, bool remapped, Index source_capacity, Index origin_capacity,
    Bytes inputs_arg, Bytes origins_arg, Offset key_origin,
    Offset value_origin, Bytes span_arg, Bytes mapping_arg, Bytes rows_arg,
    Bytes keys, Bytes values, WeightView weight, Bytes arena) {
  Bytes inputs =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          inputs_arg);
  Bytes origins =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          origins_arg);
  Bytes span =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          span_arg);
  Bytes mapping =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          mapping_arg);
  Bytes rows =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          rows_arg);
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  Index end = read_epoch_token_count(span, tokens);
  Index pool = flash_next_pool_capacity;
  Index c0{0};
  Index c1{1};
  Index c2{2};
  Index c4{4};
  Index width{256};
  Index blocks = pool / c4;
  Index span_elements = blocks * Index{4096};
  Offset origin{0};
  auto arena_bf16 = loom::buffer::cast<std::bfloat16_t>(arena);
  auto keys_bf16 = loom::buffer::cast<const std::bfloat16_t>(keys);
  auto values_bf16 = loom::buffer::cast<const std::bfloat16_t>(values);
  auto values_view =
      loom::buffer::view<loom::type::dynamic, 2, 256>(
          values_bf16, origin, loom::type::indices{tokens});
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  Index total = end * c2;
  for (Index task = worker; task < total; task = task + workers) {
    loom::assume(loom::predicate::ge(task, 0) &&
                 loom::predicate::lt(task, total));
    Index token = task / c2;
    Index head = task % c2;
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::ge(head, 0) &&
                 loom::predicate::lt(head, c2));
    QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
    Index position = binding.position;
    Index row = binding.row;
    Index begin = binding.begin;
    Index first = binding.first;
    (void)begin;
    (void)first;
    (void)capacity;
    Index physical = qsa_flash_next_physical_token(rows, row, position);
    Offset key_base = qsa_flash_next_cache_origin(rows, row, key_origin);
    Offset value_base =
        qsa_flash_next_cache_origin(rows, row, value_origin);
    auto value_view = loom::buffer::view<loom::type::dynamic>(
        arena_bf16, value_base, loom::type::indices{span_elements});
    Index input_head = token * c2 + head;
    Index physical_block = physical / c4;
    Index physical_member = physical % c4;
    Index output_block_head = physical_block * c2 + head;
    Offset output_block_relative =
        loom::index::scale(output_block_head, Offset{4096});
    Offset member_relative =
        loom::index::scale(physical_member, Offset{32});
    Offset input_origin = loom::index::scale(input_head, Offset{512});
    Offset output_relative = output_block_relative + member_relative;
    Offset output_origin = key_base + output_relative;
    Index coordinate = qsa_flash_next_token_coordinate(
        mixed, remapped, source_capacity, origin_capacity, mapping, inputs,
        origins, token, c0);
    qsa_normalize_rotate_axes_vector_attn(
        width, coordinate, coordinate, coordinate, keys, input_origin, weight,
        arena, output_origin, Index{64}, lane, lane_width);
    for (Index channel = lane; channel < width; channel = channel + lane_width) {
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::lt(channel, width));
      auto value_word =
          loom::view::load(values_view, token, head, channel);
      Index destination = physical_block * Index{4096} +
                          head * Index{2048} + channel * c4 +
                          physical_member;
      loom::assume(loom::predicate::ge(destination, 0) &&
                   loom::predicate::lt(destination, span_elements));
      loom::view::store(value_word, value_view, destination);
    }
  }
}

}  // namespace

namespace {
[[loom::inline]] auto qsa_weight_view_256(ConstBytes weight) {
  Offset origin{0};
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  return loom::buffer::view<loom::type::dynamic>(
      weight_f32, origin, loom::type::indices{Index{256}});
}
}  // namespace

void qsa_append_kv_apply(Offset key_origin, Offset value_origin, Bytes span,
                         Bytes mapping, Bytes rows, Bytes keys, Bytes values,
                         ConstBytes weight, Bytes arena) {
  Index tokens = flash_next_token_count;
  auto weights = qsa_weight_view_256(weight);
  qsa_append_kv_body(Index{0}, false, tokens, tokens, span, span, key_origin,
                     value_origin, span, mapping, rows, keys, values, weights,
                     arena);
}

void qsa_append_kv_mixed_apply(Index source_capacity, Index origin_capacity,
                               Bytes inputs, Bytes origins, Offset key_origin,
                               Offset value_origin, Bytes span, Bytes mapping,
                               Bytes rows, Bytes keys, Bytes values,
                               ConstBytes weight, Bytes arena) {
  auto weights = qsa_weight_view_256(weight);
  qsa_append_kv_body(Index{1}, false, source_capacity, origin_capacity, inputs,
                     origins, key_origin, value_origin, span, mapping, rows,
                     keys, values, weights, arena);
}

void qsa_append_kv_remapped_apply(Index source_capacity, Index origin_capacity,
                                  Bytes inputs, Bytes origins, Offset key_origin,
                                  Offset value_origin, Bytes span,
                                  Bytes mapping, Bytes rows, Bytes keys,
                                  Bytes values, ConstBytes weight, Bytes arena) {
  auto weights = qsa_weight_view_256(weight);
  qsa_append_kv_body(Index{1}, true, source_capacity, origin_capacity, inputs,
                     origins, key_origin, value_origin, span, mapping, rows,
                     keys, values, weights, arena);
}

static loom::kernel::configuration configure_append_kv(bool neural_enabled) {
  Index groups = neural_enabled ? Index{64} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_append_kv), loom::symbol("qsa_append_kv")]]
void qsa_append_kv(Offset key_origin, Offset value_origin, Bytes span,
                   Bytes mapping, Bytes rows, Bytes keys, Bytes values,
                   ConstBytes weight, Bytes arena) {
  qsa_append_kv_apply(key_origin, value_origin, span, mapping, rows, keys,
                      values, weight, arena);
}

[[loom::kernel(configure_append_kv), loom::symbol("qsa_append_kv_mixed")]]
void qsa_append_kv_mixed(Index source_capacity, Index origin_capacity,
                         Bytes inputs, Bytes origins, Offset key_origin,
                         Offset value_origin, Bytes span, Bytes mapping,
                         Bytes rows, Bytes keys, Bytes values, ConstBytes weight,
                         Bytes arena) {
  qsa_append_kv_mixed_apply(source_capacity, origin_capacity, inputs, origins,
                            key_origin, value_origin, span, mapping, rows, keys,
                            values, weight, arena);
}

[[loom::kernel(configure_append_kv), loom::symbol("qsa_append_kv_remapped")]]
void qsa_append_kv_remapped(Index source_capacity, Index origin_capacity,
                            Bytes inputs, Bytes origins, Offset key_origin,
                            Offset value_origin, Bytes span, Bytes mapping,
                            Bytes rows, Bytes keys, Bytes values, ConstBytes weight,
                            Bytes arena) {
  qsa_append_kv_remapped_apply(source_capacity, origin_capacity, inputs,
                               origins, key_origin, value_origin, span, mapping,
                               rows, keys, values, weight, arena);
}
