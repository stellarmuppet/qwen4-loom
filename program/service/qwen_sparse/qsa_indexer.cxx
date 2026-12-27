// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_indexer.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// QSA indexer projections, normalized rotary queries, four-token compressed key
// blocks, retained partial tails, and shared rotary coordinate publication.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

#include <loomcxx/vector.h>

namespace {

[[loom::inline]] float qsa_index_dot_scalar(Index token, Index row,
                                             Index hidden, Index tokens,
                                             Index rows, ConstBytes input,
                                             ConstBytes weight) {
  Offset origin{0};
  auto input_bf16 = loom::buffer::cast<const std::bfloat16_t>(input);
  auto weight_bf16 = loom::buffer::cast<const std::bfloat16_t>(weight);
  auto input_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          input_bf16, origin, loom::type::indices{tokens, hidden});
  auto weight_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          weight_bf16, origin, loom::type::indices{rows, hidden});
  float sum = 0.0f;
  for (Index channel = Index{0}; channel < hidden; channel = channel + Index{1}) {
    auto x_word = loom::view::load(input_view, token, channel);
    auto w_word = loom::view::load(weight_view, row, channel);
    float x = static_cast<float>(x_word);
    float w = static_cast<float>(w_word);
    sum = loom::scalar::fmaf(x, w, sum);
  }
  return sum;
}

template <class WeightView>
[[loom::inline]] void qsa_normalize_rotate_axes_vector(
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
      float unit = value * inverse;
      float scaled = unit * gamma;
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
    float low_cosine = low * cosine;
    float high_sine = high * sine;
    float high_cosine = high * cosine;
    float low_sine = low * sine;
    float rotated_low = low_cosine - high_sine;
    float rotated_high = high_cosine + low_sine;
    std::bfloat16_t low_packed =
        static_cast<std::bfloat16_t>(rotated_low);
    std::bfloat16_t high_packed =
        static_cast<std::bfloat16_t>(rotated_high);
    loom::assume(loom::predicate::ge(low_dest, 0) &&
                 loom::predicate::lt(low_dest, output_extent));
    loom::assume(loom::predicate::ge(high_dest, 0) &&
                 loom::predicate::lt(high_dest, output_extent));
    loom::view::store(low_packed, outputs, low_dest);
    loom::view::store(high_packed, outputs, high_dest);
  }
}

template <class WeightView>
[[loom::inline]] void qsa_prepare_queries_body(
    Index mixed, bool remapped, Index source_capacity, Index origin_capacity,
    Bytes inputs, Bytes origins, Index width, Index heads, Index head_stride,
    Bytes span, Bytes mapping, Bytes input, WeightView weight, Bytes output) {
  Index tokens = flash_next_token_count;
  Index count = read_epoch_token_count(span, tokens);
  Index end = count * heads;
  Index c0{0};
  Index c1{1};
  Offset element_bytes{2};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index linear_head = worker; linear_head < end;
       linear_head = linear_head + workers) {
    loom::assume(loom::predicate::ge(linear_head, 0) &&
                 loom::predicate::lt(linear_head, end));
    Index token = linear_head / heads;
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    Index position0 = qsa_flash_next_token_coordinate(
        mixed, remapped, source_capacity, origin_capacity, mapping, inputs,
        origins, token, c0);
    Index position1 = qsa_flash_next_token_coordinate(
        mixed, remapped, source_capacity, origin_capacity, mapping, inputs,
        origins, token, c1);
    Index position2 = qsa_flash_next_token_coordinate(
        mixed, remapped, source_capacity, origin_capacity, mapping, inputs,
        origins, token, Index{2});
    Index input_element = linear_head * head_stride;
    Index output_element = linear_head * width;
    Offset input_origin = loom::index::scale(input_element, element_bytes);
    Offset output_origin = loom::index::scale(output_element, element_bytes);
    qsa_normalize_rotate_axes_vector(
        width, position0, position1, position2, input, input_origin, weight,
        output, output_origin, Index{16}, lane, lane_width);
  }
}

template <class WeightView>
[[loom::inline]] void qsa_prepare_blocks_body(
    Index mixed, bool remapped, Index source_capacity, Index origin_capacity,
    Bytes inputs_arg, Bytes origins_arg, Offset coordinate_origin,
    Offset index_origin, Bytes epoch_arg, Bytes mapping_arg, Bytes rows_arg,
    Bytes pooled, WeightView weight, Bytes arena, Bytes working) {
  Bytes inputs =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          inputs_arg);
  Bytes origins =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          origins_arg);
  Bytes epoch =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          epoch_arg);
  Bytes mapping =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          mapping_arg);
  Bytes rows =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          rows_arg);
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(epoch, tokens);
  Index c0{0};
  Index c1{1};
  Index c3{3};
  Index c4{4};
  Index width{128};
  Offset row_bytes{256};
  for (Index token = c0; token < end; token = token + c1) {
    QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
    Index position = binding.position;
    Index row = binding.row;
    Index begin = binding.begin;
    Index first = binding.first;
    Index member = position % c4;
    bool complete = member == c3;
    if (complete) {
      Index complete_position = position;
      loom::assume(loom::predicate::ge(complete_position, 3));
      Index logical = complete_position - c3;
      Index physical = qsa_flash_next_physical_token(rows, row, logical);
      Index block = physical / c4;
      Offset base = qsa_flash_next_cache_origin(rows, row, index_origin);
      Offset input_origin = loom::index::scale(token, row_bytes);
      Offset output_relative = loom::index::scale(block, row_bytes);
      Offset output_origin = base + output_relative;
      Index source = qsa_flash_next_token_rotary(mapping, token);
      Index relative = token - begin;
      Index source_first = source - relative;
      Index coordinate0 = qsa_group_coordinate(
          mixed, remapped, source_capacity, origin_capacity, coordinate_origin,
          logical, first, source_first, begin, row, c0, inputs, origins, rows,
          working);
      Index coordinate1 = qsa_group_coordinate(
          mixed, remapped, source_capacity, origin_capacity, coordinate_origin,
          logical, first, source_first, begin, row, c1, inputs, origins, rows,
          working);
      Index coordinate2 = qsa_group_coordinate(
          mixed, remapped, source_capacity, origin_capacity, coordinate_origin,
          logical, first, source_first, begin, row, Index{2}, inputs, origins,
          rows, working);
      qsa_normalize_rotate_axes_weighted(width, coordinate0, coordinate1,
                                         coordinate2, pooled, input_origin,
                                         weight, arena, output_origin,
                                         Index{16});
    }
  }
}

[[loom::inline]] void qsa_publish_tail_body_impl(
    Index capacity, Index verification, bool publish_coordinates,
    Index coordinate_field, Index mixed, bool remapped, Index source_capacity,
    Index origin_capacity, Offset coordinate_origin, Bytes source_inputs_arg,
    Bytes origins_arg, Offset tail_origin, Bytes epoch, Bytes rows, Bytes raw,
    Offset raw_origin, Bytes arena) {
  Bytes source_inputs =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          source_inputs_arg);
  Bytes origins =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          origins_arg);
  Index first_span{0};
  Index span_stride{1};
  Index span_count = read_epoch_span_count(epoch);
  Offset header{12};
  Offset record_bytes{24};
  Index c0{0};
  Index c1{1};
  Index c3{3};
  Index c4{4};
  Offset origin{0};
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::ge(lane, 0));
  for (Index span = c0; span < span_count; span = span + c1) {
    bool publish = span_publishes(verification, epoch, span);
    if (publish) {
      Offset relative_origin = loom::index::scale(span, record_bytes);
      Offset record_origin = header + relative_origin;
      auto epoch_i32 = loom::buffer::cast<int>(epoch);
      auto record = loom::buffer::view<6>(epoch_i32, record_origin, {});
      int length_word = loom::view::load(record, Index{0});
      int begin_word = loom::view::load(record, Index{2});
      Index length_value = loom::index::cast(length_word);
      Index length = length_value;
      loom::assume(loom::predicate::range(length, 1, capacity));
      Index begin = loom::index::cast(begin_word);
      int position_word = loom::view::load(record, Index{1});
      int row_word = loom::view::load(record, Index{3});
      Index first_value = loom::index::cast(position_word);
      Index first = first_value;
      loom::assume(loom::predicate::range(first, 0, 262143));
      Index row_value = loom::index::cast(row_word);
      Index row = row_value;
      loom::assume(loom::predicate::range(row, 0, 2147483647));
      QsaRowState state =
          qsa_flash_next_row_state(rows, row, first, tail_origin);
      Offset reader = state.reader;
      Offset writer = state.writer;
      Index logical_end = first + length;
      Index tail_length = logical_end % c4;
      Index tail_begin = logical_end - tail_length;
      if (publish_coordinates) {
        if (tail_length != c0 && lane == c0) {
          QsaRowState coordinate_state =
              qsa_flash_next_row_state(rows, row, first, coordinate_origin);
          auto arena_i32 = loom::buffer::cast<int>(arena);
          auto coordinates =
              loom::buffer::view<4>(arena_i32, coordinate_state.writer, {});
          int source_word = loom::view::load(record, Index{4});
          Index source_first = loom::index::cast(source_word);
          int input_word = loom::view::load(record, coordinate_field);
          Index input_begin = loom::index::cast(input_word);
          for (Index axis_lane = c0; axis_lane < c4; axis_lane = axis_lane + c1) {
            int coordinate_word = 0;
            bool is_axis = loom::index::ult(axis_lane, c3);
            if (is_axis) {
              Index coordinate = qsa_group_coordinate(
                  mixed, remapped, source_capacity, origin_capacity,
                  coordinate_origin, tail_begin, first, source_first,
                  input_begin, row, axis_lane, source_inputs, origins, rows,
                  arena);
              coordinate_word = loom::index::cast<int>(coordinate);
            }
            loom::view::store(coordinate_word, coordinates, axis_lane);
          }
        }
      }
      auto raw_bf16 = loom::buffer::cast<const std::bfloat16_t>(raw);
      auto inputs = loom::buffer::view<loom::type::dynamic, 128>(
          raw_bf16, raw_origin, loom::type::indices{capacity});
      auto arena_bf16 = loom::buffer::cast<std::bfloat16_t>(arena);
      auto previous = loom::buffer::view<3, 128>(arena_bf16, reader, {});
      auto outputs = loom::buffer::view<3, 128>(arena_bf16, writer, {});
      for (Index slot = c0; slot < tail_length; slot = slot + c1) {
        Index logical = tail_begin + slot;
        bool prior = loom::index::ult(logical, first);
        if (lane == c0) {
          if (prior) {
            for (Index channel = c0; channel < Index{128};
                 channel = channel + c1) {
              loom::assume(loom::predicate::ge(channel, 0) &&
                           loom::predicate::lt(channel, Index{128}));
              auto value = loom::view::load(previous, slot, channel);
              loom::view::store(value, outputs, slot, channel);
            }
          } else {
            Index relative = logical - first;
            Index token_value = begin + relative;
            Index token = token_value;
            loom::assume(loom::predicate::range(token, 0, 32767));
            loom::assume(loom::predicate::lt(token, capacity));
            for (Index channel = c0; channel < Index{128};
                 channel = channel + c1) {
              loom::assume(loom::predicate::ge(channel, 0) &&
                           loom::predicate::lt(channel, Index{128}));
              auto value = loom::view::load(inputs, token, channel);
              loom::view::store(value, outputs, slot, channel);
            }
          }
        }
      }
    }
  }
  (void)first_span;
  (void)span_stride;
}

}  // namespace

[[loom::pure]] QsaIndexProjectionRows qsa_index_projection_rows(Index count) {
  Index tile{128};
  bool dense = loom::index::uge(count, tile);
  Index dots = dense ? Index{0} : count;
  Index matrix = dense ? count : Index{0};
  return {dots, matrix};
}

void qsa_index_dot_apply(Index count, Index width_arg, ConstBytes input,
                         ConstBytes weight, Bytes output) {
  Index rows = width_arg;
  loom::assume(loom::predicate::range(rows, 128, 512));
  loom::assume(loom::predicate::multiple_of(rows, 4));
  Index tokens = flash_next_token_count;
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index c0{0};
  Index c1{1};
  Offset origin{0};
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto output_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          output_bf16, origin, loom::type::indices{tokens, rows});
  for (Index token = c0; token < count; token = token + c1) {
    Index bounded_token = token;
    loom::assume(loom::predicate::lt(bounded_token, tokens));
    for (Index row = c0; row < rows; row = row + c1) {
      Index bounded_row = row;
      loom::assume(loom::predicate::lt(bounded_row, rows));
      float sum = qsa_index_dot_scalar(bounded_token, bounded_row, hidden,
                                       tokens, rows, input, weight);
      std::bfloat16_t packed = static_cast<std::bfloat16_t>(sum);
      loom::view::store(packed, output_view, bounded_token, bounded_row);
    }
  }
}

static loom::kernel::configuration configure_index_dot(Index count,
                                                       Index width) {
  Index queries = loom::index::ugt(count, Index{0}) ? count : Index{0};
  Index groups = width / Index{4};
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(queries), 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_index_dot), loom::symbol("qsa_index_dot")]]
void qsa_index_dot(Index width_arg, Bytes input, ConstBytes weight, Bytes output) {
  Index rows = width_arg;
  loom::assume(loom::predicate::range(rows, 128, 512));
  loom::assume(loom::predicate::multiple_of(rows, 4));
  Index tokens = flash_next_token_count;
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index token = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  bool valid_token = loom::index::ult(token, tokens);
  if (valid_token) {
    Offset origin{0};
    auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
    auto output_view =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
            output_bf16, origin, loom::type::indices{tokens, rows});
    for (Index wave = Index{0}; wave < Index{4}; wave = wave + Index{1}) {
      Index row = group * Index{4} + wave;
      bool valid_row = loom::index::ult(row, rows);
      if (valid_row) {
        Index bounded_row = row;
        loom::assume(loom::predicate::lt(bounded_row, rows));
        float sum = qsa_index_dot_scalar(
            token, bounded_row, hidden, tokens, rows,
            loom::buffer::cast<const unsigned char>(input),
            loom::buffer::cast<const unsigned char>(weight));
        std::bfloat16_t packed = static_cast<std::bfloat16_t>(sum);
        loom::view::store(packed, output_view, token, bounded_row);
      }
    }
  }
}

void qsa_index_matrix_apply(Index width_arg, Bytes span, ConstBytes input,
                            ConstBytes weight, Bytes output) {
  Index rows = width_arg;
  loom::assume(loom::predicate::range(rows, 128, 512));
  loom::assume(loom::predicate::multiple_of(rows, 4));
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index c0{0};
  Index c1{1};
  Offset origin{0};
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto output_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          output_bf16, origin, loom::type::indices{tokens, rows});
  for (Index token = c0; token < end; token = token + c1) {
    Index bounded_token = token;
    loom::assume(loom::predicate::lt(bounded_token, tokens));
    for (Index row = c0; row < rows; row = row + c1) {
      Index bounded_row = row;
      loom::assume(loom::predicate::lt(bounded_row, rows));
      float sum = qsa_index_dot_scalar(bounded_token, bounded_row, hidden,
                                       tokens, rows, input, weight);
      std::bfloat16_t packed = static_cast<std::bfloat16_t>(sum);
      loom::view::store(packed, output_view, bounded_token, bounded_row);
    }
  }
}

static loom::kernel::configuration configure_index_matrix(Index count,
                                                          Index width) {
  Index groups = width / Index{4};
  Index queries = loom::index::ugt(count, Index{0}) ? count : Index{0};
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(queries), 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_index_matrix), loom::symbol("qsa_index_matrix")]]
void qsa_index_matrix(Index width_arg, Bytes span, Bytes input, ConstBytes weight,
                      Bytes output) {
  Index rows = width_arg;
  loom::assume(loom::predicate::range(rows, 128, 512));
  loom::assume(loom::predicate::multiple_of(rows, 4));
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index token = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  bool valid_token = loom::index::ult(token, tokens);
  bool active = loom::index::ult(token, end);
  if (valid_token && active) {
    Offset origin{0};
    auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
    auto output_view =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
            output_bf16, origin, loom::type::indices{tokens, rows});
    for (Index wave = Index{0}; wave < Index{4}; wave = wave + Index{1}) {
      Index row = group * Index{4} + wave;
      bool valid_row = loom::index::ult(row, rows);
      if (valid_row) {
        Index bounded_row = row;
        loom::assume(loom::predicate::lt(bounded_row, rows));
        float sum = qsa_index_dot_scalar(
            token, bounded_row, hidden, tokens, rows,
            loom::buffer::cast<const unsigned char>(input),
            loom::buffer::cast<const unsigned char>(weight));
        std::bfloat16_t packed = static_cast<std::bfloat16_t>(sum);
        loom::view::store(packed, output_view, token, bounded_row);
      }
    }
  }
}

namespace {
[[loom::inline]] auto qsa_weight_view(ConstBytes weight, Index width) {
  Offset origin{0};
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  return loom::buffer::view<loom::type::dynamic>(
      weight_f32, origin, loom::type::indices{width});
}
}  // namespace

void qsa_prepare_queries_apply(Index width, Index heads, Index head_stride,
                               Bytes span, Bytes mapping, Bytes input,
                               ConstBytes weight, Bytes output) {
  Index capacity = flash_next_token_count;
  auto weights = qsa_weight_view(weight, width);
  qsa_prepare_queries_body(Index{0}, false, capacity, capacity, span, span,
                           width, heads, head_stride, span, mapping, input,
                           weights, output);
}

void qsa_prepare_queries_mixed_apply(Index source_capacity,
                                     Index origin_capacity, Bytes inputs,
                                     Bytes origins, Index width, Index heads,
                                     Index head_stride, Bytes span,
                                     Bytes mapping, Bytes input, ConstBytes weight,
                                     Bytes output) {
  auto weights = qsa_weight_view(weight, width);
  qsa_prepare_queries_body(Index{1}, false, source_capacity, origin_capacity,
                           inputs, origins, width, heads, head_stride, span,
                           mapping, input, weights, output);
}

void qsa_prepare_queries_remapped_apply(Index source_capacity,
                                        Index origin_capacity, Bytes inputs,
                                        Bytes origins, Index width, Index heads,
                                        Index head_stride, Bytes span,
                                        Bytes mapping, Bytes input,
                                        ConstBytes weight, Bytes output) {
  auto weights = qsa_weight_view(weight, width);
  qsa_prepare_queries_body(Index{1}, true, source_capacity, origin_capacity,
                           inputs, origins, width, heads, head_stride, span,
                           mapping, input, weights, output);
}

static loom::kernel::configuration configure_prepare_queries(
    bool neural_enabled, Index head_capacity) {
  (void)head_capacity;
  Index groups = neural_enabled ? Index{64} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_prepare_queries), loom::symbol("qsa_prepare_queries")]]
void qsa_prepare_queries(Index width, Index heads, Index head_stride,
                         Bytes span, Bytes mapping, Bytes input, ConstBytes weight,
                         Bytes output) {
  qsa_prepare_queries_apply(width, heads, head_stride, span, mapping, input,
                            weight, output);
}

[[loom::kernel(configure_prepare_queries),
  loom::symbol("qsa_prepare_queries_mixed")]]
void qsa_prepare_queries_mixed(Index source_capacity, Index origin_capacity,
                               Bytes inputs, Bytes origins, Index width,
                               Index heads, Index head_stride, Bytes span,
                               Bytes mapping, Bytes input, ConstBytes weight,
                               Bytes output) {
  qsa_prepare_queries_mixed_apply(source_capacity, origin_capacity, inputs,
                                  origins, width, heads, head_stride, span,
                                  mapping, input, weight, output);
}

[[loom::kernel(configure_prepare_queries),
  loom::symbol("qsa_prepare_queries_remapped")]]
void qsa_prepare_queries_remapped(Index source_capacity, Index origin_capacity,
                                  Bytes inputs, Bytes origins, Index width,
                                  Index heads, Index head_stride, Bytes span,
                                  Bytes mapping, Bytes input, ConstBytes weight,
                                  Bytes output) {
  qsa_prepare_queries_remapped_apply(source_capacity, origin_capacity, inputs,
                                     origins, width, heads, head_stride, span,
                                     mapping, input, weight, output);
}

void qsa_pool_blocks_apply(Offset tail_origin, Bytes epoch_arg, Bytes mapping_arg,
                           Bytes rows_arg, Bytes raw, Bytes arena,
                           Bytes pooled) {
  Bytes epoch =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          epoch_arg);
  Bytes mapping =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          mapping_arg);
  Bytes rows =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(
          rows_arg);
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(epoch, tokens);
  Index c0{0};
  Index c1{1};
  Index c3{3};
  Index c4{4};
  Offset origin{0};
  auto raw_bf16 = loom::buffer::cast<const std::bfloat16_t>(raw);
  auto pooled_bf16 = loom::buffer::cast<std::bfloat16_t>(pooled);
  auto arena_bf16 = loom::buffer::cast<const std::bfloat16_t>(arena);
  auto raw_view = loom::buffer::view<loom::type::dynamic, 128>(
      raw_bf16, origin, loom::type::indices{tokens});
  auto pooled_view = loom::buffer::view<loom::type::dynamic, 128>(
      pooled_bf16, origin, loom::type::indices{tokens});
  for (Index token = c0; token < end; token = token + c1) {
    QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
    Index position = binding.position;
    Index row = binding.row;
    Index begin = binding.begin;
    Index first = binding.first;
    Index member = position % c4;
    bool complete = member == c3;
    if (complete) {
      QsaRowState state =
          qsa_flash_next_row_state(rows, row, first, tail_origin);
      Offset reader = state.reader;
      Index block_begin = position - c3;
      auto tail = loom::buffer::view<3, 128>(arena_bf16, reader, {});
      for (Index channel = c0; channel < Index{128};
           channel = channel + c1) {
        float total = 0.0f;
        for (Index slot = c0; slot < c4; slot = slot + c1) {
          Index logical = block_begin + slot;
          bool prior = loom::index::ult(logical, first);
          std::bfloat16_t value;
          if (prior) {
            Index tail_slot_value = slot;
            Index tail_slot = tail_slot_value;
            loom::assume(loom::predicate::range(tail_slot, 0, 2));
            value = loom::view::load(tail, tail_slot, channel);
          } else {
            Index relative = logical - first;
            Index input_token_value = begin + relative;
            Index input_token = input_token_value;
            loom::assume(loom::predicate::range(input_token, 0, 32767));
            loom::assume(loom::predicate::lt(input_token, tokens));
            value = loom::view::load(raw_view, input_token, channel);
          }
          total = total + static_cast<float>(value);
        }
        float mean = total * 0.25f;
        std::bfloat16_t packed = static_cast<std::bfloat16_t>(mean);
        loom::view::store(packed, pooled_view, token, channel);
      }
    }
  }
}

static loom::kernel::configuration configure_pool_blocks(bool neural_enabled) {
  Index groups = neural_enabled ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_pool_blocks), loom::symbol("qsa_pool_blocks")]]
void qsa_pool_blocks(Offset tail_origin, Bytes epoch, Bytes mapping, Bytes rows,
                     Bytes raw, Bytes arena, Bytes pooled) {
  qsa_pool_blocks_apply(tail_origin, epoch, mapping, rows, raw, arena, pooled);
}

void qsa_prepare_blocks_apply(Offset coordinate_origin, Offset index_origin,
                              Bytes epoch, Bytes mapping, Bytes rows,
                              Bytes pooled, ConstBytes weight, Bytes arena,
                              Bytes working) {
  Index capacity = flash_next_token_count;
  auto weights = qsa_weight_view(weight, Index{128});
  qsa_prepare_blocks_body(Index{0}, false, capacity, capacity, epoch, epoch,
                          coordinate_origin, index_origin, epoch, mapping, rows,
                          pooled, weights, arena, working);
}

void qsa_prepare_blocks_mixed_apply(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Offset coordinate_origin, Offset index_origin, Bytes epoch, Bytes mapping,
    Bytes rows, Bytes pooled, ConstBytes weight, Bytes arena, Bytes working) {
  auto weights = qsa_weight_view(weight, Index{128});
  qsa_prepare_blocks_body(Index{1}, false, source_capacity, origin_capacity,
                          inputs, origins, coordinate_origin, index_origin,
                          epoch, mapping, rows, pooled, weights, arena, working);
}

void qsa_prepare_blocks_remapped_apply(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Offset coordinate_origin, Offset index_origin, Bytes epoch, Bytes mapping,
    Bytes rows, Bytes pooled, ConstBytes weight, Bytes arena, Bytes working) {
  auto weights = qsa_weight_view(weight, Index{128});
  qsa_prepare_blocks_body(Index{1}, true, source_capacity, origin_capacity,
                          inputs, origins, coordinate_origin, index_origin,
                          epoch, mapping, rows, pooled, weights, arena, working);
}

static loom::kernel::configuration configure_prepare_blocks(bool neural_enabled) {
  Index groups = neural_enabled ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_prepare_blocks),
  loom::symbol("qsa_prepare_blocks")]]
void qsa_prepare_blocks(Offset coordinate_origin, Offset index_origin,
                        Bytes epoch, Bytes mapping, Bytes rows, Bytes pooled,
                        ConstBytes weight, Bytes arena, Bytes working) {
  qsa_prepare_blocks_apply(coordinate_origin, index_origin, epoch, mapping,
                           rows, pooled, weight, arena, working);
}

[[loom::kernel(configure_prepare_blocks),
  loom::symbol("qsa_prepare_blocks_mixed")]]
void qsa_prepare_blocks_mixed(Index source_capacity, Index origin_capacity,
                              Bytes inputs, Bytes origins,
                              Offset coordinate_origin, Offset index_origin,
                              Bytes epoch, Bytes mapping, Bytes rows,
                              Bytes pooled, ConstBytes weight, Bytes arena,
                              Bytes working) {
  qsa_prepare_blocks_mixed_apply(
      source_capacity, origin_capacity, inputs, origins, coordinate_origin,
      index_origin, epoch, mapping, rows, pooled, weight, arena, working);
}

[[loom::kernel(configure_prepare_blocks),
  loom::symbol("qsa_prepare_blocks_remapped")]]
void qsa_prepare_blocks_remapped(Index source_capacity, Index origin_capacity,
                                 Bytes inputs, Bytes origins,
                                 Offset coordinate_origin, Offset index_origin,
                                 Bytes epoch, Bytes mapping, Bytes rows,
                                 Bytes pooled, ConstBytes weight, Bytes arena,
                                 Bytes working) {
  qsa_prepare_blocks_remapped_apply(
      source_capacity, origin_capacity, inputs, origins, coordinate_origin,
      index_origin, epoch, mapping, rows, pooled, weight, arena, working);
}

void qsa_publish_tail_apply(Offset tail_origin, Bytes epoch, Bytes rows,
                            Bytes raw, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  qsa_publish_tail_body_impl(capacity, verification, false, Index{2},
                             Index{0}, false, capacity, capacity, tail_origin,
                             epoch, epoch, tail_origin, epoch, rows, raw,
                             Offset{0}, arena);
}

static loom::kernel::configuration configure_publish_tail(bool neural_enabled) {
  Index groups = neural_enabled ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_publish_tail), loom::symbol("qsa_publish_tail")]]
void qsa_publish_tail(Offset tail_origin, Bytes epoch, Bytes rows, Bytes raw,
                      Bytes arena) {
  qsa_publish_tail_apply(tail_origin, epoch, rows, raw, arena);
}

static loom::kernel::configuration configure_publish_tail_commit() {
  return {{1u, 1u, 1u}, {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_publish_tail_commit),
  loom::symbol("qsa_publish_tail_commit")]]
void qsa_publish_tail_commit(Offset tail_origin, Bytes epoch, Bytes rows,
                             Bytes raw, Bytes arena) {
  Index capacity = flash_next_token_count;
  qsa_publish_tail_body_impl(capacity, Index{0}, false, Index{2}, Index{0},
                             false, capacity, capacity, tail_origin, epoch,
                             epoch, tail_origin, epoch, rows, raw, Offset{0},
                             arena);
}

void qsa_publish_coordinates_apply(Index source_capacity, Index origin_capacity,
                                   Offset coordinate_origin, Bytes inputs,
                                   Bytes origins, Offset tail_origin,
                                   Bytes epoch, Bytes rows, Bytes raw,
                                   Bytes arena) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  qsa_publish_tail_body_impl(capacity, verification, true, Index{2}, Index{0},
                             false, source_capacity, origin_capacity,
                             coordinate_origin, inputs, origins, tail_origin,
                             epoch, rows, raw, Offset{0}, arena);
}

void qsa_publish_coordinates_mixed_apply(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  qsa_publish_tail_body_impl(capacity, verification, true, Index{2}, Index{1},
                             false, source_capacity, origin_capacity,
                             coordinate_origin, inputs, origins, tail_origin,
                             epoch, rows, raw, Offset{0}, arena);
}

void qsa_publish_coordinates_remapped_apply(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  qsa_publish_tail_body_impl(capacity, verification, true, Index{2}, Index{1},
                             true, source_capacity, origin_capacity,
                             coordinate_origin, inputs, origins, tail_origin,
                             epoch, rows, raw, Offset{0}, arena);
}

void qsa_publish_coordinates_commit_apply(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index mixed_value = runner_qwen38_mixed_inputs;
  qsa_publish_tail_body_impl(capacity, Index{0}, true, Index{5}, mixed_value,
                             false, source_capacity, origin_capacity,
                             coordinate_origin, inputs, origins, tail_origin,
                             epoch, rows, raw, Offset{0}, arena);
}

[[loom::kernel(configure_publish_tail),
  loom::symbol("qsa_publish_coordinates_text")]]
void qsa_publish_coordinates_text(Index source_capacity, Index origin_capacity,
                                  Offset coordinate_origin, Bytes inputs,
                                  Bytes origins, Offset tail_origin,
                                  Bytes epoch, Bytes rows, Bytes raw,
                                  Bytes arena) {
  qsa_publish_coordinates_apply(source_capacity, origin_capacity,
                                coordinate_origin, inputs, origins,
                                tail_origin, epoch, rows, raw, arena);
}

[[loom::kernel(configure_publish_tail),
  loom::symbol("qsa_publish_coordinates_mixed")]]
void qsa_publish_coordinates_mixed(Index source_capacity, Index origin_capacity,
                                   Offset coordinate_origin, Bytes inputs,
                                   Bytes origins, Offset tail_origin,
                                   Bytes epoch, Bytes rows, Bytes raw,
                                   Bytes arena) {
  qsa_publish_coordinates_mixed_apply(
      source_capacity, origin_capacity, coordinate_origin, inputs, origins,
      tail_origin, epoch, rows, raw, arena);
}

[[loom::kernel(configure_publish_tail),
  loom::symbol("qsa_publish_coordinates_remapped")]]
void qsa_publish_coordinates_remapped(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  qsa_publish_coordinates_remapped_apply(
      source_capacity, origin_capacity, coordinate_origin, inputs, origins,
      tail_origin, epoch, rows, raw, arena);
}

[[loom::kernel(configure_publish_tail_commit),
  loom::symbol("qsa_publish_coordinates_commit")]]
void qsa_publish_coordinates_commit(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  qsa_publish_coordinates_commit_apply(
      source_capacity, origin_capacity, coordinate_origin, inputs, origins,
      tail_origin, epoch, rows, raw, arena);
}

[[loom::symbol("qsa_publish_tail_commit_at")]]
void qsa_publish_tail_commit_at(Offset tail_origin, Bytes epoch, Bytes rows,
                                Bytes capture, Offset raw_origin,
                                Bytes arena) {
  Index capacity = flash_next_token_count;
  qsa_publish_tail_body_impl(capacity, Index{0}, false, Index{2}, Index{0},
                             false, capacity, capacity, tail_origin, epoch,
                             epoch, tail_origin, epoch, rows, capture,
                             raw_origin, arena);
}

[[loom::symbol("qsa_publish_coordinates_commit_at")]]
void qsa_publish_coordinates_commit_at(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes capture, Offset raw_origin, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index mixed_value = runner_qwen38_mixed_inputs;
  qsa_publish_tail_body_impl(capacity, Index{0}, true, Index{5}, mixed_value,
                             false, source_capacity, origin_capacity,
                             coordinate_origin, inputs, origins, tail_origin,
                             epoch, rows, capture, raw_origin, arena);
}
