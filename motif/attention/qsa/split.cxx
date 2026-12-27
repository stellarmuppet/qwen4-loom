// Ported from the Qwen4 Loom preview motif/attention/qsa/split.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Split sparse attention across eight key partitions with online softmax
// statistics, followed by a BF16-rounded and sigmoid-gated merge.

#include "qsa.h"

namespace {

constexpr float kInitialMaximum = -3.402823466e+38f;
constexpr float kLogitScale = 0.0625f;

}  // namespace

[[loom::pure, loom::symbol("qsa.split.bytes")]] Offset qsa_split_bytes(
    Index queries, Index heads) {
  Offset row_bytes{8256};
  Offset query_bytes = loom::index::scale(heads, row_bytes);
  return loom::index::scale(queries, query_bytes);
}

[[loom::symbol("qsa.split.partial")]] void qsa_split_partial(
    Index tokens, Index heads, Index token, Index position, Index capacity,
    Index pool, Bytes pages, Offset map_origin, Bytes arena, Offset key_base,
    Offset value_base, Bytes queries, Bytes selected_blocks, Bytes output) {
  Index head = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index split = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index partial_rows =
      static_cast<Index>(loom::kernel::workgroup::count.y);
  qsa_split_partial_tile(tokens, heads, head, split, token, position,
                         partial_rows, capacity, pool, pages, map_origin, arena,
                         key_base, value_base, queries, selected_blocks, output);
}

void qsa_split_partial_tile(Index tokens, Index heads, Index head, Index split,
                            Index token, Index position, Index partial_rows,
                            Index capacity, Index pool, Bytes pages,
                            Offset map_origin, Bytes arena, Offset key_base,
                            Offset value_base, Bytes queries,
                            Bytes selected_blocks, Bytes output) {
  Index c0{0};
  Index c1{1};
  Index c2{2};
  Index c3{3};
  Index c4{4};
  Index c8{8};
  Index partitions{8};
  Index splits{8};
  Index block_stride{64};
  Index kv_heads{2};
  Index heads_per_kv = heads / kv_heads;
  Index kv_head = head / heads_per_kv;
  Index visible_value = position + c1;
  Index visible = visible_value;
  loom::assume(loom::predicate::range(visible, 1, capacity));
  Offset origin{0};
  auto queries_bf16 =
      loom::buffer::cast<const std::bfloat16_t>(queries);
  auto arena_bf16 = loom::buffer::cast<const std::bfloat16_t>(arena);
  auto selected_i32 = loom::buffer::cast<const int>(selected_blocks);
  auto query_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                         loom::type::dynamic>(
          queries_bf16, origin,
          loom::type::indices{tokens, heads, Index{256}});
  auto ids_view = loom::buffer::view<loom::type::dynamic, 512>(
      selected_i32, origin, loom::type::indices{tokens});
  Index blocks = pool / c4;
  Index blocks_per_block{4096};
  Index span_elements = blocks * blocks_per_block;
  auto key_flat = loom::buffer::view<loom::type::dynamic>(
      arena_bf16, key_base, loom::type::indices{span_elements});
  auto value_flat = loom::buffer::view<loom::type::dynamic>(
      arena_bf16, value_base, loom::type::indices{span_elements});
  auto* scratch = loom::buffer::alloca<loom::memory_space::private_, 16>(
      loom::type::offset{10336});
  Bytes scratch_bytes = loom::buffer::root(scratch);
  auto scratch_f32 = loom::buffer::cast<float>(scratch_bytes);
  auto partials = loom::buffer::view<8, 256>(scratch_f32, origin, {});
  auto statistics = loom::buffer::view<8, 2>(scratch_f32, Offset{8192}, {});
  auto query_cache = loom::buffer::view<256>(scratch_f32, Offset{8256}, {});
  auto logits = loom::buffer::view<4>(scratch_f32, Offset{9280}, {});
  auto weights = loom::buffer::view<4>(scratch_f32, Offset{9296}, {});
  auto merged = loom::buffer::view<256>(scratch_f32, Offset{9312}, {});

  for (Index channel = c0; channel < Index{256}; channel = channel + c1) {
    auto query_word = loom::view::load(query_view, token, head, channel);
    loom::view::store(static_cast<float>(query_word), query_cache, channel);
  }

  Index complete = visible / c4;
  bool sparse = loom::index::ugt(complete, Index{512});
  Index selected_block_count = sparse ? Index{512} : complete;
  Index selected_block_tokens = selected_block_count * c4;
  Index tail_tokens = visible % c4;
  Index selected_tokens = selected_block_tokens + tail_tokens;
  Index tail_origin = complete * c4;
  bool few_tokens = loom::index::ult(selected_tokens, partitions);
  Index live_partitions = few_tokens ? selected_tokens : partitions;

  for (Index wave = c0; wave < partitions; wave = wave + c1) {
    Index first_block = split * partitions + wave;
    for (Index channel = c0; channel < Index{256};
         channel = channel + c1) {
      loom::view::store(0.0f, partials, wave, channel);
    }
    float old_maximum = kInitialMaximum;
    float old_denominator = 0.0f;
    for (Index block_slot = first_block; block_slot < selected_block_count;
         block_slot = block_slot + block_stride) {
      int id = loom::view::load(ids_view, token, block_slot);
      Index logical_block = loom::index::cast(id);
      Index logical_begin_value = logical_block * c4;
      Index logical_begin = logical_begin_value;
      loom::assume(loom::predicate::ge(logical_begin, 0));
      loom::assume(loom::predicate::lt(logical_begin, visible));
      Index physical_begin =
          sequence_kv_position_64(capacity, pages, map_origin, logical_begin,
                                  pool);
      Index physical_block_value = physical_begin / c4;
      Index physical_block = physical_block_value;
      loom::assume(loom::predicate::ge(physical_block, 0));
      loom::assume(loom::predicate::lt(physical_block, blocks));
      for (Index member = c0; member < c4; member = member + c1) {
        float dot = 0.0f;
        for (Index channel = c0; channel < Index{256};
             channel = channel + c1) {
          Index group_index = channel / Index{16};
          Index component = channel % Index{16};
          Index key_element = physical_block * blocks_per_block +
                              kv_head * Index{2048} +
                              group_index * Index{64} +
                              member * Index{16} + component;
          Index key_index = key_element;
          loom::assume(loom::predicate::ge(key_index, 0));
          loom::assume(loom::predicate::lt(key_index, span_elements));
          auto key_word = loom::view::load(key_flat, key_index);
          float qv = loom::view::load(query_cache, channel);
          dot = dot + qv * static_cast<float>(key_word);
        }
        loom::view::store(dot * kLogitScale, logits, member);
      }
      float maximum01 = loom::scalar::maxnumf(
          loom::view::load(logits, c0), loom::view::load(logits, c1));
      float maximum23 = loom::scalar::maxnumf(
          loom::view::load(logits, c2), loom::view::load(logits, c3));
      float panel_maximum = loom::scalar::maxnumf(maximum01, maximum23);
      float new_maximum = loom::scalar::maxnumf(old_maximum, panel_maximum);
      float old_delta = old_maximum - new_maximum;
      float rescale = loom::scalar::approximate::expf(old_delta);
      for (Index member = c0; member < c4; member = member + c1) {
        float logit = loom::view::load(logits, member);
        float delta = logit - new_maximum;
        float weight = loom::scalar::approximate::expf(delta);
        loom::view::store(weight, weights, member);
      }
      float weight0 = loom::view::load(weights, c0);
      float weight1 = loom::view::load(weights, c1);
      float weight2 = loom::view::load(weights, c2);
      float weight3 = loom::view::load(weights, c3);
      float sum0 = loom::scalar::fmaf(old_denominator, rescale, weight0);
      float sum1 = sum0 + weight1;
      float sum2 = sum1 + weight2;
      float sum3 = sum2 + weight3;
      for (Index channel = c0; channel < Index{256};
           channel = channel + c1) {
        float prior = loom::view::load(partials, wave, channel) * rescale;
        for (Index member = c0; member < c4; member = member + c1) {
          Index value_element = physical_block * blocks_per_block +
                                kv_head * Index{2048} + member +
                                channel * c4;
          Index value_index = value_element;
          loom::assume(loom::predicate::ge(value_index, 0));
          loom::assume(loom::predicate::lt(value_index, span_elements));
          auto value_word = loom::view::load(value_flat, value_index);
          float weight = loom::view::load(weights, member);
          prior = loom::scalar::fmaf(static_cast<float>(value_word), weight,
                                     prior);
        }
        loom::view::store(prior, partials, wave, channel);
      }
      old_maximum = new_maximum;
      old_denominator = sum3;
    }
    bool tail_owner = first_block == c0;
    Index tail_end = tail_owner ? tail_tokens : c0;
    for (Index member = c0; member < tail_end; member = member + c1) {
      Index key_position = tail_origin + member;
      Index logical_token = key_position;
      loom::assume(loom::predicate::lt(logical_token, visible));
      Index key_token =
          sequence_kv_position_64(capacity, pages, map_origin, logical_token,
                                  pool);
      Index physical_block_value = key_token / c4;
      Index physical_block = physical_block_value;
      loom::assume(loom::predicate::ge(physical_block, 0));
      loom::assume(loom::predicate::lt(physical_block, blocks));
      Index physical_member_value = key_token % c4;
      Index physical_member = physical_member_value;
      loom::assume(loom::predicate::ge(physical_member, 0));
      loom::assume(loom::predicate::le(physical_member, 3));
      float dot = 0.0f;
      for (Index channel = c0; channel < Index{256};
           channel = channel + c1) {
        Index group_index = channel / Index{16};
        Index component = channel % Index{16};
        Index key_element = physical_block * blocks_per_block +
                            kv_head * Index{2048} +
                            group_index * Index{64} +
                            physical_member * Index{16} + component;
        Index key_index = key_element;
        loom::assume(loom::predicate::ge(key_index, 0));
        loom::assume(loom::predicate::lt(key_index, span_elements));
        auto key_word = loom::view::load(key_flat, key_index);
        float qv = loom::view::load(query_cache, channel);
        dot = dot + qv * static_cast<float>(key_word);
      }
      float logit = dot * kLogitScale;
      float new_maximum = loom::scalar::maxnumf(logit, old_maximum);
      float old_delta = old_maximum - new_maximum;
      float new_delta = logit - new_maximum;
      float rescale = loom::scalar::approximate::expf(old_delta);
      float weight = loom::scalar::approximate::expf(new_delta);
      float new_denominator =
          loom::scalar::fmaf(old_denominator, rescale, weight);
      for (Index channel = c0; channel < Index{256};
           channel = channel + c1) {
        Index value_element = physical_block * blocks_per_block +
                              kv_head * Index{2048} + physical_member +
                              channel * c4;
        Index value_index = value_element;
        loom::assume(loom::predicate::ge(value_index, 0));
        loom::assume(loom::predicate::lt(value_index, span_elements));
        auto value_word = loom::view::load(value_flat, value_index);
        float prior = loom::view::load(partials, wave, channel) * rescale;
        float updated = loom::scalar::fmaf(static_cast<float>(value_word),
                                           weight, prior);
        loom::view::store(updated, partials, wave, channel);
      }
      old_maximum = new_maximum;
      old_denominator = new_denominator;
    }
    loom::view::store(old_maximum, statistics, wave, Index{0});
    loom::view::store(old_denominator, statistics, wave, Index{1});
  }

  for (Index channel = c0; channel < Index{256}; channel = channel + c1) {
    loom::view::store(0.0f, merged, channel);
  }
  float merged_maximum = kInitialMaximum;
  float merged_denominator = 0.0f;
  for (Index part = c0; part < live_partitions; part = part + c1) {
    float part_maximum = loom::view::load(statistics, part, Index{0});
    float part_denominator = loom::view::load(statistics, part, Index{1});
    float next_maximum =
        loom::scalar::maxnumf(merged_maximum, part_maximum);
    float old_delta = merged_maximum - next_maximum;
    float part_delta = part_maximum - next_maximum;
    float old_scale = loom::scalar::approximate::expf(old_delta);
    float part_scale = loom::scalar::approximate::expf(part_delta);
    float old_weight = merged_denominator * old_scale;
    float next_denominator =
        loom::scalar::fmaf(part_denominator, part_scale, old_weight);
    for (Index channel = c0; channel < Index{256};
         channel = channel + c1) {
      float old_value = loom::view::load(merged, channel);
      float part_value = loom::view::load(partials, part, channel);
      float scaled_old = old_value * old_scale;
      float updated =
          loom::scalar::fmaf(part_value, part_scale, scaled_old);
      loom::view::store(updated, merged, channel);
    }
    merged_maximum = next_maximum;
    merged_denominator = next_denominator;
  }
  auto output_f32 = loom::buffer::cast<float>(output);
  auto output_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 8, 258>(
          output_f32, origin,
          loom::type::indices{partial_rows, heads});
  for (Index channel = c0; channel < Index{256}; channel = channel + c1) {
    float accumulated = loom::view::load(merged, channel);
    loom::view::store(accumulated, output_view, token, head, split, channel);
  }
  loom::view::store(merged_maximum, output_view, token, head, split,
                    Index{256});
  loom::view::store(merged_denominator, output_view, token, head, split,
                    Index{257});
}

[[loom::symbol("qsa.split.merge")]] void qsa_split_merge(
    Index tokens, Index heads, Index token, Bytes query_gate,
    Bytes partial_buffer, Bytes output) {
  Index head = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index partial_rows =
      static_cast<Index>(loom::kernel::workgroup::count.y);
  qsa_split_merge_tile(tokens, heads, head, token, partial_rows, query_gate,
                       partial_buffer, output);
}

void qsa_split_merge_tile(Index tokens, Index heads, Index head, Index token,
                          Index partial_rows, Bytes query_gate,
                          Bytes partial_buffer, Bytes output) {
  Index c0{0};
  Index c1{1};
  Index c8{8};
  Index width{256};
  Offset origin{0};
  auto partials_f32 = loom::buffer::cast<const float>(partial_buffer);
  auto gate_bf16 =
      loom::buffer::cast<const std::bfloat16_t>(query_gate);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto partials =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 8, 258>(
          partials_f32, origin,
          loom::type::indices{partial_rows, heads});
  auto gate_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                         loom::type::dynamic>(
          gate_bf16, origin,
          loom::type::indices{tokens, heads, Index{512}});
  auto output_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                         loom::type::dynamic>(
          output_bf16, origin,
          loom::type::indices{tokens, heads, Index{256}});
  for (Index channel = c0; channel < width; channel = channel + c1) {
    float old_maximum = kInitialMaximum;
    float old_denominator = 0.0f;
    float old_accumulated = 0.0f;
    for (Index split = c0; split < c8; split = split + c1) {
      float part_maximum =
          loom::view::load(partials, token, head, split, Index{256});
      float part_denominator =
          loom::view::load(partials, token, head, split, Index{257});
      float part_accumulated =
          loom::view::load(partials, token, head, split, channel);
      float next_maximum =
          loom::scalar::maxnumf(old_maximum, part_maximum);
      float old_delta = old_maximum - next_maximum;
      float part_delta = part_maximum - next_maximum;
      float old_scale = loom::scalar::approximate::expf(old_delta);
      float part_scale = loom::scalar::approximate::expf(part_delta);
      float old_weight = old_denominator * old_scale;
      float next_denominator =
          loom::scalar::fmaf(part_denominator, part_scale, old_weight);
      float previous = old_accumulated * old_scale;
      float next_accumulated =
          loom::scalar::fmaf(part_accumulated, part_scale, previous);
      old_maximum = next_maximum;
      old_denominator = next_denominator;
      old_accumulated = next_accumulated;
    }
    float weighted = old_accumulated / old_denominator;
    std::bfloat16_t attention_bf16 =
        static_cast<std::bfloat16_t>(weighted);
    float attention = static_cast<float>(attention_bf16);
    Index gate_channel = width + channel;
    auto gate_word =
        loom::view::load(gate_view, token, head, gate_channel);
    float gate = static_cast<float>(gate_word);
    float negative = -gate;
    float exponential = loom::scalar::approximate::expf(negative);
    float gate_denominator = 1.0f + exponential;
    float gated = attention / gate_denominator;
    std::bfloat16_t packed = static_cast<std::bfloat16_t>(gated);
    loom::view::store(packed, output_view, token, head, channel);
  }
}
