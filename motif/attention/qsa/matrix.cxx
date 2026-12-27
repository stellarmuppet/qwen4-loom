// Ported from the Qwen4 Loom preview motif/attention/qsa/matrix.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Portable cohort attention over selected four-token panels: F32 scores and
// online softmax, BF16 value/probability splitting, and rounded BF16 gated
// output.

#include "qsa.h"

namespace {

constexpr float kScale = 0.0625f;
constexpr float kLowest = -1.0e30f;

}  // namespace

[[loom::symbol("qsa.matrix.apply")]] void qsa_matrix_apply(
    Index tokens, Index heads, Index begin, Index length, Index count,
    QsaStatic2052View descriptors, Index capacity, Index pool, Bytes pages,
    Offset map_origin, Bytes arena, Offset key_base, Offset value_base,
    Bytes queries, Bytes gates, Bytes output) {
  Index head = static_cast<Index>(loom::kernel::workgroup::id.x);
  qsa_matrix_apply_head(tokens, heads, head, begin, length, count, descriptors,
                        capacity, pool, pages, map_origin, arena, key_base,
                        value_base, queries, gates, output);
}

void qsa_matrix_apply_head(Index tokens, Index heads, Index head_index,
                           Index begin, Index length, Index count,
                           QsaStatic2052View descriptors, Index capacity,
                           Index pool, Bytes pages, Offset map_origin,
                           Bytes arena, Offset key_base, Offset value_base,
                           Bytes queries, Bytes gates, Bytes output) {
  Index c0{0};
  Index c1{1};
  Index c2{2};
  Index c4{4};
  Index kv_heads{2};
  Index heads_per_kv = heads / kv_heads;
  Index head_base = head_index * heads_per_kv;
  Index blocks = pool / c4;
  Index blocks_per_block{4096};
  Index span_elements = blocks * blocks_per_block;
  Offset origin{0};
  auto queries_bf16 =
      loom::buffer::cast<const std::bfloat16_t>(queries);
  auto gates_bf16 = loom::buffer::cast<const std::bfloat16_t>(gates);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto arena_bf16 = loom::buffer::cast<const std::bfloat16_t>(arena);
  auto query_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                         loom::type::dynamic>(
          queries_bf16, origin,
          loom::type::indices{tokens, heads, Index{256}});
  auto gate_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                         loom::type::dynamic>(
          gates_bf16, origin,
          loom::type::indices{tokens, heads, Index{512}});
  auto output_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                         loom::type::dynamic>(
          output_bf16, origin,
          loom::type::indices{tokens, heads, Index{256}});
  auto key_flat = loom::buffer::view<loom::type::dynamic>(
      arena_bf16, key_base, loom::type::indices{span_elements});
  auto value_flat = loom::buffer::view<loom::type::dynamic>(
      arena_bf16, value_base, loom::type::indices{span_elements});
  auto* scratch = loom::buffer::alloca<loom::memory_space::private_, 16>(
      loom::type::offset{1056});
  Bytes scratch_bytes = loom::buffer::root(scratch);
  auto scratch_f32 = loom::buffer::cast<float>(scratch_bytes);
  auto acc = loom::buffer::view<256>(scratch_f32, origin, {});
  auto scores = loom::buffer::view<4>(scratch_f32, Offset{1024}, {});
  auto probabilities =
      loom::buffer::view<4>(scratch_f32, Offset{1040}, {});

  for (Index relative = c0; relative < length; relative = relative + c1) {
    Index token_value = begin + relative;
    Index token = token_value;
    loom::assume(loom::predicate::ge(token, 0));
    loom::assume(loom::predicate::lt(token, tokens));
    for (Index head_relative = c0; head_relative < heads_per_kv;
         head_relative = head_relative + c1) {
      Index query_head = head_base + head_relative;
      for (Index channel = c0; channel < Index{256};
           channel = channel + c1) {
        loom::view::store(0.0f, acc, channel);
      }
      float maximum = kLowest;
      float denominator = 0.0f;
      for (Index chunk = c0; chunk < count; chunk = chunk + c4) {
        float block_max = kLowest;
        for (Index slot = c0; slot < c4; slot = slot + c1) {
          loom::view::store(kLowest, scores, slot);
          int record = loom::view::load(descriptors, chunk + slot);
          unsigned int record_u = static_cast<unsigned int>(record);
          Index query_index = relative;
          unsigned int shift =
              18u + 3u * loom::index::cast<unsigned int>(query_index);
          unsigned int members = (record_u >> shift) & 7u;
          unsigned int slot_u = loom::index::cast<unsigned int>(slot);
          bool visible = members > slot_u;
          if (visible) {
            int block_word = qsa_cohort_id(record);
            Index logical_block = loom::index::cast(block_word);
            Index logical_value = logical_block * c4;
            Index logical = logical_value;
            loom::assume(loom::predicate::ge(logical, 0));
            loom::assume(loom::predicate::lt(logical, capacity));
            Index physical_token = sequence_kv_position_64(
                capacity, pages, map_origin, logical, pool);
            Index physical_block_value = physical_token / c4;
            Index physical_block = physical_block_value;
            loom::assume(loom::predicate::ge(physical_block, 0));
      loom::assume(loom::predicate::lt(physical_block, blocks));
            float dot = 0.0f;
            for (Index channel = c0; channel < Index{256};
                 channel = channel + c1) {
              auto query_value = loom::view::load(query_view, token,
                                                  query_head, channel);
              float qv = static_cast<float>(query_value);
              Index group_index = channel / Index{16};
              Index component = channel % Index{16};
              Index element = physical_block * blocks_per_block +
                              head_index * Index{2048} +
                              group_index * Index{64} +
                              slot * Index{16} + component;
              Index key_index = element;
              loom::assume(loom::predicate::ge(key_index, 0));
              loom::assume(loom::predicate::lt(key_index, span_elements));
              auto key_value = loom::view::load(key_flat, key_index);
              float kv = static_cast<float>(key_value);
              dot = dot + qv * kv;
            }
            loom::view::store(dot, scores, slot);
            block_max = loom::scalar::maxnumf(block_max, dot);
          }
        }
        float maximum_next = loom::scalar::maxnumf(maximum, block_max);
        float old_delta = maximum - maximum_next;
        float alpha =
            loom::scalar::approximate::expf(old_delta * kScale);
        denominator = denominator * alpha;
        for (Index channel = c0; channel < Index{256};
             channel = channel + c1) {
          float prior = loom::view::load(acc, channel);
          loom::view::store(prior * alpha, acc, channel);
        }
        for (Index slot = c0; slot < c4; slot = slot + c1) {
          int record = loom::view::load(descriptors, chunk + slot);
          unsigned int record_u = static_cast<unsigned int>(record);
          Index query_index = relative;
          unsigned int shift =
              18u + 3u * loom::index::cast<unsigned int>(query_index);
          unsigned int members = (record_u >> shift) & 7u;
          unsigned int slot_u = loom::index::cast<unsigned int>(slot);
          bool visible = members > slot_u;
          if (visible) {
            float score = loom::view::load(scores, slot);
            float delta = score - maximum_next;
            float probability =
                loom::scalar::approximate::expf(delta * kScale);
            loom::view::store(probability, probabilities, slot);
            denominator = denominator + probability;
            std::bfloat16_t high_bf =
                static_cast<std::bfloat16_t>(probability);
            float high = static_cast<float>(high_bf);
            float residual = probability - high;
            std::bfloat16_t low_bf = static_cast<std::bfloat16_t>(residual);
            float low = static_cast<float>(low_bf);
            int block_word = qsa_cohort_id(record);
            Index logical_block = loom::index::cast(block_word);
            Index logical_value = logical_block * c4;
            Index logical = logical_value;
            loom::assume(loom::predicate::ge(logical, 0));
            loom::assume(loom::predicate::lt(logical, capacity));
            Index physical_token = sequence_kv_position_64(
                capacity, pages, map_origin, logical, pool);
            Index physical_block_value = physical_token / c4;
            Index physical_block = physical_block_value;
            loom::assume(loom::predicate::ge(physical_block, 0));
      loom::assume(loom::predicate::lt(physical_block, blocks));
            for (Index channel = c0; channel < Index{256};
                 channel = channel + c1) {
              Index value_element = physical_block * blocks_per_block +
                                    head_index * Index{2048} + slot +
                                    channel * c4;
              Index value_index = value_element;
              loom::assume(loom::predicate::ge(value_index, 0));
              loom::assume(loom::predicate::lt(value_index, span_elements));
              auto value_word = loom::view::load(value_flat, value_index);
              float v = static_cast<float>(value_word);
              float prior = loom::view::load(acc, channel);
              float scaled = loom::scalar::fmaf(v, high, prior);
              float updated = loom::scalar::fmaf(v, low, scaled);
              loom::view::store(updated, acc, channel);
            }
          }
        }
        maximum = maximum_next;
      }
      float divisor = denominator;
      bool nonzero = denominator > 0.0f;
      if (!nonzero) {
        divisor = 1.0f;
      }
      for (Index channel = c0; channel < Index{256};
           channel = channel + c1) {
        float accumulated = loom::view::load(acc, channel);
        float attended_value = accumulated / divisor;
        std::bfloat16_t attended_bf =
            static_cast<std::bfloat16_t>(attended_value);
        float attended = static_cast<float>(attended_bf);
        Index gate_channel = channel + Index{256};
        auto gate_word =
            loom::view::load(gate_view, token, query_head, gate_channel);
        float gate = static_cast<float>(gate_word);
        float negative = -gate;
        float exponential = loom::scalar::approximate::expf(negative);
        float gate_divisor = 1.0f + exponential;
        float gated = attended / gate_divisor;
        std::bfloat16_t packed = static_cast<std::bfloat16_t>(gated);
        loom::view::store(packed, output_view, token, query_head, channel);
      }
    }
  }
}
