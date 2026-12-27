// Ported from the Qwen4 Loom preview motif/attention/qsa/matrix.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Cohort attention over selected four-token panels: F32 scores and online
// softmax over each 4-block/4-member tile, BF16 value/probability splitting,
// and rounded BF16 gated output.  Each lane owns an 8-channel vector tile of
// the 256-wide head; CPU targets use one lane and iterate all channel tiles.

#include "qsa.h"

namespace {

constexpr float kScale = 0.0625f;
constexpr float kLowest = -1.0e30f;

[[loom::inline]] void qsa_matrix_compute_query_head(
    Index tokens, Index heads, Index query_head, Index begin, Index length,
    Index count, QsaStatic2052View descriptors, Index capacity, Index pool,
    Bytes pages, Offset map_origin, Bytes arena, Offset key_base,
    Offset value_base, Bytes queries, Bytes gates, Bytes output, Index lane,
    Index lane_width, Bytes scores_bytes) {
  Index c0{0};
  Index c1{1};
  Index c2{2};
  Index c4{4};
  Index c16{16};
  Index c32{32};
  Index kv_heads{2};
  Index heads_per_kv = heads / kv_heads;
  Index kv_head = query_head / heads_per_kv;
  Index blocks = pool / c4;
  Index blocks_per_block{4096};
  Index span_elements = blocks * blocks_per_block;
  Offset origin{0};
  auto queries_bf16 = loom::buffer::cast<const std::bfloat16_t>(queries);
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
  auto scores = loom::buffer::view<16>(
      loom::buffer::cast<float>(scores_bytes), origin, {});

  for (Index channel_tile = lane; channel_tile < c32;
       channel_tile = channel_tile + lane_width) {
    Index channel_base = channel_tile * Index{8};
    for (Index relative = c0; relative < length; relative = relative + c1) {
      Index token_value = begin + relative;
      Index token = token_value;
      loom::assume(loom::predicate::ge(token, 0));
      loom::assume(loom::predicate::lt(token, tokens));
      Float8 accumulator = Float8{0.0f, 0.0f, 0.0f, 0.0f,
                                  0.0f, 0.0f, 0.0f, 0.0f};
      float maximum = kLowest;
      float denominator = 0.0f;
      for (Index chunk = c0; chunk < count; chunk = chunk + c4) {
        float block_max = kLowest;
        for (Index slot = c0; slot < c4; slot = slot + c1) {
          loom::view::store(kLowest, scores, slot * c4);
          int record = loom::view::load(descriptors, chunk + slot);
          unsigned int record_u = static_cast<unsigned int>(record);
          Index query_index = relative;
          unsigned int shift =
              18u + 3u * loom::index::cast<unsigned int>(query_index);
          unsigned int members = (record_u >> shift) & 7u;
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
          for (Index member = c0; member < c4; member = member + c1) {
            unsigned int member_u = loom::index::cast<unsigned int>(member);
            bool visible = members > member_u;
            if (visible) {
              Float4 partial = Float4{0.0f, 0.0f, 0.0f, 0.0f};
              for (Index tile = lane; tile < c32; tile = tile + lane_width) {
                BFloat8 query_packet = loom::vector::load<BFloat8>(
                    query_view,
                    loom::type::indices{token, query_head, tile * Index{8}});
                Index group_index = tile / c2;
                Index component_base = (tile % c2) * Index{8};
                Index key_index =
                    physical_block * blocks_per_block +
                    kv_head * Index{2048} + group_index * Index{64} +
                    member * c16 + component_base;
                loom::assume(loom::predicate::ge(key_index, 0));
                loom::assume(loom::predicate::lt(key_index, span_elements));
                BFloat8 key_packet =
                    loom::vector::load<BFloat8>(key_flat,
                                                loom::type::indices{key_index});
                partial = loom::vector::dot2f(query_packet, key_packet, partial);
              }
              float local_dot = loom::vector::reduce::addf(partial, 0.0f);
              float dot = loom::template_apply<qwen4_reduce_sum>(local_dot);
              loom::view::store(dot, scores, slot * c4 + member);
              block_max = loom::scalar::maxnumf(block_max, dot);
            }
          }
        }
        float maximum_next = loom::scalar::maxnumf(maximum, block_max);
        float old_delta = maximum - maximum_next;
        float alpha =
            loom::scalar::approximate::expf(old_delta * kScale);
        denominator = denominator * alpha;
        Float8 alpha_vector = alpha;
        accumulator = accumulator * alpha_vector;
        for (Index slot = c0; slot < c4; slot = slot + c1) {
          int record = loom::view::load(descriptors, chunk + slot);
          unsigned int record_u = static_cast<unsigned int>(record);
          Index query_index = relative;
          unsigned int shift =
              18u + 3u * loom::index::cast<unsigned int>(query_index);
          unsigned int members = (record_u >> shift) & 7u;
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
          for (Index member = c0; member < c4; member = member + c1) {
            unsigned int member_u = loom::index::cast<unsigned int>(member);
            bool visible = members > member_u;
            if (visible) {
              float score = loom::view::load(scores, slot * c4 + member);
              float delta = score - maximum_next;
              float probability =
                  loom::scalar::approximate::expf(delta * kScale);
              denominator = denominator + probability;
              std::bfloat16_t high_bf =
                  static_cast<std::bfloat16_t>(probability);
              float high = static_cast<float>(high_bf);
              float residual = probability - high;
              std::bfloat16_t low_bf =
                  static_cast<std::bfloat16_t>(residual);
              float low = static_cast<float>(low_bf);
              Index value_index =
                  physical_block * blocks_per_block +
                  kv_head * Index{2048} + member +
                  channel_base * c4;
              loom::assume(loom::predicate::ge(value_index, 0));
              loom::assume(loom::predicate::lt(value_index, span_elements));
              Float8 values = Float8{
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index)),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4)),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4 * c2)),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4 * Index{3})),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4 * c4)),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4 * Index{5})),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4 * Index{6})),
                  static_cast<float>(loom::view::load(value_flat,
                                                      value_index + c4 * Index{7}))};
              Float8 high_vector = high;
              Float8 low_vector = low;
              accumulator = loom::vector::fmaf(values, high_vector, accumulator);
              accumulator = loom::vector::fmaf(values, low_vector, accumulator);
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
      Float8 divisor_vector = divisor;
      Float8 accumulated = accumulator / divisor_vector;
      BFloat8 attended_packed = loom::convert<BFloat8>(accumulated);
      Float8 attended = loom::convert<Float8>(attended_packed);
      BFloat8 gate_packet = loom::vector::load<BFloat8>(
          gate_view,
          loom::type::indices{token, query_head,
                              channel_base + Index{256}});
      Float8 gate = loom::convert<Float8>(gate_packet);
      Float8 negative = -gate;
      Float8 exponential = loom::vector::expf(negative);
      Float8 one = 1.0f;
      Float8 divisor_gate = one + exponential;
      Float8 gated = attended / divisor_gate;
      BFloat8 packed = loom::convert<BFloat8>(gated);
      loom::vector::store(
          packed, output_view,
          loom::type::indices{token, query_head, channel_base});
    }
  }
}

}  // namespace

[[loom::pure, loom::inline]] [[loom::symbol("qsa.cohort.attention.workers")]] Index
qsa_cohort_attention_workers(Index cohort_tokens) {
  Index capacity = qsa_cohort_capacity();
  Index desired = loom::index::min(cohort_tokens, capacity);
  Index units = loom::target::execution::unit_count();
  Index bounded = loom::index::max(units, Index{1});
  Index budget = bounded * Index{8};
  return loom::index::min(desired, budget);
}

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
  Index heads_per_kv = heads / Index{2};
  Index head_base = head_index * heads_per_kv;
  for (Index head_relative = Index{0}; head_relative < heads_per_kv;
       head_relative = head_relative + Index{1}) {
    Index query_head = head_base + head_relative;
    auto* scores_storage =
        loom::buffer::alloca<loom::memory_space::private_, 16>(Offset{64});
    Bytes scores_bytes = loom::buffer::root(scores_storage);
    qsa_matrix_compute_query_head(
        tokens, heads, query_head, begin, length, count, descriptors, capacity,
        pool, pages, map_origin, arena, key_base, value_base, queries, gates,
        output, Index{0}, Index{1}, scores_bytes);
  }
}

[[loom::inline]] void qsa_matrix_apply_query_head_cached(
    Index tokens, Index heads, Index query_head, Index begin, Index length,
    Index count, QsaStatic2052View descriptors, Index capacity, Index pool,
    Bytes pages, Offset map_origin, Bytes arena, Offset key_base,
    Offset value_base, Bytes queries, Bytes gates, Bytes output) {
  auto* scores_storage =
      loom::buffer::alloca<loom::memory_space::private_, 16>(Offset{64});
  Bytes scores_bytes = loom::buffer::root(scores_storage);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  qsa_matrix_compute_query_head(
      tokens, heads, query_head, begin, length, count, descriptors, capacity,
      pool, pages, map_origin, arena, key_base, value_base, queries, gates,
      output, lane, lane_width, scores_bytes);
}

void qsa_matrix_apply_query_head(
    Index tokens, Index heads, Index query_head, Index begin, Index length,
    Index count, QsaStatic2052View descriptors, Index capacity, Index pool,
    Bytes pages, Offset map_origin, Bytes arena, Offset key_base,
    Offset value_base, Bytes queries, Bytes gates, Bytes output) {
  qsa_matrix_apply_query_head_cached(
      tokens, heads, query_head, begin, length, count, descriptors, capacity,
      pool, pages, map_origin, arena, key_base, value_base, queries, gates,
      output);
}
