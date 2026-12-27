// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_score_tiled.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Portable tiled sparse block scoring. Relative score rows match
// qsa_score_blocks and the compiled panel layout.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

void qsa_score_tiled_apply(Index query_begin_arg, Offset index_origin,
                           Bytes epoch, Bytes mapping, Bytes rows,
                           Bytes queries, Bytes arena, Bytes scores) {
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  QsaScoreLayout layout = qsa_score_layout(tokens, capacity);
  Index query_capacity = layout.rows;
  Index pool = flash_next_pool_capacity;
  Index spans = flash_next_span_capacity;
  Index live_spans_value = read_epoch_span_count(epoch);
  Index live_spans = live_spans_value;
  loom::assume(loom::predicate::range(live_spans, 0, spans));
  Index query_begin = query_begin_arg;
  loom::assume(loom::predicate::range(query_begin, 0, tokens));
  Index c0{0};
  Index c1{1};
  Index c4{4};
  Index blocks = capacity / c4;
  Index physical_blocks = pool / c4;
  Offset origin{0};
  auto queries_bf16 =
      loom::buffer::cast<const std::bfloat16_t>(queries);
  auto arena_bf16 = loom::buffer::cast<const std::bfloat16_t>(arena);
  auto scores_f32 = loom::buffer::cast<float>(scores);
  auto query_view = loom::buffer::view<loom::type::dynamic, 4, 128>(
      queries_bf16, origin, loom::type::indices{tokens});
  auto score_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          scores_f32, origin, loom::type::indices{query_capacity, blocks});
  Offset header_bytes{12};
  Offset record_bytes{24};
  Index cohort_end = query_begin + query_capacity;
  for (Index span = c0; span < live_spans; span = span + c1) {
    Offset record_relative = loom::index::scale(span, record_bytes);
    Offset record_origin = header_bytes + record_relative;
    auto epoch_i32 = loom::buffer::cast<int>(epoch);
    auto record = loom::buffer::view<6>(epoch_i32, record_origin, {});
    int length_word = loom::view::load(record, Index{0});
    int position_word = loom::view::load(record, Index{1});
    int begin_word = loom::view::load(record, Index{2});
    int row_word = loom::view::load(record, Index{3});
    Index length_value = loom::index::cast(length_word);
    Index length = length_value;
    loom::assume(loom::predicate::range(length, 1, tokens));
    Index span_begin_value = loom::index::cast(begin_word);
    Index span_begin = span_begin_value;
    loom::assume(loom::predicate::range(span_begin, 0, tokens));
    Index span_end_value = span_begin + length;
    Index span_end = span_end_value;
    loom::assume(loom::predicate::range(span_end, 1, tokens));
    Index first_value = loom::index::cast(position_word);
    Index first = first_value;
    loom::assume(loom::predicate::range(first, 0, capacity));
    Index row_value = loom::index::cast(row_word);
    Index resident_row = row_value;
    loom::assume(loom::predicate::range(resident_row, 0, 2147483647));
    Index earlier_begin = loom::index::ult(span_begin, query_begin) ? query_begin
                                                                     : span_begin;
    Index intersection_begin = earlier_begin;
    Index earlier_end = loom::index::ult(span_end, cohort_end) ? span_end
                                                               : cohort_end;
    Index intersection_end = earlier_end;
    bool overlaps = loom::index::ult(intersection_begin, intersection_end);
    if (overlaps) {
      for (Index token = intersection_begin; token < intersection_end;
           token = token + c1) {
        Index bounded_token = token;
        loom::assume(loom::predicate::lt(bounded_token, tokens));
        Index relative_token = bounded_token - span_begin;
        Index position_value = first + relative_token;
        Index visible = position_value + c1;
        Index complete_value = visible / c4;
        Index complete = complete_value;
        loom::assume(loom::predicate::range(complete, 0, blocks));
        bool sparse = loom::index::ugt(complete, Index{512});
        if (sparse) {
          for (Index block = c0; block < complete; block = block + c1) {
            Index logical = block * c4;
            Index physical_token =
                qsa_flash_next_physical_token(rows, resident_row, logical);
            Index physical_block = physical_token / c4;
            Offset cache_origin =
                qsa_flash_next_cache_origin(rows, resident_row, index_origin);
            auto block_view = loom::buffer::view<loom::type::dynamic, 128>(
                arena_bf16, cache_origin,
                loom::type::indices{physical_blocks});
            float score = 0.0f;
            for (Index head = c0; head < c4; head = head + c1) {
              float dot = 0.0f;
              for (Index channel = c0; channel < Index{128};
                   channel = channel + c1) {
                auto query_word = loom::view::load(query_view, bounded_token,
                                                   head, channel);
                auto key_word =
                    loom::view::load(block_view, physical_block, channel);
                float q = static_cast<float>(query_word);
                float k = static_cast<float>(key_word);
                dot = loom::scalar::fmaf(q, k, dot);
              }
              float positive = loom::scalar::maxnumf(dot, 0.0f);
              score = score + positive;
            }
            Index relative_query_value = bounded_token - query_begin;
            Index relative_query = relative_query_value;
            loom::assume(loom::predicate::ge(relative_query, 0));
            loom::assume(loom::predicate::lt(relative_query, query_capacity));
            loom::view::store(score, score_view, relative_query, block);
          }
        }
      }
    }
  }
  (void)mapping;
}

static loom::kernel::configuration configure_score_tiled(Index tile_rows_arg) {
  Index groups = loom::index::ugt(tile_rows_arg, Index{0}) ? Index{1}
                                                           : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_score_tiled), loom::symbol("qsa_score_tiled")]]
void qsa_score_tiled(Index query_begin_arg, Offset index_origin, Bytes span,
                     Bytes mapping, Bytes rows, Bytes queries, Bytes arena,
                     Bytes scores) {
  qsa_score_tiled_apply(query_begin_arg, index_origin, span, mapping, rows,
                        queries, arena, scores);
}
