// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_selection.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Sparse block score layout, bounded scoring over completed compressed groups,
// and stable top-block selection.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

[[loom::config("qsa.query_tile"),
  loom::where(loom::predicate::range(1, 32768))]]
const Index qsa_query_tile{32768};

[[loom::pure, loom::symbol("qsa_score_layout")]] QsaScoreLayout
qsa_score_layout(Index tokens_arg, Index context_arg) {
  Index tokens = tokens_arg;
  Index context = context_arg;
  loom::assume(loom::predicate::range(tokens, 1, 32768));
  loom::assume(loom::predicate::range(context, 64, 262144));
  loom::assume(loom::predicate::multiple_of(context, 64));
  Index limit = qsa_query_tile;
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Index head_bytes{512};
  Index output_row_bytes = heads * head_bytes;
  Index output_length = tokens * output_row_bytes;
  Index reusable_rows = output_length / context;
  Index minimum_tile{512};
  Index available = loom::index::max(reusable_rows, minimum_tile);
  Index bounded = loom::index::min(available, limit);
  Index rows = loom::index::min(tokens, bounded);
  Offset output_bytes = loom::offset::cast(output_length);
  Index score_length = rows * context;
  Index workspace_length = loom::index::max(output_length, score_length);
  Offset workspace_bytes = loom::offset::cast(workspace_length);
  return {rows, output_bytes, workspace_bytes};
}

[[loom::pure, loom::symbol("qsa_tile_rows")]] Index qsa_tile_rows(
    Index end, Index begin, Index capacity) {
  Index live_begin = loom::index::min(begin, end);
  Index remaining = end - live_begin;
  Index clipped = loom::index::min(remaining, capacity);
  Index rows = clipped;
  loom::assume(loom::predicate::range(rows, 0, capacity));
  return rows;
}

void qsa_score_blocks_apply(Index query_begin_arg, Offset index_origin,
                            Bytes span, Bytes mapping, Bytes rows,
                            Bytes queries, Bytes arena, Bytes scores) {
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  QsaScoreLayout layout = qsa_score_layout(tokens, capacity);
  Index query_capacity = layout.rows;
  Index end = read_epoch_token_count(span, tokens);
  Index query_begin = query_begin_arg;
  loom::assume(loom::predicate::range(query_begin, 0, tokens));
  Index live_rows = qsa_tile_rows(end, query_begin, query_capacity);
  Index c0{0};
  Index c1{1};
  Index c4{4};
  Index pool = flash_next_pool_capacity;
  Index block_capacity = capacity / c4;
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
          scores_f32, origin,
          loom::type::indices{query_capacity, block_capacity});
  for (Index row = c0; row < live_rows; row = row + c1) {
    Index token_value = query_begin + row;
    Index token = token_value;
    loom::assume(loom::predicate::lt(token, tokens));
    QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
    Index position = binding.position;
    Index resident_row = binding.row;
    Index begin = binding.begin;
    Index first = binding.first;
    (void)begin;
    (void)first;
    Index visible = position + c1;
    Index complete_value = visible / c4;
    Index complete = complete_value;
    loom::assume(loom::predicate::range(complete, 0, block_capacity));
    bool sparse = loom::index::ugt(complete, Index{512});
    Index key_count = sparse ? complete : c0;
    for (Index block = c0; block < key_count; block = block + c1) {
      Index logical = block * c4;
      Index physical_token =
          qsa_flash_next_physical_token(rows, resident_row, logical);
      Index physical_block = physical_token / c4;
      Offset cache_origin =
          qsa_flash_next_cache_origin(rows, resident_row, index_origin);
      auto block_view = loom::buffer::view<loom::type::dynamic, 128>(
          arena_bf16, cache_origin, loom::type::indices{physical_blocks});
      float score = 0.0f;
      for (Index head = c0; head < c4; head = head + c1) {
        float dot = 0.0f;
        for (Index channel = c0; channel < Index{128};
             channel = channel + c1) {
          auto query_word =
              loom::view::load(query_view, token, head, channel);
          auto key_word = loom::view::load(block_view, physical_block, channel);
          float q = static_cast<float>(query_word);
          float k = static_cast<float>(key_word);
          dot = loom::scalar::fmaf(q, k, dot);
        }
        float positive = loom::scalar::maxnumf(dot, 0.0f);
        score = score + positive;
      }
      loom::view::store(score, score_view, row, block);
    }
  }
}

static loom::kernel::configuration configure_score_blocks(Index tile_rows) {
  Index groups = loom::index::ugt(tile_rows, Index{0}) ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_score_blocks), loom::symbol("qsa_score_blocks")]]
void qsa_score_blocks(Index query_begin_arg, Offset index_origin, Bytes span,
                      Bytes mapping, Bytes rows, Bytes queries, Bytes arena,
                      Bytes scores) {
  qsa_score_blocks_apply(query_begin_arg, index_origin, span, mapping, rows,
                         queries, arena, scores);
}

void qsa_select_blocks_apply(Index query_begin_arg, Bytes span, Bytes mapping,
                             Bytes scores, Bytes selected) {
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  QsaScoreLayout layout = qsa_score_layout(tokens, capacity);
  Index query_capacity = layout.rows;
  Index end = read_epoch_token_count(span, tokens);
  Index query_begin = query_begin_arg;
  loom::assume(loom::predicate::range(query_begin, 0, tokens));
  Index rows = qsa_tile_rows(end, query_begin, query_capacity);
  Index c0{0};
  Index c1{1};
  Index c4{4};
  Index width{512};
  Index entries = tokens * width;
  Offset origin{0};
  Offset element_bytes{4};
  auto scores_i32 = loom::buffer::cast<int>(scores);
  auto selected_i32 = loom::buffer::cast<int>(selected);
  auto output = loom::buffer::view<loom::type::dynamic>(
      selected_i32, origin, loom::type::indices{entries});
  for (Index row = c0; row < rows; row = row + c1) {
    Index token_value = query_begin + row;
    Index token = token_value;
    loom::assume(loom::predicate::lt(token, tokens));
    QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
    Index position = binding.position;
    Index resident_row = binding.row;
    Index begin = binding.begin;
    Index first = binding.first;
    (void)resident_row;
    (void)begin;
    (void)first;
    Index visible = position + c1;
    Index blocks = capacity / c4;
    Index complete_value = visible / c4;
    Index complete = complete_value;
    loom::assume(loom::predicate::range(complete, 0, blocks));
    Index row_elements = row * blocks;
    Offset score_origin =
        loom::index::scale(row_elements, element_bytes);
    QsaIntView keys = loom::buffer::view<loom::type::dynamic>(
        scores_i32, score_origin, loom::type::indices{blocks});
    Index start = token * width;
    Offset output_origin = loom::index::scale(start, element_bytes);
    QsaOutput512View ids =
        loom::buffer::view<512>(selected_i32, output_origin, {});
    qsa_select(blocks, keys, complete, ids);
    (void)output;
  }
}

static loom::kernel::configuration configure_select_blocks(Index tile_rows) {
  Index groups = loom::index::ugt(tile_rows, Index{0}) ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_select_blocks), loom::symbol("qsa_select_blocks")]]
void qsa_select_blocks(Index query_begin_arg, Bytes span, Bytes mapping,
                       Bytes scores, Bytes selected) {
  qsa_select_blocks_apply(query_begin_arg, span, mapping, scores, selected);
}
