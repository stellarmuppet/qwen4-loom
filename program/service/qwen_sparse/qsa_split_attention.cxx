// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_split_attention.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Split sparse decode attention across eight key partitions, followed by a
// merged BF16 gated output publication.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

void qsa_attention_partial_apply(Index query_count, Offset key_origin,
                                 Offset value_origin, Bytes span, Bytes mapping,
                                 Bytes rows, Bytes queries, Bytes arena,
                                 Bytes selected_blocks, Bytes output) {
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  Index end = read_epoch_token_count(span, tokens);
  Index pool = flash_next_pool_capacity;
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Index c0{0};
  Index c1{1};
  Index c8{8};
  for (Index token = c0; token < query_count; token = token + c1) {
    bool active = loom::index::ult(token, end);
    if (active) {
      QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
      Index position = binding.position;
      Index row = binding.row;
      Index begin = binding.begin;
      Index first = binding.first;
      (void)begin;
      (void)first;
      Offset key_base = qsa_flash_next_cache_origin(rows, row, key_origin);
      Offset value_base = qsa_flash_next_cache_origin(rows, row, value_origin);
      Offset map_origin = qwen38_row_kv_map_origin(rows, row);
      for (Index head = c0; head < heads; head = head + c1) {
        for (Index split = c0; split < c8; split = split + c1) {
          qsa_split_partial_tile(
              tokens, heads, head, split, token, position, query_count,
              capacity, pool, rows, map_origin, arena, key_base, value_base,
              queries, selected_blocks, output);
        }
      }
    }
  }
}

void qsa_attention_merge_apply(Index query_count, Bytes span, Bytes query_gate,
                               Bytes partial_buffer, Bytes output) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Index c0{0};
  Index c1{1};
  for (Index token = c0; token < query_count; token = token + c1) {
    bool active = loom::index::ult(token, end);
    if (active) {
      for (Index head = c0; head < heads; head = head + c1) {
        qsa_split_merge_tile(tokens, heads, head, token, query_count,
                             query_gate, partial_buffer, output);
      }
    }
  }
}

static loom::kernel::configuration configure_attention_partial(
    Index query_count) {
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Index active_heads = loom::index::ugt(query_count, Index{0}) ? heads
                                                               : Index{0};
  return {{loom::index::cast<unsigned>(active_heads),
           loom::index::cast<unsigned>(query_count), 8u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_attention_partial),
  loom::symbol("qsa_attention_partial")]]
void qsa_attention_partial(Offset key_origin, Offset value_origin, Bytes span,
                           Bytes mapping, Bytes rows, Bytes queries,
                           Bytes arena, Bytes selected_blocks, Bytes output) {
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  Index end = read_epoch_token_count(span, tokens);
  Index token = static_cast<Index>(loom::kernel::workgroup::id.y);
  bool active = loom::index::ult(token, end);
  if (active) {
    QwenDimensions dims = qwen_dimensions();
    Index heads = dims.query_heads;
    QsaTokenBinding binding = qsa_flash_next_token_binding(mapping, token);
    Index position = binding.position;
    Index row = binding.row;
    Index begin = binding.begin;
    Index first = binding.first;
    (void)begin;
    (void)first;
    Offset key_base = qsa_flash_next_cache_origin(rows, row, key_origin);
    Offset value_base = qsa_flash_next_cache_origin(rows, row, value_origin);
    Index pool = flash_next_pool_capacity;
    Offset map_origin = qwen38_row_kv_map_origin(rows, row);
    qsa_split_partial(tokens, heads, token, position, capacity, pool, rows,
                      map_origin, arena, key_base, value_base, queries,
                      selected_blocks, output);
  }
}

static loom::kernel::configuration configure_attention_merge(Index query_count) {
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Index active_heads = loom::index::ugt(query_count, Index{0}) ? heads
                                                               : Index{0};
  return {{loom::index::cast<unsigned>(active_heads),
           loom::index::cast<unsigned>(query_count), 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_attention_merge),
  loom::symbol("qsa_attention_merge")]]
void qsa_attention_merge(Bytes span, Bytes query_gate, Bytes partial_buffer,
                         Bytes output) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  Index token = static_cast<Index>(loom::kernel::workgroup::id.y);
  bool active = loom::index::ult(token, end);
  if (active) {
    QwenDimensions dims = qwen_dimensions();
    Index heads = dims.query_heads;
    qsa_split_merge(tokens, heads, token, query_gate, partial_buffer, output);
  }
}
