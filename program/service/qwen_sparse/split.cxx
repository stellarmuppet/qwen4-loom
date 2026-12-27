// Ported from the Qwen4 Loom preview program/text/qwen_sparse/split.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Split sparse decode attention while keeping scratch bounded by the dispatch
// capacity.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

static loom::kernel::configuration configure_epoch_attention() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_epoch_attention),
  loom::symbol("qsa_epoch_attention_partial")]]
void qsa_epoch_attention_partial(Index query_count, Offset key_origin,
                                 Offset value_origin, Bytes span, Bytes mapping,
                                 Bytes rows, Bytes queries, Bytes arena,
                                 Bytes selected_blocks, Bytes output) {
  qsa_attention_partial_apply(query_count, key_origin, value_origin, span,
                              mapping, rows, queries, arena, selected_blocks,
                              output);
}

[[loom::kernel(configure_epoch_attention),
  loom::symbol("qsa_epoch_attention_merge")]]
void qsa_epoch_attention_merge(Index query_count, Bytes span,
                               Bytes query_gate, Bytes partial_buffer,
                               Bytes output) {
  qsa_attention_merge_apply(query_count, span, query_gate, partial_buffer,
                            output);
}

[[loom::command_program, loom::symbol("qsa_split_attention")]]
void qsa_split_attention(Index query_count, Index maximum_queries,
                         Offset key_origin, Offset value_origin,
                         [[loom::launch]] Bytes span, Bytes mapping, Bytes rows,
                         Bytes queries, Bytes query_gate, Bytes arena,
                         Bytes selected_blocks, Bytes output) {
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Offset partial_bytes = qsa_split_bytes(maximum_queries, heads);
  auto* partial_storage =
      loom::buffer::alloca<loom::memory_space::global, 16>(partial_bytes);
  Bytes partials = loom::buffer::root(partial_storage);
  loom::kernel::launch<qsa_epoch_attention_partial>(
      query_count, key_origin, value_origin, span, mapping, rows, queries,
      arena, selected_blocks, partials);
  loom::kernel::launch<qsa_epoch_attention_merge>(query_count, span,
                                                  query_gate, partials, output);
}
