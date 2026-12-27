// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_epoch.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Sparse-attention cache append and query composition commands.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

[[loom::command_program, loom::symbol("qsa_split_attention")]] void
qsa_split_attention_command(Index query_count, Index maximum_queries,
                            Offset key_origin, Offset value_origin,
                            [[loom::launch]] Bytes span, Bytes mapping,
                            Bytes rows, Bytes queries, Bytes query_gate,
                            Bytes arena, Bytes selected_blocks, Bytes output);

// --- Kernel entries for the QSA epoch commands ---------------------------

static loom::kernel::configuration configure_epoch_enabled(bool neural_enabled) {
  Index groups = neural_enabled ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

static loom::kernel::configuration configure_epoch_queries(bool neural_enabled,
                                                           Index head_capacity) {
  (void)head_capacity;
  Index groups = neural_enabled ? Index{64} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

static loom::kernel::configuration configure_epoch_active(Index active) {
  Index groups = loom::index::ugt(active, Index{0}) ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

static loom::kernel::configuration configure_epoch_append_kv(
    bool neural_enabled) {
  Index groups = neural_enabled ? Index{64} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_epoch_append_kv),
  loom::symbol("qsa_epoch_append_kv")]]
void qsa_epoch_append_kv(Offset key_origin, Offset value_origin, Bytes span,
                         Bytes mapping, Bytes rows, Bytes keys, Bytes values,
                         ConstBytes weight, Bytes arena) {
  qsa_append_kv_apply(key_origin, value_origin, span, mapping, rows, keys,
                      values, weight, arena);
}

[[loom::kernel(configure_epoch_append_kv),
  loom::symbol("qsa_epoch_append_kv_mixed")]]
void qsa_epoch_append_kv_mixed(Index source_capacity, Index origin_capacity,
                               Bytes inputs, Bytes origins, Offset key_origin,
                               Offset value_origin, Bytes span, Bytes mapping,
                               Bytes rows, Bytes keys, Bytes values, ConstBytes weight,
                               Bytes arena) {
  qsa_append_kv_mixed_apply(source_capacity, origin_capacity, inputs, origins,
                            key_origin, value_origin, span, mapping, rows, keys,
                            values, weight, arena);
}

[[loom::kernel(configure_epoch_append_kv),
  loom::symbol("qsa_epoch_append_kv_remapped")]]
void qsa_epoch_append_kv_remapped(Index source_capacity, Index origin_capacity,
                                  Bytes inputs, Bytes origins, Offset key_origin,
                                  Offset value_origin, Bytes span,
                                  Bytes mapping, Bytes rows, Bytes keys,
                                  Bytes values, ConstBytes weight, Bytes arena) {
  qsa_append_kv_remapped_apply(source_capacity, origin_capacity, inputs,
                               origins, key_origin, value_origin, span, mapping,
                               rows, keys, values, weight, arena);
}

[[loom::kernel(configure_epoch_enabled),
  loom::symbol("qsa_epoch_pool_blocks")]]
void qsa_epoch_pool_blocks(Offset tail_origin, Bytes epoch, Bytes mapping,
                           Bytes rows, Bytes raw, Bytes arena, Bytes pooled) {
  qsa_pool_blocks_apply(tail_origin, epoch, mapping, rows, raw, arena, pooled);
}

[[loom::kernel(configure_epoch_enabled),
  loom::symbol("qsa_epoch_prepare_blocks")]]
void qsa_epoch_prepare_blocks(Offset coordinate_origin, Offset index_origin,
                              Bytes epoch, Bytes mapping, Bytes rows,
                              Bytes pooled, ConstBytes weight, Bytes arena,
                              Bytes working) {
  qsa_prepare_blocks_apply(coordinate_origin, index_origin, epoch, mapping,
                           rows, pooled, weight, arena, working);
}

[[loom::kernel(configure_epoch_enabled),
  loom::symbol("qsa_epoch_prepare_blocks_mixed")]]
void qsa_epoch_prepare_blocks_mixed(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Offset coordinate_origin, Offset index_origin, Bytes epoch, Bytes mapping,
    Bytes rows, Bytes pooled, ConstBytes weight, Bytes arena, Bytes working) {
  qsa_prepare_blocks_mixed_apply(source_capacity, origin_capacity, inputs,
                                 origins, coordinate_origin, index_origin,
                                 epoch, mapping, rows, pooled, weight, arena,
                                 working);
}

[[loom::kernel(configure_epoch_enabled),
  loom::symbol("qsa_epoch_prepare_blocks_remapped")]]
void qsa_epoch_prepare_blocks_remapped(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Offset coordinate_origin, Offset index_origin, Bytes epoch, Bytes mapping,
    Bytes rows, Bytes pooled, ConstBytes weight, Bytes arena, Bytes working) {
  qsa_prepare_blocks_remapped_apply(source_capacity, origin_capacity, inputs,
                                    origins, coordinate_origin, index_origin,
                                    epoch, mapping, rows, pooled, weight, arena,
                                    working);
}

static loom::kernel::configuration configure_epoch_publish(bool neural_enabled) {
  Index groups = neural_enabled ? Index{1} : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_epoch_publish),
  loom::symbol("qsa_epoch_publish_tail")]]
void qsa_epoch_publish_tail(Offset tail_origin, Bytes epoch, Bytes rows,
                            Bytes raw, Bytes arena) {
  qsa_publish_tail_apply(tail_origin, epoch, rows, raw, arena);
}

[[loom::kernel(configure_epoch_publish),
  loom::symbol("qsa_epoch_publish_coordinates_text")]]
void qsa_epoch_publish_coordinates_text(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  qsa_publish_coordinates_apply(source_capacity, origin_capacity,
                                coordinate_origin, inputs, origins, tail_origin,
                                epoch, rows, raw, arena);
}

[[loom::kernel(configure_epoch_publish),
  loom::symbol("qsa_epoch_publish_coordinates_mixed")]]
void qsa_epoch_publish_coordinates_mixed(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  qsa_publish_coordinates_mixed_apply(
      source_capacity, origin_capacity, coordinate_origin, inputs, origins,
      tail_origin, epoch, rows, raw, arena);
}

[[loom::kernel(configure_epoch_publish),
  loom::symbol("qsa_epoch_publish_coordinates_remapped")]]
void qsa_epoch_publish_coordinates_remapped(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena) {
  qsa_publish_coordinates_remapped_apply(
      source_capacity, origin_capacity, coordinate_origin, inputs, origins,
      tail_origin, epoch, rows, raw, arena);
}

[[loom::kernel(configure_epoch_queries),
  loom::symbol("qsa_epoch_prepare_queries_index")]]
void qsa_epoch_prepare_queries_index(Index width, Index heads,
                                     Index head_stride, Bytes span,
                                     Bytes mapping, Bytes input,
                                     ConstBytes weight, Bytes output) {
  qsa_prepare_queries_apply(width, heads, head_stride, span, mapping, input,
                            weight, output);
}

[[loom::kernel(configure_epoch_queries),
  loom::symbol("qsa_epoch_prepare_queries_index_mixed")]]
void qsa_epoch_prepare_queries_index_mixed(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Index width, Index heads, Index head_stride, Bytes span, Bytes mapping,
    Bytes input, ConstBytes weight, Bytes output) {
  qsa_prepare_queries_mixed_apply(source_capacity, origin_capacity, inputs,
                                  origins, width, heads, head_stride, span,
                                  mapping, input, weight, output);
}

[[loom::kernel(configure_epoch_queries),
  loom::symbol("qsa_epoch_prepare_queries_index_remapped")]]
void qsa_epoch_prepare_queries_index_remapped(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Index width, Index heads, Index head_stride, Bytes span, Bytes mapping,
    Bytes input, ConstBytes weight, Bytes output) {
  qsa_prepare_queries_remapped_apply(
      source_capacity, origin_capacity, inputs, origins, width, heads,
      head_stride, span, mapping, input, weight, output);
}

[[loom::kernel(configure_epoch_queries),
  loom::symbol("qsa_epoch_prepare_queries_query")]]
void qsa_epoch_prepare_queries_query(Index width, Index heads,
                                     Index head_stride, Bytes span,
                                     Bytes mapping, Bytes input,
                                     ConstBytes weight, Bytes output) {
  qsa_prepare_queries_apply(width, heads, head_stride, span, mapping, input,
                            weight, output);
}

[[loom::kernel(configure_epoch_queries),
  loom::symbol("qsa_epoch_prepare_queries_query_mixed")]]
void qsa_epoch_prepare_queries_query_mixed(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Index width, Index heads, Index head_stride, Bytes span, Bytes mapping,
    Bytes input, ConstBytes weight, Bytes output) {
  qsa_prepare_queries_mixed_apply(source_capacity, origin_capacity, inputs,
                                  origins, width, heads, head_stride, span,
                                  mapping, input, weight, output);
}

[[loom::kernel(configure_epoch_queries),
  loom::symbol("qsa_epoch_prepare_queries_query_remapped")]]
void qsa_epoch_prepare_queries_query_remapped(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Index width, Index heads, Index head_stride, Bytes span, Bytes mapping,
    Bytes input, ConstBytes weight, Bytes output) {
  qsa_prepare_queries_remapped_apply(
      source_capacity, origin_capacity, inputs, origins, width, heads,
      head_stride, span, mapping, input, weight, output);
}

[[loom::kernel(configure_epoch_active),
  loom::symbol("qsa_epoch_merge_cohorts")]]
void qsa_epoch_merge_cohorts(Bytes epoch, Bytes selected, Bytes cohorts) {
  qsa_merge_cohorts_apply(epoch, selected, cohorts);
}

static loom::kernel::configuration configure_qsa_cohort_attention(
    Index cohort_tokens) {
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  Index workers = qsa_cohort_attention_workers(cohort_tokens);
  unsigned lane_width = loom::target::subgroup::size();
  bool active = workers > Index{0};
  unsigned grid_x = active ? loom::index::cast<unsigned>(heads) : 0u;
  unsigned grid_y = active ? loom::index::cast<unsigned>(workers) : 0u;
  return {{grid_x, grid_y, 1u}, {lane_width, 1u, 1u}};
}

[[loom::kernel(configure_qsa_cohort_attention),
  loom::symbol("qsa_epoch_cohort_attention")]]
void qsa_epoch_cohort_attention(Offset key_origin, Offset value_origin,
                                Bytes epoch, Bytes rows, Bytes queries,
                                Bytes gates, Bytes arena, Bytes cohorts,
                                Bytes output) {
  qsa_cohort_attention_apply(key_origin, value_origin, epoch, rows, queries,
                             gates, arena, cohorts, output);
}

[[loom::kernel(configure_epoch_active),
  loom::symbol("qsa_epoch_score_tiled")]]
void qsa_epoch_score_tiled(Index query_begin_arg, Offset index_origin,
                           Bytes span, Bytes mapping, Bytes rows, Bytes queries,
                           Bytes arena, Bytes scores) {
  qsa_score_tiled_apply(query_begin_arg, index_origin, span, mapping, rows,
                        queries, arena, scores);
}

[[loom::kernel(configure_epoch_active),
  loom::symbol("qsa_epoch_score_blocks")]]
void qsa_epoch_score_blocks(Index query_begin_arg, Offset index_origin,
                            Bytes span, Bytes mapping, Bytes rows,
                            Bytes queries, Bytes arena, Bytes scores) {
  qsa_score_blocks_apply(query_begin_arg, index_origin, span, mapping, rows,
                         queries, arena, scores);
}

[[loom::kernel(configure_epoch_active),
  loom::symbol("qsa_epoch_select_blocks")]]
void qsa_epoch_select_blocks(Index query_begin_arg, Bytes span, Bytes mapping,
                             Bytes scores, Bytes selected) {
  qsa_select_blocks_apply(query_begin_arg, span, mapping, scores, selected);
}

// --- Public command programs ----------------------------------------------

[[loom::command_program, loom::symbol("qsa.append")]]
void qsa_append_command(Index workload_count, Index layer, Offset key_origin,
                        Offset value_origin, Offset index_origin,
                        Offset tail_origin, Index mixed_inputs, bool remapped,
                        Index origin_capacity,
                        [[loom::launch]] Bytes parameters, Bytes span,
                        Bytes mapping, Bytes rows, Bytes input, Bytes arena,
                        Bytes working, Bytes capture, Bytes inputs,
                        Bytes origins) {
  bool neural_enabled = workload_count != Index{0};
  Index mixed = mixed_inputs != Index{0} ? Index{1} : Index{0};
  QwenStack stack = qwen_stack();
  Index predictor_layer = stack.groups * Index{4};
  Index group_count = stack.groups;
  (void)group_count;
  Index last_target = predictor_layer - Index{1};
  bool predictor = layer == predictor_layer;
  bool publishes_coordinates = loom::index::uge(layer, last_target);
  QsaEndpointResult endpoint = qsa_sparse_endpoint();
  Offset predictor_coordinate = endpoint.tail_stride;
  Offset target_coordinate = endpoint.coordinates;
  Offset coordinate_origin =
      predictor ? predictor_coordinate : target_coordinate;
  Index tokens = flash_next_token_count;
  Offset index_key_bytes{256};
  Offset small_row_bytes{1024};
  Offset small_bytes = loom::index::scale(tokens, small_row_bytes);
  Offset raw_bytes = loom::index::scale(tokens, index_key_bytes);
  auto* raw_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(raw_bytes);
  Bytes index_key_raw = loom::buffer::root(raw_storage);
  auto* pooled_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(raw_bytes);
  Bytes pooled = loom::buffer::root(pooled_storage);
  auto* keys_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(small_bytes);
  Bytes keys = loom::buffer::root(keys_storage);
  auto* values_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(small_bytes);
  Bytes values = loom::buffer::root(values_storage);
  auto index_key_norm = loom::template_apply<qwen4_qsa_index_key_template>(
      workload_count, layer, parameters, span, input, index_key_raw);
  ConstBytes index_key_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(index_key_norm));
  Index group_size{4};
  QsaCaptureLayout capture_layout = qsa_sparse_capture_layout();
  Offset capture_base = capture_layout.keys;
  Index index_ordinal = layer / group_size;
  Offset capture_relative =
      loom::index::scale(index_ordinal, index_key_bytes);
  Offset capture_prefix = capture_base + capture_relative;
  loom::command::launch<qsa_flash_next_capture_inputs>(
      neural_enabled, capture_prefix, index_key_bytes, span, index_key_raw,
      capture);
  loom::kernel::launch<qsa_epoch_pool_blocks>(
      loom::kernel::workload(neural_enabled), tail_origin, span, mapping, rows,
      index_key_raw, working, pooled);
  if (mixed != Index{0}) {
    if (remapped) {
      loom::kernel::launch<qsa_epoch_prepare_blocks_remapped>(
          loom::kernel::workload(neural_enabled), tokens, origin_capacity, inputs, origins,
          coordinate_origin, index_origin, span, mapping, rows, pooled,
          index_key_base, arena, working);
    } else {
      loom::kernel::launch<qsa_epoch_prepare_blocks_mixed>(
          loom::kernel::workload(neural_enabled), tokens, origin_capacity, inputs, origins,
          coordinate_origin, index_origin, span, mapping, rows, pooled,
          index_key_base, arena, working);
    }
  } else {
    loom::kernel::launch<qsa_epoch_prepare_blocks>(
        loom::kernel::workload(neural_enabled), coordinate_origin, index_origin,
        span, mapping, rows, pooled, index_key_base, arena, working);
  }
  if (publishes_coordinates) {
    if (mixed != Index{0}) {
      if (remapped) {
        loom::kernel::launch<qsa_epoch_publish_coordinates_remapped>(
            loom::kernel::workload(neural_enabled), tokens, origin_capacity,
            coordinate_origin, inputs,
            origins, tail_origin, span, rows, index_key_raw, working);
      } else {
        loom::kernel::launch<qsa_epoch_publish_coordinates_mixed>(
            loom::kernel::workload(neural_enabled), tokens, origin_capacity,
            coordinate_origin, inputs,
            origins, tail_origin, span, rows, index_key_raw, working);
      }
    } else {
      loom::kernel::launch<qsa_epoch_publish_coordinates_text>(
          loom::kernel::workload(neural_enabled), tokens, origin_capacity,
          coordinate_origin, inputs,
          origins, tail_origin, span, rows, index_key_raw, working);
    }
  } else {
    loom::kernel::launch<qsa_epoch_publish_tail>(
        loom::kernel::workload(neural_enabled), tail_origin, span, rows,
        index_key_raw, working);
  }
  auto key_norm = loom::template_apply<qwen4_qsa_kv_template>(
      workload_count, layer, parameters, span, input, keys, values);
  ConstBytes key_norm_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(key_norm));
  if (mixed != Index{0}) {
    if (remapped) {
      loom::kernel::launch<qsa_epoch_append_kv_remapped>(
          loom::kernel::workload(neural_enabled), tokens, origin_capacity, inputs,
          origins, key_origin,
          value_origin, span, mapping, rows, keys, values, key_norm_base, arena);
    } else {
      loom::kernel::launch<qsa_epoch_append_kv_mixed>(
          loom::kernel::workload(neural_enabled), tokens, origin_capacity, inputs,
          origins, key_origin,
          value_origin, span, mapping, rows, keys, values, key_norm_base, arena);
    }
  } else {
    loom::kernel::launch<qsa_epoch_append_kv>(
        loom::kernel::workload(neural_enabled), key_origin, value_origin, span,
        mapping, rows, keys, values, key_norm_base, arena);
  }
}

[[loom::command_program, loom::symbol("qsa.queries")]]
void qsa_queries_command(Index workload_count, Index layer, Offset key_origin,
                         Offset value_origin, Offset index_origin,
                         Offset tail_origin, Index mixed_inputs, bool remapped,
                         Index origin_capacity,
                         [[loom::launch]] Bytes parameters, Bytes span,
                         Bytes mapping, Bytes rows, Bytes input, Bytes arena,
                         Bytes output, Bytes capture, Bytes inputs,
                         Bytes origins) {
  bool neural_enabled = workload_count != Index{0};
  Index mixed = mixed_inputs != Index{0} ? Index{1} : Index{0};
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  Index c4{4};
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index heads = dims.query_heads;
  (void)hidden;
  Index index_width{128};
  Index head_width{256};
  Index small_width{512};
  Offset small_row_bytes{1024};
  Offset query_row_bytes = loom::index::scale(heads, small_row_bytes);
  Offset small_bytes = loom::index::scale(tokens, small_row_bytes);
  Offset query_bytes = loom::index::scale(tokens, query_row_bytes);
  QsaScoreLayout layout = qsa_score_layout(tokens, capacity);
  Index query_capacity = layout.rows;
  Offset output_bytes = layout.output_bytes;
  Offset workspace_bytes = layout.workspace_bytes;
  auto* index_query_raw_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(small_bytes);
  Bytes index_query_raw = loom::buffer::root(index_query_raw_storage);
  auto* index_query_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(small_bytes);
  Bytes index_query = loom::buffer::root(index_query_storage);
  auto* query_gate_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(query_bytes);
  Bytes query_gate = loom::buffer::root(query_gate_storage);
  auto* query_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(output_bytes);
  Bytes query = loom::buffer::root(query_storage);
  auto* workspace_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(workspace_bytes);
  Bytes workspace = loom::buffer::root(workspace_storage);
  Offset selection_row_bytes{2048};
  Offset selection_bytes =
      loom::index::scale(tokens, selection_row_bytes);
  auto* selected_storage =
      loom::buffer::alloca<loom::memory_space::global, 256>(selection_bytes);
  Bytes selected = loom::buffer::root(selected_storage);
  auto index_query_norm =
      loom::template_apply<qwen4_qsa_index_query_template>(
          workload_count, layer, parameters, span, input, index_query_raw);
  ConstBytes index_query_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(index_query_norm));
  if (mixed != Index{0}) {
    if (remapped) {
      loom::kernel::launch<qsa_epoch_prepare_queries_index_remapped>(
          loom::kernel::workload(neural_enabled, c4), tokens, origin_capacity,
          inputs, origins, index_width, c4, index_width, span, mapping,
          index_query_raw, index_query_base, index_query);
    } else {
      loom::kernel::launch<qsa_epoch_prepare_queries_index_mixed>(
          loom::kernel::workload(neural_enabled, c4), tokens, origin_capacity,
          inputs, origins, index_width, c4, index_width, span, mapping,
          index_query_raw, index_query_base, index_query);
    }
  } else {
    loom::kernel::launch<qsa_epoch_prepare_queries_index>(
        loom::kernel::workload(neural_enabled, c4), index_width, c4,
        index_width, span, mapping, index_query_raw, index_query_base,
        index_query);
  }
  auto query_norm = loom::template_apply<qwen4_qsa_query_template>(
      workload_count, layer, parameters, span, input, query_gate);
  ConstBytes query_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(query_norm));
  if (mixed != Index{0}) {
    if (remapped) {
      loom::kernel::launch<qsa_epoch_prepare_queries_query_remapped>(
          loom::kernel::workload(neural_enabled, heads), tokens, origin_capacity,
          inputs, origins, head_width, heads, small_width, span, mapping,
          query_gate, query_base, query);
    } else {
      loom::kernel::launch<qsa_epoch_prepare_queries_query_mixed>(
          loom::kernel::workload(neural_enabled, heads), tokens, origin_capacity,
          inputs, origins, head_width, heads, small_width, span, mapping,
          query_gate, query_base, query);
    }
  } else {
    loom::kernel::launch<qsa_epoch_prepare_queries_query>(
        loom::kernel::workload(neural_enabled, heads), head_width, heads,
        small_width, span, mapping, query_gate, query_base, query);
  }
  Index query_zero{0};
  Index one_tile{1};
  Index tile_count = (tokens + query_capacity - one_tile) / query_capacity;
  Index matrix_threshold{32};
  bool matrix_cohort = loom::index::uge(workload_count, matrix_threshold);
  bool matrix_score = loom::index::uge(query_capacity, c4);
  [[loom::unroll]] for (Index query_tile = query_zero; query_tile < tile_count;
                        query_tile = query_tile + Index{1}) {
    Index query_begin = query_tile * query_capacity;
    Index tile_rows =
        qsa_tile_rows(workload_count, query_begin, query_capacity);
    if (matrix_score) {
      loom::kernel::launch<qsa_epoch_score_tiled>(
          loom::kernel::workload(tile_rows), query_begin, index_origin, span,
          mapping, rows, index_query, arena, workspace);
    } else {
      loom::kernel::launch<qsa_epoch_score_blocks>(
          loom::kernel::workload(tile_rows), query_begin, index_origin, span,
          mapping, rows, index_query, arena, workspace);
    }
    loom::kernel::launch<qsa_epoch_select_blocks>(
        loom::kernel::workload(tile_rows), query_begin, span, mapping,
        workspace, selected);
  }
  Index cohort_tokens = matrix_cohort ? workload_count : query_zero;
  Index split_tokens = matrix_cohort ? query_zero : workload_count;
  Index one_query{1};
  Index split_limit = matrix_threshold - one_query;
  Index maximum_split = loom::index::min(tokens, split_limit);
  bool can_form_cohort = loom::index::uge(tokens, matrix_threshold);
  [[loom::concurrent]] {
    [[loom::serial]] {
      if (can_form_cohort) {
        Index cohort_count = qsa_cohort_capacity();
        Offset cohort_record_bytes = qsa_cohort_bytes();
        Offset cohort_bytes =
            loom::index::scale(cohort_count, cohort_record_bytes);
        auto* cohorts_storage =
            loom::buffer::alloca<loom::memory_space::global, 16>(cohort_bytes);
        Bytes cohorts = loom::buffer::root(cohorts_storage);
        loom::kernel::launch<qsa_epoch_merge_cohorts>(
            loom::kernel::workload(cohort_tokens), span, selected, cohorts);
        loom::kernel::launch<qsa_epoch_cohort_attention>(
            loom::kernel::workload(cohort_tokens), key_origin, value_origin,
            span, rows, query, query_gate, arena, cohorts, workspace);
      }
    }
    loom::command::launch<qsa_split_attention_command>(
        split_tokens, maximum_split, key_origin, value_origin, span, mapping,
        rows, query, query_gate, arena, selected, workspace);
  }
  loom::template_apply<qwen4_qsa_output_template>(
      workload_count, layer, parameters, span, workspace, output);
  (void)capture;
}

[[loom::command_program, loom::symbol("qsa.attention")]]
void qsa_attention_command(Index workload_count, Index layer,
                           Offset key_origin, Offset value_origin,
                           Offset index_origin, Offset tail_origin,
                           Index mixed_inputs,
                           [[loom::launch]] Bytes parameters, Bytes span,
                           Bytes mapping, Bytes rows, Bytes input, Bytes arena,
                           Bytes working, Bytes output, Bytes capture,
                           Bytes inputs) {
  bool remapped = false;
  Index capacity = flash_next_token_count;
  loom::command::launch<qsa_append_command>(
      workload_count, layer, key_origin, value_origin, index_origin,
      tail_origin, mixed_inputs, remapped, capacity, parameters, span, mapping,
      rows, input, arena, working, capture, inputs, span);
  loom::command::launch<qsa_queries_command>(
      workload_count, layer, key_origin, value_origin, index_origin,
      tail_origin, mixed_inputs, remapped, capacity, parameters, span, mapping,
      rows, input, arena, output, capture, inputs, span);
}
