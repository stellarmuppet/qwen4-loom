// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Finite PLE input stages: request planning, prefix overlap, and suffix join.
// Translated from the Qwen4 preview program/text/qwen_sparse/ple_epoch.loom
// (Copyright 2026 AMD ROCm Software, MIT). The C++ frontend cannot launch a
// kernel declared in another translation unit, so thin proxy kernels call the
// exported service helper bodies.

#include <loomcxx/command.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/target.h>

#include "../service.h"
#include "../../model/ple.h"

struct PleEndpoint {
  Offset token_history;
  Offset conv_history;
  Offset tail_base;
  Offset tail_stride;
  Offset coordinates;
  Offset extent;
};

[[loom::pure, loom::symbol("qwen_sparse.endpoint")]]
PleEndpoint flash_next_ple_endpoint();

[[loom::command_program, loom::symbol("flash_next_body_range")]]
void flash_next_ple_body_range_command(
    bool outputs_only, Index begin, Index end, bool stream,
    [[loom::launch]] Bytes parameters, Bytes cold, Bytes residual, Bytes epoch,
    Bytes rows, Bytes state, Bytes input_tokens, Bytes capture);

[[loom::command_program, loom::symbol("flash_next_ple_prefix_placed")]]
void flash_next_ple_prefix_placed([[loom::launch]] Bytes parameters,
                                  Bytes cold, Bytes residual, Bytes epoch,
                                  Bytes rows, Bytes state, Bytes tokens,
                                  Bytes outputs);

[[loom::command_program, loom::symbol("flash_next_ple_suffix_placed")]]
void flash_next_ple_suffix_placed([[loom::launch]] Bytes parameters,
                                  Bytes cold, Bytes residual, Bytes epoch,
                                  Bytes rows, Bytes state, Bytes tokens,
                                  Bytes outputs);

[[loom::inline, loom::symbol("qwen4_ple_hash_ids_body")]]
void qwen4_ple_hash_ids_body(Offset history_origin, Bytes span, Bytes mapping,
                             Bytes origins, Bytes tokens, Bytes arena,
                             Bytes rows);

[[loom::inline, loom::symbol("qwen4_ple_cache_begin_body")]]
void qwen4_ple_cache_begin_body(Bytes span, Bytes cache, Bytes transfers);

[[loom::inline, loom::symbol("qwen4_ple_cache_plan_body")]]
void qwen4_ple_cache_plan_body(Bytes header, Bytes row_ids, Bytes directory,
                               Bytes mapping, Bytes transfers);

// --- map_tokens proxy body (portable copy of pages.cxx, called because the
// C++ frontend cannot launch a kernel defined in another translation unit) --

static loom::kernel::configuration configure_ple_map_tokens(bool neural_enabled) {
  Index spans = flash_next_span_capacity;
  Index workers = loom::index::min(spans, Index{16});
  Index active = neural_enabled ? workers : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_map_tokens),
  loom::symbol("qwen4_ple_map_tokens_kernel")]]
void qwen4_ple_map_tokens_kernel(Bytes epoch, Bytes mapping) {
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index count = read_epoch_span_count(epoch);
  Index tokens = flash_next_token_count;
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto outputs = loom::buffer::view<loom::type::dynamic, 4>(
      mapping_i32, loom::type::indices{tokens});
  for (Index span = first; span < count; span = span + workers) {
    Index s = span;
    loom::assume(loom::predicate::range(s, 0, count));
    Offset record_origin = Offset{12} + loom::index::scale(s, Offset{24});
    auto record = loom::buffer::view<6>(epoch_i32, record_origin, {});
    int length_word = loom::view::load(record, Index{0});
    int position_word = loom::view::load(record, Index{1});
    int begin_word = loom::view::load(record, Index{2});
    int row_word = loom::view::load(record, Index{3});
    int source_word = loom::view::load(record, Index{4});
    Index length_value = loom::index::cast(length_word);
    Index length = length_value;
    loom::assume(loom::predicate::range(length, 1, tokens));
    Index begin_value = loom::index::cast(begin_word);
    Index begin = begin_value;
    loom::assume(loom::predicate::range(begin, 0, 32767));
    loom::assume(loom::predicate::lt(begin, tokens));
    for (Index relative = Index{0}; relative < length;
         relative = relative + Index{1}) {
      loom::assume(loom::predicate::range(relative, 0, length));
      int relative_word = loom::index::cast<int>(relative);
      int position = position_word + relative_word;
      int source = source_word + relative_word;
      Index token_value = begin + relative;
      Index token = token_value;
      loom::assume(loom::predicate::range(token, 0, 32767));
      loom::assume(loom::predicate::lt(token, tokens));
      loom::view::store(position, outputs, token, Index{0});
      loom::view::store(row_word, outputs, token, Index{1});
      loom::view::store(begin_word, outputs, token, Index{2});
      loom::view::store(source, outputs, token, Index{3});
    }
  }
}

// --- hash ids proxy -------------------------------------------------------

static loom::kernel::configuration configure_ple_hash_ids_proxy() {
  Index capacity = flash_next_token_count;
  Index groups = loom::index::min(capacity, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_hash_ids_proxy),
  loom::symbol("qwen4_ple_hash_ids_kernel")]]
void qwen4_ple_hash_ids_kernel(Offset history_origin, Bytes span, Bytes mapping,
                               Bytes origins, Bytes tokens, Bytes arena,
                               Bytes rows) {
  qwen4_ple_hash_ids_body(history_origin, span, mapping, origins, tokens,
                          arena, rows);
}

// --- cache begin/plan proxies --------------------------------------------

static loom::kernel::configuration configure_ple_cache_begin_proxy() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_cache_begin_proxy),
  loom::symbol("qwen4_ple_cache_begin_kernel")]]
void qwen4_ple_cache_begin_kernel(Bytes span, Bytes cache, Bytes transfers) {
  qwen4_ple_cache_begin_body(span, cache, transfers);
}

static loom::kernel::configuration configure_ple_cache_plan_proxy() {
  // Reserve scans and claims the shared directory without device atomics on
  // the portable CPU task target; one worker owns the reservation order.
  // Publication stays parallel: it only clears pending bits on each owner's
  // distinct tag after the read fence.
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_cache_plan_proxy),
  loom::symbol("qwen4_ple_cache_plan_kernel")]]
void qwen4_ple_cache_plan_kernel(Bytes header, Bytes row_ids, Bytes directory,
                                 Bytes mapping, Bytes transfers) {
  qwen4_ple_cache_plan_body(header, row_ids, directory, mapping, transfers);
}

// --- commands -------------------------------------------------------------

[[loom::command_program, loom::symbol("flash_next_ple_requests")]]
void flash_next_ple_requests([[loom::launch]] Bytes residual, Bytes epoch,
                             Bytes rows, Bytes state, Bytes tokens,
                             Bytes transfers) {
  Index capacity = flash_next_token_count;
  Offset map_stride{16};
  Offset id_stride{64};
  Offset map_bytes = loom::index::scale(capacity, map_stride);
  Index packet = qwen38_packet_capacity;
  Offset id_bytes = loom::index::scale(packet, id_stride);
  auto* mapping_ptr =
      loom::buffer::alloca<loom::memory_space::global, 16>(map_bytes);
  Bytes mapping = loom::buffer::root(mapping_ptr);
  auto* ids_ptr =
      loom::buffer::alloca<loom::memory_space::global, 64>(id_bytes);
  Bytes ids = loom::buffer::root(ids_ptr);
  bool enabled = true;
  PleEndpoint endpoint = flash_next_ple_endpoint();
  Offset history = endpoint.token_history;
  loom::kernel::launch<qwen4_ple_map_tokens_kernel>(
      loom::kernel::workload(enabled), epoch, mapping);
  loom::kernel::launch<qwen4_ple_hash_ids_kernel>(
      history, epoch, mapping, rows, tokens, state, ids);
  loom::kernel::launch<qwen4_ple_cache_begin_kernel>(epoch, residual,
                                                     transfers);
  loom::kernel::launch<qwen4_ple_cache_plan_kernel>(
      residual, ids, residual, residual, transfers);
}

[[loom::command_program, loom::symbol("flash_next_ple_prefix")]]
void flash_next_ple_prefix([[loom::launch]] Bytes parameters, Bytes residual,
                           Bytes epoch, Bytes rows, Bytes state, Bytes tokens,
                           Bytes outputs) {
  loom::command::launch<flash_next_ple_prefix_placed>(
      parameters, parameters, residual, epoch, rows, state, tokens, outputs);
}

[[loom::command_program, loom::symbol("flash_next_ple_prefix_placed")]]
void flash_next_ple_prefix_placed([[loom::launch]] Bytes parameters,
                                  Bytes cold, Bytes residual, Bytes epoch,
                                  Bytes rows, Bytes state, Bytes tokens,
                                  Bytes outputs) {
  bool outputs_only = true;
  Index begin{0};
  Index end{1};
  bool stream = true;
  loom::command::launch<flash_next_ple_body_range_command>(
      outputs_only, begin, end, stream, parameters, cold, residual, epoch,
      rows, state, tokens, residual);
}

[[loom::command_program, loom::symbol("flash_next_ple_suffix")]]
void flash_next_ple_suffix([[loom::launch]] Bytes parameters, Bytes residual,
                           Bytes epoch, Bytes rows, Bytes state, Bytes tokens,
                           Bytes outputs) {
  loom::command::launch<flash_next_ple_suffix_placed>(
      parameters, parameters, residual, epoch, rows, state, tokens, outputs);
}

[[loom::command_program, loom::symbol("flash_next_ple_suffix_placed")]]
void flash_next_ple_suffix_placed([[loom::launch]] Bytes parameters,
                                  Bytes cold, Bytes residual, Bytes epoch,
                                  Bytes rows, Bytes state, Bytes tokens,
                                  Bytes outputs) {
  bool outputs_only = true;
  Index begin{1};
  QwenStack stack = loom::template_apply<qwen_stack>();
  Index end = stack.groups * Index{4};
  bool stream = true;
  loom::command::launch<flash_next_ple_body_range_command>(
      outputs_only, begin, end, stream, parameters, cold, residual, epoch,
      rows, state, tokens, residual);
  loom::template_apply<qwen4_decode_output_template>(parameters, epoch,
                                                     residual, outputs);
}
