// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 PLE n-gram hashing and chronological token-history publication.
// Translated from the Qwen4 preview program/text/qwen_sparse/ple_hash.loom
// (Copyright 2026 AMD ROCm Software, MIT).

#include <loomcxx/numeric.h>

#include "../service.h"
#include "../../model/ple.h"

struct PleTokenBinding {
  Index position;
  Index row;
  Index begin;
  Index first;
};

struct PleRowState {
  Offset reader;
  Offset writer;
};

[[loom::symbol("flash_next_token_binding")]]
PleTokenBinding flash_next_token_binding(Bytes mapping, Index token);

[[loom::symbol("flash_next_row_state")]]
PleRowState flash_next_row_state(Bytes rows, Index row, Index position,
                                 Offset layer_origin);

[[loom::pure, loom::inline, loom::symbol("flash_next_ple_row")]]
int flash_next_ple_row(unsigned long long mixed, long long prime,
                       int offset) {
  unsigned long long divisor = static_cast<unsigned long long>(prime);
  unsigned long long remainder = mixed % divisor;
  int within = static_cast<int>(remainder);
  return within + offset;
}

[[loom::symbol("qwen4_ple_hash_ids_body")]]
void qwen4_ple_hash_ids_body(Offset history_origin, Bytes span_arg,
                             Bytes mapping, Bytes origins, Bytes tokens_arg,
                             Bytes history_arg, Bytes rows_arg) {
  Index mixed_inputs = runner_qwen38_mixed_inputs;
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes tokens = loom::buffer::assume::noalias(tokens_arg);
  Bytes history = loom::buffer::assume::noalias(history_arg);
  Bytes output = loom::buffer::assume::noalias(rows_arg);
  Index capacity = flash_next_token_count;
  Index end = read_epoch_token_count(span, capacity);
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index last_token = capacity - Index{1};
  for (Index token = first; token < end; token = token + stride) {
    loom::assume(loom::predicate::range(token, 0, last_token));
    PleTokenBinding binding = flash_next_token_binding(mapping, token);
    PleRowState state = flash_next_row_state(origins, binding.row,
                                             binding.first, history_origin);
    bool fresh = binding.first == Index{0};
    int eos = flash_next_ple_eos;
    Offset origin{0};
    Index c0{0};
    Index c1{1};
    Index c2{2};
    auto history_i32 = loom::buffer::cast<int>(history);
    auto retained =
        loom::buffer::view<2>(history_i32, state.reader, {});
    auto output_i32 = loom::buffer::cast<int>(output);
    auto rows = loom::buffer::view<loom::type::dynamic, 16>(
        output_i32, origin, loom::type::indices{capacity});
    Index second = binding.begin + c1;
    bool has_previous = loom::index::ugt(token, binding.begin);
    bool has_older = loom::index::ugt(token, second);
    int current_raw =
        qwen38_input_token(mixed_inputs, capacity, tokens, token);
    int previous_raw;
    if (has_previous) {
      previous_raw =
          qwen38_input_token(mixed_inputs, capacity, tokens, token - c1);
    } else if (fresh) {
      previous_raw = eos;
    } else {
      previous_raw = loom::view::load(retained, c1);
    }
    int older_raw;
    if (has_older) {
      older_raw =
          qwen38_input_token(mixed_inputs, capacity, tokens, token - c2);
    } else {
      Index position = has_previous ? c1 : c0;
      if (fresh) {
        older_raw = eos;
      } else {
        older_raw = loom::view::load(retained, position);
      }
    }
    bool cut = previous_raw == eos;
    int older = cut ? eos : older_raw;
    unsigned long long current64 =
        static_cast<unsigned int>(current_raw);
    unsigned long long previous64 =
        static_cast<unsigned int>(previous_raw);
    unsigned long long older64 = static_cast<unsigned int>(older);
    unsigned long long multiplier0 =
        static_cast<unsigned long long>(flash_next_ple_multiplier_0);
    unsigned long long multiplier1 =
        static_cast<unsigned long long>(flash_next_ple_multiplier_1);
    unsigned long long multiplier2 =
        static_cast<unsigned long long>(flash_next_ple_multiplier_2);
    unsigned long long product0 = current64 * multiplier0;
    unsigned long long product1 = previous64 * multiplier1;
    unsigned long long product2 = older64 * multiplier2;
    unsigned long long bigram = product0 ^ product1;
    unsigned long long trigram = bigram ^ product2;
    int row0 = flash_next_ple_row(bigram, flash_next_ple_prime_0,
                                  flash_next_ple_offset_0);
    loom::view::store(row0, rows, token, Index{0});
    int row1 = flash_next_ple_row(bigram, flash_next_ple_prime_1,
                                  flash_next_ple_offset_1);
    loom::view::store(row1, rows, token, Index{1});
    int row2 = flash_next_ple_row(bigram, flash_next_ple_prime_2,
                                  flash_next_ple_offset_2);
    loom::view::store(row2, rows, token, Index{2});
    int row3 = flash_next_ple_row(bigram, flash_next_ple_prime_3,
                                  flash_next_ple_offset_3);
    loom::view::store(row3, rows, token, Index{3});
    int row4 = flash_next_ple_row(bigram, flash_next_ple_prime_4,
                                  flash_next_ple_offset_4);
    loom::view::store(row4, rows, token, Index{4});
    int row5 = flash_next_ple_row(bigram, flash_next_ple_prime_5,
                                  flash_next_ple_offset_5);
    loom::view::store(row5, rows, token, Index{5});
    int row6 = flash_next_ple_row(bigram, flash_next_ple_prime_6,
                                  flash_next_ple_offset_6);
    loom::view::store(row6, rows, token, Index{6});
    int row7 = flash_next_ple_row(bigram, flash_next_ple_prime_7,
                                  flash_next_ple_offset_7);
    loom::view::store(row7, rows, token, Index{7});
    int row8 = flash_next_ple_row(trigram, flash_next_ple_prime_8,
                                  flash_next_ple_offset_8);
    loom::view::store(row8, rows, token, Index{8});
    int row9 = flash_next_ple_row(trigram, flash_next_ple_prime_9,
                                  flash_next_ple_offset_9);
    loom::view::store(row9, rows, token, Index{9});
    int row10 = flash_next_ple_row(trigram, flash_next_ple_prime_10,
                                   flash_next_ple_offset_10);
    loom::view::store(row10, rows, token, Index{10});
    int row11 = flash_next_ple_row(trigram, flash_next_ple_prime_11,
                                   flash_next_ple_offset_11);
    loom::view::store(row11, rows, token, Index{11});
    int row12 = flash_next_ple_row(trigram, flash_next_ple_prime_12,
                                   flash_next_ple_offset_12);
    loom::view::store(row12, rows, token, Index{12});
    int row13 = flash_next_ple_row(trigram, flash_next_ple_prime_13,
                                   flash_next_ple_offset_13);
    loom::view::store(row13, rows, token, Index{13});
    int row14 = flash_next_ple_row(trigram, flash_next_ple_prime_14,
                                   flash_next_ple_offset_14);
    loom::view::store(row14, rows, token, Index{14});
    int row15 = flash_next_ple_row(trigram, flash_next_ple_prime_15,
                                   flash_next_ple_offset_15);
    loom::view::store(row15, rows, token, Index{15});
  }
}

static loom::kernel::configuration configure_ple_hash_ids() {
  Index capacity = flash_next_token_count;
  Index groups = loom::index::min(capacity, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_hash_ids),
  loom::symbol("flash_next_ple_hash_ids")]]
void flash_next_ple_hash_ids(Offset history_origin, Bytes span_arg,
                             Bytes mapping, Bytes origins, Bytes tokens_arg,
                             Bytes history_arg, Bytes rows_arg) {
  qwen4_ple_hash_ids_body(history_origin, span_arg, mapping, origins,
                          tokens_arg, history_arg, rows_arg);
}

[[loom::symbol("qwen4_ple_publish_history_body")]]
void qwen4_ple_publish_history_body(Index capacity, Index verification,
                                    Index mixed_inputs, Offset history_origin,
                                    Bytes span, Bytes origins, Bytes tokens,
                                    Bytes arena) {
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index span_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index span_count = read_epoch_span_count(span);
  Index last_capacity = capacity - Index{1};
  for (Index slot = first_span; slot < span_count; slot = slot + span_stride) {
    loom::assume(loom::predicate::range(slot, 0, span_count));
    bool publish = span_publishes(verification, span, slot);
    if (publish) {
      SpanState state =
          load_span_state(span, origins, slot, history_origin, capacity);
      Index begin = state.begin;
      Index end = state.end;
      bool fresh = state.fresh;
      Offset reader = state.reader;
      Offset writer = state.writer;
      Index c1{1};
      auto arena_i32 = loom::buffer::cast<int>(arena);
      auto previous = loom::buffer::view<2>(arena_i32, reader, {});
      auto output = loom::buffer::view<2>(arena_i32, writer, {});
      Index last = end - c1;
      bool has_two = loom::index::ugt(last, begin);
      loom::assume(loom::predicate::range(last, 0, last_capacity));
      int newest =
          qwen38_input_token(mixed_inputs, capacity, tokens, last);
      int older;
      if (has_two) {
        older = qwen38_input_token(mixed_inputs, capacity, tokens,
                                   last - c1);
      } else if (fresh) {
        older = flash_next_ple_eos;
      } else {
        older = loom::view::load(previous, c1);
      }
      loom::view::store(older, output, Index{0});
      loom::view::store(newest, output, Index{1});
    }
  }
}

// Preview-compatible template family forwarding to the shared body helper.
LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.ple_publish_history.body")
void qwen4_ple_publish_history_template(Index capacity, Index verification,
                                        Index mixed_inputs,
                                        Offset history_origin, Bytes span,
                                        Bytes origins, Bytes tokens,
                                        Bytes arena);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen4_ple_publish_history_template)
void qwen4_ple_publish_history_template_body(
    Index capacity, Index verification, Index mixed_inputs,
    Offset history_origin, Bytes span, Bytes origins, Bytes tokens,
    Bytes arena) {
  qwen4_ple_publish_history_body(capacity, verification, mixed_inputs,
                                 history_origin, span, origins, tokens, arena);
}

static loom::kernel::configuration configure_ple_publish_history() {
  Index span_capacity = flash_next_span_capacity;
  Index spans = span_worker_count(span_capacity);
  return {{loom::index::cast<unsigned>(spans), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_publish_history),
  loom::symbol("flash_next_ple_publish_history")]]
void flash_next_ple_publish_history(Offset history_origin, Bytes span,
                                    Bytes origins, Bytes tokens, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  Index mixed_inputs = runner_qwen38_mixed_inputs;
  qwen4_ple_publish_history_body(capacity, verification, mixed_inputs,
                                 history_origin, span, origins, tokens, arena);
}

[[loom::kernel(configure_ple_publish_history),
  loom::symbol("flash_next_ple_publish_history_commit")]]
void flash_next_ple_publish_history_commit(Offset history_origin, Bytes span,
                                           Bytes origins, Bytes tokens,
                                           Bytes arena) {
  Index capacity = flash_next_token_count;
  Index verification{0};
  Index mixed_inputs{0};
  qwen4_ple_publish_history_body(capacity, verification, mixed_inputs,
                                 history_origin, span, origins, tokens, arena);
}

[[loom::symbol("qwen4_ple_publish_history_commit_at")]]
void qwen4_ple_publish_history_commit_at(Offset history_origin, Bytes span,
                                         Bytes origins, Bytes capture,
                                         Offset ids_origin, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index span_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index span_count = read_epoch_span_count(span);
  Index last_capacity = capacity - Index{1};
  auto capture_i32 = loom::buffer::cast<const int>(capture);
  auto tokens = loom::buffer::view<loom::type::dynamic>(
      capture_i32, ids_origin, loom::type::indices{capacity});
  for (Index slot = first_span; slot < span_count; slot = slot + span_stride) {
    loom::assume(loom::predicate::range(slot, 0, span_count));
    SpanState state =
        load_span_state(span, origins, slot, history_origin, capacity);
    Index begin = state.begin;
    Index end = state.end;
    bool fresh = state.fresh;
    Offset reader = state.reader;
    Offset writer = state.writer;
    Index c1{1};
    auto arena_i32 = loom::buffer::cast<int>(arena);
    auto previous = loom::buffer::view<2>(arena_i32, reader, {});
    auto output = loom::buffer::view<2>(arena_i32, writer, {});
    Index last = end - c1;
    bool has_two = loom::index::ugt(last, begin);
    loom::assume(loom::predicate::range(last, 0, last_capacity));
    int newest = loom::view::load(tokens, last);
    int older;
    if (has_two) {
      older = loom::view::load(tokens, last - c1);
    } else if (fresh) {
      older = flash_next_ple_eos;
    } else {
      older = loom::view::load(previous, c1);
    }
    loom::view::store(older, output, Index{0});
    loom::view::store(newest, output, Index{1});
  }
}
