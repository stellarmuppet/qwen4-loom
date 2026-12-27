// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Greedy speculative acceptance, replay-control publication, and continuation
// dispatch. Ported from the archived preview kernel/sequence/qwen3_8/accept.loom
// and program/text/qwen_sparse/verify.loom continuation command
// (Copyright 2026 AMD ROCm Software, MIT).

#include "../service.h"

[[loom::symbol("qwen38_continue_spans")]]
void qwen38_continue_spans_verify(Index mixed_inputs, Index context,
                                  Index capacity, Index feedback_capacity,
                                  Bytes epoch, Bytes tokens, Bytes results);

// --- Greedy acceptance -----------------------------------------------------

[[loom::inline]]
static void accept_spans_body(Index mixed_inputs_value, Index width_value,
                              Index token_capacity_value,
                              Index packet_capacity, bool compact,
                              Bytes epoch, Bytes inputs, Bytes predictions,
                              Bytes committed, Bytes replay, Bytes results) {
  Index mixed_inputs = mixed_inputs_value;
  Index width = width_value;
  Index token_capacity = token_capacity_value;
  loom::assume(loom::predicate::range(mixed_inputs, 0, 1));
  loom::assume(loom::predicate::range(width, 1, 16));
  loom::assume(loom::predicate::range(token_capacity, 1, 2147483647));
  loom::assume(loom::predicate::range(packet_capacity, 2, 2147483646));

  Offset origin{0};
  Offset descriptor_origin{12};
  Offset options_origin = qwen38_packet_options_origin(packet_capacity);
  Offset eos_origin = qwen38_packet_eos_origin(packet_capacity);
  Offset result_origin = qwen38_feedback_records_origin();
  auto epoch_i32 = loom::buffer::cast<const int>(epoch);
  auto header = loom::buffer::view<3>(epoch_i32, origin, {});
  auto descriptors = loom::buffer::view<loom::type::dynamic, 6>(
      epoch_i32, descriptor_origin, loom::type::indices{packet_capacity});
  auto options = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, options_origin, loom::type::indices{packet_capacity});
  auto eos_view = loom::buffer::view<1>(epoch_i32, eos_origin, {});
  int eos = loom::view::load(eos_view, Index{0});
  auto pred_i32 = loom::buffer::cast<const int>(predictions);
  auto selected = loom::buffer::view<loom::type::dynamic>(
      pred_i32, origin, loom::type::indices{packet_capacity});
  auto results_i32 = loom::buffer::cast<int>(results);
  auto committed_i32 = loom::buffer::cast<int>(committed);
  auto replay_i32 = loom::buffer::cast<int>(replay);
  auto accepted_header = loom::buffer::view<3>(committed_i32, origin, {});
  auto accepted = loom::buffer::view<loom::type::dynamic, 6>(
      committed_i32, descriptor_origin, loom::type::indices{packet_capacity});
  auto replay_header = loom::buffer::view<3>(replay_i32, origin, {});
  auto replayed = loom::buffer::view<loom::type::dynamic, 6>(
      replay_i32, descriptor_origin, loom::type::indices{packet_capacity});

  int total = loom::view::load(header, Index{0});
  int span_word = loom::view::load(header, Index{1});
  Index span_value = loom::index::cast(span_word);
  loom::assume(loom::predicate::ge(span_value, 0) &&
               loom::predicate::lt(span_value, packet_capacity));
  Index spans = span_value;
  auto outputs = loom::buffer::view<loom::type::dynamic, 18>(
      results_i32, result_origin, loom::type::indices{packet_capacity});

  auto counts = loom::buffer::view<2>(results_i32, Offset{24}, {});
  loom::view::store(total, counts, Index{0});
  loom::view::store(span_word, counts, Index{1});
  loom::view::store(total, accepted_header, Index{0});
  loom::view::store(span_word, accepted_header, Index{1});
  loom::view::store(0, accepted_header, Index{2});

  auto width_counts = loom::buffer::view<16>(results_i32, Offset{64}, {});
  for (Index i = Index{0}; i < Index{16}; i = i + Index{1}) {
    loom::view::store(0, width_counts, i);
  }

  Index replay_count = Index{0};
  int known_inputs = 0;
  int maximum_context = 0;
  long long causal_pairs = 0;
  bool has_generated = false;

  for (Index span = Index{0}; span < spans; span = span + Index{1}) {
    int count_word = loom::view::load(descriptors, span, Index{0});
    int position = loom::view::load(descriptors, span, Index{1});
    int begin_word = loom::view::load(descriptors, span, Index{2});
    int row = loom::view::load(descriptors, span, Index{3});
    int source_position = loom::view::load(descriptors, span, Index{4});
    int selection_word = loom::view::load(descriptors, span, Index{5});
    int flag = loom::view::load(options, span, Index{0});
    bool speculative = flag != 0;
    bool is_generated = static_cast<unsigned int>(flag) >= 2u;
    has_generated = has_generated || is_generated;
    if (speculative) {
      Index bin = loom::index::cast(count_word) - Index{1};
      loom::assume(loom::predicate::range(bin, 0, 15));
      int current = loom::view::load(width_counts, bin);
      loom::view::store(current + 1, width_counts, bin);
    } else {
      known_inputs = known_inputs + count_word;
    }
    int context = position + count_word;
    if (static_cast<unsigned int>(context) >
        static_cast<unsigned int>(maximum_context)) {
      maximum_context = context;
    }
    long long queries = static_cast<long long>(
        static_cast<unsigned int>(count_word));
    long long prior_keys = static_cast<long long>(
        static_cast<unsigned int>(position));
    long long prefix_pairs = queries * prior_keys;
    long long query_end = queries + 1;
    long long triangle_twice = queries * query_end;
    long long triangle = triangle_twice / 2;
    long long span_pairs = prefix_pairs + triangle;
    causal_pairs = causal_pairs + span_pairs;

    Index begin = loom::index::cast(begin_word);
    Index selection = loom::index::cast(selection_word);

    for (Index token = Index{0}; token < Index{16}; token = token + Index{1}) {
      Index slot = token + Index{2};
      loom::view::store(0, outputs, span, slot);
    }

    int consumed_word;
    int emitted_word;
    if (speculative) {
      Index span_width_value = loom::index::cast(count_word);
      loom::assume(loom::predicate::range(span_width_value, 1, width));
      Index span_width = span_width_value;
      Index draft_count = span_width - Index{1};
      int limit_word = loom::view::load(options, span, Index{1});
      Index limit = loom::index::cast(limit_word);
      Index count = Index{0};
      bool live = true;
      for (Index token = Index{0}; token < span_width;
           token = token + Index{1}) {
        bool credited = loom::index::ult(token, limit);
        bool emit = live && credited;
        if (emit) {
          Index prediction_value = selection + token;
          loom::assume(loom::predicate::ge(prediction_value, 0) &&
                       loom::predicate::lt(prediction_value, packet_capacity));
          int prediction = loom::view::load(selected, prediction_value);
          Index slot = token + Index{2};
          loom::view::store(prediction, outputs, span, slot);
          count = count + Index{1};
          bool has_draft = loom::index::ult(token, draft_count);
          bool matches = false;
          if (has_draft) {
            Index relative = token + Index{1};
            Index candidate_value = begin + relative;
            loom::assume(loom::predicate::ge(candidate_value, 0) &&
                         loom::predicate::lt(candidate_value, token_capacity));
            int candidate = qwen38_input_token(mixed_inputs, token_capacity,
                                               inputs, candidate_value);
            matches = prediction == candidate;
          }
          bool not_eos = prediction != eos;
          live = matches && not_eos;
        } else {
          live = false;
        }
      }
      consumed_word = loom::index::cast<int>(count);
      emitted_word = consumed_word;
    } else {
      bool has_output = selection_word >= 0;
      if (has_output) {
        loom::assume(loom::predicate::ge(selection, 0) &&
                     loom::predicate::lt(selection, packet_capacity));
        int prediction = loom::view::load(selected, selection);
        loom::view::store(prediction, outputs, span, Index{2});
        emitted_word = 1;
      } else {
        emitted_word = 0;
      }
      consumed_word = count_word;
    }
    loom::view::store(consumed_word, outputs, span, Index{0});
    int candidates = count_word - 1;
    int proposed = speculative ? candidates : 0;
    int counts_word = qwen38_feedback_counts(emitted_word, proposed);
    loom::view::store(counts_word, outputs, span, Index{1});
    loom::view::store(consumed_word, accepted, span, Index{0});
    loom::view::store(position, accepted, span, Index{1});
    loom::view::store(begin_word, accepted, span, Index{2});
    loom::view::store(row, accepted, span, Index{3});
    loom::view::store(source_position, accepted, span, Index{4});
    loom::view::store(-1, accepted, span, Index{5});
    if (speculative) {
      loom::assume(loom::predicate::ge(replay_count, 0) &&
                   loom::predicate::lt(replay_count, packet_capacity));
      loom::view::store(consumed_word, replayed, replay_count, Index{0});
      loom::view::store(position, replayed, replay_count, Index{1});
      int capture_begin = compact ? selection_word : begin_word;
      loom::view::store(capture_begin, replayed, replay_count, Index{2});
      loom::view::store(row, replayed, replay_count, Index{3});
      loom::view::store(source_position, replayed, replay_count, Index{4});
      loom::view::store(begin_word, replayed, replay_count, Index{5});
      replay_count = replay_count + Index{1};
    }
  }

  auto context_counts = loom::buffer::view<2>(results_i32, Offset{128}, {});
  loom::view::store(known_inputs, context_counts, Index{0});
  loom::view::store(maximum_context, context_counts, Index{1});
  auto pair_view = loom::buffer::view<1>(loom::buffer::cast<long long>(results),
                                         Offset{136}, {});
  loom::view::store(causal_pairs, pair_view, Index{0});
  auto shape = loom::buffer::view<1>(results_i32, Offset{144}, {});
  loom::view::store(loom::index::cast<int>(token_capacity), shape, Index{0});
  if (!has_generated) {
    auto proposal_steps = loom::buffer::view<1>(results_i32, Offset{32}, {});
    loom::view::store(0, proposal_steps, Index{0});
  }
  int replay_word = loom::index::cast<int>(replay_count);
  int selected_count = loom::view::load(header, Index{2});
  int capture_count = compact ? selected_count : total;
  loom::view::store(capture_count, replay_header, Index{0});
  loom::view::store(replay_word, replay_header, Index{1});
  loom::view::store(0, replay_header, Index{2});
}

static loom::kernel::configuration configure_accept() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_accept), loom::symbol("qwen38_accept_spans")]]
void qwen38_accept_spans(Index mixed_inputs_value, Index width_value,
                         Index token_capacity_value, Index packet_capacity,
                         bool compact, Bytes epoch, Bytes inputs,
                         Bytes predictions, Bytes committed, Bytes replay,
                         Bytes results) {
  accept_spans_body(mixed_inputs_value, width_value, token_capacity_value,
                    packet_capacity, compact, epoch, inputs, predictions,
                    committed, replay, results);
}


[[loom::command_program, loom::symbol("qwen38_accept_spans_command")]]
void qwen38_accept_spans_command(Index mixed_inputs, Index width,
                                 Index token_capacity, Index packet_capacity,
                                 bool compact, [[loom::launch]] Bytes epoch,
                                 Bytes inputs, Bytes predictions,
                                 Bytes committed, Bytes replay,
                                 Bytes results) {
  loom::kernel::launch<qwen38_accept_spans>(
      mixed_inputs, width, token_capacity, packet_capacity, compact, epoch,
      inputs, predictions, committed, replay, results);
}
// --- Continuation dispatch -------------------------------------------------

static loom::kernel::configuration configure_continue() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_continue), loom::symbol("flash_next_continue")]]
void flash_next_continue_kernel(Bytes epoch, Bytes tokens, Bytes results) {
  Index mixed_inputs = runner_qwen38_mixed_inputs;
  Index context = flash_next_context_capacity;
  Index capacity = flash_next_epoch_capacity;
  Index feedback_capacity = qwen38_feedback_capacity;
  qwen38_continue_spans_verify(mixed_inputs, context, capacity,
                               feedback_capacity, epoch, tokens, results);
}
