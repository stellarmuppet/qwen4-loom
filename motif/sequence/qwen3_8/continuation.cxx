// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen queued continuation compaction. Capacity bounds the retained packet and
// ordinary input planes, independently of current epoch width. Feedback capacity
// bounds prepared request spans, independently of those token planes. Mixed
// records carry their own two input-plane capacities. Results contain two banks
// of eighteen-word records, with a 152-byte timing/work header before each bank.
// The second bank's first-owner tags follow its live records. Immutable queued
// plans and first results survive in-place compaction. Source-frontier scratch
// lives in the retained packet; no dynamic private allocation is required.

#include "../../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using Int32x4 = int __attribute__((ext_vector_type(4)));

void qwen38_continue_spans(Index mixed_inputs, Index context,
                           Index capacity_value,
                           Index feedback_capacity_value, Bytes epoch,
                           Bytes tokens, Bytes results) {
  loom::assume(loom::predicate::range(capacity_value, 2, 16777216) &&
               loom::predicate::multiple_of(capacity_value, 2));
  Index capacity = capacity_value;
  loom::assume(
      loom::predicate::range(feedback_capacity_value, 1, capacity));
  Index feedback_capacity = feedback_capacity_value;
  Offset origin{0};
  Offset descriptor_origin{12};
  Offset selection_origin = qwen38_packet_selection_origin(capacity);
  Offset options_origin = qwen38_packet_options_origin(capacity);
  Offset eos_origin = qwen38_packet_eos_origin(capacity);
  Offset plan_origin = qwen38_packet_bank_bytes(capacity);
  Offset plan_descriptors = plan_origin + descriptor_origin;
  Offset plan_options = plan_origin + options_origin;
  Offset indices_origin = qwen38_packet_indices_origin(capacity);
  Offset identity_origin = qwen38_packet_identity_origin(capacity);
  Offset sources_origin = qwen38_packet_sources_origin(capacity);
  // Ordinary IDs occupy two equal retained planes. Mixed input descriptors
  // point directly into their shared record array.
  Offset word_bytes{4};
  Offset queued_origin = loom::index::scale(capacity, word_bytes);
  Offset result_origin = qwen38_feedback_records_origin();
  Offset next_bank = qwen38_feedback_bank_bytes(feedback_capacity);
  Offset tags_origin = next_bank + next_bank;
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto tokens_i32 = loom::buffer::cast<int>(tokens);
  auto results_i32 = loom::buffer::cast<int>(results);
  auto header = loom::buffer::view<3>(epoch_i32, origin, {});
  auto spans = loom::buffer::view<loom::type::dynamic, 6>(
      epoch_i32, descriptor_origin, loom::type::indices{capacity});
  auto selections = loom::buffer::view<loom::type::dynamic>(
      epoch_i32, selection_origin, loom::type::indices{capacity});
  auto options = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, options_origin, loom::type::indices{capacity});
  auto terminal = loom::buffer::view<1>(epoch_i32, eos_origin, {});
  auto plan = loom::buffer::view<3>(epoch_i32, plan_origin, {});
  auto planned = loom::buffer::view<loom::type::dynamic, 6>(
      epoch_i32, plan_descriptors, loom::type::indices{capacity});
  auto credits = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, plan_options, loom::type::indices{capacity});
  auto indices = loom::buffer::view<loom::type::dynamic>(
      epoch_i32, indices_origin, loom::type::indices{capacity});
  auto identities = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, identity_origin, loom::type::indices{capacity});
  auto prior = loom::buffer::view<loom::type::dynamic, 18>(
      results_i32, result_origin, loom::type::indices{feedback_capacity});
  // This tail is temporary tag storage until compaction establishes the live
  // record count. It is disjoint from both record banks and first feedback.
  auto tags = loom::buffer::view<loom::type::dynamic>(
      results_i32, tags_origin, loom::type::indices{feedback_capacity});
  Index c0{0};
  Index c1{1};
  Index c4{4};
  Index max_index{16777215};
  int c0_2 = 0;
  int c1_2 = 1;
  int none = -1;
  Int32x4 zero4 = Int32x4{0, 0, 0, 0};
  bool mixed = mixed_inputs != c0;
  Index next_capacity = capacity;
  if (mixed) {
    int next_word = loom::view::load(plan, Index{0});
    Index next_value = loom::index::cast(next_word);
    loom::assume(loom::predicate::range(next_value, 1, capacity));
    next_capacity = next_value;
  }
  loom::assume(loom::predicate::range(next_capacity, 1, 16777216));
  Index next_last = next_capacity - c1;
  Index store_limit =
      loom::index::min(next_capacity - c1, max_index);
  auto inputs = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, origin, loom::type::indices{next_capacity});
  auto queued = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, queued_origin, loom::type::indices{next_capacity});
  Index token_length = loom::index::cast(loom::buffer::length(tokens));
  Index record_length{32};
  Index record_capacity = token_length / record_length;
  auto records = loom::buffer::view<loom::type::dynamic, 8>(
      tokens_i32, origin, loom::type::indices{record_capacity});
  // Snapshot accepted source frontiers before in-place record and descriptor
  // compaction. Ordinary inputs do not access this scratch.
  auto source_positions = loom::buffer::view<loom::type::dynamic>(
      epoch_i32, sources_origin, loom::type::indices{capacity});
  if (mixed) {
    int first_count_word = loom::view::load(header, Index{1});
    Index first_count_value = loom::index::cast(first_count_word);
    loom::assume(
        loom::predicate::range(first_count_value, 1, feedback_capacity));
    Index first_count = first_count_value;
    for (Index i = c0; i < first_count; i = i + c1) {
      int begin_word = loom::view::load(spans, i, Index{2});
      int consumed_word = loom::view::load(prior, i, Index{0});
      int end_word = begin_word + consumed_word;
      int last_word = end_word - c1_2;
      Index last_value = loom::index::cast(last_word);
      loom::assume(loom::predicate::ge(last_value, 0) &&
                   loom::predicate::lt(last_value, capacity) &&
                   loom::predicate::lt(last_value, record_capacity));
      int source = loom::view::load(records, last_value, Index{5});
      loom::view::store(source, source_positions, i);
    }
  } else {
    Index packet_count = next_capacity / c4;
    Index packet_end = packet_count * c4;
    auto input_packets = loom::buffer::view<loom::type::dynamic, 4>(
        tokens_i32, origin, loom::type::indices{packet_count});
    for (Index packet = c0; packet < packet_count; packet = packet + c1) {
      loom::vector::store(zero4, input_packets,
                          loom::type::indices{packet, Index{0}});
    }
    for (Index i = packet_end; i < next_capacity; i = i + c1) {
      loom::view::store(c0_2, inputs, i);
    }
  }
  int eos = loom::view::load(terminal, Index{0});
  int context_word = loom::index::cast<int>(context);
  int count_word = loom::view::load(plan, Index{1});
  Index count_value = loom::index::cast(count_word);
  loom::assume(loom::predicate::range(count_value, 0, feedback_capacity));
  Index count = count_value;
  Index live = c0;
  Index begin = c0;
  Index selected = c0;
  for (Index span = c0; span < count; span = span + c1) {
    int tag = loom::view::load(indices, span);
    Index tag_value = loom::index::cast(tag);
    loom::assume(loom::predicate::ge(tag_value, 0) &&
                 loom::predicate::lt(tag_value, feedback_capacity));
    Index first = tag_value;
    int consumed = loom::view::load(prior, first, Index{0});
    int counts = loom::view::load(prior, first, Index{1});
    int emitted = qwen38_feedback_outputs(counts);
    int length_word = loom::view::load(planned, span, Index{0});
    int position = loom::view::load(planned, span, Index{1});
    int source_word = loom::view::load(planned, span, Index{2});
    int row = loom::view::load(planned, span, Index{3});
    int source_position = loom::view::load(planned, span, Index{4});
    int selection = loom::view::load(planned, span, Index{5});
    int flag = loom::view::load(credits, span, Index{0});
    int credit = loom::view::load(credits, span, Index{1});
    bool speculative = flag != c0_2;
    int advanced = position + consumed;
    int advanced_source;
    if (mixed) {
      advanced_source =
          loom::view::load(source_positions, first);
    } else {
      advanced_source = source_position + consumed;
    }
    int remaining = credit - emitted;
    bool continues = true;
    int prediction = c0_2;
    if (speculative) {
      int last_word = emitted + c1_2;
      Index last_value = loom::index::cast(last_word);
      loom::assume(loom::predicate::range(last_value, 2, 17));
      prediction = loom::view::load(prior, first, last_value);
      int extent = advanced + length_word;
      bool fits = static_cast<unsigned>(extent) <=
                  static_cast<unsigned>(context_word);
      // A final single output uses ordinary decode. Admission reserves the
      // speculative high-water only while at least two outputs remain.
      bool credited = remaining > c1_2;
      bool not_eos = prediction != eos;
      bool ready = fits && credited;
      continues = ready && not_eos;
    }
    if (continues) {
      loom::assume(loom::predicate::ge(live, 0) &&
                   loom::predicate::lt(live, feedback_capacity));
      Index slot = live;
      int begin_word = loom::index::cast<int>(begin);
      bool has_output = selection >= c0_2;
      int selected_word = loom::index::cast<int>(selected);
      int output = has_output ? selected_word : none;
      Index length_value = loom::index::cast(length_word);
      loom::assume(loom::predicate::range(length_value, 1, next_capacity));
      Index length = length_value;
      loom::view::store(length_word, spans, slot, Index{0});
      loom::view::store(advanced, spans, slot, Index{1});
      loom::view::store(begin_word, spans, slot, Index{2});
      loom::view::store(row, spans, slot, Index{3});
      loom::view::store(advanced_source, spans, slot, Index{4});
      loom::view::store(output, spans, slot, Index{5});
      loom::view::store(flag, options, slot, Index{0});
      loom::view::store(remaining, options, slot, Index{1});
      loom::view::store(tag, tags, slot);
      if (speculative) {
        loom::assume(loom::predicate::ge(begin, 0) &&
                     loom::predicate::lt(begin, next_capacity));
        Index anchor = begin;
        if (mixed) {
          for (Index token = c0; token < length; token = token + c1) {
            Index target_value = begin + token;
            loom::assume(loom::predicate::ge(target_value, 0) &&
                         loom::predicate::lt(target_value, next_capacity) &&
                         loom::predicate::lt(target_value, record_capacity));
            Index target = target_value;
            int relative = loom::index::cast<int>(token);
            int position_value = advanced_source + relative;
            int following = position_value + c1_2;
            bool first_token = token == c0;
            int id = first_token ? prediction : c0_2;
            loom::view::store(id, records, target, Index{0});
            loom::view::store(c0_2, records, target, Index{1});
            loom::view::store(position_value, records, target, Index{2});
            loom::view::store(position_value, records, target, Index{3});
            loom::view::store(position_value, records, target, Index{4});
            loom::view::store(following, records, target, Index{5});
            loom::view::store(c0_2, records, target, Index{6});
            loom::view::store(c0_2, records, target, Index{7});
          }
        } else {
          loom::view::store(prediction, inputs, anchor);
        }
      } else {
        Index source = loom::index::cast(source_word);
        for (Index token = c0; token < length; token = token + c1) {
          Index source_value = source + token;
          Index target_value = begin + token;
          loom::assume(loom::predicate::ge(target_value, 0) &&
                       loom::predicate::lt(target_value, next_capacity));
          Index target = target_value;
          if (mixed) {
            loom::assume(loom::predicate::ge(source_value, 0) &&
                         loom::predicate::lt(source_value, record_capacity));
            Index queued_index = source_value;
            loom::assume(loom::predicate::lt(target, record_capacity));
            Index target_record = target;
            Int32x4 low =
                loom::vector::load<Int32x4>(
                    records, loom::type::indices{queued_index, Index{0}});
            Int32x4 high =
                loom::vector::load<Int32x4>(
                    records, loom::type::indices{queued_index, Index{4}});
            loom::vector::store(
                low, records, loom::type::indices{target_record, Index{0}});
            loom::vector::store(
                high, records, loom::type::indices{target_record, Index{4}});
          } else {
            loom::assume(loom::predicate::range(source_value, 0, next_last));
            loom::assume(loom::predicate::range(target_value, 0, store_limit));
            Offset source_byte =
                queued_origin + loom::index::scale(source_value, word_bytes);
            Offset target_byte =
                loom::index::scale(target_value, word_bytes);
            auto tokens_read =
                loom::buffer::cast<const unsigned char>(tokens);
            loom::buffer::copy(tokens_read, source_byte, tokens, target_byte,
                               word_bytes);
          }
        }
      }
      Index selection_count = c0;
      if (has_output) {
        selection_count = speculative ? length : c1;
        Index end = begin + length;
        Index selection_begin = end - selection_count;
        for (Index token = c0; token < selection_count; token = token + c1) {
          Index selection_value = selected + token;
          loom::assume(loom::predicate::ge(selection_value, 0) &&
                       loom::predicate::lt(selection_value, capacity));
          Index selection_index = selection_value;
          Index selected_token = selection_begin + token;
          int word = loom::index::cast<int>(selected_token);
          loom::view::store(word, selections, selection_index);
          Index relative = selected_token - begin;
          int relative_word = loom::index::cast<int>(relative);
          int input_position = advanced + relative_word;
          int target_position = input_position + c1_2;
          loom::view::store(tag, identities, selection_index, Index{0});
          loom::view::store(target_position, identities, selection_index,
                            Index{1});
        }
      }
      live = slot + c1;
      begin = begin + length;
      selected = selected + selection_count;
    }
  }
  if (mixed) {
    for (Index i = begin; i < next_capacity; i = i + c1) {
      loom::assume(loom::predicate::ge(i, 0) &&
                   loom::predicate::lt(i, next_capacity) &&
                   loom::predicate::lt(i, record_capacity));
      Index record = i;
      loom::vector::store(zero4, records,
                          loom::type::indices{record, Index{0}});
      loom::vector::store(zero4, records,
                          loom::type::indices{record, Index{4}});
    }
  }
  // Acceptance writes every live record and publishes this same span count.
  // Pack tags directly after those records; unused feedback remains untouched.
  // The destination is at or below the temporary tail, so forward movement is
  // valid even when the two tag ranges overlap.
  loom::assume(loom::predicate::range(live, 0, feedback_capacity) &&
               loom::predicate::le(live, count));
  Index live_extent = live;
  Offset live_bank_bytes = qwen38_feedback_bank_bytes(live_extent);
  Offset live_tags_origin = next_bank + live_bank_bytes;
  auto live_tags = loom::buffer::view<loom::type::dynamic>(
      results_i32, live_tags_origin, loom::type::indices{live_extent});
  for (Index i = c0; i < live_extent; i = i + c1) {
    int tag = loom::view::load(tags, i);
    loom::view::store(tag, live_tags, i);
  }
  int total_word = loom::index::cast<int>(begin);
  int live_word = loom::index::cast<int>(live);
  int output_word = loom::index::cast<int>(selected);
  loom::view::store(total_word, header, Index{0});
  loom::view::store(live_word, header, Index{1});
  loom::view::store(output_word, header, Index{2});
}
