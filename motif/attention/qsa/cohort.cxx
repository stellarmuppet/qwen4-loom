// Ported from the Qwen4 Loom preview motif/attention/qsa/cohort.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Sparse query cohort records: a sorted union of up to four queries' selected
// four-token panels with per-query membership counts.

#include "qsa.h"

[[loom::pure, loom::symbol("qsa.cohort.bytes")]] Offset qsa_cohort_bytes() {
  return Offset{8224};
}

[[loom::pure, loom::symbol("qsa.cohort.views")]] QsaCohortViews
qsa_cohort_views(Bytes cohorts, Index group) {
  Offset stride = qsa_cohort_bytes();
  Offset base = loom::index::scale(group, stride);
  Offset origin = base + Offset{16};
  auto cohorts_i32 = loom::buffer::cast<int>(cohorts);
  QsaStatic4View header = loom::buffer::view<4>(cohorts_i32, base, {});
  QsaStatic2052View records =
      loom::buffer::view<2052>(cohorts_i32, origin, {});
  return {header, records};
}

[[loom::pure, loom::symbol("qsa.cohort.id")]] int qsa_cohort_id(int record) {
  unsigned int record_u = static_cast<unsigned int>(record);
  unsigned int mask = 262143u;
  return static_cast<int>(record_u & mask);
}

[[loom::pure, loom::symbol("qsa.cohort.record")]] int qsa_cohort_record(
    int id, int count0, int count1, int count2, int count3) {
  unsigned int c0 = static_cast<unsigned int>(count0);
  unsigned int c1 = static_cast<unsigned int>(count1);
  unsigned int c2 = static_cast<unsigned int>(count2);
  unsigned int c3 = static_cast<unsigned int>(count3);
  unsigned int maximum01 = c0 > c1 ? c0 : c1;
  unsigned int maximum23 = c2 > c3 ? c2 : c3;
  unsigned int count = maximum01 > maximum23 ? maximum01 : maximum23;
  unsigned int last = count - 1u;
  unsigned int bits0 = c0 << 18u;
  unsigned int bits1 = c1 << 21u;
  unsigned int bits2 = c2 << 24u;
  unsigned int bits3 = c3 << 27u;
  unsigned int last_bits = last << 30u;
  unsigned int bits01 = bits0 | bits1;
  unsigned int bits23 = bits2 | bits3;
  unsigned int counts = bits01 | bits23;
  unsigned int identity =
      static_cast<unsigned int>(id) | last_bits;
  return static_cast<int>(identity | counts);
}

[[loom::pure, loom::symbol("qsa.cohort.visible")]] bool qsa_cohort_visible(
    int record, Index member) {
  unsigned int index = static_cast<unsigned int>(loom::index::cast<int>(member));
  unsigned int minimum = index << 30u;
  unsigned int record_u = static_cast<unsigned int>(record);
  return record_u > minimum;
}

[[loom::pure, loom::symbol("qsa.cohort.members")]] QsaMask4
qsa_cohort_members(int record) {
  QsaUInt4Vector records = loom::vector::splat<QsaUInt4Vector>(
      loom::type::indices<0>{}, static_cast<unsigned int>(record));
  QsaUInt4Vector indices = loom::vector::iota<QsaUInt4Vector>(0u, 1u);
  QsaUInt4Vector shifts =
      loom::vector::splat<QsaUInt4Vector>(loom::type::indices<0>{}, 30u);
  QsaUInt4Vector minimum = indices << shifts;
  return loom::vector::cmpi::ugt<QsaMask4>(records, minimum);
}

[[loom::pure, loom::symbol("qsa.cohort.score_mask")]] QsaMask8
qsa_cohort_score_mask(QsaUInt4Vector records, Index query, Index parity) {
  Index start{18};
  Index stride{3};
  Index base = loom::index::madd(query, stride, start);
  unsigned int word = loom::index::cast<unsigned int>(base);
  QsaUInt4Vector shifts =
      loom::vector::splat<QsaUInt4Vector>(loom::type::indices<0>{}, word);
  QsaUInt4Vector mask =
      loom::vector::splat<QsaUInt4Vector>(loom::type::indices<0>{}, 7u);
  QsaUInt4Vector fields = records >> shifts;
  QsaUInt4Vector counts = fields & mask;
  unsigned int first = loom::index::cast<unsigned int>(parity);
  unsigned int next = first + 2u;
  QsaUInt4Vector even_members =
      loom::vector::splat<QsaUInt4Vector>(loom::type::indices<0>{}, first);
  QsaUInt4Vector odd_members =
      loom::vector::splat<QsaUInt4Vector>(loom::type::indices<0>{}, next);
  QsaMask4 even = loom::vector::cmpi::ugt<QsaMask4>(counts, even_members);
  QsaMask4 odd = loom::vector::cmpi::ugt<QsaMask4>(counts, odd_members);
  return loom::vector::interleave<0, QsaMask8>(even, odd);
}

[[loom::inline]] Index qsa_cohort_capacity() {
  Index tokens = flash_next_token_count;
  Index spans = flash_next_span_capacity;
  Index c1{1};
  Index c3{3};
  Index c4{4};
  Index rounded = tokens + c3;
  Index groups = rounded / c4;
  Index slack = spans - c1;
  return groups + slack;
}

[[loom::readonly, loom::inline]] Index qsa_cohort_extent(Bytes epoch) {
  Offset origin{0};
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto header = loom::buffer::view<3>(epoch_i32, origin, {});
  int token_word = loom::view::load(header, Index{0});
  int span_word = loom::view::load(header, Index{1});
  Index token_value = loom::index::cast(token_word);
  Index span_value = loom::index::cast(span_word);
  Index tokens = token_value;
  loom::assume(loom::predicate::range(tokens, 0, 32768));
  Index spans = span_value;
  loom::assume(loom::predicate::ge(spans, 0));
  loom::assume(loom::predicate::le(spans, tokens));
  Index rounded = loom::index::madd(spans, Index{3}, tokens);
  return rounded / Index{4};
}

QsaCohortBinding qsa_cohort_binding(Bytes epoch, Index group) {
  Index tokens = flash_next_token_count;
  Index spans = flash_next_span_capacity;
  Offset origin{0};
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto header = loom::buffer::view<3>(epoch_i32, origin, {});
  int span_word = loom::view::load(header, Index{1});
  Index span_value = loom::index::cast(span_word);
  Index span_count = span_value;
  loom::assume(loom::predicate::range(span_count, 0, spans));
  Index begin{0};
  Index length{0};
  Index row{0};
  Index position{0};
  Index left = group;
  bool found = false;
  for (Index span = Index{0}; span < span_count; span = span + Index{1}) {
    Offset relative = loom::index::scale(span, Offset{24});
    Offset record_origin = Offset{12} + relative;
    auto record = loom::buffer::view<6>(epoch_i32, record_origin, {});
    int length_word = loom::view::load(record, Index{0});
    int position_word = loom::view::load(record, Index{1});
    int begin_word = loom::view::load(record, Index{2});
    int row_word = loom::view::load(record, Index{3});
    Index length_value = loom::index::cast(length_word);
    Index span_length = length_value;
    loom::assume(loom::predicate::range(span_length, 1, tokens));
    Index groups = (span_length + Index{3}) / Index{4};
    if (!found) {
      if (loom::index::ult(left, groups)) {
        Index relative_query = left * Index{4};
        Index unbounded_begin = loom::index::cast(begin_word);
        Index begin_value = unbounded_begin + relative_query;
        Index begin_candidate = begin_value;
        loom::assume(loom::predicate::range(begin_candidate, 0, 32767));
        loom::assume(loom::predicate::lt(begin_candidate, tokens));
        Index remaining = span_length - relative_query;
        bool partial = loom::index::ult(remaining, Index{4});
        Index count_value = partial ? remaining : Index{4};
        Index count = count_value;
        loom::assume(loom::predicate::range(count, 1, 4));
        Index row_value = loom::index::cast(row_word);
        Index row_candidate = row_value;
        loom::assume(loom::predicate::range(row_candidate, 0, 2147483647));
        Index first = loom::index::cast(position_word);
        Index position_candidate = first + relative_query;
        begin = begin_candidate;
        length = count;
        row = row_candidate;
        position = position_candidate;
        found = true;
      } else {
        left = left - groups;
      }
    }
  }
  return {begin, length, row, position};
}

[[loom::symbol("qsa.cohort.merge")]] void qsa_cohort_merge(
    Index tokens, QsaIdsView ids, Index begin, Index query_count, Index row,
    Index position, Index group, Bytes cohorts) {
  QsaCohortViews views = qsa_cohort_views(cohorts, group);
  auto header = views.header;
  auto output = views.records;
  int begin_word = loom::index::cast<int>(begin);
  int count_word = loom::index::cast<int>(query_count);
  int row_word = loom::index::cast<int>(row);
  loom::view::store(begin_word, header, Index{0});
  loom::view::store(count_word, header, Index{1});
  loom::view::store(row_word, header, Index{2});
  if (loom::index::ugt(query_count, Index{0})) {
    auto* scratch = loom::buffer::alloca<loom::memory_space::private_, 16>(
        loom::type::offset{8272});
    Bytes scratch_bytes = loom::buffer::root(scratch);
    auto scratch_i32 = loom::buffer::cast<int>(scratch_bytes);
    Offset origin{0};
    auto lists = loom::buffer::view<4, 516>(scratch_i32, origin, {});
    auto lengths = loom::buffer::view<4>(scratch_i32, Offset{8256}, {});
    for (Index query = Index{0}; query < Index{4}; query = query + Index{1}) {
      Index length{0};
      bool live = loom::index::ult(query, query_count);
      if (live) {
        Index token_value = begin + query;
        Index token = token_value;
        loom::assume(loom::predicate::ge(token, 0));
        loom::assume(loom::predicate::lt(token, tokens));
        Index query_position = position + query;
        Index visible_value = query_position + Index{1};
        Index visible = visible_value;
        loom::assume(loom::predicate::range(visible, 1, 1048576));
        Index complete = visible / Index{4};
        bool sparse = loom::index::ugt(complete, Index{512});
        Index chosen_value = sparse ? Index{512} : complete;
        Index chosen = chosen_value;
        loom::assume(loom::predicate::range(chosen, 0, 512));
        Index tail = visible % Index{4};
        bool has_tail = loom::index::ugt(tail, Index{0});
        Index tail_slots = has_tail ? Index{1} : Index{0};
        length = chosen + tail_slots;
        for (Index slot = Index{0}; slot < length; slot = slot + Index{1}) {
          bool complete_block = loom::index::ult(slot, chosen);
          int block_word{0};
          int members_word{0};
          if (complete_block) {
            int id = loom::view::load(ids, token, slot);
            block_word = id;
            members_word = 4;
          } else {
            block_word = loom::index::cast<int>(complete);
            members_word = loom::index::cast<int>(tail);
          }
          unsigned int bits =
              static_cast<unsigned int>(members_word) << 18u;
          int record =
              static_cast<int>(static_cast<unsigned int>(block_word) | bits);
          loom::view::store(record, lists, query, slot);
        }
      }
      int word = loom::index::cast<int>(length);
      loom::view::store(word, lengths, query);
    }
    Index len0 = loom::index::cast(loom::view::load(lengths, Index{0}));
    Index len1 = loom::index::cast(loom::view::load(lengths, Index{1}));
    Index len2 = loom::index::cast(loom::view::load(lengths, Index{2}));
    Index len3 = loom::index::cast(loom::view::load(lengths, Index{3}));
    Index c0{0};
    Index c1{0};
    Index c2{0};
    Index c3{0};
    Index out_count{0};
    int sentinel = 262144;
    bool more = true;
    while (more) {
      int h0 = sentinel;
      if (loom::index::ult(c0, len0)) {
        Index slot_value = c0;
        Index slot = slot_value;
        loom::assume(loom::predicate::range(slot, 0, 511));
        int record = loom::view::load(lists, Index{0}, slot);
        h0 = qsa_cohort_id(record);
      }
      int h1 = sentinel;
      if (loom::index::ult(c1, len1)) {
        Index slot_value = c1;
        Index slot = slot_value;
        loom::assume(loom::predicate::range(slot, 0, 511));
        int record = loom::view::load(lists, Index{1}, slot);
        h1 = qsa_cohort_id(record);
      }
      int h2 = sentinel;
      if (loom::index::ult(c2, len2)) {
        Index slot_value = c2;
        Index slot = slot_value;
        loom::assume(loom::predicate::range(slot, 0, 511));
        int record = loom::view::load(lists, Index{2}, slot);
        h2 = qsa_cohort_id(record);
      }
      int h3 = sentinel;
      if (loom::index::ult(c3, len3)) {
        Index slot_value = c3;
        Index slot = slot_value;
        loom::assume(loom::predicate::range(slot, 0, 511));
        int record = loom::view::load(lists, Index{3}, slot);
        h3 = qsa_cohort_id(record);
      }
      int a = h0 < h1 ? h0 : h1;
      int b = h2 < h3 ? h2 : h3;
      int key = a < b ? a : b;
      if (key >= sentinel) {
        more = false;
      } else {
        int m0 = 0;
        int m1 = 0;
        int m2 = 0;
        int m3 = 0;
        if (loom::index::ult(c0, len0) && h0 == key) {
          Index slot_value = c0;
          Index slot = slot_value;
          loom::assume(loom::predicate::range(slot, 0, 511));
          int record = loom::view::load(lists, Index{0}, slot);
          m0 = static_cast<int>(static_cast<unsigned int>(record) >> 18u);
          c0 = c0 + Index{1};
        }
        if (loom::index::ult(c1, len1) && h1 == key) {
          Index slot_value = c1;
          Index slot = slot_value;
          loom::assume(loom::predicate::range(slot, 0, 511));
          int record = loom::view::load(lists, Index{1}, slot);
          m1 = static_cast<int>(static_cast<unsigned int>(record) >> 18u);
          c1 = c1 + Index{1};
        }
        if (loom::index::ult(c2, len2) && h2 == key) {
          Index slot_value = c2;
          Index slot = slot_value;
          loom::assume(loom::predicate::range(slot, 0, 511));
          int record = loom::view::load(lists, Index{2}, slot);
          m2 = static_cast<int>(static_cast<unsigned int>(record) >> 18u);
          c2 = c2 + Index{1};
        }
        if (loom::index::ult(c3, len3) && h3 == key) {
          Index slot_value = c3;
          Index slot = slot_value;
          loom::assume(loom::predicate::range(slot, 0, 511));
          int record = loom::view::load(lists, Index{3}, slot);
          m3 = static_cast<int>(static_cast<unsigned int>(record) >> 18u);
          c3 = c3 + Index{1};
        }
        int record = qsa_cohort_record(key, m0, m1, m2, m3);
        Index slot = out_count;
        loom::assume(loom::predicate::range(slot, 0, 2051));
        loom::view::store(record, output, slot);
        out_count = out_count + Index{1};
      }
    }
    Index rounded = out_count + Index{3};
    Index padded = (rounded / Index{4}) * Index{4};
    for (Index slot = out_count; slot < padded; slot = slot + Index{1}) {
      Index bound = slot;
      loom::assume(loom::predicate::range(bound, 0, 2051));
      loom::view::store(0, output, bound);
    }
    int padded_word = loom::index::cast<int>(padded);
    loom::view::store(padded_word, header, Index{3});
  } else {
    loom::view::store(0, header, Index{3});
  }
}
