// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Compact set-associative directory for one immutable source and serialized
// cohorts. Entries hold a 32-bit generation, pending bit, and key plus one.
// Translated from the Qwen4 preview motif/cache/cohort.loom
// (Copyright 2026 AMD ROCm Software, MIT).

#include "cache.h"

#include <loomcxx/atomic.h>
#include <loomcxx/kernel.h>

[[loom::inline, loom::symbol("cohort_cache_reserve")]]
CohortReserveResult cohort_cache_reserve(Index capacity, Index ways,
                                         FileRowTags tags, long long generation,
                                         int row_word) {
  Index c0{0};
  Index c1{1};
  Index sets = capacity / ways;
  Index rounds = ways + c1;
  unsigned long long generation_bits =
      static_cast<unsigned long long>(generation) << 32;
  const unsigned long long key_mask = 2147483647ULL;
  const unsigned long long pending_bit = 2147483648ULL;
  const int hash_factor = static_cast<int>(0x9e3779b1u);
  Index set_mask_value = sets - c1;
  int set_mask = loom::index::cast<int>(set_mask_value);
  unsigned int row_word_u = static_cast<unsigned int>(row_word);
  unsigned long long row =
      static_cast<unsigned long long>(row_word_u);
  unsigned long long key = row + 1ULL;
  int hash = static_cast<int>(row_word_u * static_cast<unsigned int>(hash_factor));
  int set_word = hash & set_mask;
  Index set_value = loom::index::cast(set_word);
  loom::assume(loom::predicate::range(set_value, 0, set_mask_value));
  Index set = set_value;
  Index base = set * ways;
  Index slot = capacity;
  bool read = true;
  bool done = false;
  for (Index round = c0; round < rounds; round = round + c1) {
    if (!done) {
      Index match = capacity;
      unsigned long long match_tag = 0ULL;
      Index victim = capacity;
      unsigned long long victim_tag = 0ULL;
      unsigned long long age = static_cast<unsigned long long>(generation);
      for (Index way = c0; way < ways; way = way + c1) {
        Index index = base + way;
        unsigned long long tag = loom::view::load(tags, index);
        unsigned long long tag_generation = tag >> 32;
        unsigned long long tag_key = tag & key_mask;
        unsigned long long pending = tag & pending_bit;
        bool ready = pending == 0ULL;
        bool current =
            tag_generation == static_cast<unsigned long long>(generation);
        bool valid = ready || current;
        bool equal = tag_key == key;
        bool hit = equal && valid;
        if (hit) {
          match = index;
          match_tag = tag;
        }
        bool older = tag_generation < age;
        if (older) {
          victim = index;
          victim_tag = tag;
          age = tag_generation;
        }
      }
      bool hit = loom::index::ult(match, capacity);
      Index selected = hit ? match : victim;
      unsigned long long expected = hit ? match_tag : victim_tag;
      bool available = loom::index::ult(selected, capacity);
      if (available) {
        loom::assume(loom::predicate::range(selected, 0, capacity));
        loom::assume(loom::predicate::lt(selected, capacity));
        unsigned long long expected_generation = expected >> 32;
        bool already_claimed =
            expected_generation == static_cast<unsigned long long>(generation);
        bool miss = !hit;
        unsigned long long status = miss ? pending_bit : 0ULL;
        unsigned long long tag_key = key | status;
        unsigned long long desired = generation_bits | tag_key;
        bool accepted;
        if (already_claimed) {
          accepted = true;
        } else {
          unsigned long long observed = loom::view::load(tags, selected);
          accepted = observed == expected;
          if (accepted) {
            loom::view::store(desired, tags, selected);
          }
        }
        if (accepted) {
          slot = selected;
          read = miss;
          done = true;
        }
      } else {
        slot = capacity;
        read = true;
        done = true;
      }
    }
  }
  return {slot, read};
}

[[loom::inline, loom::symbol("cohort_cache_publish")]]
void cohort_cache_publish(Index capacity, FileRowTags tags, Index slot) {
  (void)capacity;
  const unsigned long long ready_mask = 0xFFFFFFFF7FFFFFFFULL;
  unsigned long long tag = loom::view::load(tags, slot);
  unsigned long long ready = tag & ready_mask;
  loom::view::store(ready, tags, slot);
}

[[loom::inline, loom::symbol("cohort_cache_begin")]]
long long cohort_cache_begin(Index capacity, FileRowTags directory,
                             long long previous) {
  // Portable single-invocation workgroups require no inter-lane barrier here;
  // the rollover clear runs sequentially before the generation is published.
  const long long limit = 4294967295LL;
  bool rollover = previous == limit;
  if (rollover) {
    for (Index slot = Index{0}; slot < capacity; slot = slot + Index{1}) {
      loom::assume(loom::predicate::range(slot, 0, capacity));
      loom::view::store(0ULL, directory, slot);
    }
  }
  long long next = previous + 1LL;
  long long generation = rollover ? 1LL : next;
  return generation;
}
