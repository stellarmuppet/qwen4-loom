// Ported from the Qwen4 Loom preview motif/attention/qsa/selection.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Stable top-block selection. Unused slots are untouched; the dense path emits
// every causal block, and the sparse path keeps the highest 512 nonnegative F32
// score bit patterns with earlier logical blocks winning ties.

#include "qsa.h"

[[loom::pure, loom::symbol("qsa.select.threads")]] Index
qsa_select_threads(Index queries) {
  bool narrow = loom::index::ule(queries, Index{4});
  return narrow ? Index{1024} : Index{256};
}

[[loom::symbol("qsa.select")]] void qsa_select(Index blocks,
                                                QsaIntView scores, Index complete,
                                                QsaOutput512View output) {
  Index budget{512};
  bool sparse = loom::index::ugt(complete, budget);
  if (sparse) {
    unsigned int prefix = 0u;
    unsigned int remaining = 512u;
    unsigned int high_mask = 0u;
    for (int step = 0; step < 32; step = step + 1) {
      int bit = 31 - step;
      unsigned int bit_mask = static_cast<unsigned int>(1u) << bit;
      unsigned int count = 0u;
      for (Index i = Index{0}; i < complete; i = i + Index{1}) {
        Index index = i;
        loom::assume(loom::predicate::lt(index, blocks));
        int key_word = loom::view::load(scores, index);
        unsigned int key = static_cast<unsigned int>(key_word);
        bool match = (key & high_mask) == prefix;
        bool set = (key & bit_mask) != 0u;
        if (match && set) {
          count = count + 1u;
        }
      }
      if (remaining <= count) {
        prefix = prefix | bit_mask;
      } else {
        remaining = remaining - count;
      }
      high_mask = high_mask | bit_mask;
    }
    unsigned int ties_taken = 0u;
    unsigned int slot_count = 0u;
    for (Index i = Index{0}; i < complete; i = i + Index{1}) {
      Index index = i;
      loom::assume(loom::predicate::lt(index, blocks));
      int key_word = loom::view::load(scores, index);
      unsigned int key = static_cast<unsigned int>(key_word);
      bool above = key > prefix;
      bool tie = key == prefix;
      bool take_tie = tie && ties_taken < remaining;
      if (above || take_tie) {
        if (take_tie) {
          ties_taken = ties_taken + 1u;
        }
        Index slot_value = loom::index::cast(slot_count);
        Index slot = slot_value;
        loom::assume(loom::predicate::range(slot, 0, 511));
        int id = loom::index::cast<int>(index);
        loom::view::store(id, output, slot);
        slot_count = slot_count + 1u;
      }
    }
  } else {
    Index count = complete;
    loom::assume(loom::predicate::range(count, 0, 512));
    for (Index slot = Index{0}; slot < count; slot = slot + Index{1}) {
      int id = loom::index::cast<int>(slot);
      loom::view::store(id, output, slot);
    }
  }
}
