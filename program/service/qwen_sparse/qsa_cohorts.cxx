// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_cohorts.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Merge per-query selected blocks into resolved query cohorts.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

void qsa_merge_cohorts_apply(Bytes epoch, Bytes selected, Bytes cohorts) {
  Index tokens = flash_next_token_count;
  Offset origin{0};
  auto selected_i32 = loom::buffer::cast<int>(selected);
  QsaIdsView ids = loom::buffer::view<loom::type::dynamic, 512>(
      selected_i32, origin, loom::type::indices{tokens});
  Index count = qsa_cohort_extent(epoch);
  for (Index group = Index{0}; group < count; group = group + Index{1}) {
    QsaCohortBinding binding = qsa_cohort_binding(epoch, group);
    qsa_cohort_merge(tokens, ids, binding.begin, binding.length, binding.row,
                     binding.position, group, cohorts);
  }
}

static loom::kernel::configuration configure_merge_cohorts(
    Index cohort_tokens) {
  Index groups = loom::index::ugt(cohort_tokens, Index{0}) ? Index{1}
                                                            : Index{0};
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_merge_cohorts), loom::symbol("qsa_merge_cohorts")]]
void qsa_merge_cohorts(Bytes epoch, Bytes selected, Bytes cohorts) {
  qsa_merge_cohorts_apply(epoch, selected, cohorts);
}
