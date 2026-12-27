// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_matrix.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Cohort attention entry point. Each query head is one workgroup; y workers
// stride over the live cohort groups. Each nonempty cohort resolves its cache
// origin, page map, and descriptor union once.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

void qsa_cohort_attention_apply(Offset key_origin, Offset value_origin,
                                Bytes epoch, Bytes rows, Bytes queries,
                                Bytes gates, Bytes arena, Bytes cohorts,
                                Bytes output) {
  Index tokens = flash_next_token_count;
  Index capacity = flash_next_context_capacity;
  Index pool = flash_next_pool_capacity;
  Index group_count = qsa_cohort_extent(epoch);
  Index query_head = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index first_group = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index group_stride = static_cast<Index>(loom::kernel::workgroup::count.y);
  QwenDimensions dims = qwen_dimensions();
  Index heads = dims.query_heads;
  loom::assume(loom::predicate::ge(query_head, 0) &&
               loom::predicate::lt(query_head, heads));
  Index c0{0};
  Index c1{1};
  for (Index group = first_group; group < group_count;
       group = group + group_stride) {
    QsaCohortViews views = qsa_cohort_views(cohorts, group);
    auto header = views.header;
    auto descriptors = views.records;
    int count_word = loom::view::load(header, Index{3});
    int c0_word = 0;
    bool active = count_word != c0_word;
    if (active) {
      Index count_value = loom::index::cast(count_word);
      Index count = count_value;
      loom::assume(loom::predicate::range(count, 4, 2052));
      loom::assume(loom::predicate::multiple_of(count, 4));
      int begin_word = loom::view::load(header, Index{0});
      int length_word = loom::view::load(header, Index{1});
      int row_word = loom::view::load(header, Index{2});
      Index begin_value = loom::index::cast(begin_word);
      Index begin = begin_value;
      loom::assume(loom::predicate::range(begin, 0, 32767));
      loom::assume(loom::predicate::lt(begin, tokens));
      Index length_value = loom::index::cast(length_word);
      Index length = length_value;
      loom::assume(loom::predicate::range(length, 1, 4));
      Index row_value = loom::index::cast(row_word);
      Index resident_row = row_value;
      loom::assume(loom::predicate::range(resident_row, 0, 2147483647));
      Offset key_base =
          qsa_flash_next_cache_origin(rows, resident_row, key_origin);
      Offset value_base =
          qsa_flash_next_cache_origin(rows, resident_row, value_origin);
      Offset map_origin = qwen38_row_kv_map_origin(rows, resident_row);
      qsa_matrix_apply_query_head(tokens, heads, query_head, begin, length,
                                  count, descriptors, capacity, pool, rows,
                                  map_origin, arena, key_base, value_base,
                                  queries, gates, output);
    }
  }
  (void)c0;
  (void)c1;
}

static loom::kernel::configuration configure_cohort_attention(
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

[[loom::kernel(configure_cohort_attention),
  loom::symbol("qsa_cohort_attention")]]
void qsa_cohort_attention(Offset key_origin, Offset value_origin, Bytes epoch,
                          Bytes rows, Bytes queries, Bytes gates, Bytes arena,
                          Bytes cohorts, Bytes output) {
  qsa_cohort_attention_apply(key_origin, value_origin, epoch, rows, queries,
                             gates, arena, cohorts, output);
}
