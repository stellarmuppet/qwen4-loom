// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// PLE file-row cache planning, publication, and generation begin kernels.
// Translated from the Qwen4 preview program/text/qwen_sparse/ple_cache.loom
// (Copyright 2026 AMD ROCm Software, MIT).

#include <loomcxx/numeric.h>
#include <loomcxx/target.h>

#include "../service.h"
#include "../../model/ple.h"
#include "../../../motif/cache/cache.h"

[[loom::symbol("qwen4_ple_cache_plan_body")]]
void qwen4_ple_cache_plan_body(Bytes header, Bytes row_ids, Bytes directory,
                               Bytes mapping, Bytes transfers) {
  Offset origin{0};
  const Index c1{1};
  Index threads{128};
  Index packet = qwen38_packet_capacity;
  Index heads{16};
  Index requests = packet * heads;
  PleCacheDimensions dims = qwen4_ple_cache_dimensions();
  Index capacity = dims.capacity;
  Index ways = dims.ways;
  PleCacheLayout layout = qwen_ple_cache_layout_shared(packet);
  Offset header_origin = layout.header;
  Offset directory_origin = layout.directory;
  Offset mapping_origin = layout.mapping;

  auto header_i64 = loom::buffer::cast<long long>(header);
  auto header_view = loom::buffer::view<2>(header_i64, header_origin, {});
  long long count_word = loom::view::load(header_view, Index{0});
  loom::assume(loom::predicate::range(count_word, 0LL, 524288LL));
  Index count_value = loom::index::cast(count_word);
  Index count = count_value;
  loom::assume(loom::predicate::range(count, 0, requests));
  long long generation = loom::view::load(header_view, Index{1});

  QwenPleRow row = loom::template_apply<qwen_ple_row>();
  Offset stride_bytes = row.row_bytes;
  int window_rows = row.window_rows;
  long long row_bytes = loom::offset::cast<long long>(stride_bytes);

  auto row_ids_i32 = loom::buffer::cast<int>(row_ids);
  auto ids = loom::buffer::view<loom::type::dynamic>(
      row_ids_i32, origin, loom::type::indices{requests});
  auto directory_u64 = loom::buffer::cast<unsigned long long>(directory);
  auto tags = loom::buffer::view<loom::type::dynamic>(
      directory_u64, directory_origin, loom::type::indices{capacity});
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto indices = loom::buffer::view<loom::type::dynamic>(
      mapping_i32, mapping_origin, loom::type::indices{requests});
  PleRequestLayout request_layout = qwen4_ple_request_layout(packet);
  Offset record_origin = request_layout.records;
  auto transfers_i64 = loom::buffer::cast<long long>(transfers);
  auto records = loom::buffer::view<loom::type::dynamic, 8>(
      transfers_i64, record_origin, loom::type::indices{requests});

  (void)threads;
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index last_request = requests - c1;
  for (Index request = first; request < count; request = request + stride) {
    loom::assume(loom::predicate::range(request, 0, last_request));
    int row_word = loom::view::load(ids, request);
    FileRowReserveResult reserved = file_row_reserve(
        capacity, ways, tags, generation, request, row_word, window_rows,
        row_bytes);
    loom::view::store(reserved.entry, indices, request);
    loom::view::store(reserved.file, records, request, Index{0});
    loom::view::store(reserved.destination, records, request, Index{1});
    loom::view::store(reserved.length, records, request, Index{2});
  }
}

[[loom::symbol("qwen4_ple_cache_publish_body")]]
void qwen4_ple_cache_publish_body(Bytes header, Bytes directory,
                                  Bytes mapping) {
  Offset origin{0};
  Index threads{128};
  Index packet = qwen38_packet_capacity;
  Index heads{16};
  Index requests = packet * heads;
  PleCacheDimensions dims = qwen4_ple_cache_dimensions();
  Index capacity = dims.capacity;
  PleCacheLayout layout = qwen_ple_cache_layout_shared(packet);
  Offset header_origin = layout.header;
  Offset directory_origin = layout.directory;
  Offset mapping_origin = layout.mapping;

  auto header_i64 = loom::buffer::cast<long long>(header);
  auto header_view = loom::buffer::view<2>(header_i64, header_origin, {});
  long long count_word = loom::view::load(header_view, Index{0});
  loom::assume(loom::predicate::range(count_word, 0LL, 524288LL));
  Index count_value = loom::index::cast(count_word);
  Index count = count_value;
  loom::assume(loom::predicate::range(count, 0, requests));

  auto directory_u64 = loom::buffer::cast<unsigned long long>(directory);
  auto tags = loom::buffer::view<loom::type::dynamic>(
      directory_u64, directory_origin, loom::type::indices{capacity});
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto indices = loom::buffer::view<loom::type::dynamic>(
      mapping_i32, mapping_origin, loom::type::indices{requests});

  (void)threads;
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index last_request = requests - Index{1};
  for (Index request = first; request < count; request = request + stride) {
    loom::assume(loom::predicate::range(request, 0, last_request));
    int entry = loom::view::load(indices, request);
    file_row_publish(capacity, tags, entry);
  }
}

[[loom::symbol("qwen4_ple_cache_begin_body")]]
void qwen4_ple_cache_begin_body(Bytes span, Bytes cache, Bytes transfers) {
  Index packet = qwen38_packet_capacity;
  PleCacheLayout layout = qwen_ple_cache_layout_shared(packet);
  Offset header_origin = layout.header;
  Offset directory_origin = layout.directory;
  auto cache_i64 = loom::buffer::cast<long long>(cache);
  auto header = loom::buffer::view<2>(cache_i64, header_origin, {});
  long long previous = loom::view::load(header, Index{1});
  PleCacheDimensions dims = qwen4_ple_cache_dimensions();
  Index capacity = dims.capacity;
  auto cache_u64 = loom::buffer::cast<unsigned long long>(cache);
  auto directory = loom::buffer::view<loom::type::dynamic>(
      cache_u64, directory_origin, loom::type::indices{capacity});
  long long generation =
      cohort_cache_begin(capacity, directory, previous);
  Index token_capacity = flash_next_token_count;
  Index count = read_epoch_token_count(span, token_capacity);
  Index heads{16};
  Index active = count * heads;
  long long active_word = loom::index::cast<long long>(active);
  Offset origin{0};
  auto transfers_i64 = loom::buffer::cast<long long>(transfers);
  auto transfer_count = loom::buffer::view<1>(transfers_i64, origin, {});
  loom::view::store(active_word, transfer_count, Index{0});
  loom::view::store(active_word, header, Index{0});
  loom::view::store(generation, header, Index{1});
}

static loom::kernel::configuration configure_ple_cache_plan() {
  // Portable sequential planning: one worker owns the shared directory so
  // reserve/publication needs no device atomic provider (x86 task target).
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_cache_plan),
  loom::symbol("flash_next_ple_cache_plan")]]
void flash_next_ple_cache_plan(Bytes header, Bytes row_ids, Bytes directory,
                               Bytes mapping, Bytes transfers) {
  qwen4_ple_cache_plan_body(header, row_ids, directory, mapping, transfers);
}

static loom::kernel::configuration configure_ple_cache_publish() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_cache_publish),
  loom::symbol("flash_next_ple_cache_publish")]]
void flash_next_ple_cache_publish(Bytes header, Bytes directory,
                                  Bytes mapping) {
  qwen4_ple_cache_publish_body(header, directory, mapping);
}

static loom::kernel::configuration configure_ple_cache_begin() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_cache_begin),
  loom::symbol("flash_next_ple_cache_begin")]]
void flash_next_ple_cache_begin(Bytes span, Bytes cache, Bytes transfers) {
  qwen4_ple_cache_begin_body(span, cache, transfers);
}
