// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared file-row cache layout and set-associative cohort directory motifs.
// Translated from the Qwen4 preview motif/cache/{file_rows,cohort}.loom.

#ifndef QWEN4_LOOM_MOTIF_CACHE_H_
#define QWEN4_LOOM_MOTIF_CACHE_H_

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

using Index = loom::type::index;
using Offset = loom::type::offset;

struct FileRowsLayout {
  Offset total;
  Offset header;
  Offset directory;
  Offset payload;
  Offset mapping;
};

struct FileRowsRequestLayout {
  Offset total;
  Offset records;
};

struct FileRowReserveResult {
  int entry;
  long long file;
  long long destination;
  long long length;
};

struct CohortReserveResult {
  Index slot;
  bool read;
};

using FileRowTags = loom::type::view<loom::type::shape<loom::type::dynamic>,
                                      unsigned long long>;

[[loom::pure, loom::inline]]
FileRowsLayout file_rows_layout(Offset prefix_bytes, Index requests,
                                Index capacity, Offset row_bytes);

[[loom::pure, loom::inline]]
FileRowsRequestLayout file_rows_request_layout(Index requests);

[[loom::pure, loom::inline]]
long long file_row_address(int key, int window_rows, long long row_bytes);

[[loom::inline]]
FileRowReserveResult file_row_reserve(Index capacity, Index ways,
                                      FileRowTags tags, long long generation,
                                      Index request, int key, int window_rows,
                                      long long row_bytes);

[[loom::pure, loom::inline]]
Index file_row_slot(int entry);

[[loom::inline]]
void file_row_publish(Index capacity, FileRowTags tags, int entry);

[[loom::inline]]
CohortReserveResult cohort_cache_reserve(Index capacity, Index ways,
                                         FileRowTags tags,
                                         long long generation, int row_word);

[[loom::inline]]
void cohort_cache_publish(Index capacity, FileRowTags tags, Index slot);

[[loom::inline]]
long long cohort_cache_begin(Index capacity, FileRowTags directory,
                             long long previous);

#endif  // QWEN4_LOOM_MOTIF_CACHE_H_
