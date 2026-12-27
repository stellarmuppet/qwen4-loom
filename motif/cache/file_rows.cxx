// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Immutable equally sized row cache layout and reservation records. The
// directory is indexed by the global row ordinal across file windows.
// Translated from the Qwen4 preview motif/cache/file_rows.loom
// (Copyright 2026 AMD ROCm Software, MIT).

#include "cache.h"

[[loom::pure]]
static Offset align_up(Offset value, Offset alignment) {
  loom::assume(loom::predicate::range(value, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(alignment, 0, 9223372036854775807LL));
  Index index_value = loom::index::cast(value);
  Index index_alignment = loom::index::cast(alignment);
  Index round = index_value + (index_alignment - Index{1});
  Index count = round / index_alignment;
  Index aligned = count * index_alignment;
  loom::assume(loom::predicate::range(aligned, 0, 9223372036854775807LL));
  return loom::offset::cast(aligned);
}

[[loom::pure, loom::inline, loom::symbol("file_rows_layout")]]
FileRowsLayout file_rows_layout(Offset prefix_bytes, Index requests,
                                Index capacity, Offset row_bytes) {
  Offset header_bytes{16};
  Offset tag_bytes{8};
  Offset directory_bytes = loom::index::scale(capacity, tag_bytes);
  Index slots = capacity + requests;
  Offset payload_bytes = loom::index::scale(slots, row_bytes);
  Offset word_bytes{4};
  Offset mapping_bytes = loom::index::scale(requests, word_bytes);
  Offset alignment{256};
  Offset prefix = align_up(prefix_bytes, alignment);
  Offset header_size = align_up(header_bytes, alignment);
  Offset directory_size = align_up(directory_bytes, alignment);
  Offset payload_size = align_up(payload_bytes, alignment);
  Offset mapping_size = align_up(mapping_bytes, alignment);
  Offset header = prefix;
  Offset directory = header + header_size;
  Offset payload = directory + directory_size;
  Offset mapping = payload + payload_size;
  Offset total = mapping + mapping_size;
  return {total, header, directory, payload, mapping};
}

[[loom::pure, loom::inline, loom::symbol("file_rows_request_layout")]]
FileRowsRequestLayout file_rows_request_layout(Index requests) {
  Offset word{8};
  Offset stride{64};
  Offset bytes = loom::index::scale(requests, stride);
  Offset alignment{64};
  Offset count = align_up(word, alignment);
  Offset records = align_up(count, alignment);
  Offset payload = align_up(bytes, alignment);
  Offset total = records + payload;
  return {total, records};
}

// A zero window height uses a single binding. Otherwise window i begins at
// global row i * window_rows. File and destination offsets fit in 48 bits,
// binding indices in 16 bits.
[[loom::pure, loom::inline, loom::symbol("file_row_address")]]
long long file_row_address(int key, int window_rows, long long row_bytes) {
  unsigned int key_bits = static_cast<unsigned int>(key);
  unsigned int window_bits = static_cast<unsigned int>(window_rows);
  unsigned int binding = 0u;
  unsigned int local = key_bits;
  if (window_bits != 0u) {
    binding = key_bits / window_bits;
    local = key_bits % window_bits;
  }
  unsigned long long file =
      static_cast<unsigned long long>(binding);
  unsigned long long row = static_cast<unsigned long long>(local);
  unsigned long long bytes = static_cast<unsigned long long>(row_bytes);
  unsigned long long high = file << 48;
  unsigned long long position = row * bytes;
  unsigned long long address = high | position;
  return static_cast<long long>(address);
}

// Run once per request. An exhausted set spills into capacity + request.
// The low 31 bits of the mapping name that slot or a shared resident row.
// Only its unique fill owner sets the high bit and requests a transfer.
[[loom::inline, loom::symbol("file_row_reserve")]]
FileRowReserveResult file_row_reserve(Index capacity, Index ways,
                                      FileRowTags tags, long long generation,
                                      Index request, int key, int window_rows,
                                      long long row_bytes) {
  CohortReserveResult selected =
      cohort_cache_reserve(capacity, ways, tags, generation, key);
  bool resident = loom::index::ult(selected.slot, capacity);
  Index spill = capacity + request;
  Index slot = resident ? selected.slot : spill;
  int id = loom::index::cast<int>(slot);
  int fill_bit = static_cast<int>(0x80000000u);
  int owner = selected.read ? fill_bit : 0;
  int entry = id | owner;
  long long file = file_row_address(key, window_rows, row_bytes);
  long long slot_wide = loom::index::cast<long long>(slot);
  long long destination = slot_wide * row_bytes;
  long long length = selected.read ? row_bytes : 0LL;
  return {entry, file, destination, length};
}

[[loom::pure, loom::inline, loom::symbol("file_row_slot")]]
Index file_row_slot(int entry) {
  int id = entry & 2147483647;
  return loom::index::cast(id);
}

[[loom::inline, loom::symbol("file_row_publish")]]
void file_row_publish(Index capacity, FileRowTags tags, int entry) {
  bool owner = entry < 0;
  Index slot = file_row_slot(entry);
  bool resident = loom::index::ult(slot, capacity);
  bool publish = owner && resident;
  if (publish) {
    cohort_cache_publish(capacity, tags, slot);
  }
}
