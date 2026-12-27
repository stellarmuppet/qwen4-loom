// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 Per-Layer Embedding (PLE) n-gram hashing and file-window cache
// layout. Native BF16 table: 128 shards of 1,250,028 rows x 256 bytes.
// Hash constants match the pinned contract in docs/porting-notes.md.

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::pure, loom::inline]]
Index qwen4_align256(Index value) {
  return ((value + Index{255}) / Index{256}) * Index{256};
}

[[loom::pure, loom::inline]]
Index qwen4_align64(Index value) {
  return ((value + Index{63}) / Index{64}) * Index{64};
}

[[loom::pure, loom::inline]]
Offset qwen4_offset(Index value) {
  loom::assume(loom::predicate::range(value, 0, 2147483647LL));
  return loom::offset::cast(value);
}

// PLE n-gram hash: unsigned remainder of the mixed 64-bit products.
[[loom::pure, loom::inline, loom::symbol("qwen4_ple_hash_row")]]
int qwen4_ple_hash_row(unsigned long long mixed, unsigned long long prime,
                       int offset) {
  unsigned long long remainder = mixed % prime;
  int value = static_cast<int>(remainder);
  return value + offset;
}

// Combine current/previous/older ids into the bigram and trigram mixed words.
[[loom::pure, loom::inline, loom::symbol("qwen4_ple_bigram")]]
unsigned long long qwen4_ple_bigram(int current, int previous) {
  unsigned long long cur = static_cast<unsigned long long>(current);
  unsigned long long prev = static_cast<unsigned long long>(previous);
  unsigned long long a = cur * 23703573157769ULL;
  unsigned long long b = prev * 20109073645365ULL;
  return a ^ b;
}

[[loom::pure, loom::inline, loom::symbol("qwen4_ple_trigram")]]
unsigned long long qwen4_ple_trigram(unsigned long long bigram, int older) {
  unsigned long long old = static_cast<unsigned long long>(older);
  return bigram ^ (old * 8052911324071ULL);
}

// One workgroup/token is enough for the scalar reference hash; the production
// path widens this over tokens. Tokens are i32 in [0, 248319], history is
// [older, newer] and updated in place to the new retained pair.
static loom::kernel::configuration configure_ple_hash(Index count) {
  (void)count;
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_hash), loom::symbol("qwen4_ple_hash")]]
void qwen4_ple_hash(Bytes tokens_arg, Bytes history_arg, Bytes rows_arg,
                    Index count_arg) {
  Bytes tokens = loom::buffer::assume::noalias(tokens_arg);
  Bytes rows = loom::buffer::assume::noalias(rows_arg);
  Index count = count_arg;
  loom::assume(loom::predicate::range(count, 1, 32768));
  auto tokens_i32 = loom::buffer::cast<int>(tokens);
  auto history_i32 = loom::buffer::cast<int>(history_arg);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  Offset origin{0};
  auto token_view = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, origin, loom::type::indices{count});
  auto history_view = loom::buffer::view<2>(history_i32, origin, {});
  auto row_view = loom::buffer::view<loom::type::dynamic, 16>(
      rows_i32, origin, loom::type::indices{count});
  int ret_older = loom::view::load(history_view, Index{0});
  int ret_newer = loom::view::load(history_view, Index{1});
  int eos = 248044;
  for (Index token = Index{0}; token < count; token = token + Index{1}) {
    loom::assume(loom::predicate::range(token, 0, 32767));
    int current = loom::view::load(token_view, token);
    loom::assume(loom::predicate::range(current, 0, Qwen4Vocab - 1));
    int previous = ret_newer;
    if (token > Index{0}) {
      previous = loom::view::load(token_view, token - Index{1});
    }
    int older = ret_older;
    if (token == Index{0}) {
      older = ret_older;
    } else if (token == Index{1}) {
      older = ret_newer;
    } else {
      older = loom::view::load(token_view, token - Index{2});
    }
    if (previous == eos) {
      older = eos;
    }
    unsigned long long bigram = qwen4_ple_bigram(current, previous);
    unsigned long long trigram = qwen4_ple_trigram(bigram, older);
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000019ULL, 0), row_view, token, Index{0});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000079ULL, 10000019), row_view, token,
        Index{1});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000103ULL, 20000098), row_view, token,
        Index{2});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000121ULL, 30000201), row_view, token,
        Index{3});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000139ULL, 40000322), row_view, token,
        Index{4});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000141ULL, 50000461), row_view, token,
        Index{5});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000169ULL, 60000602), row_view, token,
        Index{6});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000189ULL, 70000771), row_view, token,
        Index{7});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000223ULL, 80000960), row_view, token,
        Index{8});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000229ULL, 90001183), row_view, token,
        Index{9});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000247ULL, 100001412), row_view, token,
        Index{10});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000253ULL, 110001659), row_view, token,
        Index{11});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000261ULL, 120001912), row_view, token,
        Index{12});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000271ULL, 130002173), row_view, token,
        Index{13});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000303ULL, 140002444), row_view, token,
        Index{14});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000339ULL, 150002747), row_view, token,
        Index{15});
  }
  // Retained history after the sequence: last two tokens, or (retained newer,
  // token0) for a one-token sequence.
  if (count == Index{1}) {
    loom::view::store(ret_newer, history_view, Index{0});
    loom::view::store(loom::view::load(token_view, Index{0}), history_view,
                      Index{1});
  } else {
    loom::view::store(loom::view::load(token_view, count - Index{2}),
                      history_view, Index{0});
    loom::view::store(loom::view::load(token_view, count - Index{1}),
                      history_view, Index{1});
  }
}

// --- PLE file-window cache layout ----------------------------------------

// Layout shared by storage preparation and device consumers: prefix (optional
// residual), header (16 B: live count + generation), directory (capacity x
// i64 tags), payload (capacity + requests rows of row_bytes), mapping
// (requests x i32). Every segment is 256-byte aligned as in preview
// file_rows_layout.
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.ple.cache_layout")]]
PleCacheLayout qwen4_ple_cache_layout(Index tokens) {
  auto capacity = qwen4_ple_cache_rows;
  Index residual_bytes = tokens * Index{16384};
  Index requests = tokens * Index{16};
  Index directory_bytes = capacity * Index{8};
  Index slots = capacity + requests;
  Index payload_bytes = slots * Index{256};
  Index mapping_bytes = requests * Index{4};
  Index header = qwen4_align256(residual_bytes);
  Index directory = header + qwen4_align256(Index{16});
  Index payload = directory + qwen4_align256(directory_bytes);
  Index mapping = payload + qwen4_align256(payload_bytes);
  Index total = mapping + qwen4_align256(mapping_bytes);
  return {qwen4_offset(total), qwen4_offset(header), qwen4_offset(directory),
          qwen4_offset(payload), qwen4_offset(mapping)};
}

// A separately placed root publishes the live u64 count at zero and finite HAL
// records at a cache-line boundary (count 8 B, records requests x 64 B).
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.ple.request_layout")]]
PleRequestLayout qwen4_ple_request_layout(Index tokens) {
  Index requests = tokens * Index{16};
  Index bytes = requests * Index{64};
  Index count_bytes = qwen4_align64(Index{8});
  Index records = qwen4_align64(count_bytes);
  Index total = records + qwen4_align64(bytes);
  return {qwen4_offset(total), qwen4_offset(records)};
}
