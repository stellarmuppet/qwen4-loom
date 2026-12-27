// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// PLE BF16 table file-window readers. Native checkpoint table: 128 BF16 shards
// named model.language_model.layers.1.ple.ple_embedding.ngram_embedding.
// shard_<n>.weight with 1,250,028 rows of 256 bytes per shard. Also exposes
// the archived preview single-window GGUF table adapter. Translated from the
// Qwen4 preview model/Qwen/Qwen4-35B-A3B/program/table.loom and
// program/text/qwen_sparse/ple_table.loom (Copyright 2026 AMD ROCm Software,
// MIT).

#include <loomcxx/numeric.h>
#include <loomcxx/kernel.h>

#include "ple.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/object.h>
#include <loomcxx/template.h>
#include <loomcxx/view.h>

struct [[loom::import("hal", "buffer")]] HalBuffer;
struct [[loom::import("hal", "fence")]] HalFence;
struct [[loom::import("hal", "file")]] HalFile;

using HalBufferPtr = loom::ptr<HalBuffer>;
using HalFencePtr = loom::ptr<HalFence>;
using HalFilePtr = loom::ptr<HalFile>;

struct PleFileResult {
  loom::type::ref<HalFile> file;
  long long offset;
  long long length;
};

using PleFilePointers =
    loom::type::view<loom::type::shape<128>, loom::ptr<HalFile>>;
using PleFileWindows = loom::type::view<loom::type::shape<256>, long long>;
using PleFileSinglePointers =
    loom::type::view<loom::type::shape<1>, loom::ptr<HalFile>>;
using PleFileSingleWindows =
    loom::type::view<loom::type::shape<2>, long long>;
using PleBufferPointers =
    loom::type::view<loom::type::shape<1>, loom::ptr<HalBuffer>>;
using PleBufferWindows = loom::type::view<loom::type::shape<2>, long long>;

[[loom::import("prepare")]] int source_scope(ConstBytes scope);

[[loom::import("parameters")]] PleFileResult file(int source, ConstBytes key);

[[loom::import("experimental.hal.file", "read_indirect")]]
loom::type::ref<HalFence> read_shards(
    [[loom::access("read")]] PleFilePointers files,
    [[loom::access("read")]] PleFileWindows file_windows,
    [[loom::access("read")]] PleBufferPointers buffers,
    [[loom::access("read")]] PleBufferWindows buffer_windows,
    HalFencePtr wait, HalBufferPtr records, long long records_offset,
    long long records_length, HalBufferPtr count, long long count_offset);

[[loom::import("experimental.hal.file", "read_indirect")]]
loom::type::ref<HalFence> read_gguf_indirect(
    [[loom::access("read")]] PleFileSinglePointers files,
    [[loom::access("read")]] PleFileSingleWindows file_windows,
    [[loom::access("read")]] PleBufferPointers buffers,
    [[loom::access("read")]] PleBufferWindows buffer_windows,
    HalFencePtr wait, HalBufferPtr records, long long records_offset,
    long long records_length, HalBufferPtr count, long long count_offset);

[[loom::symbol("qwen4_read_shards")]]
loom::type::ref<HalFence> qwen4_read_shards(
    int source, HalBufferPtr residual, long long payload_offset,
    long long payload_length, HalFencePtr wait, HalBufferPtr requests,
    long long records_offset, long long records_length) {
  auto files = loom::view::alloca<PleFilePointers>();
  auto file_windows = loom::view::alloca<PleFileWindows>();
  auto buffers = loom::view::alloca<PleBufferPointers>();
  auto buffer_windows = loom::view::alloca<PleBufferWindows>();
  Index c0{0};
  Index c1{1};
  Index c2{2};
  Index radix{10};
  int ascii_zero = 48;
  Index shards{128};
  Offset origin{0};
  auto head_ptr = loom::buffer::constant(
      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
      "shard_");
  ConstBytes head = loom::buffer::root(head_ptr);
  auto suffix_ptr = loom::buffer::constant(".weight");
  ConstBytes suffix = loom::buffer::root(suffix_ptr);
  Offset h = loom::buffer::length(head);
  Offset s = loom::buffer::length(suffix);
  Offset fixed = h + s;
  Index past_digits{4};
  Index begin = c0;
  Index end = radix;
  for (Index digits = c1; digits < past_digits; digits = digits + c1) {
    Offset extra = loom::offset::cast(digits);
    Offset length = fixed + extra;
    auto* key_ptr =
        loom::buffer::alloca<loom::memory_space::private_, 1>(length);
    Bytes key = loom::buffer::root(key_ptr);
    loom::buffer::copy(head, origin, key, origin, h);
    Offset tail = h + extra;
    loom::buffer::copy(suffix, origin, key, tail, s);
    Index limit = loom::index::min(end, shards);
    for (Index i = begin; i < limit; i = i + c1) {
      loom::assume(loom::predicate::range(i, 0, 127));
      Index value = i;
      for (Index d = c0; d < digits; d = d + c1) {
        Index digit = value % radix;
        int word = loom::index::cast<int>(digit);
        int ascii = ascii_zero + word;
        Index reverse = d + c1;
        Offset back = loom::offset::cast(reverse);
        Offset at = tail - back;
        auto cell = loom::buffer::view<1>(key, at, {});
        loom::view::store(static_cast<unsigned char>(ascii), cell, Index{0});
        value = value / radix;
      }
      ConstBytes const_key = loom::buffer::cast<const unsigned char>(key);
      PleFileResult opened = file(source, const_key);
      HalFilePtr file_pointer = loom::detail::object_borrow(opened.file);
      Index x = i * c2;
      Index y = x + c1;
      loom::assume(loom::predicate::range(x, 0, 254));
      loom::assume(loom::predicate::range(y, 0, 255));
      loom::view::store(file_pointer, files, i);
      loom::view::store(opened.offset, file_windows, x);
      loom::view::store(opened.length, file_windows, y);
      loom::detail::object_release(opened.file);
    }
    begin = end;
    end = end * radix;
  }
  loom::view::store(residual, buffers, Index{0});
  loom::view::store(payload_offset, buffer_windows, Index{0});
  loom::view::store(payload_length, buffer_windows, Index{1});
  long long c0_i64 = 0;
  return read_shards(files, file_windows, buffers, buffer_windows, wait,
                     requests, records_offset, records_length, requests,
                     c0_i64);
}

// GGUF IQ4_NL table adapter: one shared window named per_layer_token_embd.weight.
// The native path never selects this helper; the separate import symbol keeps
// its single-window signature distinct from the 128-shard native reader.
[[loom::symbol("qwen_sparse.read_gguf_table")]]
loom::type::ref<HalFence> qwen_sparse_read_gguf_table(
    int source, HalBufferPtr residual, long long payload_offset,
    long long payload_length, HalFencePtr wait, HalBufferPtr requests,
    long long records_offset, long long records_length) {
  long long c0_i64 = 0;
  auto key_ptr = loom::buffer::constant("per_layer_token_embd.weight");
  ConstBytes key = loom::buffer::root(key_ptr);
  PleFileResult opened = file(source, key);
  HalFilePtr file_pointer = loom::detail::object_borrow(opened.file);
  auto files = loom::view::alloca<PleFileSinglePointers>();
  auto file_windows = loom::view::alloca<PleFileSingleWindows>();
  auto buffers = loom::view::alloca<PleBufferPointers>();
  auto buffer_windows = loom::view::alloca<PleBufferWindows>();
  loom::view::store(file_pointer, files, Index{0});
  loom::view::store(opened.offset, file_windows, Index{0});
  loom::view::store(opened.length, file_windows, Index{1});
  loom::view::store(residual, buffers, Index{0});
  loom::view::store(payload_offset, buffer_windows, Index{0});
  loom::view::store(payload_length, buffer_windows, Index{1});
  auto ready = read_gguf_indirect(
      files, file_windows, buffers, buffer_windows, wait, requests,
      records_offset, records_length, requests, c0_i64);
  loom::detail::object_release(opened.file);
  return ready;
}

LOOM_TEMPLATE_DECL("qwen_sparse.ple.source")
int qwen_sparse_ple_source(int model);

LOOM_TEMPLATE_DEF(qwen_sparse_ple_source)
int qwen4_table_source(int model) {
  // Native checkpoints use the dedicated 128-shard PLE parameter scope. The
  // archived GGUF recipe keeps its table in the model source itself; its
  // expert/activation policy checks are outside this native-only package.
  if (qwen4_gguf()) {
    return model;
  }
  auto scope_ptr = loom::buffer::constant("ple");
  ConstBytes scope = loom::buffer::root(scope_ptr);
  return source_scope(scope);
}

LOOM_TEMPLATE_DECL("qwen_sparse.ple.read")
loom::type::ref<HalFence> qwen_sparse_ple_read(
    int source, HalBufferPtr residual, long long payload_offset,
    long long payload_length, HalFencePtr wait, HalBufferPtr requests,
    long long records_offset, long long records_length);

LOOM_TEMPLATE_DEF(qwen_sparse_ple_read)
loom::type::ref<HalFence> qwen4_read_table(
    int source, HalBufferPtr residual, long long payload_offset,
    long long payload_length, HalFencePtr wait, HalBufferPtr requests,
    long long records_offset, long long records_length) {
  if (qwen4_gguf()) {
    return qwen_sparse_read_gguf_table(source, residual, payload_offset,
                                       payload_length, wait, requests,
                                       records_offset, records_length);
  }
  return qwen4_read_shards(source, residual, payload_offset, payload_length,
                           wait, requests, records_offset, records_length);
}
