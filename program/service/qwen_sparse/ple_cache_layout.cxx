// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// PLE file-window cache dimensions. Cache/request layouts live in
// program/model/ple.cxx (qwen_sparse.ple.cache_layout and
// qwen_sparse.ple.request_layout); the row provider lives in
// program/model/config.cxx (qwen_sparse.ple.row). The native 128-shard table
// reader (qwen4_read_shards) and the GGUF single-window adapter
// (qwen_sparse.read_gguf_table) both live in program/model/ple_extra.cxx, each
// with its own import symbol for the distinct read_indirect window shape.

#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>

#include "../../model/ple.h"

[[loom::pure, loom::symbol("qwen_sparse.ple.cache_dimensions")]]
PleCacheDimensions qwen4_ple_cache_dimensions() {
  Index capacity = qwen4_ple_cache_rows;
  Index ways{8};
  return {capacity, ways};
}
