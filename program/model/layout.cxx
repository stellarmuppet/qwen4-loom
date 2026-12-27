// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 model geometry and state layout. Matches the archived preview
// program/text/qwen_sparse/layout.loom (MIT, Copyright 2026 AMD ROCm Software).

#include "model.h"

struct QwenSparsePlanes {
  Offset kv_plane;
  Offset index_plane;
  Offset index_base;
  Offset extent;
};

struct QwenSparseGdnLayout {
  Offset matrix_bytes;
  Offset stride_bytes;
};

struct QwenSparseEndpoint {
  Offset token_history;
  Offset conv_history;
  Offset tail_base;
  Offset tail_stride;
  Offset coordinates;
  Offset extent;
};

struct QwenSparseCaptureLayout {
  Offset transition;
  Offset ple;
  Offset keys;
  Offset ids;
  Offset total;
};

[[loom::inline]]
QwenLayers qwen_layers() {
  auto stack = loom::template_apply<qwen_stack>();
  return {stack.groups * Index{4}, stack.groups};
}

// A 64-token physical page holds two KV heads of 256 BF16 keys and values per
// token (2048 B/token/layer) and one 128-channel BF16 index key per four
// tokens (64 B/token/layer). Return plane strides, index base, and extent.
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.planes")]]
QwenSparsePlanes qwen_sparse_planes(Index pool) {
  auto stack = loom::template_apply<qwen_stack>();
  Offset kv_stride{2048};
  Offset index_stride{64};
  Offset kv_plane = loom::index::scale(pool, kv_stride);
  Offset index_plane = loom::index::scale(pool, index_stride);
  Offset index_base = loom::index::scale(stack.groups, kv_plane);
  Offset index_bytes = loom::index::scale(stack.groups, index_plane);
  Offset extent = index_base + index_bytes;
  return {kv_plane, index_plane, index_base, extent};
}

// Offsets within one independently writable recurrent endpoint. Each GDN
// layer has 32 value heads x 128x128 F32 matrices followed by three BF16
// samples per channel of Q, K and V (16 Q + 16 K + 32 V heads).
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.gdn_layout")]]
QwenSparseGdnLayout qwen_sparse_gdn_layout() {
  auto stack = loom::template_apply<qwen_stack>();
  Index qk_heads{32};
  Offset head_matrix{65536};
  Offset head_history{768};
  Index qkv_heads = qk_heads + stack.value_heads;
  Offset matrix = loom::index::scale(stack.value_heads, head_matrix);
  Offset history = loom::index::scale(qkv_heads, head_history);
  return {matrix, matrix + history};
}

// Endpoint = GDN state regions, then token history record (256 B), PLE
// convolution history (hidden * 72 B: 9 rows x 4 streams x BF16), QSA index
// tails (groups x 768 B), and rotary coordinates record (256 B).
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.endpoint")]]
QwenSparseEndpoint qwen_sparse_endpoint() {
  auto stack = loom::template_apply<qwen_stack>();
  auto dims = loom::template_apply<qwen_dimensions>();
  auto gdn = qwen_sparse_gdn_layout();
  Index recurrent_layers = stack.groups * Index{3};
  Offset tokens = loom::index::scale(recurrent_layers, gdn.stride_bytes);
  Offset record{256};
  Offset ple_stride{72};
  Offset tail_stride{768};
  Offset convolution = tokens + record;
  Offset ple_bytes = loom::index::scale(dims.hidden, ple_stride);
  Offset tails = convolution + ple_bytes;
  Offset tail_bytes = loom::index::scale(stack.groups, tail_stride);
  Offset coordinates = tails + tail_bytes;
  Offset extent = coordinates + record;
  return {tokens, convolution, tails, tail_stride, coordinates, extent};
}

// Verification capture prefixes per token: GDN raw QKV BF16 + alpha/beta F32,
// PLE normalized four-stream BF16, QSA raw index keys, and token ID history.
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.capture_layout")]]
QwenSparseCaptureLayout qwen_sparse_capture_layout() {
  auto stack = loom::template_apply<qwen_stack>();
  auto dims = loom::template_apply<qwen_dimensions>();
  Index groups{3};
  Index qk_heads{32};
  Offset channel_bytes{256};
  Offset pair{8};
  Offset word{4};
  Index qkv_heads = qk_heads + stack.value_heads;
  Offset qkv = loom::index::scale(qkv_heads, channel_bytes);
  Offset gates = loom::index::scale(stack.value_heads, pair);
  Offset transition = qkv + gates;
  Index recurrent = stack.groups * groups;
  Offset ple = loom::index::scale(recurrent, transition);
  Offset features = loom::index::scale(dims.hidden, pair);
  Offset keys = ple + features;
  Offset tails = loom::index::scale(stack.groups, channel_bytes);
  Offset ids = keys + tails;
  Offset total = ids + word;
  return {transition, ple, keys, ids, total};
}

// Features follow the PLE cache, its mappings, and the optional expert cache.
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.feature_origin")]]
Offset qwen_sparse_feature_origin(Index capacity) {
  PleCacheLayout ple_layout = qwen_ple_cache_layout_shared(capacity);
  QwenExpertStorage storage =
      loom::template_apply<qwen_expert_storage>(capacity);
  return ple_layout.total + storage.total_bytes;
}
