// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen4-35B-A3B geometry, configuration, and provider declarations.
// Native FP8 checkpoint only (E4M3FN 128x128 block-scaled routed experts,
// BF16 dense/shared/embedding/head/PLE weights). No GGUF paths.

#ifndef QWEN4_LOOM_MODEL_H_
#define QWEN4_LOOM_MODEL_H_

#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <loomcxx/template.h>

using Index = loom::type::index;
using Offset = loom::type::offset;

// --- Configuration -------------------------------------------------------

[[loom::config("qwen4.experts.host_layers"),
  loom::where(loom::predicate::range(0, 40))]]
extern const Index qwen4_host_layers;

[[loom::config("qwen4.experts.retained"),
  loom::where(loom::predicate::range(0, 256))]]
extern const Index qwen4_retained;

[[loom::config("qwen_sparse.ple.cache_rows"),
  loom::where(loom::predicate::range(8, 1073741824) &&
              loom::predicate::power_of_two())]]
extern const Index qwen4_ple_cache_rows;

[[loom::config("flash_next.token_count"),
  loom::where(loom::predicate::range(1, 32768))]]
extern const Index flash_next_token_count;

[[loom::config("flash_next.span_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
extern const Index flash_next_span_capacity;

[[loom::config("flash_next.context_capacity"),
  loom::where(loom::predicate::range(64, 262144) &&
              loom::predicate::multiple_of(64))]]
extern const Index flash_next_context_capacity;

[[loom::config("flash_next.pool_capacity"),
  loom::where(loom::predicate::range(64, 2147483584) &&
              loom::predicate::multiple_of(64))]]
extern const Index flash_next_pool_capacity;

[[loom::config("flash_next.verification_width"),
  loom::where(loom::predicate::range(0, 16))]]
extern const Index flash_next_verification_width;

[[loom::config("flash_next.dot_packet"),
  loom::where(loom::predicate::range(0, 1))]]
extern const Index flash_next_dot_packet;

[[loom::config("runner.qwen38.mixed_inputs"),
  loom::where(loom::predicate::range(0, 1))]]
extern const Index runner_qwen38_mixed_inputs;

[[loom::config("qwen38.packet_capacity"),
  loom::where(loom::predicate::range(2, 2147483646) &&
              loom::predicate::multiple_of(2))]]
extern const Index qwen38_packet_capacity;

[[loom::config("qwen4.rows"),
  loom::where(loom::predicate::range(1, 1024))]]
extern const Index qwen4_rows;

// --- Shared geometry records ---------------------------------------------

inline constexpr long long Qwen4LayersCount = 40;
inline constexpr long long Qwen4Hidden = 2048;
inline constexpr long long Qwen4Vocab = 248320;
inline constexpr long long Qwen4HcCount = 4;
inline constexpr long long Qwen4HcLowrank = 256;
inline constexpr long long Qwen4HeadDim = 256;
inline constexpr long long Qwen4QueryHeads = 16;
inline constexpr long long Qwen4KvHeads = 2;
inline constexpr long long Qwen4RotaryDim = 64;
inline constexpr long long Qwen4GdnKeyHeads = 16;
inline constexpr long long Qwen4GdnValueHeads = 32;
inline constexpr long long Qwen4GdnHeadDim = 128;
inline constexpr long long Qwen4GdnConv = 4;
inline constexpr long long Qwen4IndexerHeads = 4;
inline constexpr long long Qwen4IndexerHeadDim = 128;
inline constexpr long long Qwen4IndexerRatio = 4;
inline constexpr long long Qwen4IndexerBudget = 2048;
inline constexpr long long QwenExpertsCount = 256;
inline constexpr long long QwenRoutesPerToken = 8;
inline constexpr long long QwenExpertChannels = 512;
inline constexpr long long Qwen4PleLayer = 1;
inline constexpr long long Qwen4PleHeads = 16;
inline constexpr long long Qwen4PleHeadDim = 128;
inline constexpr long long Qwen4PleShardRows = 1250028;
inline constexpr long long Qwen4PleRowBytes = 256;
inline constexpr long long Qwen4PleEos = 248044;
inline constexpr long long Qwen4ExpertRecordBytes = 1048832;

struct QwenDimensions {
  Index hidden;
  Index query_heads;
};

struct QwenStack {
  Index groups;
  Index value_heads;
};

struct QwenExperts {
  Index experts;
  Index routes;
  Index channels;
};

struct QwenPleRow {
  Offset row_bytes;
  int window_rows;
};

struct QwenExpertLayout {
  Index gate_format;
  Index down_format;
  Index gate_bytes;
  Index down_bytes;
};

struct QwenExpertExtent {
  Offset stride;
};

struct QwenLayers {
  Index layers;
  Index groups;
};

struct QwenCacheExtent {
  Index layers;
  Offset directory_stride;
  Offset directory_bytes;
  Offset bank_bytes;
  Offset total_bytes;
};

struct QwenExpertBounds {
  Index quota;
  Index slots;
};

struct QwenExpertRecords {
  bool grouped;
  Index rows;
};

struct QwenExpertStrides {
  Offset gate_bytes;
  Offset down_bytes;
};

struct QwenExpertPlacement {
  Index host;
  Index first;
  Index retained;
};

struct QwenExpertStorage {
  Index host_layers;
  Offset total_bytes;
  Offset directory_bytes;
};

struct PleCacheLayout {
  Offset total;
  Offset header;
  Offset directory;
  Offset payload;
  Offset mapping;
};

struct PleRequestLayout {
  Offset total;
  Offset records;
};

// --- Template families ---------------------------------------------------

[[loom::pure]]
LOOM_TEMPLATE_DECL("qsa.dimensions") QwenDimensions qwen_dimensions();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.stack") QwenStack qwen_stack();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.key_head") Index qwen_key_head(Index value_head);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.experts") QwenExperts qwen_experts();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.ple.row") QwenPleRow qwen_ple_row();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.bounds") QwenExpertBounds
qwen_expert_bounds();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.records") QwenExpertRecords
qwen_expert_records(Index tokens, Index verification);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.strides") QwenExpertStrides
qwen_expert_strides(Index gate_bytes, Index down_bytes);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.placement") QwenExpertPlacement
qwen_expert_placement();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert_storage") QwenExpertStorage
qwen_expert_storage(Index tokens);

[[loom::pure]]
[[loom::symbol("qwen4_expert_extent")]] Offset qwen_expert_extent();

[[loom::pure]]
[[loom::symbol("qwen4_expert_layout")]] QwenExpertLayout
qwen_expert_layout(Index layer);

[[loom::pure]]
[[loom::symbol("qwen4_overflow_bytes")]] Offset
qwen_overflow_bytes(Index tokens, Index retained);

[[loom::symbol("qwen_sparse.layers")]] QwenLayers qwen_layers();

// --- Expert storage extent -------------------------------------------------

[[loom::pure]] [[loom::symbol("qwen4_cache_extent")]] QwenCacheExtent
qwen_cache_extent(Index host, Index retained);

#endif  // QWEN4_LOOM_MODEL_H_
