// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen4-35B-A3B geometry, configuration, and provider declarations.
// Native FP8 checkpoint only (E4M3FN 128x128 block-scaled routed experts,
// BF16 dense/shared/embedding/head/PLE weights). No GGUF paths.

#ifndef QWEN4_LOOM_MODEL_H_
#define QWEN4_LOOM_MODEL_H_

#include <loomcxx/buffer.h>
#include <loomcxx/command.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/predicate.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

using BFloat = std::bfloat16_t;
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Mask8 = loom::type::vector<loom::type::shape<8>, bool>;
using Int8Vector = signed char __attribute__((ext_vector_type(8)));
using Mask4 = loom::type::vector<loom::type::shape<4>, bool>;
using F8x4 = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(4)));

using DynamicFloat = loom::type::vector<loom::type::shape<loom::type::dynamic>, float>;
using F32View128 = loom::type::view<loom::type::shape<128>, const float>;
using F32View256 = loom::type::view<loom::type::shape<256>, const float>;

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

[[loom::config("dflash.linear.q8")]]
extern const bool dflash_linear_q8;

[[loom::config("dflash.confidence_percent"),
  loom::where(loom::predicate::range(0, 100))]]
extern const int dflash_confidence_percent;

[[loom::config("qwen4.draft.leading_tokens"),
  loom::where(loom::predicate::range(4096, 248044) &&
              loom::predicate::multiple_of(4))]]
extern const Index qwen4_draft_leading_tokens;

[[loom::config("runner.qwen38.verification_width"),
  loom::where(loom::predicate::range(2, 8))]]
extern const Index runner_qwen38_verification_width;

[[loom::config("runner.qwen38.span_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
extern const Index runner_qwen38_span_capacity;

[[loom::config("qwen38.attention.cache_capacity"),
  loom::where(loom::predicate::range(1, 262144))]]
extern const Index qwen38_attention_cache_capacity;

[[loom::config("qwen38.attention.pool_capacity"),
  loom::where(loom::predicate::range(0, 2147483584) &&
              loom::predicate::multiple_of(64))]]
extern const Index qwen38_attention_pool_capacity;

[[loom::config("qwen38.feedback_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
extern const Index qwen38_feedback_capacity;

[[loom::config("flash_next.epoch_capacity"),
  loom::where(loom::predicate::range(1, 32768))]]
extern const Index flash_next_epoch_capacity;

[[loom::config("qwen4.checkpoint"),
  loom::where(loom::predicate::range(0, 2))]]
extern const Index qwen4_checkpoint;

[[loom::config("qwen4.activations.q8_1")]]
extern const bool qwen4_activations_q8_1;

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
inline constexpr long long Qwen4ExpertCodesBytes = 1048576;
inline constexpr long long Qwen4ExpertScalesBytes = 256;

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

struct QwenDraftGeometry {
  Index hidden;
  Index queries;
  Index kv_heads;
  int mask_id;
  bool causal;
};

struct QwenDraftFeatures {
  Index first;
  Index step;
  bool mean;
};

struct QwenDraftDomain {
  Index columns;
  Index stride;
  Index partitions;
};

struct QwenDraftMatrix {
  Index k;
  Index bytes;
};

// --- Draft config providers ---------------------------------------------

[[loom::pure]]
LOOM_TEMPLATE_DECL("dflash.geometry") QwenDraftGeometry qwen4_draft_geometry();

[[loom::pure]]
LOOM_TEMPLATE_DECL("dflash.features") QwenDraftFeatures qwen4_draft_features();

[[loom::pure]]
LOOM_TEMPLATE_DECL("dflash.rotary_step") float qwen4_draft_rotary_step();

[[loom::pure]]
LOOM_TEMPLATE_DECL("dflash.leading") Index qwen4_draft_leading();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.uses_dflash") bool qwen4_draft_uses_dflash();

[[loom::pure, loom::symbol("dflash_domain")]]
QwenDraftDomain qwen4_draft_domain();

[[loom::pure, loom::symbol("dflash_token_id")]]
Index qwen4_draft_token_id(Index column);

[[loom::pure, loom::symbol("dflash.matrix")]]
QwenDraftMatrix qwen4_draft_matrix(Index inputs, Index outputs);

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

// --- PLE cache layout ------------------------------------------------------

[[loom::pure]] [[loom::symbol("qwen_sparse.ple.cache_layout")]] PleCacheLayout
qwen_ple_cache_layout_shared(Index tokens);

// --- Native dense projection hooks ---------------------------------------

[[loom::pure]] [[loom::symbol("qwen4_projection_bytes")]] Index
qwen4_projection_bytes(Index elements);

[[loom::pure]] [[loom::symbol("qwen4_gguf")]] bool qwen4_gguf();

LOOM_TEMPLATE_DECL("qwen4.dense_input") Bytes
qwen_dense_input(Index count, Index width, bool expanded, Bytes epoch,
                 Bytes input);

LOOM_TEMPLATE_DECL("qwen4.integer_input") Bytes
qwen_integer_input(bool enabled, Index count, Index capacity, Index copies,
                   Index width, Bytes epoch, Bytes input);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_sparse.embedding.load") BFloat8
qwen_sparse_embedding_load(Bytes weight, Index id, Index packet);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_sparse.dot") DynamicFloat
qwen_sparse_dot(Index width, Index group_size, Index batch_size, Index first,
                Index end, Index row, Index lane, Index stride, Bytes input,
                Bytes weight);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_sparse.vocabulary.dot") DynamicFloat
qwen_sparse_vocabulary_dot(Index width, Index group_size, Index capacity,
                           Index first, Index end, Index row, Index lane,
                           Index stride, Bytes input, Bytes weight);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen4.lane_size") Index qwen4_lane_size();

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen4.reduce_sum") float qwen4_reduce_sum(
    float value);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen4.reduce_sum4") float qwen4_reduce_sum4(
    float value);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen4.reduce_max") float qwen4_reduce_max(
    float value);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen4.reduce_min_ui") unsigned int
qwen4_reduce_min_ui(unsigned int value);

// --- QSA projection template families ------------------------------------

LOOM_TEMPLATE_DECL("qsa.project.index_key") F32View128
qwen4_qsa_index_key_template(Index workload_count, Index layer, Bytes parameters,
                             Bytes span, Bytes input, Bytes index_key_raw);

LOOM_TEMPLATE_DECL("qsa.project.kv") F32View256
qwen4_qsa_kv_template(Index workload_count, Index layer, Bytes parameters,
                      Bytes span, Bytes input, Bytes keys, Bytes values);

LOOM_TEMPLATE_DECL("qsa.project.index_query") F32View128
qwen4_qsa_index_query_template(Index workload_count, Index layer,
                               Bytes parameters, Bytes span, Bytes input,
                               Bytes index_query_raw);

LOOM_TEMPLATE_DECL("qsa.project.query") F32View256
qwen4_qsa_query_template(Index workload_count, Index layer, Bytes parameters,
                         Bytes span, Bytes input, Bytes query_gate);

LOOM_TEMPLATE_DECL("qsa.project.output") void
qwen4_qsa_output_template(Index workload_count, Index layer, Bytes parameters,
                          Bytes span, Bytes workspace, Bytes output);

// --- Decode template families -------------------------------------------

LOOM_TEMPLATE_DECL("qwen_sparse.decode.route") void
qwen4_decode_route_template(Index workload_count, Index layer, Bytes parameters,
                            Bytes span, Bytes input, Bytes ids, Bytes weights,
                            Bytes shared_gate);

LOOM_TEMPLATE_DECL("qwen_sparse.decode.experts") void
qwen4_decode_experts_template(Index workload_count, Index layer, bool cached,
                              Bytes parameters, Bytes routed, Bytes workspace,
                              Bytes span, Bytes input, Bytes ids, Bytes weights,
                              Bytes shared_gate, Bytes output);

LOOM_TEMPLATE_DECL("qwen_sparse.vocabulary") void
qwen4_output_projection_template(bool expanded, Bytes parameters, Bytes epoch,
                                 Bytes input, Bytes output);

LOOM_TEMPLATE_DECL("qwen_sparse.decode.output") void
qwen4_decode_output_template(Bytes parameters, Bytes epoch, Bytes residual,
                             Bytes outputs);

// --- Cross-component command programs -----------------------------------


[[loom::command_program, loom::symbol("qwen4_qsa_index_key")]] void
qwen4_qsa_index_key_command(Index workload_count, Index layer,
                            [[loom::launch]] Bytes parameters, Bytes span,
                            Bytes input, Bytes index_key_raw);

[[loom::command_program, loom::symbol("qwen4_qsa_kv")]] void
qwen4_qsa_kv_command(Index workload_count, Index layer,
                     [[loom::launch]] Bytes parameters, Bytes span,
                     Bytes input, Bytes keys, Bytes values);

[[loom::command_program, loom::symbol("qwen4_qsa_index_query")]] void
qwen4_qsa_index_query_command(Index workload_count, Index layer,
                              [[loom::launch]] Bytes parameters, Bytes span,
                              Bytes input, Bytes index_query_raw);

[[loom::command_program, loom::symbol("qwen4_qsa_query")]] void
qwen4_qsa_query_command(Index workload_count, Index layer,
                        [[loom::launch]] Bytes parameters, Bytes span,
                        Bytes input, Bytes query_gate);

[[loom::command_program, loom::symbol("qwen4_qsa_output")]] void
qwen4_qsa_output_command(Index workload_count, Index layer,
                         [[loom::launch]] Bytes parameters, Bytes span,
                         Bytes workspace, Bytes output);

[[loom::command_program, loom::symbol("qwen4_dense_prepared")]] void
qwen4_dense_prepared_command(Index count, Index inputs, Index width,
                             bool expanded, [[loom::launch]] Bytes span,
                             Bytes input, Bytes prepared, ConstBytes weight,
                             Bytes output);

[[loom::command_program, loom::symbol("qwen4_dense")]] void
qwen4_dense_command(Index count, Index inputs, Index width, bool expanded,
                    [[loom::launch]] Bytes span, Bytes input,
                    ConstBytes weight, Bytes output);

[[loom::command_program, loom::symbol("qwen4_bf16_dense")]] void
qwen4_bf16_dense_command(Index count, Index inputs, Index width, bool expanded,
                         [[loom::launch]] Bytes span, Bytes input,
                         ConstBytes weight, Bytes output);

[[loom::command_program, loom::symbol("qwen4_emit_dense")]] void
qwen4_emit_dense_command(Index count, Index inputs, Index width, bool expanded,
                         bool packed, [[loom::launch]] Bytes span, Bytes input,
                         Bytes prepared, ConstBytes weight, Bytes output);

[[loom::command_program, loom::symbol("qwen4_shared_gate_up_cmd")]] void
qwen4_shared_gate_up_command(Index workload_count, [[loom::launch]] Bytes span,
                             Bytes input, ConstBytes gate_weight,
                             ConstBytes up_weight, Bytes output);

[[loom::command_program, loom::symbol("qsa_index_projection")]] void
qsa_index_projection_command(Index count, Index width, [[loom::launch]] Bytes span,
                             Bytes input, ConstBytes weight, Bytes output);

[[loom::command_program, loom::symbol("qwen4_decode_route")]] void
qwen4_decode_route_command(Index workload_count, Index layer,
                           [[loom::launch]] Bytes parameters, Bytes span,
                           Bytes input, Bytes ids, Bytes weights,
                           Bytes shared_gate);

[[loom::command_program, loom::symbol("qwen4_decode_experts")]] void
qwen4_decode_experts_command(Index workload_count, Index layer, bool cached,
                             [[loom::launch]] Bytes parameters, Bytes routed,
                             Bytes workspace, Bytes span, Bytes input,
                             Bytes ids, Bytes weights, Bytes shared_gate,
                             Bytes output);

[[loom::command_program, loom::symbol("qwen4_embedding")]] void
qwen4_embedding_command(bool draft, Index count,
                        [[loom::launch]] Bytes parameters, Bytes epoch,
                        Bytes input, Bytes output);

[[loom::command_program, loom::symbol("qwen4_vocabulary")]] void
qwen4_vocabulary_command(bool draft, bool expanded,
                         [[loom::launch]] Bytes parameters, Bytes epoch,
                         Bytes input, Bytes output);

[[loom::command_program, loom::symbol("qwen4_output_projection")]] void
qwen4_output_projection_command(bool expanded, [[loom::launch]] Bytes parameters,
                                Bytes epoch, Bytes input, Bytes output);

[[loom::command_program, loom::symbol("qwen4_decode_output")]] void
qwen4_decode_output_command([[loom::launch]] Bytes parameters, Bytes epoch,
                            Bytes residual, Bytes outputs);

#endif  // QWEN4_LOOM_MODEL_H_
