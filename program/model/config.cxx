// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 configuration defaults and geometry providers. Config definitions live
// here; other translation units read them through the headers so card
// overrides are never constant-folded (see docs/cxx-authoring-notes.md).

#include "model.h"

#include <loomcxx/target.h>

// --- Exact configuration defaults ----------------------------------------

[[loom::config("qwen4.experts.host_layers"),
  loom::where(loom::predicate::range(0, 40))]]
const Index qwen4_host_layers{40};

[[loom::config("qwen4.experts.retained"),
  loom::where(loom::predicate::range(0, 256))]]
const Index qwen4_retained{200};

[[loom::config("qwen_sparse.ple.cache_rows"),
  loom::where(loom::predicate::range(8, 1073741824) &&
              loom::predicate::power_of_two())]]
const Index qwen4_ple_cache_rows{131072};

[[loom::config("flash_next.token_count"),
  loom::where(loom::predicate::range(1, 32768))]]
const Index flash_next_token_count{384};

[[loom::config("flash_next.span_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
const Index flash_next_span_capacity{8};

[[loom::config("flash_next.context_capacity"),
  loom::where(loom::predicate::range(64, 262144) &&
              loom::predicate::multiple_of(64))]]
const Index flash_next_context_capacity{8192};

[[loom::config("flash_next.pool_capacity"),
  loom::where(loom::predicate::range(64, 2147483584) &&
              loom::predicate::multiple_of(64))]]
const Index flash_next_pool_capacity{8192};

[[loom::config("flash_next.verification_width"),
  loom::where(loom::predicate::range(0, 16))]]
const Index flash_next_verification_width{0};

[[loom::config("flash_next.dot_packet"),
  loom::where(loom::predicate::range(0, 1))]]
const Index flash_next_dot_packet{0};

[[loom::config("runner.qwen38.mixed_inputs"),
  loom::where(loom::predicate::range(0, 1))]]
const Index runner_qwen38_mixed_inputs{0};

[[loom::config("qwen38.packet_capacity"),
  loom::where(loom::predicate::range(2, 2147483646) &&
              loom::predicate::multiple_of(2))]]
const Index qwen38_packet_capacity{384};

[[loom::config("qwen4.rows"),
  loom::where(loom::predicate::range(1, 1024))]]
const Index qwen4_rows{8};

[[loom::config("dflash.linear.q8")]]
const bool dflash_linear_q8{false};

[[loom::config("dflash.confidence_percent"),
  loom::where(loom::predicate::range(0, 100))]]
const int dflash_confidence_percent{50};

[[loom::config("qwen4.draft.leading_tokens"),
  loom::where(loom::predicate::range(4096, 248044) &&
              loom::predicate::multiple_of(4))]]
const Index qwen4_draft_leading_tokens{248044};

[[loom::config("runner.qwen38.verification_width"),
  loom::where(loom::predicate::range(2, 8))]]
const Index runner_qwen38_verification_width{8};

[[loom::config("runner.qwen38.span_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
const Index runner_qwen38_span_capacity{1};

[[loom::config("qwen38.attention.cache_capacity"),
  loom::where(loom::predicate::range(1, 262144))]]
const Index qwen38_attention_cache_capacity{8192};

[[loom::config("qwen38.attention.pool_capacity"),
  loom::where(loom::predicate::range(0, 2147483584) &&
              loom::predicate::multiple_of(64))]]
const Index qwen38_attention_pool_capacity{8192};

[[loom::config("qwen38.feedback_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
const Index qwen38_feedback_capacity{8};

[[loom::config("flash_next.epoch_capacity"),
  loom::where(loom::predicate::range(1, 32768))]]
const Index flash_next_epoch_capacity{384};

[[loom::config("qwen4.checkpoint"),
  loom::where(loom::predicate::range(0, 2))]]
const Index qwen4_checkpoint{0};

[[loom::config("qwen4.activations.q8_1")]]
const bool qwen4_activations_q8_1{false};

// --- Geometry providers --------------------------------------------------

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_dimensions)
QwenDimensions qwen_dimensions_provider() {
  return {Index{Qwen4Hidden}, Index{Qwen4QueryHeads}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_stack)
QwenStack qwen_stack_provider() {
  // Ten groups, each holding three Gated DeltaNet layers and one QSA layer;
  // 32 Gated DeltaNet value heads.
  return {Index{10}, Index{32}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_key_head)
Index qwen_key_head_provider(Index value_head) {
  return value_head / Index{2};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_experts)
QwenExperts qwen_expert_shape_provider() {
  // 256 routed experts, top-8, intermediate width 512.
  return {Index{QwenExpertsCount}, Index{QwenRoutesPerToken},
          Index{QwenExpertChannels}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_ple_row)
QwenPleRow qwen_ple_row_provider() {
  // Native BF16 table: 128 BF16 values per row (256 bytes), 1,250,028 rows per
  // shard window (128 shards).
  return {Offset{Qwen4PleRowBytes}, static_cast<int>(Qwen4PleShardRows)};
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_lane_size)
[[loom::priority(20)]]
Index qwen4_lane_size_gpu() [[loom::where(loom::target::subgroup::size() == 32u)]] {
  return Index{32};
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_lane_size)
[[loom::priority(1)]]
Index qwen4_lane_size_cpu() { return Index{1}; }

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_sum)
[[loom::priority(20)]]
float qwen4_reduce_sum_gpu(float value)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  return loom::kernel::subgroup::reduce::addf(value);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_sum)
[[loom::priority(1)]]
float qwen4_reduce_sum_cpu(float value) { return value; }


LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_sum4)
[[loom::priority(20)]]
float qwen4_reduce_sum4_gpu(float value)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  return loom::kernel::subgroup::reduce::addf<4>(value);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_sum4)
[[loom::priority(1)]]
float qwen4_reduce_sum4_cpu(float value) { return value; }

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_max)
[[loom::priority(20)]]
float qwen4_reduce_max_gpu(float value)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  return loom::kernel::subgroup::reduce::maxnumf(value);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_max)
[[loom::priority(1)]]
float qwen4_reduce_max_cpu(float value) { return value; }

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_min_ui)
[[loom::priority(20)]]
unsigned int qwen4_reduce_min_ui_gpu(unsigned int value)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  return loom::kernel::subgroup::reduce::minui(value);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(qwen4_reduce_min_ui)
[[loom::priority(1)]]
unsigned int qwen4_reduce_min_ui_cpu(unsigned int value) { return value; }
