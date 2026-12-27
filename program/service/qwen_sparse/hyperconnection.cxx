// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Four-stream hyper-connection mixing for Qwen4: grouped centered RMSNorm,
// low-rank down projection with quarter-scaled SiLU, sigmoid up mixing over
// four streams, block injection with quarter-scaled 2*sigmoid, and stream
// combine kernels.  The portable schedules below preserve the numerical
// contract in docs/porting-notes.md (F32 accumulation, BF16 publication at
// the contract rounding points) while keeping the exported Loom kernel names
// and launch signatures of the preview program.

#include "../service.h"

#include <loomcxx/kernel.h>
#include <loomcxx/pipeline.h>
#include <loomcxx/view.h>

#include <stdfloat>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;
using Float = float;
using BFloat = std::bfloat16_t;

static constexpr long long kHcHidden = 2048;
static constexpr long long kHcStreams = 4;
static constexpr long long kHcChannels = 8192;
static constexpr long long kHcRank = 256;
static constexpr long long kHcThreads = 1;
static constexpr long long kHcGroupCap = 1024;

// The contract rounds linear outputs to BF16 before the activation and rounds
// the activation result back to BF16 (see qwen4_oracle hyperconnection).
static LOOM_INLINE float hc_bf16_round(float value) {
  BFloat packed = static_cast<BFloat>(value);
  return static_cast<float>(packed);
}

static LOOM_INLINE float hc_sigmoid(float value) {
  float negative = -value;
  float exponential = loom::scalar::expf(negative);
  return 1.0f / (1.0f + exponential);
}

static LOOM_INLINE Index hc_groups(Index tasks) {
  Index one{1};
  Index bounded = loom::index::min(loom::index::max(tasks, one),
                                   Index{kHcGroupCap});
  return bounded;
}

// Single-invocation workgroups keep the portable path buildable and runnable
// on the scalar CPU task target, which has no workitem-id contract.
static LOOM_INLINE Index hc_global_task() {
  return static_cast<Index>(loom::kernel::workgroup::id.x);
}

static LOOM_INLINE Index hc_global_stride() {
  return static_cast<Index>(loom::kernel::workgroup::count.x);
}

// --- Normalization -------------------------------------------------------

static loom::kernel::configuration configure_hc_normalize(bool neural_enabled,
                                                         Index row_capacity) {
  Index tasks = row_capacity * Index{kHcStreams};
  Index groups = hc_groups(tasks);
  Index active = neural_enabled ? groups : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_hc_normalize), loom::symbol("hc_normalize")]]
void hc_normalize(Index capacity_argument, Bytes span_arg,
                  ConstBytes residual_arg, ConstBytes gamma_arg,
                  Bytes normalized_arg) {
  Index capacity = capacity_argument;
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Index end = read_epoch_token_count(span_arg, capacity);
  auto residual = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<const BFloat>(residual_arg),
      loom::type::indices{capacity});
  auto gamma = loom::buffer::view<kHcStreams, kHcHidden>(
      loom::buffer::cast<const float>(gamma_arg), {});
  auto output = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<BFloat>(normalized_arg),
      loom::type::indices{capacity});
  Index total = end * Index{kHcStreams};
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / Index{kHcStreams};
    Index stream = task % Index{kHcStreams};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, capacity));
    loom::assume(loom::predicate::ge(stream, 0) &&
                 loom::predicate::lt(stream, Index{kHcStreams}));
    float sum = 0.0f;
    for (Index channel = Index{0}; channel < Index{kHcHidden};
         channel = channel + Index{1}) {
      float value = static_cast<float>(
          loom::view::load(residual, token, stream, channel));
      sum = sum + value * value;
    }
    float inv_width = 1.0f / static_cast<float>(kHcHidden);
    float epsilon = 9.9999999999999995e-07f;
    float variance = sum * inv_width + epsilon;
    float inverse = loom::scalar::rsqrtf(variance);
    for (Index channel = Index{0}; channel < Index{kHcHidden};
         channel = channel + Index{1}) {
      float value = static_cast<float>(
          loom::view::load(residual, token, stream, channel));
      float scale = loom::view::load(gamma, stream, channel);
      float normalized_value = value * inverse * scale;
      loom::view::store(static_cast<BFloat>(normalized_value), output, token,
                        stream, channel);
    }
  }
  (void)span_arg;
}

// --- Low-rank down projection -------------------------------------------

static loom::kernel::configuration configure_hc_down(Index active_rows) {
  Index tasks = active_rows * Index{kHcRank};
  Index groups = hc_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_hc_down), loom::symbol("hc_down")]]
void hc_down(Index capacity, Bytes epoch_arg, ConstBytes input_arg,
             ConstBytes weight_arg, Bytes output_arg) {
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Index end = read_epoch_token_count(epoch_arg, capacity);
  auto input = loom::buffer::view<loom::type::dynamic, kHcChannels>(
      loom::buffer::cast<const BFloat>(input_arg),
      loom::type::indices{capacity});
  auto weight = loom::buffer::view<kHcRank, kHcChannels>(
      loom::buffer::cast<const BFloat>(weight_arg), {});
  auto output = loom::buffer::view<loom::type::dynamic, kHcRank>(
      loom::buffer::cast<BFloat>(output_arg), loom::type::indices{capacity});
  Index total = end * Index{kHcRank};
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / Index{kHcRank};
    Index row = task % Index{kHcRank};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, capacity));
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, Index{kHcRank}));
    float sum = 0.0f;
    for (Index channel = Index{0}; channel < Index{kHcChannels};
         channel = channel + Index{1}) {
      float x = static_cast<float>(loom::view::load(input, token, channel));
      float w = static_cast<float>(loom::view::load(weight, row, channel));
      sum = sum + x * w;
    }
    float scaled = sum * 0.25f;
    float rounded = hc_bf16_round(scaled);
    float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
    loom::view::store(static_cast<BFloat>(activated), output, token, row);
  }
}

// --- Down projection with block injection -------------------------------

static loom::kernel::configuration configure_hc_down_inject(Index active_rows) {
  Index rows = Index{kHcRank + kHcStreams};
  Index tasks = active_rows * rows;
  Index groups = hc_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

static LOOM_INLINE void hc_down_inject_body(bool packed_injection,
                                            Bytes span_arg,
                                            ConstBytes normalized_arg,
                                            ConstBytes down_weight_arg,
                                            ConstBytes injection_weight_arg,
                                            Bytes lowrank_arg,
                                            Bytes injection_arg) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span_arg, tokens);
  auto normalized = loom::buffer::view<loom::type::dynamic, kHcChannels>(
      loom::buffer::cast<const BFloat>(normalized_arg),
      loom::type::indices{tokens});
  auto down = loom::buffer::view<kHcRank, kHcChannels>(
      loom::buffer::cast<const BFloat>(down_weight_arg), {});
  auto injection_weight_bf16 = loom::buffer::view<kHcStreams, kHcChannels>(
      loom::buffer::cast<const BFloat>(injection_weight_arg), {});
  auto injection_weight_f32 = loom::buffer::view<kHcStreams, kHcChannels>(
      loom::buffer::cast<const float>(injection_weight_arg), {});
  auto lowrank = loom::buffer::view<loom::type::dynamic, kHcRank>(
      loom::buffer::cast<BFloat>(lowrank_arg), loom::type::indices{tokens});
  auto injection = loom::buffer::view<loom::type::dynamic, kHcStreams>(
      loom::buffer::cast<float>(injection_arg), loom::type::indices{tokens});
  Index rows = Index{kHcRank + kHcStreams};
  Index total = end * rows;
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / rows;
    Index row = task % rows;
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, rows));
    float sum = 0.0f;
    if (row < Index{kHcRank}) {
      for (Index channel = Index{0}; channel < Index{kHcChannels};
           channel = channel + Index{1}) {
        float x = static_cast<float>(
            loom::view::load(normalized, token, channel));
        float w = static_cast<float>(loom::view::load(down, row, channel));
        sum = sum + x * w;
      }
      float rounded = hc_bf16_round(sum * 0.25f);
      float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
      loom::view::store(static_cast<BFloat>(activated), lowrank, token, row);
    } else {
      Index injection_row = row - Index{kHcRank};
      if (packed_injection) {
        for (Index channel = Index{0}; channel < Index{kHcChannels};
             channel = channel + Index{1}) {
          float x = static_cast<float>(
              loom::view::load(normalized, token, channel));
          float w = static_cast<float>(loom::view::load(
              injection_weight_bf16, injection_row, channel));
          sum = sum + x * w;
        }
      } else {
        for (Index channel = Index{0}; channel < Index{kHcChannels};
             channel = channel + Index{1}) {
          float x = static_cast<float>(
              loom::view::load(normalized, token, channel));
          float w = loom::view::load(injection_weight_f32, injection_row,
                                     channel);
          sum = sum + x * w;
        }
      }
      float rounded = hc_bf16_round(sum * 0.25f);
      float gate = 2.0f * hc_sigmoid(rounded);
      gate = hc_bf16_round(gate);
      loom::view::store(gate, injection, token, injection_row);
    }
  }
}

[[loom::kernel(configure_hc_down_inject), loom::symbol("hc_down_inject")]]
void hc_down_inject(Bytes span_arg, ConstBytes normalized_arg,
                    ConstBytes down_weight_arg, ConstBytes injection_weight_arg,
                    Bytes lowrank_arg, Bytes injection_arg) {
  bool packed_injection = false;
  hc_down_inject_body(packed_injection, span_arg, normalized_arg,
                      down_weight_arg, injection_weight_arg, lowrank_arg,
                      injection_arg);
}

[[loom::kernel(configure_hc_down_inject),
  loom::symbol("hc_down_inject_packed")]]
void hc_down_inject_packed(Bytes span_arg, ConstBytes normalized_arg,
                           ConstBytes down_weight_arg,
                           ConstBytes injection_weight_arg, Bytes lowrank_arg,
                           Bytes injection_arg) {
  bool packed_injection = true;
  hc_down_inject_body(packed_injection, span_arg, normalized_arg,
                      down_weight_arg, injection_weight_arg, lowrank_arg,
                      injection_arg);
}

// --- Injection-only kernels ---------------------------------------------

static loom::kernel::configuration configure_hc_inject_only(
    bool neural_enabled) {
  Index tokens = flash_next_token_count;
  Index tasks = tokens * Index{kHcStreams};
  Index groups = hc_groups(tasks);
  Index active = neural_enabled ? groups : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {1u, 1u, 1u}};
}

static LOOM_INLINE void hc_inject_only_body(bool packed_injection,
                                            Bytes span_arg,
                                            ConstBytes normalized_arg,
                                            ConstBytes injection_weight_arg,
                                            Bytes injection_arg) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span_arg, tokens);
  auto normalized = loom::buffer::view<loom::type::dynamic, kHcChannels>(
      loom::buffer::cast<const BFloat>(normalized_arg),
      loom::type::indices{tokens});
  auto injection_weight_bf16 = loom::buffer::view<kHcStreams, kHcChannels>(
      loom::buffer::cast<const BFloat>(injection_weight_arg), {});
  auto injection_weight_f32 = loom::buffer::view<kHcStreams, kHcChannels>(
      loom::buffer::cast<const float>(injection_weight_arg), {});
  auto injection = loom::buffer::view<loom::type::dynamic, kHcStreams>(
      loom::buffer::cast<float>(injection_arg), loom::type::indices{tokens});
  Index total = end * Index{kHcStreams};
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / Index{kHcStreams};
    Index row = task % Index{kHcStreams};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, Index{kHcStreams}));
    float sum = 0.0f;
    if (packed_injection) {
      for (Index channel = Index{0}; channel < Index{kHcChannels};
           channel = channel + Index{1}) {
        float x = static_cast<float>(
            loom::view::load(normalized, token, channel));
        float w = static_cast<float>(loom::view::load(
            injection_weight_bf16, row, channel));
        sum = sum + x * w;
      }
    } else {
      for (Index channel = Index{0}; channel < Index{kHcChannels};
           channel = channel + Index{1}) {
        float x = static_cast<float>(
            loom::view::load(normalized, token, channel));
        float w = loom::view::load(injection_weight_f32, row, channel);
        sum = sum + x * w;
      }
    }
    float rounded = hc_bf16_round(sum * 0.25f);
    float gate = 2.0f * hc_sigmoid(rounded);
    gate = hc_bf16_round(gate);
    loom::view::store(gate, injection, token, row);
  }
}

[[loom::kernel(configure_hc_inject_only), loom::symbol("hc_inject_only")]]
void hc_inject_only(Bytes span_arg, ConstBytes normalized_arg,
                    ConstBytes down_weight_arg, ConstBytes injection_weight_arg,
                    ConstBytes lowrank_arg, Bytes injection_arg) {
  (void)down_weight_arg;
  (void)lowrank_arg;
  bool packed_injection = false;
  hc_inject_only_body(packed_injection, span_arg, normalized_arg,
                      injection_weight_arg, injection_arg);
}

[[loom::kernel(configure_hc_inject_only),
  loom::symbol("hc_inject_only_packed")]]
void hc_inject_only_packed(Bytes span_arg, ConstBytes normalized_arg,
                           ConstBytes down_weight_arg,
                           ConstBytes injection_weight_arg,
                           ConstBytes lowrank_arg, Bytes injection_arg) {
  (void)down_weight_arg;
  (void)lowrank_arg;
  bool packed_injection = true;
  hc_inject_only_body(packed_injection, span_arg, normalized_arg,
                      injection_weight_arg, injection_arg);
}

// --- Up mix and matrix up -------------------------------------------------

static LOOM_INLINE void hc_up_mix_body(Index capacity_argument, Bytes span_arg,
                                       ConstBytes normalized_arg,
                                       ConstBytes lowrank_arg,
                                       ConstBytes weight_arg,
                                       Bytes mixed_arg) {
  Index capacity = capacity_argument;
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Index end = read_epoch_token_count(span_arg, capacity);
  auto normalized = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<const BFloat>(normalized_arg),
      loom::type::indices{capacity});
  auto lowrank = loom::buffer::view<loom::type::dynamic, kHcRank>(
      loom::buffer::cast<const BFloat>(lowrank_arg),
      loom::type::indices{capacity});
  auto weight = loom::buffer::view<kHcChannels, kHcRank>(
      loom::buffer::cast<const BFloat>(weight_arg), {});
  auto mixed = loom::buffer::view<loom::type::dynamic, kHcHidden>(
      loom::buffer::cast<BFloat>(mixed_arg), loom::type::indices{capacity});
  Index total = end * Index{kHcHidden};
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / Index{kHcHidden};
    Index feature = task % Index{kHcHidden};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, capacity));
    loom::assume(loom::predicate::ge(feature, 0) &&
                 loom::predicate::lt(feature, Index{kHcHidden}));
    float combined = 0.0f;
    for (Index stream = Index{0}; stream < Index{kHcStreams};
         stream = stream + Index{1}) {
      Index weight_row = stream * Index{kHcHidden} + feature;
      loom::assume(loom::predicate::ge(weight_row, 0) &&
                   loom::predicate::lt(weight_row, Index{kHcChannels}));
      float dot = 0.0f;
      for (Index rank = Index{0}; rank < Index{kHcRank};
           rank = rank + Index{1}) {
        float x = static_cast<float>(loom::view::load(lowrank, token, rank));
        float w = static_cast<float>(loom::view::load(weight, weight_row, rank));
        dot = dot + x * w;
      }
      float rounded = hc_bf16_round(dot);
      float gate = hc_sigmoid(rounded);
      float norm = static_cast<float>(
          loom::view::load(normalized, token, stream, feature));
      combined = combined + gate * norm;
    }
    float mean = combined * 0.25f;
    loom::view::store(static_cast<BFloat>(mean), mixed, token, feature);
  }
}

static loom::kernel::configuration configure_hc_up_mix(bool neural_enabled,
                                                       Index row_capacity) {
  Index tasks = row_capacity * Index{kHcHidden};
  Index groups = hc_groups(tasks);
  groups = loom::index::min(groups, Index{65536});
  Index active = neural_enabled ? groups : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_hc_up_mix), loom::symbol("hc_up_mix")]]
void hc_up_mix(Index capacity_argument, Bytes span_arg,
               ConstBytes normalized_arg, ConstBytes lowrank_arg,
               ConstBytes weight_arg, Bytes mixed_arg) {
  hc_up_mix_body(capacity_argument, span_arg, normalized_arg, lowrank_arg,
                 weight_arg, mixed_arg);
}

static loom::kernel::configuration configure_hc_matrix_up(Index active_rows) {
  Index tasks = active_rows * Index{kHcHidden};
  Index groups = hc_groups(tasks);
  groups = loom::index::min(groups, Index{65536});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_hc_matrix_up), loom::symbol("hc_matrix_up")]]
void hc_matrix_up(Bytes span_arg, ConstBytes normalized_arg,
                  ConstBytes input_arg, ConstBytes weight_arg,
                  Bytes output_arg) {
  Index capacity = flash_next_token_count;
  hc_up_mix_body(capacity, span_arg, normalized_arg, input_arg, weight_arg,
                 output_arg);
}

// --- Stream combine ------------------------------------------------------

static loom::kernel::configuration configure_hc_combine(bool neural_enabled) {
  Index tokens = flash_next_token_count;
  Index tasks = tokens * Index{kHcChannels};
  Index groups = hc_groups(tasks);
  groups = loom::index::min(groups, Index{65536});
  Index active = neural_enabled ? groups : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_hc_combine), loom::symbol("hc_combine")]]
void hc_combine(Bytes span_arg, ConstBytes residual_arg,
                ConstBytes projected_arg, ConstBytes injection_arg,
                Bytes output_arg) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span_arg, tokens);
  auto residual = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<const BFloat>(residual_arg),
      loom::type::indices{tokens});
  auto projected = loom::buffer::view<loom::type::dynamic, kHcHidden>(
      loom::buffer::cast<const BFloat>(projected_arg),
      loom::type::indices{tokens});
  auto injection = loom::buffer::view<loom::type::dynamic, kHcStreams>(
      loom::buffer::cast<const float>(injection_arg),
      loom::type::indices{tokens});
  auto output = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<BFloat>(output_arg), loom::type::indices{tokens});
  Index total = end * Index{kHcChannels};
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / Index{kHcChannels};
    Index within = task % Index{kHcChannels};
    Index stream = within / Index{kHcHidden};
    Index feature = within % Index{kHcHidden};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::ge(stream, 0) &&
                 loom::predicate::lt(stream, Index{kHcStreams}));
    loom::assume(loom::predicate::ge(feature, 0) &&
                 loom::predicate::lt(feature, Index{kHcHidden}));
    float residual_value = static_cast<float>(
        loom::view::load(residual, token, stream, feature));
    float projected_value = static_cast<float>(
        loom::view::load(projected, token, feature));
    float gate = loom::view::load(injection, token, stream);
    float sum = residual_value + projected_value * gate;
    loom::view::store(static_cast<BFloat>(sum), output, token, stream,
                      feature);
  }
}

static loom::kernel::configuration configure_hc_combine_normalize(
    Index live_rows) {
  Index tasks = live_rows * Index{kHcStreams};
  Index groups = hc_groups(tasks);
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_hc_combine_normalize),
  loom::symbol("hc_combine_normalize")]]
void hc_combine_normalize(Bytes span_arg, ConstBytes residual_arg,
                          ConstBytes projected_arg, ConstBytes injection_arg,
                          ConstBytes gamma_arg, Bytes output_arg,
                          Bytes normalized_arg) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span_arg, tokens);
  auto residual = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<const BFloat>(residual_arg),
      loom::type::indices{tokens});
  auto projected = loom::buffer::view<loom::type::dynamic, kHcHidden>(
      loom::buffer::cast<const BFloat>(projected_arg),
      loom::type::indices{tokens});
  auto injection = loom::buffer::view<loom::type::dynamic, kHcStreams>(
      loom::buffer::cast<const float>(injection_arg),
      loom::type::indices{tokens});
  auto gamma = loom::buffer::view<kHcStreams, kHcHidden>(
      loom::buffer::cast<const float>(gamma_arg), {});
  auto output = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<BFloat>(output_arg), loom::type::indices{tokens});
  auto normalized = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<BFloat>(normalized_arg),
      loom::type::indices{tokens});
  Index total = end * Index{kHcStreams};
  Index stride = hc_global_stride();
  for (Index task = hc_global_task(); task < total; task = task + stride) {
    loom::assume(loom::predicate::range(task, 0, total));
    Index token = task / Index{kHcStreams};
    Index stream = task % Index{kHcStreams};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::ge(stream, 0) &&
                 loom::predicate::lt(stream, Index{kHcStreams}));
    float gate = loom::view::load(injection, token, stream);
    float sum = 0.0f;
    for (Index feature = Index{0}; feature < Index{kHcHidden};
         feature = feature + Index{1}) {
      float residual_value = static_cast<float>(
          loom::view::load(residual, token, stream, feature));
      float projected_value = static_cast<float>(
          loom::view::load(projected, token, feature));
      float combined = residual_value + projected_value * gate;
      BFloat packed = static_cast<BFloat>(combined);
      loom::view::store(packed, output, token, stream, feature);
      float value = static_cast<float>(packed);
      sum = sum + value * value;
    }
    float inv_width = 1.0f / static_cast<float>(kHcHidden);
    float epsilon = 9.9999999999999995e-07f;
    float inverse = loom::scalar::rsqrtf(sum * inv_width + epsilon);
    for (Index feature = Index{0}; feature < Index{kHcHidden};
         feature = feature + Index{1}) {
      float value = static_cast<float>(
          loom::view::load(output, token, stream, feature));
      float scale = loom::view::load(gamma, stream, feature);
      float normed = value * inverse * scale;
      loom::view::store(static_cast<BFloat>(normed), normalized, token, stream,
                        feature);
    }
  }
}

// --- Cross-translation-unit command wrappers -----------------------------
//
// Loom C++ compiles configured kernels per translation unit and does not
// expose cross-TU kernel declarations, so the composition command programs
// call these command wrappers.  Each wrapper launches its kernel directly
// with the same workload and launch arguments as the preview declaration.

[[loom::command_program, loom::symbol("qwen4_hc_normalize_op")]]
void qwen4_hc_normalize_op(bool neural_enabled, Index row_capacity,
                           Index capacity_argument,
                           [[loom::launch]] Bytes span_arg,
                           ConstBytes residual_arg, ConstBytes gamma_arg,
                           Bytes normalized_arg) {
  loom::kernel::launch<hc_normalize>(
      loom::kernel::workload(neural_enabled, row_capacity), capacity_argument,
      span_arg, residual_arg, gamma_arg, normalized_arg);
}

[[loom::command_program, loom::symbol("qwen4_hc_down_op")]]
void qwen4_hc_down_op(Index active_rows, Index capacity,
                      [[loom::launch]] Bytes epoch, ConstBytes input,
                      ConstBytes weight, Bytes output) {
  loom::kernel::launch<hc_down>(loom::kernel::workload(active_rows), capacity,
                                epoch, input, weight, output);
}

[[loom::command_program, loom::symbol("qwen4_hc_down_inject_op")]]
void qwen4_hc_down_inject_op(Index active_rows, [[loom::launch]] Bytes span,
                             ConstBytes normalized, ConstBytes down_weight,
                             ConstBytes injection_weight, Bytes lowrank,
                             Bytes injection) {
  loom::kernel::launch<hc_down_inject>(
      loom::kernel::workload(active_rows), span, normalized, down_weight,
      injection_weight, lowrank, injection);
}

[[loom::command_program, loom::symbol("qwen4_hc_down_inject_packed_op")]]
void qwen4_hc_down_inject_packed_op(
    Index active_rows, [[loom::launch]] Bytes span, ConstBytes normalized,
    ConstBytes down_weight, ConstBytes injection_weight, Bytes lowrank,
    Bytes injection) {
  loom::kernel::launch<hc_down_inject_packed>(
      loom::kernel::workload(active_rows), span, normalized, down_weight,
      injection_weight, lowrank, injection);
}

[[loom::command_program, loom::symbol("qwen4_hc_inject_only_op")]]
void qwen4_hc_inject_only_op(bool neural_enabled,
                             [[loom::launch]] Bytes span,
                             ConstBytes normalized, ConstBytes down_weight,
                             ConstBytes injection_weight, ConstBytes lowrank,
                             Bytes injection) {
  loom::kernel::launch<hc_inject_only>(
      loom::kernel::workload(neural_enabled), span, normalized, down_weight,
      injection_weight, lowrank, injection);
}

[[loom::command_program, loom::symbol("qwen4_hc_inject_only_packed_op")]]
void qwen4_hc_inject_only_packed_op(
    bool neural_enabled, [[loom::launch]] Bytes span, ConstBytes normalized,
    ConstBytes down_weight, ConstBytes injection_weight, ConstBytes lowrank,
    Bytes injection) {
  loom::kernel::launch<hc_inject_only_packed>(
      loom::kernel::workload(neural_enabled), span, normalized, down_weight,
      injection_weight, lowrank, injection);
}

[[loom::command_program, loom::symbol("qwen4_hc_up_mix_op")]]
void qwen4_hc_up_mix_op(bool neural_enabled, Index row_capacity,
                        Index capacity_argument, [[loom::launch]] Bytes span,
                        ConstBytes normalized, ConstBytes lowrank,
                        ConstBytes weight, Bytes mixed) {
  loom::kernel::launch<hc_up_mix>(
      loom::kernel::workload(neural_enabled, row_capacity), capacity_argument,
      span, normalized, lowrank, weight, mixed);
}

[[loom::command_program, loom::symbol("qwen4_hc_matrix_up_op")]]
void qwen4_hc_matrix_up_op(Index active_rows, [[loom::launch]] Bytes span,
                           ConstBytes normalized, ConstBytes input,
                           ConstBytes weight, Bytes output) {
  loom::kernel::launch<hc_matrix_up>(loom::kernel::workload(active_rows), span,
                                     normalized, input, weight, output);
}

[[loom::command_program, loom::symbol("qwen4_hc_combine_op")]]
void qwen4_hc_combine_op(bool neural_enabled, [[loom::launch]] Bytes span,
                         ConstBytes residual, ConstBytes projected,
                         ConstBytes injection, Bytes output) {
  loom::kernel::launch<hc_combine>(
      loom::kernel::workload(neural_enabled), span, residual, projected,
      injection, output);
}

[[loom::command_program, loom::symbol("qwen4_hc_combine_normalize_op")]]
void qwen4_hc_combine_normalize_op(
    Index live_rows, [[loom::launch]] Bytes span, ConstBytes residual,
    ConstBytes projected, ConstBytes injection, ConstBytes gamma, Bytes output,
    Bytes normalized) {
  loom::kernel::launch<hc_combine_normalize>(
      loom::kernel::workload(live_rows), span, residual, projected, injection,
      gamma, output, normalized);
}
