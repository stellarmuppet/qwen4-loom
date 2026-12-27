// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Four-stream hyper-connection mixing for Qwen4: grouped centered RMSNorm,
// low-rank down projection with quarter-scaled SiLU, sigmoid up mixing over
// four streams, block injection with quarter-scaled 2*sigmoid, and stream
// combine kernels.  Vectorized 8-channel lane schedules run on GPU targets;
// the same loops reduce to one lane on the CPU task target.

#include "../service.h"

#include <loomcxx/kernel.h>
#include <loomcxx/pipeline.h>
#include <loomcxx/target.h>
#include <loomcxx/view.h>

#include <stdfloat>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

static constexpr long long kHcHidden = 2048;
static constexpr long long kHcStreams = 4;
static constexpr long long kHcChannels = 8192;
static constexpr long long kHcRank = 256;

static LOOM_INLINE float hc_bf16_round(float value) {
  BFloat packed = static_cast<BFloat>(value);
  return static_cast<float>(packed);
}

static LOOM_INLINE float hc_sigmoid(float value) {
  float negative = -value;
  float exponential = loom::scalar::expf(negative);
  return 1.0f / (1.0f + exponential);
}

// --- Cohort dot helpers -------------------------------------------------

struct HcBatch4 {
  float v0;
  float v1;
  float v2;
  float v3;
};

[[loom::inline]]
static HcBatch4 hc_dot4_bf16(Index width, Index row, Index first, Index end,
                             ConstBytes input, ConstBytes weight, Index input_rows,
                             Index lane, Index lane_width) {
  loom::assume(loom::predicate::ge(first, 0));
  loom::assume(loom::predicate::ge(end, 1));
  loom::assume(loom::predicate::lt(first, end));
  Index last = end - Index{1};
  Index t0 = first;
  Index t1 = loom::index::min(first + Index{1}, last);
  Index t2 = loom::index::min(first + Index{2}, last);
  Index t3 = loom::index::min(first + Index{3}, last);
  loom::assume(loom::predicate::ge(last, 0) && loom::predicate::lt(last, end));
  loom::assume(loom::predicate::ge(t0, 0) && loom::predicate::lt(t0, end));
  loom::assume(loom::predicate::ge(t1, 0) && loom::predicate::lt(t1, end));
  loom::assume(loom::predicate::ge(t2, 0) && loom::predicate::lt(t2, end));
  loom::assume(loom::predicate::ge(t3, 0) && loom::predicate::lt(t3, end));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{input_rows, width});
  loom::assume(loom::predicate::ge(row, 0));
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, width});
  Index chunks = width / (lane_width * Index{8});
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  loom::assume(loom::predicate::ge(lane_width, 1));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  if (first + Index{1} >= end) {
    Float4 a0 = zero;
    for (Index k = Index{0}; k < chunks; k = k + Index{1}) {
      Index col = k * (lane_width * Index{8}) + lane * Index{8};
      loom::assume(loom::predicate::ge(col, 0));
      BFloat8 wv = loom::vector::load<BFloat8>(
          weight_view, loom::type::indices{row, col});
      BFloat8 x0 = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t0, col});
      a0 = loom::vector::dot2f(x0, wv, a0);
    }
    return {loom::vector::reduce::addf(a0, 0.0f), 0.0f, 0.0f, 0.0f};
  }
  Float4 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  for (Index k = Index{0}; k < chunks; k = k + Index{1}) {
    Index col = k * (lane_width * Index{8}) + lane * Index{8};
    loom::assume(loom::predicate::ge(col, 0));
    BFloat8 wv = loom::vector::load<BFloat8>(
        weight_view, loom::type::indices{row, col});
    BFloat8 x0 = loom::vector::load<BFloat8>(
        input_view, loom::type::indices{t0, col});
    a0 = loom::vector::dot2f(x0, wv, a0);
    if (first + Index{1} < end) {
      BFloat8 x1 = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t1, col});
      a1 = loom::vector::dot2f(x1, wv, a1);
    }
    if (first + Index{2} < end) {
      BFloat8 x2 = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t2, col});
      a2 = loom::vector::dot2f(x2, wv, a2);
    }
    if (first + Index{3} < end) {
      BFloat8 x3 = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t3, col});
      a3 = loom::vector::dot2f(x3, wv, a3);
    }
  }
  return {loom::vector::reduce::addf(a0, 0.0f),
          loom::vector::reduce::addf(a1, 0.0f),
          loom::vector::reduce::addf(a2, 0.0f),
          loom::vector::reduce::addf(a3, 0.0f)};
}

[[loom::inline]]
static HcBatch4 hc_dot4_f32(Index width, Index row, Index first, Index end,
                            ConstBytes input, ConstBytes weight, Index input_rows,
                            Index lane, Index lane_width) {
  loom::assume(loom::predicate::ge(first, 0));
  loom::assume(loom::predicate::ge(end, 1));
  loom::assume(loom::predicate::lt(first, end));
  Index last = end - Index{1};
  Index t0 = first;
  Index t1 = loom::index::min(first + Index{1}, last);
  Index t2 = loom::index::min(first + Index{2}, last);
  Index t3 = loom::index::min(first + Index{3}, last);
  loom::assume(loom::predicate::ge(last, 0) && loom::predicate::lt(last, end));
  loom::assume(loom::predicate::ge(t0, 0) && loom::predicate::lt(t0, end));
  loom::assume(loom::predicate::ge(t1, 0) && loom::predicate::lt(t1, end));
  loom::assume(loom::predicate::ge(t2, 0) && loom::predicate::lt(t2, end));
  loom::assume(loom::predicate::ge(t3, 0) && loom::predicate::lt(t3, end));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{input_rows, width});
  loom::assume(loom::predicate::ge(row, 0));
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_f32, Offset{0}, loom::type::indices{row + Index{1}, width});
  Index chunks = width / (lane_width * Index{8});
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  loom::assume(loom::predicate::ge(lane_width, 1));
  Float8 zero = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (first + Index{1} >= end) {
    Float8 a0 = zero;
    for (Index k = Index{0}; k < chunks; k = k + Index{1}) {
      Index col = k * (lane_width * Index{8}) + lane * Index{8};
      loom::assume(loom::predicate::ge(col, 0));
      Float8 wv = loom::vector::load<Float8>(
          weight_view, loom::type::indices{row, col});
      Float8 x0 = loom::convert<Float8>(loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t0, col}));
      a0 = loom::vector::fmaf(x0, wv, a0);
    }
    return {loom::vector::reduce::addf(a0, 0.0f), 0.0f, 0.0f, 0.0f};
  }
  Float8 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  for (Index k = Index{0}; k < chunks; k = k + Index{1}) {
    Index col = k * (lane_width * Index{8}) + lane * Index{8};
    loom::assume(loom::predicate::ge(col, 0));
    Float8 wv = loom::vector::load<Float8>(
        weight_view, loom::type::indices{row, col});
    Float8 x0 = loom::convert<Float8>(loom::vector::load<BFloat8>(
        input_view, loom::type::indices{t0, col}));
    a0 = loom::vector::fmaf(x0, wv, a0);
    if (first + Index{1} < end) {
      Float8 x1 = loom::convert<Float8>(loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t1, col}));
      a1 = loom::vector::fmaf(x1, wv, a1);
    }
    if (first + Index{2} < end) {
      Float8 x2 = loom::convert<Float8>(loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t2, col}));
      a2 = loom::vector::fmaf(x2, wv, a2);
    }
    if (first + Index{3} < end) {
      Float8 x3 = loom::convert<Float8>(loom::vector::load<BFloat8>(
          input_view, loom::type::indices{t3, col}));
      a3 = loom::vector::fmaf(x3, wv, a3);
    }
  }
  return {loom::vector::reduce::addf(a0, 0.0f),
          loom::vector::reduce::addf(a1, 0.0f),
          loom::vector::reduce::addf(a2, 0.0f),
          loom::vector::reduce::addf(a3, 0.0f)};
}

// --- Normalization -------------------------------------------------------

static loom::kernel::configuration configure_hc_normalize(bool neural_enabled,
                                                         Index row_capacity) {
  Index capped = loom::index::max(row_capacity, Index{1});
  Index workers = loom::index::min(capped, Index{64});
  Index active = neural_enabled ? workers : Index{0};
  return {{loom::index::cast<unsigned>(active),
           loom::index::cast<unsigned>(Index{kHcStreams}), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_hc_normalize), loom::symbol("hc_normalize")]]
void hc_normalize(Index capacity_argument, Bytes span_arg,
                  ConstBytes residual_arg, ConstBytes gamma_arg,
                  Bytes normalized_arg) {
  Index capacity = capacity_argument;
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Index end = read_epoch_token_count(span_arg, capacity);
  Bytes span = loom::buffer::assume::noalias(span_arg);
  ConstBytes residual_arg_n = loom::buffer::assume::noalias(residual_arg);
  ConstBytes gamma_arg_n = loom::buffer::assume::noalias(gamma_arg);
  Bytes normalized_arg_n = loom::buffer::assume::noalias(normalized_arg);
  (void)span;
  auto residual = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<const BFloat>(residual_arg_n),
      loom::type::indices{capacity});
  auto gamma = loom::buffer::view<kHcStreams, kHcHidden>(
      loom::buffer::cast<const float>(gamma_arg_n), {});
  auto output = loom::buffer::view<loom::type::dynamic, 4, kHcHidden>(
      loom::buffer::cast<BFloat>(normalized_arg_n),
      loom::type::indices{capacity});
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index stream = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  Index chunks = Index{256};
  loom::assume(loom::predicate::ge(stream, 0) &&
               loom::predicate::lt(stream, Index{kHcStreams}));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, capacity));
    Float8 sum_vec = Float8{0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f};
    for (Index chunk = lane; chunk < chunks; chunk = chunk + lane_width) {
      Index channel = chunk * Index{8};
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::le(channel, Index{kHcHidden - 8}));
      BFloat8 stored = loom::vector::load<BFloat8>(
          residual, loom::type::indices{token, stream, channel});
      Float8 values = loom::convert<Float8>(stored);
      sum_vec = loom::vector::fmaf(values, values, sum_vec);
    }
    float local = loom::vector::reduce::addf(sum_vec, 0.0f);
    float sum = loom::template_apply<qwen4_reduce_sum>(local);
    float inv_width = 1.0f / static_cast<float>(kHcHidden);
    float epsilon = 9.9999999999999995e-07f;
    float inverse = loom::scalar::rsqrtf(sum * inv_width + epsilon);
    Float8 inverse_vec = inverse;
    for (Index chunk = lane; chunk < chunks; chunk = chunk + lane_width) {
      Index channel = chunk * Index{8};
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::le(channel, Index{kHcHidden - 8}));
      BFloat8 stored = loom::vector::load<BFloat8>(
          residual, loom::type::indices{token, stream, channel});
      Float8 values = loom::convert<Float8>(stored);
      Float8 scales = loom::vector::load<Float8>(
          gamma, loom::type::indices{stream, channel});
      Float8 normalized = (values * inverse_vec) * scales;
      BFloat8 packed = loom::convert<BFloat8>(normalized);
      loom::vector::store(
          packed, output, loom::type::indices{token, stream, channel});
    }
  }
}

// --- Low-rank down projection -------------------------------------------

static loom::kernel::configuration configure_hc_down(Index active_rows) {
  (void)active_rows;
  Index workers = Index{4};
  return {{loom::index::cast<unsigned>(Index{kHcRank}),
           loom::index::cast<unsigned>(workers), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_hc_down), loom::symbol("hc_down")]]
void hc_down(Index capacity, Bytes epoch_arg, ConstBytes input_arg,
             ConstBytes weight_arg, Bytes output_arg) {
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Index end = read_epoch_token_count(epoch_arg, capacity);
  auto output = loom::buffer::view<loom::type::dynamic, kHcRank>(
      loom::buffer::cast<BFloat>(output_arg),
      loom::type::indices{capacity});
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, Index{kHcRank}));
  for (Index first = worker * Index{4}; first < end;
       first = first + workers * Index{4}) {
    loom::assume(loom::predicate::ge(first, 0) &&
                 loom::predicate::lt(first, capacity));
    HcBatch4 p = hc_dot4_bf16(Index{kHcChannels}, row, first, end, input_arg,
                              weight_arg, capacity, lane, lane_width);
    float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (first + Index{1} < end) {
      s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      if (first + Index{2} < end) {
        s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
        if (first + Index{3} < end) {
          s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
        }
      }
    }
    if (lane == Index{0}) {
      if (first < end) {
        float rounded = hc_bf16_round(s0 * 0.25f);
        float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
        loom::assume(loom::predicate::ge(first, 0) &&
                     loom::predicate::lt(first, capacity));
        loom::view::store(static_cast<BFloat>(activated), output, first, row);
      }
      if (first + Index{1} < end) {
        float rounded = hc_bf16_round(s1 * 0.25f);
        float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
        loom::view::store(static_cast<BFloat>(activated), output,
                          first + Index{1}, row);
      }
      if (first + Index{2} < end) {
        float rounded = hc_bf16_round(s2 * 0.25f);
        float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
        loom::view::store(static_cast<BFloat>(activated), output,
                          first + Index{2}, row);
      }
      if (first + Index{3} < end) {
        float rounded = hc_bf16_round(s3 * 0.25f);
        float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
        loom::view::store(static_cast<BFloat>(activated), output,
                          first + Index{3}, row);
      }
    }
  }
}

// --- Down projection with block injection -------------------------------

static loom::kernel::configuration configure_hc_down_inject(Index active_rows) {
  (void)active_rows;
  Index workers = Index{4};
  return {{loom::index::cast<unsigned>(Index{kHcRank + kHcStreams}),
           loom::index::cast<unsigned>(workers), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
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
  auto lowrank = loom::buffer::view<loom::type::dynamic, kHcRank>(
      loom::buffer::cast<BFloat>(lowrank_arg), loom::type::indices{tokens});
  auto injection = loom::buffer::view<loom::type::dynamic, kHcStreams>(
      loom::buffer::cast<float>(injection_arg), loom::type::indices{tokens});
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  bool projection = row < Index{kHcRank};
  Index injection_row = row - Index{kHcRank};
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, Index{kHcRank + kHcStreams}));
  if (projection) {
    loom::assume(loom::predicate::lt(row, Index{kHcRank}));
  } else {
    loom::assume(loom::predicate::ge(injection_row, 0) &&
                 loom::predicate::lt(injection_row, Index{kHcStreams}));
  }
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index first = worker * Index{4}; first < end;
       first = first + workers * Index{4}) {
    loom::assume(loom::predicate::ge(first, 0) &&
                 loom::predicate::lt(first, tokens));
    HcBatch4 p;
    if (projection) {
      p = hc_dot4_bf16(Index{kHcChannels}, row, first, end, normalized_arg,
                       down_weight_arg, tokens, lane, lane_width);
    } else if (packed_injection) {
      p = hc_dot4_bf16(Index{kHcChannels}, injection_row, first, end,
                       normalized_arg, injection_weight_arg, tokens, lane,
                       lane_width);
    } else {
      p = hc_dot4_f32(Index{kHcChannels}, injection_row, first, end,
                      normalized_arg, injection_weight_arg, tokens, lane,
                      lane_width);
    }
    float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (first + Index{1} < end) {
      s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      if (first + Index{2} < end) {
        s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
        if (first + Index{3} < end) {
          s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
        }
      }
    }
    if (lane == Index{0}) {
      if (first < end) {
        float rounded = hc_bf16_round(s0 * 0.25f);
        if (projection) {
          float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
          loom::view::store(static_cast<BFloat>(activated), lowrank, first, row);
        } else {
          float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
          loom::view::store(gate, injection, first, injection_row);
        }
      }
      if (first + Index{1} < end) {
        float rounded = hc_bf16_round(s1 * 0.25f);
        if (projection) {
          float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
          loom::view::store(static_cast<BFloat>(activated), lowrank,
                            first + Index{1}, row);
        } else {
          float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
          loom::view::store(gate, injection,
                            first + Index{1}, injection_row);
        }
      }
      if (first + Index{2} < end) {
        float rounded = hc_bf16_round(s2 * 0.25f);
        if (projection) {
          float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
          loom::view::store(static_cast<BFloat>(activated), lowrank,
                            first + Index{2}, row);
        } else {
          float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
          loom::view::store(gate, injection,
                            first + Index{2}, injection_row);
        }
      }
      if (first + Index{3} < end) {
        float rounded = hc_bf16_round(s3 * 0.25f);
        if (projection) {
          float activated = rounded / (1.0f + loom::scalar::expf(-rounded));
          loom::view::store(static_cast<BFloat>(activated), lowrank,
                            first + Index{3}, row);
        } else {
          float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
          loom::view::store(gate, injection,
                            first + Index{3}, injection_row);
        }
      }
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
  Index workers = Index{4};
  Index active = neural_enabled ? workers : Index{0};
  return {{loom::index::cast<unsigned>(Index{kHcStreams}),
           loom::index::cast<unsigned>(active), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

static LOOM_INLINE void hc_inject_only_body(bool packed_injection,
                                            Bytes span_arg,
                                            ConstBytes normalized_arg,
                                            ConstBytes injection_weight_arg,
                                            Bytes injection_arg) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span_arg, tokens);
  auto injection = loom::buffer::view<loom::type::dynamic, kHcStreams>(
      loom::buffer::cast<float>(injection_arg), loom::type::indices{tokens});
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, Index{kHcStreams}));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index first = worker * Index{4}; first < end;
       first = first + workers * Index{4}) {
    loom::assume(loom::predicate::ge(first, 0) &&
                 loom::predicate::lt(first, tokens));
    HcBatch4 p;
    if (packed_injection) {
      p = hc_dot4_bf16(Index{kHcChannels}, row, first, end, normalized_arg,
                       injection_weight_arg, tokens, lane, lane_width);
    } else {
      p = hc_dot4_f32(Index{kHcChannels}, row, first, end, normalized_arg,
                      injection_weight_arg, tokens, lane, lane_width);
    }
    float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (first + Index{1} < end) {
      s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      if (first + Index{2} < end) {
        s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
        if (first + Index{3} < end) {
          s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
        }
      }
    }
    if (lane == Index{0}) {
      if (first < end) {
        float rounded = hc_bf16_round(s0 * 0.25f);
        float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
        loom::view::store(gate, injection, first, row);
      }
      if (first + Index{1} < end) {
        float rounded = hc_bf16_round(s1 * 0.25f);
        float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
        loom::view::store(gate, injection,
                          first + Index{1}, row);
      }
      if (first + Index{2} < end) {
        float rounded = hc_bf16_round(s2 * 0.25f);
        float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
        loom::view::store(gate, injection,
                          first + Index{2}, row);
      }
      if (first + Index{3} < end) {
        float rounded = hc_bf16_round(s3 * 0.25f);
        float gate = hc_bf16_round(2.0f * hc_sigmoid(rounded));
        loom::view::store(gate, injection,
                          first + Index{3}, row);
      }
    }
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
  Index feature = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(feature, 0, kHcHidden - 1));
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  for (Index first = Index{0}; first < end; first = first + Index{4}) {
    Index last = end - Index{1};
    Index t0 = first;
    Index t1 = loom::index::min(first + Index{1}, last);
    Index t2 = loom::index::min(first + Index{2}, last);
    Index t3 = loom::index::min(first + Index{3}, last);
    loom::assume(loom::predicate::ge(last, 0) &&
                 loom::predicate::lt(last, capacity));
    loom::assume(loom::predicate::ge(t0, 0) &&
                 loom::predicate::lt(t0, capacity));
    loom::assume(loom::predicate::ge(t1, 0) &&
                 loom::predicate::lt(t1, capacity));
    loom::assume(loom::predicate::ge(t2, 0) &&
                 loom::predicate::lt(t2, capacity));
    loom::assume(loom::predicate::ge(t3, 0) &&
                 loom::predicate::lt(t3, capacity));
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (Index stream = Index{0}; stream < Index{kHcStreams};
         stream = stream + Index{1}) {
      Index weight_row = stream * Index{kHcHidden} + feature;
      loom::assume(loom::predicate::ge(weight_row, 0) &&
                   loom::predicate::lt(weight_row, Index{kHcChannels}));
      Float4 p0 = zero, p1 = zero, p2 = zero, p3 = zero;
      for (Index chunk = lane; chunk < Index{32};
           chunk = chunk + lane_width) {
        Index col = chunk * Index{8};
        loom::assume(loom::predicate::ge(col, 0) &&
                     loom::predicate::le(col, Index{kHcRank - 8}));
        BFloat8 wv = loom::vector::load<BFloat8>(
            weight, loom::type::indices{weight_row, col});
        BFloat8 x0 = loom::vector::load<BFloat8>(
            lowrank, loom::type::indices{t0, col});
        p0 = loom::vector::dot2f(x0, wv, p0);
        if (first + Index{1} < end) {
          BFloat8 x1 = loom::vector::load<BFloat8>(
              lowrank, loom::type::indices{t1, col});
          p1 = loom::vector::dot2f(x1, wv, p1);
        }
        if (first + Index{2} < end) {
          BFloat8 x2 = loom::vector::load<BFloat8>(
              lowrank, loom::type::indices{t2, col});
          p2 = loom::vector::dot2f(x2, wv, p2);
        }
        if (first + Index{3} < end) {
          BFloat8 x3 = loom::vector::load<BFloat8>(
              lowrank, loom::type::indices{t3, col});
          p3 = loom::vector::dot2f(x3, wv, p3);
        }
      }
      float s0 = loom::template_apply<qwen4_reduce_sum>(
          loom::vector::reduce::addf(p0, 0.0f));
      float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      if (first + Index{1} < end) {
        s1 = loom::template_apply<qwen4_reduce_sum>(
            loom::vector::reduce::addf(p1, 0.0f));
        if (first + Index{2} < end) {
          s2 = loom::template_apply<qwen4_reduce_sum>(
              loom::vector::reduce::addf(p2, 0.0f));
          if (first + Index{3} < end) {
            s3 = loom::template_apply<qwen4_reduce_sum>(
                loom::vector::reduce::addf(p3, 0.0f));
          }
        }
      }
      if (lane == Index{0}) {
        if (first < end) {
          float gate = hc_sigmoid(hc_bf16_round(s0));
          float value = static_cast<float>(
              loom::view::load(normalized, first, stream, feature));
          c0 = c0 + gate * value;
        }
        if (first + Index{1} < end) {
          float gate = hc_sigmoid(hc_bf16_round(s1));
          float value = static_cast<float>(
              loom::view::load(normalized, first + Index{1}, stream, feature));
          c1 = c1 + gate * value;
        }
        if (first + Index{2} < end) {
          float gate = hc_sigmoid(hc_bf16_round(s2));
          float value = static_cast<float>(
              loom::view::load(normalized, first + Index{2}, stream, feature));
          c2 = c2 + gate * value;
        }
        if (first + Index{3} < end) {
          float gate = hc_sigmoid(hc_bf16_round(s3));
          float value = static_cast<float>(
              loom::view::load(normalized, first + Index{3}, stream, feature));
          c3 = c3 + gate * value;
        }
      }
    }
    if (lane == Index{0}) {
      if (first < end) {
        loom::view::store(static_cast<BFloat>(c0 * 0.25f), mixed, t0, feature);
      }
      if (first + Index{1} < end) {
        loom::view::store(static_cast<BFloat>(c1 * 0.25f), mixed, t1, feature);
      }
      if (first + Index{2} < end) {
        loom::view::store(static_cast<BFloat>(c2 * 0.25f), mixed, t2, feature);
      }
      if (first + Index{3} < end) {
        loom::view::store(static_cast<BFloat>(c3 * 0.25f), mixed, t3, feature);
      }
    }
  }
}

static loom::kernel::configuration configure_hc_up_mix(bool neural_enabled,
                                                       Index row_capacity) {
  (void)row_capacity;
  Index active = neural_enabled ? Index{kHcHidden} : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_hc_up_mix), loom::symbol("hc_up_mix")]]
void hc_up_mix(Index capacity_argument, Bytes span_arg,
               ConstBytes normalized_arg, ConstBytes lowrank_arg,
               ConstBytes weight_arg, Bytes mixed_arg) {
  hc_up_mix_body(capacity_argument, span_arg, normalized_arg, lowrank_arg,
                 weight_arg, mixed_arg);
}

static loom::kernel::configuration configure_hc_matrix_up(Index active_rows) {
  (void)active_rows;
  return {{loom::index::cast<unsigned>(Index{kHcHidden}), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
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
  Index workers = Index{64};
  Index active = neural_enabled ? workers : Index{0};
  return {{loom::index::cast<unsigned>(Index{kHcStreams}),
           loom::index::cast<unsigned>(active), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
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
  Index stream = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(stream, 0) &&
               loom::predicate::lt(stream, Index{kHcStreams}));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    float gate = loom::view::load(injection, token, stream);
    Float8 gate_vec = gate;
    for (Index chunk = lane; chunk < Index{256}; chunk = chunk + lane_width) {
      Index channel = chunk * Index{8};
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::le(channel, Index{kHcHidden - 8}));
      BFloat8 r_stored = loom::vector::load<BFloat8>(
          residual, loom::type::indices{token, stream, channel});
      BFloat8 p_stored = loom::vector::load<BFloat8>(
          projected, loom::type::indices{token, channel});
      Float8 r = loom::convert<Float8>(r_stored);
      Float8 p = loom::convert<Float8>(p_stored);
      Float8 sum = loom::vector::fmaf(p, gate_vec, r);
      BFloat8 packed = loom::convert<BFloat8>(sum);
      loom::vector::store(
          packed, output, loom::type::indices{token, stream, channel});
    }
  }
}

static loom::kernel::configuration configure_hc_combine_normalize(
    Index live_rows) {
  Index capped = loom::index::max(live_rows, Index{1});
  Index workers = loom::index::min(capped, Index{64});
  return {{loom::index::cast<unsigned>(workers),
           loom::index::cast<unsigned>(Index{kHcStreams}), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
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
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index stream = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(stream, 0) &&
               loom::predicate::lt(stream, Index{kHcStreams}));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, tokens));
    float gate = loom::view::load(injection, token, stream);
    Float8 gate_vec = gate;
    Float8 sum_vec = Float8{0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f};
    for (Index chunk = lane; chunk < Index{256}; chunk = chunk + lane_width) {
      Index channel = chunk * Index{8};
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::le(channel, Index{kHcHidden - 8}));
      BFloat8 r_stored = loom::vector::load<BFloat8>(
          residual, loom::type::indices{token, stream, channel});
      BFloat8 p_stored = loom::vector::load<BFloat8>(
          projected, loom::type::indices{token, channel});
      Float8 r = loom::convert<Float8>(r_stored);
      Float8 p = loom::convert<Float8>(p_stored);
      Float8 combined = loom::vector::fmaf(p, gate_vec, r);
      BFloat8 packed = loom::convert<BFloat8>(combined);
      loom::vector::store(
          packed, output, loom::type::indices{token, stream, channel});
      Float8 rounded = loom::convert<Float8>(packed);
      sum_vec = loom::vector::fmaf(rounded, rounded, sum_vec);
    }
    float local = loom::vector::reduce::addf(sum_vec, 0.0f);
    float sum = loom::template_apply<qwen4_reduce_sum>(local);
    float inv_width = 1.0f / static_cast<float>(kHcHidden);
    float epsilon = 9.9999999999999995e-07f;
    float inverse = loom::scalar::rsqrtf(sum * inv_width + epsilon);
    Float8 inverse_vec = inverse;
    for (Index chunk = lane; chunk < Index{256}; chunk = chunk + lane_width) {
      Index channel = chunk * Index{8};
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::le(channel, Index{kHcHidden - 8}));
      BFloat8 stored = loom::vector::load<BFloat8>(
          output, loom::type::indices{token, stream, channel});
      Float8 values = loom::convert<Float8>(stored);
      Float8 scales = loom::vector::load<Float8>(
          gamma, loom::type::indices{stream, channel});
      Float8 normed = (values * inverse_vec) * scales;
      BFloat8 packed = loom::convert<BFloat8>(normed);
      loom::vector::store(
          packed, normalized, loom::type::indices{token, stream, channel});
    }
  }
}

// --- Cross-translation-unit command wrappers -----------------------------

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
