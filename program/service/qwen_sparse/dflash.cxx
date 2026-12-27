// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// DFlash2 draft network, proposal chain, feature tap, and draft command
// programs. Ported from the archived Qwen4 preview package
// program/text/dflash/*.loom, program/text/qwen_sparse/dflash*.loom, and
// program/text/qwen_sparse/dflash_features.loom (Copyright 2026 AMD ROCm
// Software, MIT).

#include "../service.h"

#include <loomcxx/command.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>

#include <stdfloat>

using Half = std::float16_t;
using Half4 = std::float16_t __attribute__((ext_vector_type(4)));

[[loom::pure, loom::symbol("qwen_sparse.feature_origin")]]
Offset qwen_sparse_feature_origin(Index capacity);

// --- Pure geometry helpers -------------------------------------------------

[[loom::pure, loom::inline]]
static Index dflash_row_workers_formula(Index capacity, Index groups_per_row,
                                        Index units) {
  Index bounded = loom::index::min(units, Index{256});
  Index budget = bounded * Index{32};
  Index available = budget / groups_per_row;
  Index row_budget = loom::index::max(available, Index{1});
  return loom::index::min(capacity, row_budget);
}

[[loom::pure, loom::inline]]
static Index dflash_clamped_workers(Index desired, Index minimum) {
  return loom::index::max(desired, minimum);
}

// --- DFlash linear projection ---------------------------------------------

using DraftStripeView = loom::type::view<loom::type::shape<256>, const BFloat>;

// Map a logical BF16 matrix row/stripe into the checkpoint's 64 KiB panel
// permutation (16 x 8 transpose of 256-coefficient stripes).
[[loom::pure, loom::inline]]
static DraftStripeView dflash_panel_stripe(ConstBytes weight, Index row,
                                           Index width, Index column) {
  Index stripes = width / Index{256};
  Index col = column / Index{256};
  Index linear = row * stripes + col;
  Index tile = linear / Index{128};
  Index x = linear % Index{16};
  Index line = linear / Index{16};
  Index y = line % Index{8};
  Offset tile_bytes = Offset{65536};
  Offset stripe_bytes = Offset{512};
  Offset start = loom::index::scale(tile, tile_bytes);
  Index ordinal = x * Index{8} + y;
  Offset relative = loom::index::scale(ordinal, stripe_bytes);
  Offset origin = start + relative;
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  return loom::buffer::view<256>(weight_bf16, origin, {});
}

[[loom::inline]]
static BFloat8 dflash_activation8(bool packed, ConstBytes input, Offset origin,
                                  Index rows, Index inputs, Index row,
                                  Index col) {
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, rows));
  loom::assume(loom::predicate::ge(col, 0) &&
               loom::predicate::lt(col, inputs));
  if (packed) {
    auto in_bf16 = loom::buffer::cast<const BFloat>(input);
    auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
        in_bf16, origin, loom::type::indices{rows, inputs});
    return loom::vector::load<BFloat8>(view,
                                       loom::type::indices{row, col});
  }
  auto in_f32 = loom::buffer::cast<const float>(input);
  auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      in_f32, Offset{0}, loom::type::indices{rows, inputs});
  Float8 wide =
      loom::vector::load<Float8>(view, loom::type::indices{row, col});
  return loom::convert<BFloat8>(wide);
}

struct DflashBatch8 {
  float v0;
  float v1;
  float v2;
  float v3;
  float v4;
  float v5;
  float v6;
  float v7;
};

[[loom::inline]]
static DflashBatch8 dflash_linear_cohort(
    Index row, Index inputs, Index outputs, Index first, Index live,
    bool packed, Offset origin, ConstBytes input, ConstBytes weight,
    Index lane, Index group_size, bool q8) {
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, outputs));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  loom::assume(loom::predicate::multiple_of(inputs, Index{256}));
  loom::assume(loom::predicate::ge(first, 0) &&
               loom::predicate::lt(first, live));
  Index last = live - Index{1};
  Index t0 = first;
  Index t1 = loom::index::min(first + Index{1}, last);
  Index t2 = loom::index::min(first + Index{2}, last);
  Index t3 = loom::index::min(first + Index{3}, last);
  Index t4 = loom::index::min(first + Index{4}, last);
  Index t5 = loom::index::min(first + Index{5}, last);
  Index t6 = loom::index::min(first + Index{6}, last);
  Index t7 = loom::index::min(first + Index{7}, last);
  loom::assume(loom::predicate::ge(t0, 0) && loom::predicate::lt(t0, live));
  loom::assume(loom::predicate::ge(t1, 0) && loom::predicate::lt(t1, live));
  loom::assume(loom::predicate::ge(t2, 0) && loom::predicate::lt(t2, live));
  loom::assume(loom::predicate::ge(t3, 0) && loom::predicate::lt(t3, live));
  loom::assume(loom::predicate::ge(t4, 0) && loom::predicate::lt(t4, live));
  loom::assume(loom::predicate::ge(t5, 0) && loom::predicate::lt(t5, live));
  loom::assume(loom::predicate::ge(t6, 0) && loom::predicate::lt(t6, live));
  loom::assume(loom::predicate::ge(t7, 0) && loom::predicate::lt(t7, live));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  Float4 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  Float4 a4 = zero, a5 = zero, a6 = zero, a7 = zero;
  Index count = inputs / (group_size * Index{8});
  if (q8) {
    Index outputs_tiles = outputs / Index{16};
    Index packets = inputs / Index{16};
    Index blocks = inputs / Index{32};
    Index row_tile = row / Index{16};
    Index row_local = row - row_tile * Index{16};
    Offset code_bytes =
        loom::index::scale(outputs, loom::offset::cast(inputs));
    auto codes = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                    16, 16>(
        loom::buffer::cast<const signed char>(weight), Offset{0},
        loom::type::indices{outputs_tiles, packets});
    auto scales = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                     16>(
        loom::buffer::cast<const Half>(weight), code_bytes,
        loom::type::indices{outputs_tiles, blocks});
    for (Index k = Index{0}; k < count; k = k + Index{1}) {
      Index col = k * (group_size * Index{8}) + lane * Index{8};
      Index packet = col / Index{16};
      Index within = col - packet * Index{16};
      Index block = col / Index{32};
      loom::assume(loom::predicate::ge(col, 0) &&
                   loom::predicate::lt(col, inputs));
      loom::assume(loom::predicate::lt(within, Index{9}));
      loom::assume(loom::predicate::ge(packet, 0) &&
                   loom::predicate::lt(packet, packets));
      loom::assume(loom::predicate::ge(block, 0) &&
                   loom::predicate::lt(block, blocks));
      loom::assume(loom::predicate::ge(row_tile, 0) &&
                   loom::predicate::lt(row_tile, outputs_tiles));
      loom::assume(loom::predicate::ge(row_local, 0) &&
                   loom::predicate::lt(row_local, Index{16}));
      Int8Vector raw = loom::vector::load<Int8Vector>(
          codes, loom::type::indices{row_tile, packet, row_local, within});
      Half scale_h =
          loom::view::load(scales, row_tile, block, row_local);
      Float8 scale_vec = static_cast<float>(scale_h);
      Float8 signed_values = loom::convert<Float8>(raw);
      Float8 scaled = signed_values * scale_vec;
      BFloat8 w = loom::convert<BFloat8>(scaled);
      BFloat8 x0 = dflash_activation8(packed, input, origin, live, inputs, t0,
                                      col);
      BFloat8 x1 = dflash_activation8(packed, input, origin, live, inputs, t1,
                                      col);
      BFloat8 x2 = dflash_activation8(packed, input, origin, live, inputs, t2,
                                      col);
      BFloat8 x3 = dflash_activation8(packed, input, origin, live, inputs, t3,
                                      col);
      BFloat8 x4 = dflash_activation8(packed, input, origin, live, inputs, t4,
                                      col);
      BFloat8 x5 = dflash_activation8(packed, input, origin, live, inputs, t5,
                                      col);
      BFloat8 x6 = dflash_activation8(packed, input, origin, live, inputs, t6,
                                      col);
      BFloat8 x7 = dflash_activation8(packed, input, origin, live, inputs, t7,
                                      col);
      a0 = loom::vector::dot2f(x0, w, a0);
      a1 = loom::vector::dot2f(x1, w, a1);
      a2 = loom::vector::dot2f(x2, w, a2);
      a3 = loom::vector::dot2f(x3, w, a3);
      a4 = loom::vector::dot2f(x4, w, a4);
      a5 = loom::vector::dot2f(x5, w, a5);
      a6 = loom::vector::dot2f(x6, w, a6);
      a7 = loom::vector::dot2f(x7, w, a7);
    }
  } else {
    Index stripes = inputs / Index{256};
    for (Index k = Index{0}; k < count; k = k + Index{1}) {
      Index col = k * (group_size * Index{8}) + lane * Index{8};
      Index stripe_index = (k * group_size) / Index{32};
      Index within = (k * group_size) % Index{32} + lane;
      loom::assume(loom::predicate::ge(col, 0) &&
                   loom::predicate::lt(col, inputs));
      loom::assume(loom::predicate::ge(stripe_index, 0) &&
                   loom::predicate::lt(stripe_index, stripes));
      loom::assume(loom::predicate::ge(within, 0) &&
                   loom::predicate::lt(within, Index{32}));
      DraftStripeView stripe = dflash_panel_stripe(
          weight, row, inputs, stripe_index * Index{256});
      BFloat8 w = loom::vector::load<BFloat8>(
          stripe, loom::type::indices{within * Index{8}});
      BFloat8 x0 = dflash_activation8(packed, input, origin, live, inputs, t0,
                                      col);
      BFloat8 x1 = dflash_activation8(packed, input, origin, live, inputs, t1,
                                      col);
      BFloat8 x2 = dflash_activation8(packed, input, origin, live, inputs, t2,
                                      col);
      BFloat8 x3 = dflash_activation8(packed, input, origin, live, inputs, t3,
                                      col);
      BFloat8 x4 = dflash_activation8(packed, input, origin, live, inputs, t4,
                                      col);
      BFloat8 x5 = dflash_activation8(packed, input, origin, live, inputs, t5,
                                      col);
      BFloat8 x6 = dflash_activation8(packed, input, origin, live, inputs, t6,
                                      col);
      BFloat8 x7 = dflash_activation8(packed, input, origin, live, inputs, t7,
                                      col);
      a0 = loom::vector::dot2f(x0, w, a0);
      a1 = loom::vector::dot2f(x1, w, a1);
      a2 = loom::vector::dot2f(x2, w, a2);
      a3 = loom::vector::dot2f(x3, w, a3);
      a4 = loom::vector::dot2f(x4, w, a4);
      a5 = loom::vector::dot2f(x5, w, a5);
      a6 = loom::vector::dot2f(x6, w, a6);
      a7 = loom::vector::dot2f(x7, w, a7);
    }
  }
  return {loom::vector::reduce::addf(a0, 0.0f),
          loom::vector::reduce::addf(a1, 0.0f),
          loom::vector::reduce::addf(a2, 0.0f),
          loom::vector::reduce::addf(a3, 0.0f),
          loom::vector::reduce::addf(a4, 0.0f),
          loom::vector::reduce::addf(a5, 0.0f),
          loom::vector::reduce::addf(a6, 0.0f),
          loom::vector::reduce::addf(a7, 0.0f)};
}

static loom::kernel::configuration configure_dflash_linear(Index active,
                                                           Index outputs) {
  Index groups = outputs;
  Index padded = active + Index{7};
  Index batches = padded / Index{8};
  Index workers = loom::index::min(Index{2}, loom::index::max(batches, Index{1}));
  unsigned lane_width = loom::target::subgroup::size();
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(workers), 1u},
          {lane_width, 1u, 1u}};
}

[[loom::kernel(configure_dflash_linear), loom::symbol("dflash_linear")]]
void dflash_linear_kernel(Index capacity, Index inputs_arg, Index outputs_arg,
                          bool packed, Bytes epoch, Offset origin,
                          ConstBytes input, ConstBytes weight, Bytes output) {
  Index inputs = inputs_arg;
  Index outputs = outputs_arg;
  loom::assume(loom::predicate::range(inputs, 256, 32768) &&
               loom::predicate::multiple_of(inputs, 256));
  loom::assume(loom::predicate::range(outputs, 64, 32768) &&
               loom::predicate::multiple_of(outputs, 64));
  loom::assume(loom::predicate::range(capacity, 1, 32768));
  Index live = read_epoch_token_count(epoch, capacity);
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  bool q8 = dflash_linear_q8;
  if (loom::index::ult(row, outputs) && loom::index::ugt(live, Index{0})) {
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, outputs));
    Index base = worker * Index{8};
    Index step = workers * Index{8};
    for (Index first = base; first < live; first = first + step) {
      loom::assume(loom::predicate::ge(first, 0) &&
                   loom::predicate::lt(first, live));
      DflashBatch8 p = dflash_linear_cohort(
          row, inputs, outputs, first, live, packed, origin, input, weight,
          lane, group_size, q8);
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
      float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
      float s4 = loom::template_apply<qwen4_reduce_sum>(p.v4);
      float s5 = loom::template_apply<qwen4_reduce_sum>(p.v5);
      float s6 = loom::template_apply<qwen4_reduce_sum>(p.v6);
      float s7 = loom::template_apply<qwen4_reduce_sum>(p.v7);
      if (lane == Index{0}) {
        auto dst =
            loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
                loom::buffer::cast<float>(output), Offset{0},
                loom::type::indices{live, outputs});
        if (first < live) loom::view::store(s0, dst, first, row);
        if (first + Index{1} < live)
          loom::view::store(s1, dst, first + Index{1}, row);
        if (first + Index{2} < live)
          loom::view::store(s2, dst, first + Index{2}, row);
        if (first + Index{3} < live)
          loom::view::store(s3, dst, first + Index{3}, row);
        if (first + Index{4} < live)
          loom::view::store(s4, dst, first + Index{4}, row);
        if (first + Index{5} < live)
          loom::view::store(s5, dst, first + Index{5}, row);
        if (first + Index{6} < live)
          loom::view::store(s6, dst, first + Index{6}, row);
        if (first + Index{7} < live)
          loom::view::store(s7, dst, first + Index{7}, row);
      }
    }
  }
}

// --- DFlash normalization and SwiGLU --------------------------------------

static loom::kernel::configuration configure_dflash_norm(Index active) {
  Index workers = dflash_clamped_workers(active, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_dflash_norm), loom::symbol("dflash_norm")]]
void dflash_norm_kernel(Index capacity, bool compact, Bytes epoch,
                        ConstBytes input, ConstBytes weight, Bytes output) {
  Index live = read_epoch_token_count(epoch, capacity);
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index hidden = geom.hidden;
  Index block = runner_qwen38_verification_width;
  Index depth = block - Index{1};
  Index drop = live / block;
  Index selected = live - drop;
  Index rows = compact ? selected : live;
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  float epsilon = 9.9999999999999995e-07f;
  Index chunks = hidden / Index{8};
  Index last_channel = hidden - Index{8};
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const float>(input), Offset{0},
      loom::type::indices{capacity, hidden});
  auto weight_view = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(weight), Offset{0},
      loom::type::indices{hidden});
  Float8 zero = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row = worker; row < rows; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, rows));
    Index span = row / depth;
    Index source = row + span + Index{1};
    Index requested = compact ? source : row;
    loom::assume(loom::predicate::ge(requested, 0) &&
                 loom::predicate::lt(requested, capacity));
    Float8 sum_vec = zero;
    for (Index chunk = lane; chunk < chunks; chunk = chunk + group_size) {
      Index channel = chunk * Index{8};
      loom::assume(loom::predicate::ge(channel, 0) &&
                   loom::predicate::le(channel, last_channel));
      Float8 values = loom::vector::load<Float8>(
          input_view, loom::type::indices{requested, channel});
      sum_vec = loom::vector::fmaf(values, values, sum_vec);
    }
    float local = loom::vector::reduce::addf(sum_vec, 0.0f);
    float total = loom::template_apply<qwen4_reduce_sum>(local);
    float inverse =
        loom::scalar::approximate::rsqrtf(total / 2048.0f + epsilon);
    Float8 inverse_vec = inverse;
    if (compact) {
      auto out_view =
          loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
              loom::buffer::cast<BFloat>(output), Offset{0},
              loom::type::indices{rows, hidden});
      for (Index chunk = lane; chunk < chunks; chunk = chunk + group_size) {
        Index channel = chunk * Index{8};
        loom::assume(loom::predicate::ge(channel, 0) &&
                     loom::predicate::le(channel, last_channel));
        Float8 values = loom::vector::load<Float8>(
            input_view, loom::type::indices{requested, channel});
        BFloat8 scale_raw = loom::vector::load<BFloat8>(
            weight_view, loom::type::indices{channel});
        Float8 scales = loom::convert<Float8>(scale_raw);
        Float8 normalized = (values * inverse_vec) * scales;
        BFloat8 packed = loom::convert<BFloat8>(normalized);
        loom::vector::store(packed, out_view,
                            loom::type::indices{row, channel});
      }
    } else {
      auto out_view =
          loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
              loom::buffer::cast<float>(output), Offset{0},
              loom::type::indices{rows, hidden});
      for (Index chunk = lane; chunk < chunks; chunk = chunk + group_size) {
        Index channel = chunk * Index{8};
        loom::assume(loom::predicate::ge(channel, 0) &&
                     loom::predicate::le(channel, last_channel));
        Float8 values = loom::vector::load<Float8>(
            input_view, loom::type::indices{requested, channel});
        BFloat8 scale_raw = loom::vector::load<BFloat8>(
            weight_view, loom::type::indices{channel});
        Float8 scales = loom::convert<Float8>(scale_raw);
        Float8 normalized = (values * inverse_vec) * scales;
        loom::vector::store(normalized, out_view,
                            loom::type::indices{row, channel});
      }
    }
  }
}

static loom::kernel::configuration configure_dflash_swiglu(Index active) {
  Index workers = dflash_clamped_workers(active, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_dflash_swiglu), loom::symbol("dflash_swiglu")]]
void dflash_swiglu_kernel(Index capacity, Bytes epoch, ConstBytes gate,
                          ConstBytes up, Bytes output) {
  Index live = read_epoch_token_count(epoch, capacity);
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index intermediate = geom.hidden * Index{3};
  Index packets = intermediate / Index{8};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  auto gate_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                      8>(
      loom::buffer::cast<const float>(gate), Offset{0},
      loom::type::indices{capacity, packets});
  auto up_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                    8>(
      loom::buffer::cast<const float>(up), Offset{0},
      loom::type::indices{capacity, packets});
  auto out_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                     8>(
      loom::buffer::cast<float>(output), Offset{0},
      loom::type::indices{capacity, packets});
  Float8 one = Float8{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  for (Index row = worker; row < live; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, live));
    for (Index packet = lane; packet < packets; packet = packet + group_size) {
      loom::assume(loom::predicate::ge(packet, 0) &&
                   loom::predicate::lt(packet, packets));
      Float8 g = loom::vector::load<Float8>(
          gate_view, loom::type::indices{row, packet, Index{0}});
      Float8 u = loom::vector::load<Float8>(
          up_view, loom::type::indices{row, packet, Index{0}});
      Float8 negative = -g;
      Float8 exponential = loom::vector::approximate::expf(negative);
      Float8 denominator = one + exponential;
      Float8 silu = g / denominator;
      Float8 product = silu * u;
      loom::vector::store(product, out_view,
                          loom::type::indices{row, packet, Index{0}});
    }
  }
}

// --- Top-k and merge -------------------------------------------------------

[[loom::pure, loom::inline]]
static Index dflash_grid_workers(Index work) {
  Index units = Index{64};
  Index budget = units * Index{16};
  Index capped = loom::index::min(work, budget);
  return loom::index::max(capped, Index{1});
}

static loom::kernel::configuration configure_dflash_topk(Index active) {
  QwenDraftDomain domain = qwen4_draft_domain();
  Index tiles = active * domain.partitions;
  Index workers = dflash_grid_workers(tiles);
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_topk), loom::symbol("dflash_topk")]]
void dflash_topk_kernel(Index capacity, Bytes epoch, ConstBytes logits,
                        Bytes partial_values, Bytes partial_ids) {
  Index live = read_epoch_token_count(epoch, capacity);
  QwenDraftDomain domain = qwen4_draft_domain();
  Index columns = domain.columns;
  Index stride = domain.stride;
  Index partitions = domain.partitions;
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index tiles = live * partitions;
  auto logits_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          loom::buffer::cast<const BFloat>(logits), Offset{0},
          loom::type::indices{live, stride});
  auto out_vals = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<float>(partial_values), Offset{0},
      loom::type::indices{live * partitions, Index{16}});
  auto out_ids = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<int>(partial_ids), Offset{0},
      loom::type::indices{live * partitions, Index{16}});
  float negative = -__builtin_inff();
  int largest = 2147483647;
  for (Index tile = worker; tile < tiles; tile = tile + workers) {
    loom::assume(loom::predicate::ge(tile, 0) &&
                 loom::predicate::lt(tile, tiles));
    Index row = tile / partitions;
    Index partition = tile - row * partitions;
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, live));
    loom::assume(loom::predicate::ge(partition, 0) &&
                 loom::predicate::lt(partition, partitions));
    Index begin = partition * Index{4096};
    Index end = loom::index::min(begin + Index{4096}, columns);
    for (Index rank = Index{0}; rank < Index{16}; rank = rank + Index{1}) {
      loom::assume(loom::predicate::ge(rank, 0) &&
                   loom::predicate::lt(rank, Index{16}));
      loom::view::store(negative, out_vals, tile, rank);
      loom::view::store(largest, out_ids, tile, rank);
    }
    for (Index col = begin; col < end; col = col + Index{1}) {
      loom::assume(loom::predicate::ge(col, 0) &&
                   loom::predicate::lt(col, columns));
      float value = static_cast<float>(
          loom::view::load(logits_view, row, col));
      int id = loom::index::cast<int>(col);
      float worst = loom::view::load(out_vals, tile, Index{15});
      int worst_id = loom::view::load(out_ids, tile, Index{15});
      bool better = value > worst || (value == worst && id < worst_id);
      if (better) {
        Index pos = Index{15};
        for (Index step = Index{0}; step < Index{15};
             step = step + Index{1}) {
          Index prev = pos - Index{1};
          loom::assume(loom::predicate::ge(pos, 1) &&
                       loom::predicate::lt(pos, Index{16}));
          loom::assume(loom::predicate::ge(prev, 0) &&
                       loom::predicate::lt(prev, Index{16}));
          float prev_value = loom::view::load(out_vals, tile, prev);
          int prev_id = loom::view::load(out_ids, tile, prev);
          bool above = value > prev_value ||
                       (value == prev_value && id < prev_id);
          if (above) {
            loom::view::store(prev_value, out_vals, tile, pos);
            loom::view::store(prev_id, out_ids, tile, pos);
            pos = prev;
          }
        }
        loom::assume(loom::predicate::ge(pos, 0) &&
                     loom::predicate::lt(pos, Index{16}));
        loom::view::store(value, out_vals, tile, pos);
        loom::view::store(id, out_ids, tile, pos);
      }
    }
  }
}

static loom::kernel::configuration configure_dflash_merge(Index active) {
  Index workers = dflash_grid_workers(active);
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_merge), loom::symbol("dflash_merge")]]
void dflash_merge_kernel(Index capacity, Bytes epoch, ConstBytes partial_values,
                         ConstBytes partial_ids, Bytes scores, Bytes ids_out) {
  Index live = read_epoch_token_count(epoch, capacity);
  QwenDraftDomain domain = qwen4_draft_domain();
  Index partitions = domain.partitions;
  Index columns = partitions * Index{16};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto in_vals = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const float>(partial_values), Offset{0},
      loom::type::indices{live, columns});
  auto in_ids = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const int>(partial_ids), Offset{0},
      loom::type::indices{live, columns});
  auto out_vals = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<float>(scores), Offset{0},
      loom::type::indices{live, Index{16}});
  auto out_ids = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<int>(ids_out), Offset{0},
      loom::type::indices{live, Index{16}});
  float negative = -__builtin_inff();
  int largest = 2147483647;
  for (Index row = worker; row < live; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, live));
    for (Index rank = Index{0}; rank < Index{16}; rank = rank + Index{1}) {
      loom::assume(loom::predicate::ge(rank, 0) &&
                   loom::predicate::lt(rank, Index{16}));
      loom::view::store(negative, out_vals, row, rank);
      loom::view::store(largest, out_ids, row, rank);
    }
    for (Index col = Index{0}; col < columns; col = col + Index{1}) {
      loom::assume(loom::predicate::ge(col, 0) &&
                   loom::predicate::lt(col, columns));
      float value = loom::view::load(in_vals, row, col);
      int id = loom::view::load(in_ids, row, col);
      float worst = loom::view::load(out_vals, row, Index{15});
      int worst_id = loom::view::load(out_ids, row, Index{15});
      bool better = value > worst || (value == worst && id < worst_id);
      if (better) {
        Index pos = Index{15};
        for (Index step = Index{0}; step < Index{15};
             step = step + Index{1}) {
          Index prev = pos - Index{1};
          loom::assume(loom::predicate::ge(pos, 1) &&
                       loom::predicate::lt(pos, Index{16}));
          loom::assume(loom::predicate::ge(prev, 0) &&
                       loom::predicate::lt(prev, Index{16}));
          float prev_value = loom::view::load(out_vals, row, prev);
          int prev_id = loom::view::load(out_ids, row, prev);
          bool above = value > prev_value ||
                       (value == prev_value && id < prev_id);
          if (above) {
            loom::view::store(prev_value, out_vals, row, pos);
            loom::view::store(prev_id, out_ids, row, pos);
            pos = prev;
          }
        }
        loom::assume(loom::predicate::ge(pos, 0) &&
                     loom::predicate::lt(pos, Index{16}));
        loom::view::store(value, out_vals, row, pos);
        loom::view::store(id, out_ids, row, pos);
      }
    }
  }
}

// --- Draft attention helpers ----------------------------------------------

struct DraftPair {
  float a;
  float b;
};

[[loom::inline]]
static DraftPair dflash_rotate_pair(float a, float b, float inverse,
                                    Index left, float wa, float wb,
                                    Index position) {
  float sa = (a * inverse) * wa;
  float sb = (b * inverse) * wb;
  float pair_f =
      static_cast<float>(loom::index::cast<unsigned int>(left));
  float position_f =
      static_cast<float>(loom::index::cast<unsigned int>(position));
  float log_step = loom::template_apply<qwen4_draft_rotary_step>();
  float frequency = loom::scalar::approximate::expf(pair_f * log_step);
  float angle = position_f * frequency;
  float sine = loom::scalar::approximate::sinf(angle);
  float cosine = loom::scalar::approximate::cosf(angle);
  return {sa * cosine - sb * sine, sb * cosine + sa * sine};
}

[[loom::inline]]
static float dflash_head_inverse(Index tokens, Index heads, Index token,
                                 Index head, ConstBytes input) {
  auto input_f32 = loom::buffer::cast<const float>(input);
  auto x = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
      input_f32, Offset{0}, loom::type::indices{tokens, heads});
  float sum = 0.0f;
  for (Index channel = Index{0}; channel < Index{128};
       channel = channel + Index{1}) {
    float value = loom::view::load(x, token, head, channel);
    sum = loom::scalar::fmaf(value, value, sum);
  }
  return loom::scalar::approximate::rsqrtf(
      sum / 128.0f + 9.9999999999999995e-07f);
}

[[loom::inline]]
static void dflash_prepare_key_value(Index tokens, Index storage, Index token,
                                     Index destination, Index head,
                                     Index position, Offset key_origin,
                                     Offset value_origin, ConstBytes key,
                                     ConstBytes value, ConstBytes weight,
                                     Bytes cache) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index kv_heads = geom.kv_heads;
  auto key_f32 = loom::buffer::cast<const float>(key);
  auto kview = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                  128>(
      key_f32, Offset{0}, loom::type::indices{tokens, kv_heads});
  auto value_f32 = loom::buffer::cast<const float>(value);
  auto vview = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                  128>(
      value_f32, Offset{0}, loom::type::indices{tokens, kv_heads});
  auto weight_bf = loom::buffer::cast<const BFloat>(weight);
  auto wview = loom::buffer::view<128>(weight_bf, Offset{0}, {});
  auto cache_half = loom::buffer::cast<Half>(cache);
  auto keys = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
      cache_half, key_origin, loom::type::indices{storage, kv_heads});
  auto values =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
          cache_half, value_origin, loom::type::indices{storage, kv_heads});
  float inverse = dflash_head_inverse(tokens, kv_heads, token, head, key);
  for (Index left = Index{0}; left < Index{64}; left = left + Index{1}) {
    Index right = left + Index{64};
    float a = loom::view::load(kview, token, head, left);
    float b = loom::view::load(kview, token, head, right);
    float wa = static_cast<float>(loom::view::load(wview, left));
    float wb = static_cast<float>(loom::view::load(wview, right));
    DraftPair pair =
        dflash_rotate_pair(a, b, inverse, left, wa, wb, position);
    loom::view::store(static_cast<Half>(pair.a), keys, destination, head,
                      left);
    loom::view::store(static_cast<Half>(pair.b), keys, destination, head,
                      right);
    float va = loom::view::load(vview, token, head, left);
    float vb = loom::view::load(vview, token, head, right);
    loom::view::store(static_cast<Half>(va), values, destination, head, left);
    loom::view::store(static_cast<Half>(vb), values, destination, head,
                      right);
  }
}

// --- Draft query / block / context preparation ----------------------------

static loom::kernel::configuration configure_dflash_query_prepare(Index spans) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index block_length = runner_qwen38_verification_width;
  Index units = Index{64};
  Index per_owner = block_length * geom.queries;
  Index workers = dflash_row_workers_formula(spans, per_owner, units);
  workers = dflash_clamped_workers(workers, Index{1});
  return {{loom::index::cast<unsigned>(block_length),
           loom::index::cast<unsigned>(geom.queries),
           loom::index::cast<unsigned>(workers)},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_query_prepare),
  loom::symbol("qwen38_dflash_query_prepare")]]
void qwen38_dflash_query_prepare_kernel(Index capacity, Bytes epoch,
                                        ConstBytes input, ConstBytes weight,
                                        Bytes output) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index heads = geom.queries;
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index span_step = static_cast<Index>(loom::kernel::workgroup::count.z);
  Index span_count = read_epoch_span_count(epoch);
  Index relative = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index head = static_cast<Index>(loom::kernel::workgroup::id.y);
  auto input_f32 = loom::buffer::cast<const float>(input);
  auto x = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
      input_f32, Offset{0}, loom::type::indices{capacity, heads});
  auto weight_bf = loom::buffer::cast<const BFloat>(weight);
  auto wview = loom::buffer::view<128>(weight_bf, Offset{0}, {});
  auto y = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
      loom::buffer::cast<float>(output), Offset{0},
      loom::type::indices{capacity, heads});
  for (Index span = first_span; span < span_count; span = span + span_step) {
    SpanBindingResult b = qwen38_span_binding(epoch, span);
    int source_word = qwen38_span_source_position(epoch, span);
    Index source_position = loom::index::cast(source_word);
    Index token_value = b.begin + relative;
    loom::assume(loom::predicate::ge(token_value, 0) &&
                 loom::predicate::lt(token_value, capacity));
    Index token = token_value;
    Index absolute = source_position + relative;
    float inverse = dflash_head_inverse(capacity, heads, token, head, input);
    for (Index left = Index{0}; left < Index{64}; left = left + Index{1}) {
      Index right = left + Index{64};
      float a = loom::view::load(x, token, head, left);
      float bb = loom::view::load(x, token, head, right);
      float wa = static_cast<float>(loom::view::load(wview, left));
      float wb = static_cast<float>(loom::view::load(wview, right));
      DraftPair pair =
          dflash_rotate_pair(a, bb, inverse, left, wa, wb, absolute);
      loom::view::store(pair.a, y, token, head, left);
      loom::view::store(pair.b, y, token, head, right);
    }
  }
}

static loom::kernel::configuration configure_dflash_block_prepare(Index spans) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index block_length = runner_qwen38_verification_width;
  Index units = Index{64};
  Index per_owner = block_length * geom.kv_heads;
  Index workers = dflash_row_workers_formula(spans, per_owner, units);
  workers = dflash_clamped_workers(workers, Index{1});
  return {{loom::index::cast<unsigned>(block_length),
           loom::index::cast<unsigned>(geom.kv_heads),
           loom::index::cast<unsigned>(workers)},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_block_prepare),
  loom::symbol("qwen38_dflash_block_prepare")]]
void qwen38_dflash_block_prepare_kernel(Index capacity, Bytes epoch,
                                        ConstBytes key, ConstBytes value,
                                        ConstBytes weight, Bytes cache) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index kv_heads = geom.kv_heads;
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index span_step = static_cast<Index>(loom::kernel::workgroup::count.z);
  Index span_count = read_epoch_span_count(epoch);
  Index relative = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index head = static_cast<Index>(loom::kernel::workgroup::id.y);
  Offset head_bytes{256};
  Offset token_bytes = loom::index::scale(kv_heads, head_bytes);
  Offset values = loom::index::scale(capacity, token_bytes);
  for (Index span = first_span; span < span_count; span = span + span_step) {
    SpanBindingResult b = qwen38_span_binding(epoch, span);
    int source_word = qwen38_span_source_position(epoch, span);
    Index source_position = loom::index::cast(source_word);
    Index token_value = b.begin + relative;
    loom::assume(loom::predicate::ge(token_value, 0) &&
                 loom::predicate::lt(token_value, capacity));
    Index token = token_value;
    Index absolute = source_position + relative;
    dflash_prepare_key_value(capacity, capacity, token, token, head,
                             absolute, Offset{0}, values, key, value, weight,
                             cache);
  }
}

static loom::kernel::configuration configure_dflash_context_prepare(
    Index token_extent, Index span_capacity) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index units = Index{64};
  Index bounded = loom::index::min(units, Index{156});
  Index budget = bounded * Index{64};
  SpanWorkersResult sw = qwen38_span_workers(
      loom::index::max(token_extent, Index{1}),
      loom::index::max(span_capacity, Index{1}), geom.kv_heads, budget);
  Index row_workers = loom::index::max(sw.row_workers, Index{1});
  Index span_workers = loom::index::max(sw.span_workers, Index{1});
  return {{loom::index::cast<unsigned>(row_workers),
           loom::index::cast<unsigned>(geom.kv_heads),
           loom::index::cast<unsigned>(span_workers)},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_context_prepare),
  loom::symbol("qwen38_dflash_context_prepare")]]
void qwen38_dflash_context_prepare_kernel(Index capacity, Bytes epoch,
                                          Bytes rows, Offset layer_origin,
                                          ConstBytes key, ConstBytes value,
                                          ConstBytes weight, Bytes cache) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index kv_heads = geom.kv_heads;
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index span_step = static_cast<Index>(loom::kernel::workgroup::count.z);
  Index first_row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index row_step = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index head = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index span_count = read_epoch_span_count(epoch);
  for (Index span = first_span; span < span_count; span = span + span_step) {
    SpanBindingResult b = qwen38_span_binding(epoch, span);
    auto epoch_i32 = loom::buffer::cast<const int>(epoch);
    auto control = loom::buffer::view<6>(epoch_i32, b.control_origin, {});
    int count_word = loom::view::load(control, Index{0});
    int position_word = loom::view::load(control, Index{1});
    int source_word = qwen38_span_source_position(epoch, span);
    Index count = loom::index::cast(count_word);
    Index position = loom::index::cast(position_word);
    Index source_position = loom::index::cast(source_word);
    loom::assume(loom::predicate::range(count, 0, 32768));
    loom::assume(loom::predicate::range(position, 0, 262143));
    for (Index relative = first_row; relative < count;
         relative = relative + row_step) {
      Index token_value = b.begin + relative;
      loom::assume(loom::predicate::ge(token_value, 0) &&
                   loom::predicate::lt(token_value, capacity));
      Index token = token_value;
      Index absolute = position + relative;
      Index source_absolute = source_position + relative;
      Index logical = qwen38_attention_cache_capacity;
      Index pool = qwen38_attention_pool_capacity;
      bool paged = pool != Index{0};
      Index storage = paged ? pool : logical;
      Offset key_origin = qwen38_row_kv_origin(rows, b.row, layer_origin);
      Offset head_bytes{256};
      Offset token_bytes = loom::index::scale(kv_heads, head_bytes);
      Offset plane_bytes = loom::index::scale(storage, token_bytes);
      Offset value_origin = key_origin + plane_bytes;
      Offset map_origin = qwen38_row_kv_map_origin(rows, b.row);
      loom::assume(loom::predicate::ge(absolute, 0) &&
                   loom::predicate::lt(absolute, logical));
      Index logical_position = absolute;
      Index destination = qwen38_kv_position(logical, rows, map_origin,
                                             logical_position, pool);
      loom::assume(loom::predicate::ge(destination, 0) &&
                   loom::predicate::lt(destination, storage));
      dflash_prepare_key_value(capacity, storage, token, destination, head,
                               source_absolute, key_origin, value_origin, key,
                               value, weight, cache);
    }
  }
}

// --- Draft proposal attention ---------------------------------------------

static loom::kernel::configuration configure_dflash_attention(Index spans) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index block_length = runner_qwen38_verification_width;
  Index units = Index{64};
  Index per_owner = block_length * geom.queries;
  Index workers = dflash_row_workers_formula(spans, per_owner, units);
  workers = dflash_clamped_workers(workers, Index{1});
  return {{loom::index::cast<unsigned>(block_length),
           loom::index::cast<unsigned>(geom.queries),
           loom::index::cast<unsigned>(workers)},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_dflash_attention),
  loom::symbol("qwen38_dflash_attention")]]
void qwen38_dflash_attention_kernel(Index capacity, Bytes epoch, Bytes rows,
                                    Offset layer_origin, ConstBytes query,
                                    ConstBytes block_cache, Bytes context,
                                    Bytes output) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index heads = geom.queries;
  Index kv_heads = geom.kv_heads;
  bool causal = geom.causal;
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index span_step = static_cast<Index>(loom::kernel::workgroup::count.z);
  Index span_count = read_epoch_span_count(epoch);
  Index relative = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index head = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index block_length = runner_qwen38_verification_width;
  Index window_tail{2047};
  float scale = 0.088388347648318447f;
  Index queries_per_key = heads / kv_heads;
  Index kv_head = head / queries_per_key;
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  auto query_f32 = loom::buffer::cast<const float>(query);
  auto q = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
      query_f32, Offset{0}, loom::type::indices{capacity, heads});
  auto block_half = loom::buffer::cast<const Half>(block_cache);
  auto cache_half = loom::buffer::cast<const Half>(context);
  auto y = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
      loom::buffer::cast<float>(output), Offset{0},
      loom::type::indices{capacity, heads});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  for (Index span = first_span; span < span_count; span = span + span_step) {
    loom::assume(loom::predicate::ge(span, 0) &&
                 loom::predicate::lt(span, span_count));
    SpanBindingResult b = qwen38_span_binding(epoch, span);
    auto epoch_i32 = loom::buffer::cast<const int>(epoch);
    auto control = loom::buffer::view<6>(epoch_i32, b.control_origin, {});
    int position_word = loom::view::load(control, Index{1});
    Index position = loom::index::cast(position_word);
    loom::assume(loom::predicate::range(position, 0, 262143));
    Index token_value = b.begin + relative;
    loom::assume(loom::predicate::ge(token_value, 0) &&
                 loom::predicate::lt(token_value, capacity));
    Index token = token_value;
    Index absolute = position + relative;
    Index earliest = loom::index::max(absolute, window_tail);
    Index start = earliest - window_tail;
    Index history = position - start;
    Index through_query = relative + Index{1};
    Index current = causal ? through_query : block_length;
    Index visible = history + current;
    loom::assume(loom::predicate::range(visible, 1, 2048));
    Index logical = qwen38_attention_cache_capacity;
    Index pool = qwen38_attention_pool_capacity;
    bool paged = pool != Index{0};
    Index storage = paged ? pool : logical;
    Offset key_origin = qwen38_row_kv_origin(rows, b.row, layer_origin);
    Offset head_bytes{256};
    Offset token_bytes = loom::index::scale(kv_heads, head_bytes);
    Offset plane_bytes = loom::index::scale(storage, token_bytes);
    Offset value_origin = key_origin + plane_bytes;
    Offset map_origin = qwen38_row_kv_map_origin(rows, b.row);
    Offset block_value_origin = loom::index::scale(capacity, token_bytes);
    auto block_k =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
            block_half, Offset{0}, loom::type::indices{capacity, kv_heads});
    auto block_v =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
            block_half, block_value_origin,
            loom::type::indices{capacity, kv_heads});
    auto context_k =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
            cache_half, key_origin, loom::type::indices{storage, kv_heads});
    auto context_v =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 128>(
            cache_half, value_origin, loom::type::indices{storage, kv_heads});
    float maximum = -__builtin_inff();
    for (Index key = Index{0}; key < visible; key = key + Index{1}) {
      loom::assume(loom::predicate::ge(key, 0) &&
                   loom::predicate::lt(key, visible));
      float dot_partial = 0.0f;
      for (Index kchunk = lane; kchunk < Index{32};
           kchunk = kchunk + group_size) {
        loom::assume(loom::predicate::ge(kchunk, 0) &&
                     loom::predicate::lt(kchunk, Index{32}));
        Index ch = kchunk * Index{4};
        loom::assume(loom::predicate::ge(ch, 0) &&
                     loom::predicate::le(ch, Index{124}));
        Float4 qv = loom::vector::load<Float4>(
            q, loom::type::indices{token, head, ch});
        Float4 kv;
        if (loom::index::ult(key, history)) {
          Index logical_value = start + key;
          loom::assume(loom::predicate::ge(logical_value, 0) &&
                       loom::predicate::lt(logical_value, logical));
          Index logical_position = logical_value;
          Index physical = qwen38_kv_position(logical, rows, map_origin,
                                              logical_position, pool);
          loom::assume(loom::predicate::ge(physical, 0) &&
                       loom::predicate::lt(physical, storage));
          Half4 kh = loom::vector::load<Half4>(
              context_k, loom::type::indices{physical, kv_head, ch});
          kv = loom::convert<Float4>(kh);
        } else {
          Index within = key - history;
          Index block_token_value = b.begin + within;
          loom::assume(loom::predicate::ge(block_token_value, 0) &&
                       loom::predicate::lt(block_token_value, capacity));
          Index block_token = block_token_value;
          Half4 kh = loom::vector::load<Half4>(
              block_k, loom::type::indices{block_token, kv_head, ch});
          kv = loom::convert<Float4>(kh);
        }
        Float4 products = qv * kv;
        dot_partial = dot_partial + loom::vector::reduce::addf(products, 0.0f);
      }
      float dot = loom::template_apply<qwen4_reduce_sum>(dot_partial);
      float score = dot * scale;
      maximum = loom::scalar::maxnumf(score, maximum);
    }
    for (Index ochunk = lane; ochunk < Index{32};
         ochunk = ochunk + group_size) {
      loom::assume(loom::predicate::ge(ochunk, 0) &&
                   loom::predicate::lt(ochunk, Index{32}));
      Index out_channel = ochunk * Index{4};
      loom::assume(loom::predicate::ge(out_channel, 0) &&
                   loom::predicate::le(out_channel, Index{124}));
      Float4 acc = zero;
      float total = 0.0f;
      for (Index key = Index{0}; key < visible; key = key + Index{1}) {
        loom::assume(loom::predicate::ge(key, 0) &&
                     loom::predicate::lt(key, visible));
        float dot_partial = 0.0f;
        for (Index kchunk = lane; kchunk < Index{32};
             kchunk = kchunk + group_size) {
          loom::assume(loom::predicate::ge(kchunk, 0) &&
                       loom::predicate::lt(kchunk, Index{32}));
          Index ch = kchunk * Index{4};
          loom::assume(loom::predicate::ge(ch, 0) &&
                       loom::predicate::le(ch, Index{124}));
          Float4 qv = loom::vector::load<Float4>(
              q, loom::type::indices{token, head, ch});
          Float4 kv;
          if (loom::index::ult(key, history)) {
            Index logical_value = start + key;
            loom::assume(loom::predicate::ge(logical_value, 0) &&
                         loom::predicate::lt(logical_value, logical));
            Index logical_position = logical_value;
            Index physical = qwen38_kv_position(logical, rows, map_origin,
                                                logical_position, pool);
            loom::assume(loom::predicate::ge(physical, 0) &&
                         loom::predicate::lt(physical, storage));
            Half4 kh = loom::vector::load<Half4>(
                context_k, loom::type::indices{physical, kv_head, ch});
            kv = loom::convert<Float4>(kh);
          } else {
            Index within = key - history;
            Index block_token_value = b.begin + within;
            loom::assume(loom::predicate::ge(block_token_value, 0) &&
                         loom::predicate::lt(block_token_value, capacity));
            Index block_token = block_token_value;
            Half4 kh = loom::vector::load<Half4>(
                block_k, loom::type::indices{block_token, kv_head, ch});
            kv = loom::convert<Float4>(kh);
          }
          Float4 products = qv * kv;
          dot_partial =
              dot_partial + loom::vector::reduce::addf(products, 0.0f);
        }
        float dot = loom::template_apply<qwen4_reduce_sum>(dot_partial);
        float score = dot * scale;
        float weight = loom::scalar::approximate::expf(score - maximum);
        total = total + weight;
        Float4 vv;
        if (loom::index::ult(key, history)) {
          Index logical_value = start + key;
          loom::assume(loom::predicate::ge(logical_value, 0) &&
                       loom::predicate::lt(logical_value, logical));
          Index logical_position = logical_value;
          Index physical = qwen38_kv_position(logical, rows, map_origin,
                                              logical_position, pool);
          loom::assume(loom::predicate::ge(physical, 0) &&
                       loom::predicate::lt(physical, storage));
          Half4 vh = loom::vector::load<Half4>(
              context_v, loom::type::indices{physical, kv_head, out_channel});
          vv = loom::convert<Float4>(vh);
        } else {
          Index within = key - history;
          Index block_token_value = b.begin + within;
          loom::assume(loom::predicate::ge(block_token_value, 0) &&
                       loom::predicate::lt(block_token_value, capacity));
          Index block_token = block_token_value;
          Half4 vh = loom::vector::load<Half4>(
              block_v, loom::type::indices{block_token, kv_head, out_channel});
          vv = loom::convert<Float4>(vh);
        }
        Float4 weight_vec = weight;
        acc = loom::vector::fmaf(vv, weight_vec, acc);
      }
      Float4 out = acc / total;
      loom::vector::store(
          out, y, loom::type::indices{token, head, out_channel});
    }
  }
}

// --- Draft grouped causal convolution -------------------------------------

static loom::kernel::configuration configure_dflash_convolve(Index active) {
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index tile_width{512};
  Index tiles = geom.hidden / tile_width;
  Index length = runner_qwen38_verification_width;
  Index units = Index{64};
  Index per_owner = length * tiles;
  Index workers = dflash_row_workers_formula(active, per_owner, units);
  workers = dflash_clamped_workers(workers, Index{1});
  return {{loom::index::cast<unsigned>(tiles),
           loom::index::cast<unsigned>(length),
           loom::index::cast<unsigned>(workers)},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_dflash_convolve),
  loom::symbol("qwen38_dflash_convolve")]]
void qwen38_dflash_convolve_kernel(Bytes epoch, bool add, ConstBytes input,
                                   ConstBytes dynamic, ConstBytes base,
                                   Bytes output) {
  Index blocks = read_epoch_span_count(epoch);
  Index length = runner_qwen38_verification_width;
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index channels = geom.hidden;
  Index group_width{16};
  Index groups = channels / group_width;
  Index branch = add ? Index{1} : Index{0};
  Index tile = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index position = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index first_block = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index block_step = static_cast<Index>(loom::kernel::workgroup::count.z);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(position, 0) &&
               loom::predicate::lt(position, length));
  Index tile_count = channels / Index{512};
  loom::assume(loom::predicate::ge(tile, 0) &&
               loom::predicate::lt(tile, tile_count));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  auto in_f32 = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                   2048>(
      loom::buffer::cast<const float>(input), Offset{0},
      loom::type::indices{blocks, length});
  auto dyn_f32 = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 2,
                                    2, loom::type::dynamic>(
      loom::buffer::cast<const float>(dynamic), Offset{0},
      loom::type::indices{blocks, length, groups});
  auto base_bf = loom::buffer::view<2, 2, 2048>(
      loom::buffer::cast<const BFloat>(base), Offset{0}, {});
  auto out_f32 = loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                                    2048>(
      loom::buffer::cast<float>(output), Offset{0},
      loom::type::indices{blocks, length});
  Index available = position + Index{1};
  Index taps = loom::index::min(available, Index{2});
  Float8 zero = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Index last_channel = channels - Index{8};
  for (Index block = first_block; block < blocks; block = block + block_step) {
    loom::assume(loom::predicate::ge(block, 0) &&
                 loom::predicate::lt(block, blocks));
    for (Index group_offset = lane; group_offset < Index{32};
         group_offset = group_offset + group_size) {
      loom::assume(loom::predicate::ge(group_offset, 0) &&
                   loom::predicate::lt(group_offset, Index{32}));
      Index group = tile * Index{32} + group_offset;
      loom::assume(loom::predicate::ge(group, 0) &&
                   loom::predicate::lt(group, groups));
      Index base_channel = tile * Index{512} + group_offset * Index{16};
      for (Index half = Index{0}; half < Index{2}; half = half + Index{1}) {
        Index ch = base_channel + half * Index{8};
        loom::assume(loom::predicate::ge(ch, 0) &&
                     loom::predicate::le(ch, last_channel));
        Float8 sum = zero;
        for (Index tap = Index{0}; tap < taps; tap = tap + Index{1}) {
          loom::assume(loom::predicate::ge(tap, 0) &&
                       loom::predicate::lt(tap, Index{2}));
          loom::assume(loom::predicate::ge(branch, 0) &&
                       loom::predicate::lt(branch, Index{2}));
          Index source = position - tap;
          loom::assume(loom::predicate::ge(source, 0) &&
                       loom::predicate::lt(source, length));
          Float8 x = loom::vector::load<Float8>(
              in_f32, loom::type::indices{block, source, ch});
          BFloat8 bw_raw = loom::vector::load<BFloat8>(
              base_bf, loom::type::indices{branch, tap, ch});
          Float8 bw = loom::convert<Float8>(bw_raw);
          Float8 static_product = bw * x;
          Float8 with_base = sum + static_product;
          float coeff = loom::view::load(dyn_f32, block, position, branch, tap,
                                         group);
          Float8 dynamic_vec = coeff;
          Float8 dynamic_product = dynamic_vec * x;
          sum = with_base + dynamic_product;
        }
        if (add) {
          Float8 previous = loom::vector::load<Float8>(
              out_f32, loom::type::indices{block, position, ch});
          loom::vector::store(previous + sum, out_f32,
                              loom::type::indices{block, position, ch});
        } else {
          loom::vector::store(sum, out_f32,
                              loom::type::indices{block, position, ch});
        }
      }
    }
  }
}

// --- DFlash target feature tap --------------------------------------------

static loom::kernel::configuration configure_dflash_tap(Index tokens) {
  Index units = Index{64};
  Index workers = dflash_row_workers_formula(tokens, Index{1}, units);
  workers = dflash_clamped_workers(workers, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_tap), loom::symbol("dflash_tap")]]
void dflash_tap_kernel(Bytes epoch, Bytes source, Index tap_arg, Offset origin,
                       Bytes workspace) {
  Index tap = tap_arg;
  loom::assume(loom::predicate::range(tap, 0, 4));
  Index capacity = qwen38_packet_capacity;
  Index live = read_epoch_token_count(epoch, capacity);
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index hidden = geom.hidden;
  Index packets = hidden / Index{8};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto destination = loom::buffer::view<loom::type::dynamic, 5,
                                        loom::type::dynamic, 8>(
      loom::buffer::cast<BFloat>(workspace), origin,
      loom::type::indices{live, packets});
  auto src = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 8>(
      loom::buffer::cast<const BFloat>(source), Offset{0},
      loom::type::indices{live, packets});
  for (Index row = worker; row < live; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, live));
    for (Index packet = Index{0}; packet < packets;
         packet = packet + Index{1}) {
      loom::assume(loom::predicate::ge(packet, 0) &&
                   loom::predicate::lt(packet, packets));
      BFloat8 values = loom::vector::load<BFloat8>(
          src, loom::type::indices{row, packet, Index{0}});
      loom::vector::store(values, destination,
                          loom::type::indices{row, tap, packet, Index{0}});
    }
  }
}

// --- Proposal preparation, selection, and publication ---------------------

static loom::kernel::configuration configure_dflash_proposal_prepare() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_proposal_prepare),
  loom::symbol("qwen38_dflash_proposal_prepare")]]
void qwen38_dflash_proposal_prepare_kernel(Bytes epoch, Bytes target_tokens,
                                           Bytes draft, Bytes owners,
                                           Bytes draft_tokens,
                                           Bytes selection, Bytes carry) {
  (void)carry;
  Index mixed = runner_qwen38_mixed_inputs;
  Index packet_capacity = qwen38_packet_capacity;
  Index slots = runner_qwen38_span_capacity;
  Index verification_width = runner_qwen38_verification_width;
  Index capacity = slots * verification_width;
  Index draft_depth = verification_width - Index{1};
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  int mask_id = geom.mask_id;
  Offset origin{0};
  Offset descriptor_origin{12};
  Offset options_origin = qwen38_packet_options_origin(packet_capacity);
  auto epoch_i32 = loom::buffer::cast<const int>(epoch);
  auto epoch_header = loom::buffer::view<3>(epoch_i32, origin, {});
  auto spans = loom::buffer::view<loom::type::dynamic, 6>(
      epoch_i32, descriptor_origin, loom::type::indices{packet_capacity});
  auto options = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, options_origin, loom::type::indices{packet_capacity});
  auto draft_i32 = loom::buffer::cast<int>(draft);
  auto draft_header = loom::buffer::view<3>(draft_i32, origin, {});
  auto draft_spans = loom::buffer::view<loom::type::dynamic, 6>(
      draft_i32, descriptor_origin, loom::type::indices{slots});
  auto mapping_i32 = loom::buffer::cast<int>(owners);
  auto mapping =
      loom::buffer::view<loom::type::dynamic>(mapping_i32, origin,
                                              loom::type::indices{slots});
  auto inputs_i32 = loom::buffer::cast<int>(draft_tokens);
  auto inputs = loom::buffer::view<loom::type::dynamic>(
      inputs_i32, origin, loom::type::indices{capacity});
  auto selection_i32 = loom::buffer::cast<int>(selection);
  auto selection_header = loom::buffer::view<4>(selection_i32, origin, {});
  int span_word = loom::view::load(epoch_header, Index{1});
  Index span_value = loom::index::cast(span_word);
  loom::assume(loom::predicate::range(span_value, 0, packet_capacity));
  Index span_count = span_value;
  int minimum_generated_width = 2;
  Index count = Index{0};
  bool any_full = false;
  for (Index span = Index{0}; span < span_count; span = span + Index{1}) {
    loom::assume(loom::predicate::ge(span, 0) &&
                 loom::predicate::lt(span, packet_capacity));
    int flag = loom::view::load(options, span, Index{0});
    bool generated =
        loom::index::cast(flag) >= loom::index::cast(minimum_generated_width);
    if (generated && loom::index::ult(count, slots)) {
      Index slot = count;
      loom::assume(loom::predicate::ge(slot, 0) &&
                   loom::predicate::lt(slot, slots));
      int position = loom::view::load(spans, span, Index{1});
      int begin_word = loom::view::load(spans, span, Index{2});
      int row = loom::view::load(spans, span, Index{3});
      int source_position = loom::view::load(spans, span, Index{4});
      int width_word = loom::view::load(spans, span, Index{0});
      Index begin_value = loom::index::cast(begin_word);
      loom::assume(loom::predicate::ge(begin_value, 0) &&
                   loom::predicate::lt(begin_value, packet_capacity));
      Index begin = begin_value;
      int anchor = qwen38_input_token(mixed, packet_capacity, target_tokens,
                                      begin);
      Index draft_begin = slot * verification_width;
      Index selection_begin = slot * draft_depth;
      loom::assume(loom::predicate::ge(draft_begin, 0) &&
                   loom::predicate::lt(draft_begin, capacity));
      int draft_begin_word = loom::index::cast<int>(draft_begin);
      int selection_word = loom::index::cast<int>(selection_begin);
      loom::view::store(width_word, draft_spans, slot, Index{0});
      loom::view::store(position, draft_spans, slot, Index{1});
      loom::view::store(draft_begin_word, draft_spans, slot, Index{2});
      loom::view::store(row, draft_spans, slot, Index{3});
      loom::view::store(source_position, draft_spans, slot, Index{4});
      loom::view::store(selection_word, draft_spans, slot, Index{5});
      int owner = loom::index::cast<int>(span);
      loom::view::store(owner, mapping, slot);
      loom::view::store(anchor, inputs, draft_begin);
      for (Index relative = Index{1}; relative < verification_width;
           relative = relative + Index{1}) {
        Index token = draft_begin + relative;
        loom::assume(loom::predicate::ge(token, 0) &&
                     loom::predicate::lt(token, capacity));
        loom::view::store(mask_id, inputs, token);
      }
      any_full = true;
      count = count + Index{1};
    }
  }
  Index token_count = count * verification_width;
  Index selection_count = count * draft_depth;
  int count_word = loom::index::cast<int>(count);
  int token_word = loom::index::cast<int>(token_count);
  int selection_word_out = loom::index::cast<int>(selection_count);
  loom::view::store(token_word, draft_header, Index{0});
  loom::view::store(count_word, draft_header, Index{1});
  loom::view::store(selection_word_out, draft_header, Index{2});
  loom::view::store(selection_word_out, selection_header, Index{0});
  loom::view::store(count_word, selection_header, Index{1});
  loom::view::store(selection_word_out, selection_header, Index{2});
  loom::view::store(any_full ? 1 : 0, selection_header, Index{3});
}

static loom::kernel::configuration configure_dflash_select(Index active) {
  Index units = Index{64};
  Index budget = units * Index{4};
  Index workers = loom::index::min(active, budget);
  workers = dflash_clamped_workers(workers, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

struct DraftGuess {
  int token;
  float probability;
};

[[loom::inline]]
static DraftGuess dflash_guess(Index blocks, Index depth, Index block,
                               Index position, int previous, bool adaptive,
                               Bytes candidates, Bytes unary, Bytes hidden,
                               ConstBytes predecessors, ConstBytes successors) {
  loom::assume(loom::predicate::ge(block, 0) &&
               loom::predicate::lt(block, blocks));
  loom::assume(loom::predicate::ge(position, 0) &&
               loom::predicate::lt(position, depth));
  auto cand_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 16>(
          loom::buffer::cast<int>(candidates), Offset{0},
          loom::type::indices{blocks, depth});
  auto unary_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 16>(
          loom::buffer::cast<float>(unary), Offset{0},
          loom::type::indices{blocks, depth});
  auto hidden_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 256>(
          loom::buffer::cast<float>(hidden), Offset{0},
          loom::type::indices{blocks, depth});
  auto prev_view = loom::buffer::view<248320, 16, 16>(
      loom::buffer::cast<const BFloat>(predecessors), Offset{0}, {});
  auto next_view = loom::buffer::view<248320, 16, 16>(
      loom::buffer::cast<const BFloat>(successors), Offset{0}, {});
  loom::assume(loom::predicate::range(previous, 0, 248319));
  Index previous_index = loom::index::cast(previous);
  float maximum = -__builtin_inff();
  int best_id = 2147483647;
  for (Index candidate = Index{0}; candidate < Index{16};
       candidate = candidate + Index{1}) {
    loom::assume(loom::predicate::ge(candidate, 0) &&
                 loom::predicate::lt(candidate, Index{16}));
    int column_word =
        loom::view::load(cand_view, block, position, candidate);
    Index column = loom::index::cast(column_word);
    Index next_index = qwen4_draft_token_id(column);
    loom::assume(loom::predicate::range(next_index, 0, 248319));
    int id = loom::index::cast<int>(next_index);
    float transition = 0.0f;
    for (Index l = Index{0}; l < Index{16}; l = l + Index{1}) {
      loom::assume(loom::predicate::ge(l, 0) &&
                   loom::predicate::lt(l, Index{16}));
      for (Index j = Index{0}; j < Index{16}; j = j + Index{1}) {
        loom::assume(loom::predicate::ge(j, 0) &&
                     loom::predicate::lt(j, Index{16}));
        float pv = static_cast<float>(
            loom::view::load(prev_view, previous_index, l, j));
        float nv = static_cast<float>(
            loom::view::load(next_view, next_index, l, j));
        float feat = loom::view::load(hidden_view, block, position,
                                      l * Index{16} + j);
        float conditioned = pv * feat;
        float product = conditioned * nv;
        transition = transition + product;
      }
    }
    float logit = loom::view::load(unary_view, block, position, candidate);
    float score = logit + transition;
    if (score > maximum || (score == maximum && id < best_id)) {
      maximum = score;
      best_id = id;
    }
  }
  float probability = 1.0f;
  if (adaptive) {
    float total = 0.0f;
    for (Index candidate = Index{0}; candidate < Index{16};
         candidate = candidate + Index{1}) {
      loom::assume(loom::predicate::ge(candidate, 0) &&
                   loom::predicate::lt(candidate, Index{16}));
      int column_word =
          loom::view::load(cand_view, block, position, candidate);
      Index column = loom::index::cast(column_word);
      Index next_index = qwen4_draft_token_id(column);
      loom::assume(loom::predicate::range(next_index, 0, 248319));
      float transition = 0.0f;
      for (Index l = Index{0}; l < Index{16}; l = l + Index{1}) {
        loom::assume(loom::predicate::ge(l, 0) &&
                     loom::predicate::lt(l, Index{16}));
        for (Index j = Index{0}; j < Index{16}; j = j + Index{1}) {
          loom::assume(loom::predicate::ge(j, 0) &&
                       loom::predicate::lt(j, Index{16}));
          float pv = static_cast<float>(
              loom::view::load(prev_view, previous_index, l, j));
          float nv = static_cast<float>(
              loom::view::load(next_view, next_index, l, j));
          float feat = loom::view::load(hidden_view, block, position,
                                        l * Index{16} + j);
          float conditioned = pv * feat;
          float product = conditioned * nv;
          transition = transition + product;
        }
      }
      float logit =
          loom::view::load(unary_view, block, position, candidate);
      float score = logit + transition;
      total = total + loom::scalar::approximate::expf(score - maximum);
    }
    probability = 1.0f / total;
  }
  return {best_id, probability};
}
[[loom::inline]]
static DraftGuess dflash_guess_parallel(
    Index blocks, Index depth, Index block, Index position, int previous,
    bool adaptive, Bytes candidates, Bytes unary, Bytes hidden,
    ConstBytes predecessors, ConstBytes successors, Index lane,
    Index group_size) {
  loom::assume(loom::predicate::ge(block, 0) &&
               loom::predicate::lt(block, blocks));
  loom::assume(loom::predicate::ge(position, 0) &&
               loom::predicate::lt(position, depth));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  Index candidates_per_lane = Index{16};
  auto cand_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 16>(
          loom::buffer::cast<int>(candidates), Offset{0},
          loom::type::indices{blocks, depth});
  auto unary_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 16>(
          loom::buffer::cast<float>(unary), Offset{0},
          loom::type::indices{blocks, depth});
  auto hidden_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 256>(
          loom::buffer::cast<float>(hidden), Offset{0},
          loom::type::indices{blocks, depth});
  auto prev_view = loom::buffer::view<248320, 256>(
      loom::buffer::cast<const BFloat>(predecessors), Offset{0}, {});
  auto next_view = loom::buffer::view<248320, 256>(
      loom::buffer::cast<const BFloat>(successors), Offset{0}, {});
  loom::assume(loom::predicate::range(previous, 0, 248319));
  Index previous_index = loom::index::cast(previous);
  float score = -__builtin_inff();
  unsigned int token_id = 4294967295u;
  if (loom::index::ult(lane, candidates_per_lane)) {
    Index candidate = lane;
    int column_word =
        loom::view::load(cand_view, block, position, candidate);
    Index column = loom::index::cast(column_word);
    Index next_index = qwen4_draft_token_id(column);
    loom::assume(loom::predicate::range(next_index, 0, 248319));
    token_id = loom::index::cast<unsigned int>(next_index);
    Float8 acc = Float8{0.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f};
    for (Index chunk = Index{0}; chunk < Index{32}; chunk = chunk + Index{1}) {
      Index ch = chunk * Index{8};
      loom::assume(loom::predicate::ge(ch, 0) &&
                   loom::predicate::le(ch, Index{248}));
      BFloat8 pv_raw = loom::vector::load<BFloat8>(
          prev_view, loom::type::indices{previous_index, ch});
      BFloat8 nv_raw = loom::vector::load<BFloat8>(
          next_view, loom::type::indices{next_index, ch});
      Float8 feat = loom::vector::load<Float8>(
          hidden_view, loom::type::indices{block, position, ch});
      Float8 pv = loom::convert<Float8>(pv_raw);
      Float8 nv = loom::convert<Float8>(nv_raw);
      Float8 conditioned = pv * feat;
      Float8 product = conditioned * nv;
      acc = acc + product;
    }
    float transition = loom::vector::reduce::addf(acc, 0.0f);
    float logit = loom::view::load(unary_view, block, position, candidate);
    score = logit + transition;
  }
  float maximum = loom::template_apply<qwen4_reduce_max>(score);
  unsigned int eligible = score == maximum ? token_id : 4294967295u;
  unsigned int selected =
      loom::template_apply<qwen4_reduce_min_ui>(eligible);
  int best_id = static_cast<int>(selected);
  float probability = 1.0f;
  if (adaptive) {
    float mass = 0.0f;
    if (loom::index::ult(lane, candidates_per_lane)) {
      mass = loom::scalar::approximate::expf(score - maximum);
    }
    float total = loom::template_apply<qwen4_reduce_sum>(mass);
    probability = 1.0f / total;
  }
  return {best_id, probability};
}

[[loom::kernel(configure_dflash_select),
  loom::symbol("qwen38_dflash_select")]]
void qwen38_dflash_select_kernel(Bytes draft, Bytes owners, Bytes epoch,
                                 Bytes tokens, Bytes candidates,
                                 Bytes unary, Bytes hidden,
                                 ConstBytes predecessors,
                                 ConstBytes successors) {
  Index blocks = runner_qwen38_span_capacity;
  Index width = runner_qwen38_verification_width;
  Index capacity = qwen38_packet_capacity;
  Index mixed = runner_qwen38_mixed_inputs;
  int percent = dflash_confidence_percent;
  Index depth = width - Index{1};
  bool adaptive = percent != 0;
  float threshold = static_cast<float>(percent) / 100.0f;
  Offset origin{0};
  Offset descriptors{12};
  auto owners_i32 = loom::buffer::cast<const int>(owners);
  auto mapping = loom::buffer::view<loom::type::dynamic>(
      owners_i32, origin, loom::type::indices{blocks});
  auto draft_i32 = loom::buffer::cast<const int>(draft);
  auto reservations = loom::buffer::view<loom::type::dynamic, 6>(
      draft_i32, descriptors, loom::type::indices{blocks});
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto targets = loom::buffer::view<loom::type::dynamic, 6>(
      epoch_i32, descriptors, loom::type::indices{capacity});
  Index live = read_epoch_span_count(draft);
  loom::assume(loom::predicate::range(live, 0, blocks));
  Index count = live;
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  for (Index block = first; block < count; block = block + stride) {
    loom::assume(loom::predicate::ge(block, 0) &&
                 loom::predicate::lt(block, blocks));
    int span_word = loom::view::load(mapping, block);
    Index owner = loom::index::cast(span_word);
    loom::assume(loom::predicate::ge(owner, 0) &&
                 loom::predicate::lt(owner, capacity));
    int begin_word = loom::view::load(targets, owner, Index{2});
    Index begin_value = loom::index::cast(begin_word);
    loom::assume(loom::predicate::ge(begin_value, 0) &&
                 loom::predicate::lt(begin_value, capacity));
    Index begin = begin_value;
    int reservation = loom::view::load(reservations, block, Index{0});
    Index reserved = loom::index::cast(reservation);
    Index available = reserved - Index{1};
    loom::assume(loom::predicate::range(available, 1, depth));
    Index limit = available;
    int anchor = qwen38_input_token(mixed, capacity, tokens, begin);
    int previous = anchor;
    float prefix = 1.0f;
    Index kept = Index{1};
    for (Index position = Index{0}; position < limit;
         position = position + Index{1}) {
      DraftGuess guess;
      if (group_size == Index{1}) {
        guess = dflash_guess(
            blocks, depth, block, position, previous, adaptive, candidates,
            unary, hidden, predecessors, successors);
      } else {
        guess = dflash_guess_parallel(
            blocks, depth, block, position, previous, adaptive, candidates,
            unary, hidden, predecessors, successors, lane, group_size);
      }
      Index relative = position + Index{1};
      Index destination = begin + relative;
      if (lane == Index{0}) {
        qwen38_input_store_token(mixed, capacity, tokens, destination,
                                 guess.token);
      }
      float survival = prefix * guess.probability;
      bool likely = survival >= threshold;
      kept = likely ? relative : kept;
      prefix = survival;
      previous = guess.token;
    }
    if (adaptive && lane == Index{0}) {
      Index retained = kept + Index{1};
      int word = loom::index::cast<int>(retained);
      loom::view::store(word, targets, owner, Index{0});
    }
  }
}

static loom::kernel::configuration configure_dflash_proposal_finish() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_proposal_finish),
  loom::symbol("qwen38_dflash_proposal_finish")]]
void qwen38_dflash_proposal_finish_kernel(Bytes epoch, Bytes target_tokens,
                                          Bytes draft, Bytes results) {
  Index slots = runner_qwen38_span_capacity;
  Index block = runner_qwen38_verification_width;
  Index origin{0};
  auto draft_i32 = loom::buffer::cast<const int>(draft);
  auto header = loom::buffer::view<3>(draft_i32, origin, {});
  int tokens = loom::view::load(header, Index{0});
  Index shape = slots * block;
  qwen38_feedback_proposal(results, Index{0}, tokens, shape);
  int percent = dflash_confidence_percent;
  bool adaptive = percent != 0;
  if (adaptive) {
    Index packet_capacity = qwen38_packet_capacity;
    Index mixed = runner_qwen38_mixed_inputs;
    qwen38_packet_compact_prefix(mixed, packet_capacity, epoch,
                                 target_tokens);
  }
}

// --- Draft publish command -------------------------------------------------

[[loom::command_program, loom::symbol("qwen38_dflash_publish")]]
void qwen38_dflash_publish_command([[loom::launch]] Bytes draft,
                                   Bytes owners, Bytes epoch, Bytes tokens,
                                   Bytes candidates, Bytes scores,
                                   Bytes hidden, ConstBytes predecessors,
                                   ConstBytes successors, Bytes results) {
  Index active = read_epoch_span_count(draft);
  loom::kernel::launch<qwen38_dflash_select_kernel>(
      loom::kernel::workload(active), draft, owners, epoch, tokens,
      candidates, scores, hidden, predecessors, successors);
  loom::kernel::launch<qwen38_dflash_proposal_finish_kernel>(
      epoch, tokens, draft, results);
}

// --- Draft warm command ----------------------------------------------------

[[loom::command_program, loom::symbol("qwen_sparse_dflash_warm")]]
void qwen_sparse_dflash_warm_command([[loom::launch]] Bytes parameters,
                                     Bytes context_parameters, Bytes workspace,
                                     Bytes epoch, Bytes rows, Bytes cache,
                                     Bytes carry, Bytes ids) {
  (void)carry;
  (void)ids;
  Index tokens = flash_next_token_count;
  Index capacity = qwen38_packet_capacity;
  Index live_spans = read_epoch_span_count(epoch);
  Index live = read_epoch_token_count(epoch, tokens);
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index hidden = geom.hidden;
  Index queries = geom.queries;
  Index kv_heads = geom.kv_heads;
  (void)queries;
  Index channels{128};
  Index keys = kv_heads * channels;
  Index features = Index{5} * hidden;
  Offset feature_origin = qwen_sparse_feature_origin(capacity);
  Offset word{4};
  Offset row_stride = loom::index::scale(hidden, word);
  Offset row_bytes = loom::index::scale(tokens, row_stride);
  auto* projected_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(row_bytes);
  Bytes projected = loom::buffer::root(projected_ptr);
  auto* normalized_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(row_bytes);
  Bytes normalized = loom::buffer::root(normalized_ptr);
  Offset key_stride = loom::index::scale(keys, word);
  Offset key_bytes = loom::index::scale(tokens, key_stride);
  auto* key_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(key_bytes);
  Bytes key = loom::buffer::root(key_ptr);
  auto* value_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(key_bytes);
  Bytes value = loom::buffer::root(value_ptr);
  Index pool = qwen38_attention_pool_capacity;
  Offset layer_bytes = loom::index::scale(pool, key_stride);
  QwenDraftMatrix encoder_matrix =
      qwen4_draft_matrix(features, hidden);
  auto encoder = loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                          const signed char>(
      parameters, encoder_matrix.bytes, "draft/{}/fc.weight",
      encoder_matrix.k);
  ConstBytes encoder_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(encoder));
  auto scale_view =
      loom::command::parameter<loom::type::shape<2048>, const BFloat>(
          parameters, "hidden_norm.weight");
  ConstBytes scale_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(scale_view));
  ConstBytes workspace_const =
      loom::buffer::cast<const unsigned char>(workspace);
  ConstBytes projected_const =
      loom::buffer::cast<const unsigned char>(projected);
  ConstBytes normalized_const =
      loom::buffer::cast<const unsigned char>(normalized);
  ConstBytes key_const = loom::buffer::cast<const unsigned char>(key);
  ConstBytes value_const = loom::buffer::cast<const unsigned char>(value);
  loom::kernel::launch<dflash_linear_kernel>(
      loom::kernel::workload(live, hidden), tokens, features, hidden, true,
      epoch, feature_origin, workspace_const, encoder_base, projected);
  loom::kernel::launch<dflash_norm_kernel>(
      loom::kernel::workload(live), tokens, false, epoch, projected_const,
      scale_base, normalized);
  QwenDraftMatrix keys_matrix = qwen4_draft_matrix(hidden, keys);
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{5};
                        layer = layer + Index{1}) {
    auto key_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            context_parameters, keys_matrix.bytes,
            "draft/{}/layers.{}.self_attn.k_proj.weight", keys_matrix.k,
            layer);
    auto value_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            context_parameters, keys_matrix.bytes,
            "draft/{}/layers.{}.self_attn.v_proj.weight", keys_matrix.k,
            layer);
    auto key_norm_view =
        loom::command::parameter<loom::type::shape<128>, const BFloat>(
            context_parameters, "layers.{}.self_attn.k_norm.weight", layer);
    ConstBytes key_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(key_weight));
    ConstBytes value_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(value_weight));
    ConstBytes key_norm_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(key_norm_view));
    Offset layer_origin = loom::index::scale(layer, layer_bytes);
    [[loom::concurrent]] {
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live, keys), tokens, hidden, keys, false,
          epoch, Offset{0}, normalized_const, key_weight_base, key);
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live, keys), tokens, hidden, keys, false,
          epoch, Offset{0}, normalized_const, value_weight_base, value);
    }
    loom::kernel::launch<qwen38_dflash_context_prepare_kernel>(
        loom::kernel::workload(live, live_spans), tokens, epoch, rows,
        layer_origin, key_const, value_const, key_norm_base, cache);
  }
}

// --- Draft transform command -----------------------------------------------

[[loom::command_program, loom::symbol("qwen_sparse_dflash_transform")]]
void qwen_sparse_dflash_transform_command([[loom::launch]] Bytes parameters,
                                          Bytes context_parameters,
                                          Bytes epoch, Bytes rows,
                                          Bytes cache, Bytes residual,
                                          Bytes selected) {
  Index live_spans = read_epoch_span_count(epoch);
  Index tokens = flash_next_token_count;
  Index live_tokens = read_epoch_token_count(epoch, tokens);
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index hidden = geom.hidden;
  Index queries = geom.queries;
  Index kv_heads = geom.kv_heads;
  Index channels{128};
  Index keys = kv_heads * channels;
  Index query_width = queries * channels;
  Index intermediate = hidden * Index{3};
  Index coefficients = hidden / Index{4};
  Index group_width{16};
  Index dynamic_groups = hidden / group_width;
  (void)dynamic_groups;
  QwenDraftMatrix keys_matrix = qwen4_draft_matrix(hidden, keys);
  QwenDraftMatrix query_matrix = qwen4_draft_matrix(hidden, query_width);
  QwenDraftMatrix output_matrix = qwen4_draft_matrix(query_width, hidden);
  QwenDraftMatrix control_matrix = qwen4_draft_matrix(hidden, coefficients);
  QwenDraftMatrix mlp_matrix = qwen4_draft_matrix(hidden, intermediate);
  QwenDraftMatrix down_matrix = qwen4_draft_matrix(intermediate, hidden);
  Offset word{4};
  Offset element{2};
  Offset row_stride = loom::index::scale(hidden, word);
  Offset row_bytes = loom::index::scale(tokens, row_stride);
  auto* normalized_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(row_bytes);
  Bytes normalized = loom::buffer::root(normalized_ptr);
  auto* convolved_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(row_bytes);
  Bytes convolved = loom::buffer::root(convolved_ptr);
  auto* projected_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(row_bytes);
  Bytes projected = loom::buffer::root(projected_ptr);
  Offset control_stride = loom::index::scale(coefficients, word);
  Offset control_bytes = loom::index::scale(tokens, control_stride);
  auto* dynamic_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(control_bytes);
  Bytes dynamic = loom::buffer::root(dynamic_ptr);
  Offset query_stride = loom::index::scale(query_width, word);
  Offset query_bytes = loom::index::scale(tokens, query_stride);
  auto* query_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(query_bytes);
  Bytes query = loom::buffer::root(query_ptr);
  auto* rotated_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(query_bytes);
  Bytes rotated = loom::buffer::root(rotated_ptr);
  auto* attended_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(query_bytes);
  Bytes attended = loom::buffer::root(attended_ptr);
  Offset key_stride = loom::index::scale(keys, word);
  Offset key_bytes = loom::index::scale(tokens, key_stride);
  auto* key_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(key_bytes);
  Bytes key = loom::buffer::root(key_ptr);
  auto* value_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(key_bytes);
  Bytes value = loom::buffer::root(value_ptr);
  auto* block_cache_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(key_bytes);
  Bytes block_cache = loom::buffer::root(block_cache_ptr);
  Offset mlp_stride = loom::index::scale(intermediate, word);
  Offset mlp_bytes = loom::index::scale(tokens, mlp_stride);
  auto* gate_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(mlp_bytes);
  Bytes gate = loom::buffer::root(gate_ptr);
  auto* up_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(mlp_bytes);
  Bytes up = loom::buffer::root(up_ptr);
  auto* activated_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(mlp_bytes);
  Bytes activated = loom::buffer::root(activated_ptr);
  Index pool = qwen38_attention_pool_capacity;
  Offset layer_bytes = loom::index::scale(pool, key_stride);
  ConstBytes residual_const = loom::buffer::cast<const unsigned char>(residual);
  ConstBytes normalized_const =
      loom::buffer::cast<const unsigned char>(normalized);
  ConstBytes convolved_const =
      loom::buffer::cast<const unsigned char>(convolved);
  ConstBytes dynamic_const =
      loom::buffer::cast<const unsigned char>(dynamic);
  ConstBytes query_const = loom::buffer::cast<const unsigned char>(query);
  ConstBytes rotated_const =
      loom::buffer::cast<const unsigned char>(rotated);
  ConstBytes key_const = loom::buffer::cast<const unsigned char>(key);
  ConstBytes value_const = loom::buffer::cast<const unsigned char>(value);
  ConstBytes block_cache_const =
      loom::buffer::cast<const unsigned char>(block_cache);
  ConstBytes projected_const =
      loom::buffer::cast<const unsigned char>(projected);
  ConstBytes attended_const =
      loom::buffer::cast<const unsigned char>(attended);
  ConstBytes activated_const =
      loom::buffer::cast<const unsigned char>(activated);
  (void)element;
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{5};
                        layer = layer + Index{1}) {
    auto key_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            context_parameters, keys_matrix.bytes,
            "draft/{}/layers.{}.self_attn.k_proj.weight", keys_matrix.k,
            layer);
    auto value_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            context_parameters, keys_matrix.bytes,
            "draft/{}/layers.{}.self_attn.v_proj.weight", keys_matrix.k,
            layer);
    auto key_norm_view =
        loom::command::parameter<loom::type::shape<128>, const BFloat>(
            context_parameters, "layers.{}.self_attn.k_norm.weight", layer);
    auto attention_scale =
        loom::command::parameter<loom::type::shape<2048>, const BFloat>(
            parameters, "layers.{}.input_layernorm.weight", layer);
    auto attention_dynamic =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, control_matrix.bytes,
            "draft/{}/layers.{}.attention_conv.kernel_projection.weight",
            control_matrix.k, layer);
    auto attention_base =
        loom::command::parameter<loom::type::shape<2, 2, 2048>, const BFloat>(
            parameters, "layers.{}.attention_conv.base_kernel", layer);
    auto query_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, query_matrix.bytes,
            "draft/{}/layers.{}.self_attn.q_proj.weight", query_matrix.k,
            layer);
    auto query_norm_view =
        loom::command::parameter<loom::type::shape<128>, const BFloat>(
            parameters, "layers.{}.self_attn.q_norm.weight", layer);
    auto output_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, output_matrix.bytes,
            "draft/{}/layers.{}.self_attn.o_proj.weight", output_matrix.k,
            layer);
    auto mlp_scale =
        loom::command::parameter<loom::type::shape<2048>, const BFloat>(
            parameters, "layers.{}.post_attention_layernorm.weight", layer);
    auto mlp_dynamic =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, control_matrix.bytes,
            "draft/{}/layers.{}.mlp_conv.kernel_projection.weight",
            control_matrix.k, layer);
    auto mlp_base =
        loom::command::parameter<loom::type::shape<2, 2, 2048>, const BFloat>(
            parameters, "layers.{}.mlp_conv.base_kernel", layer);
    auto gate_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, mlp_matrix.bytes,
            "draft/{}/layers.{}.mlp.gate_proj.weight", mlp_matrix.k, layer);
    auto up_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, mlp_matrix.bytes,
            "draft/{}/layers.{}.mlp.up_proj.weight", mlp_matrix.k, layer);
    auto down_weight =
        loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                                 const signed char>(
            parameters, down_matrix.bytes,
            "draft/{}/layers.{}.mlp.down_proj.weight", down_matrix.k, layer);
    ConstBytes key_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(key_weight));
    ConstBytes value_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(value_weight));
    ConstBytes key_norm_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(key_norm_view));
    ConstBytes attention_scale_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(attention_scale));
    ConstBytes attention_dynamic_base =
        loom::buffer::cast<const unsigned char>(
            loom::command::base(attention_dynamic));
    ConstBytes attention_base_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(attention_base));
    ConstBytes query_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(query_weight));
    ConstBytes query_norm_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(query_norm_view));
    ConstBytes output_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(output_weight));
    ConstBytes mlp_scale_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(mlp_scale));
    ConstBytes mlp_dynamic_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(mlp_dynamic));
    ConstBytes mlp_base_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(mlp_base));
    ConstBytes gate_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(gate_weight));
    ConstBytes up_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(up_weight));
    ConstBytes down_weight_base = loom::buffer::cast<const unsigned char>(
        loom::command::base(down_weight));
    Offset layer_origin = loom::index::scale(layer, layer_bytes);
    loom::kernel::launch<dflash_norm_kernel>(
        loom::kernel::workload(live_tokens), tokens, false, epoch,
        residual_const, attention_scale_base, normalized);
    loom::kernel::launch<dflash_linear_kernel>(
        loom::kernel::workload(live_tokens, coefficients), tokens, hidden,
        coefficients, false, epoch, Offset{0}, normalized_const,
        attention_dynamic_base, dynamic);
    loom::kernel::launch<qwen38_dflash_convolve_kernel>(
        loom::kernel::workload(live_spans), epoch, false, normalized_const,
        dynamic_const, attention_base_base, convolved);
    [[loom::concurrent]] {
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live_tokens, query_width), tokens, hidden,
          query_width, false, epoch, Offset{0}, convolved_const,
          query_weight_base, query);
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live_tokens, keys), tokens, hidden, keys,
          false, epoch, Offset{0}, convolved_const, key_weight_base, key);
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live_tokens, keys), tokens, hidden, keys,
          false, epoch, Offset{0}, convolved_const, value_weight_base, value);
    }
    [[loom::concurrent]] {
      loom::kernel::launch<qwen38_dflash_query_prepare_kernel>(
          loom::kernel::workload(live_spans), tokens, epoch, query_const,
          query_norm_base, rotated);
      loom::kernel::launch<qwen38_dflash_block_prepare_kernel>(
          loom::kernel::workload(live_spans), tokens, epoch, key_const,
          value_const, key_norm_base, block_cache);
    }
    loom::kernel::launch<qwen38_dflash_attention_kernel>(
        loom::kernel::workload(live_spans), tokens, epoch, rows, layer_origin,
        rotated_const, block_cache_const, cache, attended);
    loom::kernel::launch<dflash_linear_kernel>(
        loom::kernel::workload(live_tokens, hidden), tokens, query_width,
        hidden, false, epoch, Offset{0}, attended_const, output_weight_base,
        projected);
    loom::kernel::launch<qwen38_dflash_convolve_kernel>(
        loom::kernel::workload(live_spans), epoch, true, projected_const,
        dynamic_const, attention_base_base, residual);
    loom::kernel::launch<dflash_norm_kernel>(
        loom::kernel::workload(live_tokens), tokens, false, epoch,
        residual_const, mlp_scale_base, normalized);
    loom::kernel::launch<dflash_linear_kernel>(
        loom::kernel::workload(live_tokens, coefficients), tokens, hidden,
        coefficients, false, epoch, Offset{0}, normalized_const,
        mlp_dynamic_base, dynamic);
    loom::kernel::launch<qwen38_dflash_convolve_kernel>(
        loom::kernel::workload(live_spans), epoch, false, normalized_const,
        dynamic_const, mlp_base_base, convolved);
    [[loom::concurrent]] {
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live_tokens, intermediate), tokens, hidden,
          intermediate, false, epoch, Offset{0}, convolved_const,
          gate_weight_base, gate);
      loom::kernel::launch<dflash_linear_kernel>(
          loom::kernel::workload(live_tokens, intermediate), tokens, hidden,
          intermediate, false, epoch, Offset{0}, convolved_const,
          up_weight_base, up);
    }
    loom::kernel::launch<dflash_swiglu_kernel>(
        loom::kernel::workload(live_tokens), tokens, epoch, gate, up,
        activated);
    loom::kernel::launch<dflash_linear_kernel>(
        loom::kernel::workload(live_tokens, hidden), tokens, intermediate,
        hidden, false, epoch, Offset{0}, activated_const, down_weight_base,
        projected);
    loom::kernel::launch<qwen38_dflash_convolve_kernel>(
        loom::kernel::workload(live_spans), epoch, true, projected_const,
        dynamic_const, mlp_base_base, residual);
  }
  auto final_view =
      loom::command::parameter<loom::type::shape<2048>, const BFloat>(
          parameters, "norm.weight");
  ConstBytes final_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(final_view));
  loom::kernel::launch<dflash_norm_kernel>(
      loom::kernel::workload(live_tokens), tokens, true, epoch, residual_const,
      final_base, selected);
}

// --- Draft proposal command ------------------------------------------------

[[loom::command_program, loom::symbol("qwen_sparse_dflash_propose")]]
void qwen_sparse_dflash_propose_command(
    [[loom::launch]] Bytes parameters, Bytes context_parameters,
    Bytes head_parameters, Bytes embedding_parameters, Bytes epoch,
    Bytes target_tokens, Bytes rows, Bytes cache, Bytes carry, Bytes results) {
  Index tokens = flash_next_token_count;
  Index spans = runner_qwen38_span_capacity;
  Index count = tokens - spans;
  Index rank{256};
  Offset origin{0};
  Offset word{4};
  Offset element{2};
  QwenDraftGeometry geom = loom::template_apply<qwen4_draft_geometry>();
  Index hidden = geom.hidden;
  Offset header_bytes{12};
  Offset descriptor_stride{24};
  Offset descriptor_bytes = loom::index::scale(spans, descriptor_stride);
  Offset metadata_bytes = header_bytes + descriptor_bytes;
  Offset token_bytes = loom::index::scale(tokens, word);
  Offset mapping_bytes = loom::index::scale(spans, word);
  auto* draft_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(metadata_bytes);
  Bytes draft = loom::buffer::root(draft_ptr);
  auto* mapping_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(mapping_bytes);
  Bytes mapping = loom::buffer::root(mapping_ptr);
  auto* inputs_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(token_bytes);
  Bytes inputs = loom::buffer::root(inputs_ptr);
  Offset selection_bytes{16};
  auto* selection_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(selection_bytes);
  Bytes selection = loom::buffer::root(selection_ptr);
  Offset row_stride = loom::index::scale(hidden, word);
  Offset row_bytes = loom::index::scale(tokens, row_stride);
  auto* residual_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(row_bytes);
  Bytes residual = loom::buffer::root(residual_ptr);
  Offset compact_stride = loom::index::scale(hidden, element);
  Offset compact_bytes = loom::index::scale(count, compact_stride);
  auto* compact_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(compact_bytes);
  Bytes compact = loom::buffer::root(compact_ptr);
  loom::kernel::launch<qwen38_dflash_proposal_prepare_kernel>(
      epoch, target_tokens, draft, mapping, inputs, selection, carry);
  Index live_selections = read_epoch_token_count(selection, count);
  loom::command::launch<qwen4_embedding_command>(
      true, tokens, embedding_parameters, draft, inputs, residual);
  loom::command::launch<qwen_sparse_dflash_transform_command>(
      parameters, context_parameters, draft, rows, cache, residual, compact);
  QwenDraftDomain domain = qwen4_draft_domain();
  Offset logit_stride = loom::index::scale(domain.stride, element);
  Offset logit_bytes = loom::index::scale(count, logit_stride);
  auto* logits_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(logit_bytes);
  Bytes logits = loom::buffer::root(logits_ptr);
  Offset candidate_row{64};
  Offset partial_stride = loom::index::scale(domain.partitions, candidate_row);
  Offset partial_bytes = loom::index::scale(count, partial_stride);
  auto* partial_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(partial_bytes);
  Bytes partial = loom::buffer::root(partial_ptr);
  auto* partial_ids_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(partial_bytes);
  Bytes partial_ids = loom::buffer::root(partial_ids_ptr);
  Offset candidate_stride{64};
  Offset candidate_bytes = loom::index::scale(count, candidate_stride);
  auto* scores_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(candidate_bytes);
  Bytes scores = loom::buffer::root(scores_ptr);
  auto* candidates_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(candidate_bytes);
  Bytes candidates = loom::buffer::root(candidates_ptr);
  Offset hidden_stride{1024};
  Offset hidden_bytes = loom::index::scale(count, hidden_stride);
  auto* projected_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(hidden_bytes);
  Bytes projected = loom::buffer::root(projected_ptr);
  QwenDraftMatrix selector_matrix = qwen4_draft_matrix(hidden, rank);
  auto projection =
      loom::command::parameter<loom::type::shape<loom::type::dynamic>,
                               const signed char>(
          parameters, selector_matrix.bytes,
          "draft/{}/candidate_selector.hidden_projection.weight",
          selector_matrix.k);
  auto prev_view =
      loom::command::parameter<loom::type::shape<248320, 256>, const BFloat>(
          parameters, "candidate_selector.predecessor_codebook");
  auto next_view =
      loom::command::parameter<loom::type::shape<248320, 256>, const BFloat>(
          parameters, "candidate_selector.successor_codebook");
  ConstBytes projection_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(projection));
  ConstBytes prev_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(prev_view));
  ConstBytes next_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(next_view));
  ConstBytes compact_const =
      loom::buffer::cast<const unsigned char>(compact);
  [[loom::concurrent]] {
    loom::command::launch<qwen4_vocabulary_command>(
        true, false, head_parameters, selection, compact, logits);
    loom::kernel::launch<dflash_linear_kernel>(
        loom::kernel::workload(live_selections, rank), count, hidden, rank,
        true, selection, origin, compact_const, projection_base, projected);
  }
  loom::kernel::launch<dflash_topk_kernel>(
      loom::kernel::workload(live_selections), count, selection, logits,
      partial, partial_ids);
  loom::kernel::launch<dflash_merge_kernel>(
      loom::kernel::workload(live_selections), count, selection, partial,
      partial_ids, scores, candidates);
  loom::command::launch<qwen38_dflash_publish_command>(
      draft, mapping, epoch, target_tokens, candidates, scores, projected,
      prev_base, next_base, results);
}
