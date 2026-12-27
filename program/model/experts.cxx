// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Native E4M3FN routed experts (128x128 block-scaled), shared expert router
// and top-8 selection, MRU cache route/fill/commit, and BF16 combine.
// Native expert records are copied verbatim: 1,048,576 E4M3FN codes followed
// by 64 F32 block multipliers (1,048,832 bytes total).

#include "model_math.h"

#include "../../motif/motif.h"

#include <loomcxx/atomic.h>
#include <loomcxx/target.h>

using Int4 = int __attribute__((ext_vector_type(4)));
using F8x32 = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(32)));
using BFloat32 = std::bfloat16_t __attribute__((ext_vector_type(32)));
using Float16 = float __attribute__((ext_vector_type(16)));

// --- Shared geometry helpers --------------------------------------------

[[loom::pure, loom::inline]]
static Index qwen4_grid_workers(Index work, Index per_worker) {
  Index rounding = per_worker - Index{1};
  Index rounded = work + rounding;
  Index needed = rounded / per_worker;
  Index capped = loom::index::min(needed, Index{1024});
  return loom::index::max(capped, Index{1});
}

[[loom::pure, loom::inline]]
static Index qwen4_capped_workers(Index desired, Index minimum, Index maximum) {
  Index bounded = loom::index::min(desired, maximum);
  return loom::index::max(bounded, minimum);
}

[[loom::inline]]
static Index qwen4_live_count(Bytes epoch, Index capacity) {
  auto header = loom::buffer::view<3>(loom::buffer::cast<int>(epoch), {});
  int word = loom::view::load(header, Index{0});
  Index value = loom::index::cast(word);
  loom::assume(loom::predicate::range(value, 0, capacity));
  return value;
}

[[loom::inline]]
static Index qwen4_task_record_count(Bytes tasks) {
  auto header = loom::buffer::view<1>(loom::buffer::cast<int>(tasks), {});
  int word = loom::view::load(header, Index{0});
  Index count = loom::index::cast(word);
  loom::assume(loom::predicate::ge(count, 0));
  return count;
}

struct ExpertExtentLocal {
  Index records;
  Index fields;
  Offset bytes;
};

[[loom::pure, loom::inline]]
static ExpertExtentLocal qwen4_task_extent(Index capacity, Index record_rows) {
  Index routes = capacity * Index{8};
  Index full_records = routes / record_rows;
  Index population_bound = full_records + Index{256};
  bool route_bound = loom::index::ult(routes, population_bound);
  Index records = route_bound ? routes : population_bound;
  Index fields = record_rows + Index{2};
  Offset word_bytes = Offset{4};
  Offset record_bytes = loom::index::scale(fields, word_bytes);
  Offset table = loom::index::scale(records, record_bytes);
  Offset bytes = table + word_bytes;
  return {records, fields, bytes};
}

// --- FP8 routed projection math -----------------------------------------

[[loom::inline]]
static float qwen4_fp8_linear_dot(ConstBytes weight, Offset record_origin,
                                  Index output_row, Index inputs,
                                  Index outputs, Bytes input,
                                  Index input_row) {
  auto weight_codes =
      loom::buffer::cast<const loom::type::float8_e4m3fn_t>(weight);
  auto matrix = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_codes, record_origin, loom::type::indices{outputs, inputs});
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{input_row + Index{1}, inputs});
  Index in_blocks = inputs / Index{128};
  Index out_block = output_row / Index{128};
  float total = 0.0f;
  for (Index ib = Index{0}; ib < in_blocks; ib = ib + Index{1}) {
    Index base = ib * Index{128};
    Float4 acc = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    for (Index j = Index{0}; j < Index{128}; j = j + Index{4}) {
      Index column = base + j;
      loom::assume(loom::predicate::ge(column, 0) &&
                   loom::predicate::lt(column, inputs));
      BFloat4 raw = loom::vector::load<BFloat4>(
          input_view, loom::type::indices{input_row, column});
      Float4 x = loom::convert<Float4>(raw);
      F8x4 packed = loom::vector::load<F8x4>(
          matrix, loom::type::indices{output_row, column});
      Float4 w = loom::convert<Float4>(packed);
      acc = x * w + acc;
    }
    float block_sum = loom::vector::reduce::addf(acc, 0.0f);
    float scale = qwen4_fp8_block_scale(weight, record_origin, out_block, ib,
                                        in_blocks);
    total = total + block_sum * scale;
  }
  return total;
}

[[loom::inline]]
static BFloat qwen4_fp8_gate_up_value(ConstBytes weight_gate,
                                      ConstBytes weight_up,
                                      Offset gate_origin, Offset up_origin,
                                      Index output_row, Index inputs,
                                      Index outputs, Bytes input,
                                      Index input_row) {
  float gate = qwen4_fp8_linear_dot(weight_gate, gate_origin, output_row,
                                    inputs, outputs, input, input_row);
  float up = qwen4_fp8_linear_dot(weight_up, up_origin, output_row, inputs,
                                  outputs, input, input_row);
  float neg = -gate;
  float exponential = loom::scalar::approximate::expf(neg);
  float silu = gate / (1.0f + exponential);
  return static_cast<BFloat>(silu * up);
}

struct ExpertTaskRecord {
  Index slot;
  Index live;
};

[[loom::inline]]
static ExpertTaskRecord qwen4_read_task_record(Bytes tasks, Index task,
                                               Index record_fields) {
  auto tasks_i32 = loom::buffer::cast<int>(tasks);
  auto records = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      tasks_i32, Offset{4}, loom::type::indices{task + Index{1}, record_fields});
  int slot_word = loom::view::load(records, task, Index{0});
  int live_word = loom::view::load(records, task, Index{1});
  Index slot = loom::index::cast(slot_word);
  Index live = loom::index::cast(live_word);
  return {slot, live};
}

[[loom::inline]]
static Index qwen4_task_route(Bytes tasks, Index task, Index ordinal,
                              Index record_fields) {
  auto tasks_i32 = loom::buffer::cast<int>(tasks);
  auto records = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      tasks_i32, Offset{4}, loom::type::indices{task + Index{1}, record_fields});
  Index column = ordinal + Index{2};
  loom::assume(loom::predicate::ge(column, 0) &&
               loom::predicate::lt(column, record_fields));
  int route_word = loom::view::load(records, task, column);
  return loom::index::cast(route_word);
}

// --- Routed expert kernel cores -----------------------------------------

[[loom::inline]]
static float qwen4_expert_swiglu(float gate, float up) {
  float neg = -gate;
  float exponential = loom::scalar::approximate::expf(neg);
  float silu = gate / (1.0f + exponential);
  return static_cast<float>(static_cast<BFloat>(silu * up));
}

struct Qwen4ExpertRoute4 {
  float s0;
  float s1;
  float s2;
  float s3;
};

[[loom::inline]]
static Qwen4ExpertRoute4 qwen4_fp8_route4(
    ConstBytes weight, Offset record_origin, Index output_channel,
    Index inputs, Index outputs, Bytes input, Index input_capacity,
    Index row0, Index row1, Index row2, Index row3, Index live,
    Index lane, Index lanes) {
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lanes));
  loom::assume(loom::predicate::multiple_of(inputs, Index{128}));
  loom::assume(loom::predicate::ge(row0, 0) &&
               loom::predicate::lt(row0, input_capacity));
  loom::assume(loom::predicate::ge(row1, 0) &&
               loom::predicate::lt(row1, input_capacity));
  loom::assume(loom::predicate::ge(row2, 0) &&
               loom::predicate::lt(row2, input_capacity));
  loom::assume(loom::predicate::ge(row3, 0) &&
               loom::predicate::lt(row3, input_capacity));
  loom::assume(loom::predicate::ge(output_channel, 0) &&
               loom::predicate::lt(output_channel, outputs));
  auto weight_codes =
      loom::buffer::cast<const loom::type::float8_e4m3fn_t>(weight);
  auto matrix = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_codes, record_origin, loom::type::indices{outputs, inputs});
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{input_capacity, inputs});
  Index blocks = inputs / Index{32};
  Index in_blocks = inputs / Index{128};
  Index out_block = output_channel / Index{128};
  Float16 zero16 = {};
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (Index block = lane; block < blocks; block = block + lanes) {
    Index column = block * Index{32};
    loom::assume(loom::predicate::ge(column, 0) &&
                 loom::predicate::lt(column, inputs));
    F8x32 packed = loom::vector::load<F8x32>(
        matrix, loom::type::indices{output_channel, column});
    BFloat32 codes = loom::convert<BFloat32>(packed);
    float scale = qwen4_fp8_block_scale(weight, record_origin, out_block,
                                        column / Index{128}, in_blocks);
    BFloat32 x0 = loom::vector::load<BFloat32>(
        input_view, loom::type::indices{row0, column});
    Float16 p0 = loom::vector::dot2f(codes, x0, zero16);
    s0 = s0 + loom::vector::reduce::addf(p0, 0.0f) * scale;
    if (live > Index{1}) {
      BFloat32 x1 = loom::vector::load<BFloat32>(
          input_view, loom::type::indices{row1, column});
      Float16 p1 = loom::vector::dot2f(codes, x1, zero16);
      s1 = s1 + loom::vector::reduce::addf(p1, 0.0f) * scale;
    }
    if (live > Index{2}) {
      BFloat32 x2 = loom::vector::load<BFloat32>(
          input_view, loom::type::indices{row2, column});
      Float16 p2 = loom::vector::dot2f(codes, x2, zero16);
      s2 = s2 + loom::vector::reduce::addf(p2, 0.0f) * scale;
    }
    if (live > Index{3}) {
      BFloat32 x3 = loom::vector::load<BFloat32>(
          input_view, loom::type::indices{row3, column});
      Float16 p3 = loom::vector::dot2f(codes, x3, zero16);
      s3 = s3 + loom::vector::reduce::addf(p3, 0.0f) * scale;
    }
  }
  return {s0, s1, s2, s3};
}

[[loom::inline]]
static void qwen4_store_expert_row(Bytes output, Index route_capacity,
                                   Index width, Index route, Index channel,
                                   float value) {
  loom::assume(loom::predicate::ge(route, 0) &&
               loom::predicate::lt(route, route_capacity));
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto out_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          out_bf16, Offset{0}, loom::type::indices{route_capacity, width});
  loom::view::store(static_cast<BFloat>(value), out_view, route, channel);
}

[[loom::inline]]
static void qwen4_gate_up_core(Index format, Bytes input, Bytes tasks,
                               ConstBytes gate_root, Offset gate_base,
                               ConstBytes up_root, Offset up_base, Bytes output,
                               Index split, ConstBytes spill_gate,
                               ConstBytes spill_up) {
  (void)format;
  Index capacity = flash_next_token_count;
  Index route_capacity = capacity * Index{8};
  Index record_count = qwen4_task_record_count(tasks);
  bool matrix = flash_next_dot_packet == Index{0};
  Index record_fields = matrix ? Index{66} : Index{6};
  Index max_live = matrix ? Index{64} : Index{4};
  Index total = record_count * Index{512};
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lanes = loom::template_apply<qwen4_lane_size>();
  for (Index job = global; job < total; job = job + stride) {
    loom::assume(loom::predicate::ge(job, 0) && loom::predicate::lt(job, total));
    Index task = job / Index{512};
    Index channel = job % Index{512};
    ExpertTaskRecord rec = qwen4_read_task_record(tasks, task, record_fields);
    Index slot = rec.slot;
    Index live = rec.live;
    loom::assume(loom::predicate::ge(slot, 0) &&
                 loom::predicate::lt(slot, Index{256}));
    loom::assume(loom::predicate::ge(live, 1) &&
                 loom::predicate::le(live, max_live));
    Index local = slot;
    bool temporary = false;
    if (split < Index{256}) {
      if (slot >= split) {
        temporary = true;
        local = slot - split;
      }
    }
    ConstBytes gate = temporary ? spill_gate : gate_root;
    ConstBytes up = temporary ? spill_up : up_root;
    Offset gate_origin =
        temporary ? loom::index::scale(local, Offset{Qwen4ExpertRecordBytes})
                  : gate_base +
                        loom::index::scale(local, Offset{Qwen4ExpertRecordBytes});
    Offset up_origin =
        temporary ? loom::index::scale(local, Offset{Qwen4ExpertRecordBytes})
                  : up_base +
                        loom::index::scale(local, Offset{Qwen4ExpertRecordBytes});
    for (Index route_base = Index{0}; route_base < live;
         route_base = route_base + Index{4}) {
      Index remaining = live - route_base;
      Index chunk = loom::index::min(remaining, Index{4});
      Index route0 = qwen4_task_route(tasks, task, route_base, record_fields);
      Index route1 = qwen4_task_route(tasks, task, route_base + Index{1}, record_fields);
      Index route2 = qwen4_task_route(tasks, task, route_base + Index{2}, record_fields);
      Index route3 = qwen4_task_route(tasks, task, route_base + Index{3}, record_fields);
      loom::assume(loom::predicate::ge(route0, 0) && loom::predicate::lt(route0, route_capacity));
      loom::assume(loom::predicate::ge(route1, 0) && loom::predicate::lt(route1, route_capacity));
      loom::assume(loom::predicate::ge(route2, 0) && loom::predicate::lt(route2, route_capacity));
      loom::assume(loom::predicate::ge(route3, 0) && loom::predicate::lt(route3, route_capacity));
      Index row0 = route0 / Index{8};
      Index row1 = route1 / Index{8};
      Index row2 = route2 / Index{8};
      Index row3 = route3 / Index{8};
      Qwen4ExpertRoute4 g = qwen4_fp8_route4(
          gate, gate_origin, channel, Index{2048}, Index{512}, input, capacity,
          row0, row1, row2, row3, chunk, lane, lanes);
      Qwen4ExpertRoute4 u = qwen4_fp8_route4(
          up, up_origin, channel, Index{2048}, Index{512}, input, capacity,
          row0, row1, row2, row3, chunk, lane, lanes);
      float g0 = loom::template_apply<qwen4_reduce_sum>(g.s0);
      float g1 = loom::template_apply<qwen4_reduce_sum>(g.s1);
      float g2 = loom::template_apply<qwen4_reduce_sum>(g.s2);
      float g3 = loom::template_apply<qwen4_reduce_sum>(g.s3);
      float u0 = loom::template_apply<qwen4_reduce_sum>(u.s0);
      float u1 = loom::template_apply<qwen4_reduce_sum>(u.s1);
      float u2 = loom::template_apply<qwen4_reduce_sum>(u.s2);
      float u3 = loom::template_apply<qwen4_reduce_sum>(u.s3);
      if (lane == Index{0}) {
        if (chunk > Index{0})
          qwen4_store_expert_row(output, route_capacity, Index{512}, route0,
                                 channel, qwen4_expert_swiglu(g0, u0));
        if (chunk > Index{1})
          qwen4_store_expert_row(output, route_capacity, Index{512}, route1,
                                 channel, qwen4_expert_swiglu(g1, u1));
        if (chunk > Index{2})
          qwen4_store_expert_row(output, route_capacity, Index{512}, route2,
                                 channel, qwen4_expert_swiglu(g2, u2));
        if (chunk > Index{3})
          qwen4_store_expert_row(output, route_capacity, Index{512}, route3,
                                 channel, qwen4_expert_swiglu(g3, u3));
      }
    }
  }
}

[[loom::inline]]
static void qwen4_down_core(Index format, Bytes input, Bytes tasks,
                            ConstBytes weight_root, Offset weight_base,
                            Bytes output, Index split,
                            ConstBytes spill_weight) {
  (void)format;
  Index capacity = flash_next_token_count;
  Index route_capacity = capacity * Index{8};
  Index record_count = qwen4_task_record_count(tasks);
  bool matrix = flash_next_dot_packet == Index{0};
  Index record_fields = matrix ? Index{66} : Index{6};
  Index max_live = matrix ? Index{64} : Index{4};
  Index total = record_count * Index{2048};
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lanes = loom::template_apply<qwen4_lane_size>();
  for (Index job = global; job < total; job = job + stride) {
    loom::assume(loom::predicate::ge(job, 0) && loom::predicate::lt(job, total));
    Index task = job / Index{2048};
    Index channel = job % Index{2048};
    ExpertTaskRecord rec = qwen4_read_task_record(tasks, task, record_fields);
    Index slot = rec.slot;
    Index live = rec.live;
    loom::assume(loom::predicate::ge(slot, 0) &&
                 loom::predicate::lt(slot, Index{256}));
    loom::assume(loom::predicate::ge(live, 1) &&
                 loom::predicate::le(live, max_live));
    Index local = slot;
    bool temporary = false;
    if (split < Index{256}) {
      if (slot >= split) {
        temporary = true;
        local = slot - split;
      }
    }
    ConstBytes weight = temporary ? spill_weight : weight_root;
    Offset origin =
        temporary ? loom::index::scale(local, Offset{Qwen4ExpertRecordBytes})
                  : weight_base +
                        loom::index::scale(local, Offset{Qwen4ExpertRecordBytes});
    for (Index route_base = Index{0}; route_base < live;
         route_base = route_base + Index{4}) {
      Index remaining = live - route_base;
      Index chunk = loom::index::min(remaining, Index{4});
      Index route0 = qwen4_task_route(tasks, task, route_base, record_fields);
      Index route1 = qwen4_task_route(tasks, task, route_base + Index{1}, record_fields);
      Index route2 = qwen4_task_route(tasks, task, route_base + Index{2}, record_fields);
      Index route3 = qwen4_task_route(tasks, task, route_base + Index{3}, record_fields);
      loom::assume(loom::predicate::ge(route0, 0) && loom::predicate::lt(route0, route_capacity));
      loom::assume(loom::predicate::ge(route1, 0) && loom::predicate::lt(route1, route_capacity));
      loom::assume(loom::predicate::ge(route2, 0) && loom::predicate::lt(route2, route_capacity));
      loom::assume(loom::predicate::ge(route3, 0) && loom::predicate::lt(route3, route_capacity));
      Qwen4ExpertRoute4 d = qwen4_fp8_route4(
          weight, origin, channel, Index{512}, Index{2048}, input,
          route_capacity, route0, route1, route2, route3, chunk, lane, lanes);
      float d0 = loom::template_apply<qwen4_reduce_sum>(d.s0);
      float d1 = loom::template_apply<qwen4_reduce_sum>(d.s1);
      float d2 = loom::template_apply<qwen4_reduce_sum>(d.s2);
      float d3 = loom::template_apply<qwen4_reduce_sum>(d.s3);
      if (lane == Index{0}) {
        if (chunk > Index{0})
          qwen4_store_expert_row(output, route_capacity, Index{2048}, route0,
                                 channel, d0);
        if (chunk > Index{1})
          qwen4_store_expert_row(output, route_capacity, Index{2048}, route1,
                                 channel, d1);
        if (chunk > Index{2})
          qwen4_store_expert_row(output, route_capacity, Index{2048}, route2,
                                 channel, d2);
        if (chunk > Index{3})
          qwen4_store_expert_row(output, route_capacity, Index{2048}, route3,
                                 channel, d3);
      }
    }
  }
}

static loom::kernel::configuration configure_expert_kernels(bool neural_enabled) {
  Index active = neural_enabled ? Index{5120} : Index{0};
  unsigned lane_width = loom::target::subgroup::size();
  return {{loom::index::cast<unsigned>(active), 1u, 1u},
          {lane_width, 1u, 1u}};
}

[[loom::kernel(configure_expert_kernels), loom::symbol("qwen4_gate_up")]]
void qwen4_gate_up_kernel(Index format, Bytes input, Bytes tasks,
                          ConstBytes gate_weight, ConstBytes up_weight,
                          Bytes output, Index split, ConstBytes spill_weight,
                          ConstBytes spill_up) {
  qwen4_gate_up_core(format, input, tasks, gate_weight, Offset{0}, up_weight,
                     Offset{0}, output, split, spill_weight, spill_up);
}

[[loom::kernel(configure_expert_kernels), loom::symbol("qwen4_down")]]
void qwen4_down_kernel(Index format, Bytes input, Bytes tasks,
                       ConstBytes weight, Bytes output, Index split,
                       ConstBytes spill_weight) {
  qwen4_down_core(format, input, tasks, weight, Offset{0}, output, split,
                  spill_weight);
}

// Cached-path variants read the per-layer bank slice from the workspace root
// with explicit byte origins.
[[loom::kernel(configure_expert_kernels)]]
void qwen4_gate_up_at_kernel(Index format, Bytes input, Bytes tasks,
                             ConstBytes workspace, Offset gate_origin,
                             Offset up_origin, Bytes output, Index split,
                             ConstBytes spill_weight, ConstBytes spill_up) {
  qwen4_gate_up_core(format, input, tasks, workspace, gate_origin, workspace,
                     up_origin, output, split, spill_weight, spill_up);
}

[[loom::kernel(configure_expert_kernels)]]
void qwen4_down_at_kernel(Index format, Bytes input, Bytes tasks,
                          ConstBytes workspace, Offset weight_origin,
                          Bytes output, Index split,
                          ConstBytes spill_weight) {
  qwen4_down_core(format, input, tasks, workspace, weight_origin, output,
                  split, spill_weight);
}

// --- Router and top-8 selection -----------------------------------------

struct RouterBatch4 {
  float v0;
  float v1;
  float v2;
  float v3;
};

static loom::kernel::configuration configure_router_project(Index count) {
  (void)count;
  return {{257u, 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_router_project), loom::symbol("qwen4_router_project")]]
void qwen4_router_project_kernel(Bytes span, Bytes input,
                                 ConstBytes router_weight,
                                 ConstBytes shared_weight, Bytes logits,
                                 Bytes shared_gate) {
  Index capacity = flash_next_token_count;
  Index end = qwen4_live_count(span, capacity);
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(row, 0, 256));
  bool is_route = row < Index{256};
  Index weight_row = is_route ? row : Index{0};
  ConstBytes weight = is_route ? router_weight : shared_weight;
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{capacity, Index{2048}});
  auto weight_f32 = loom::buffer::cast<const float>(weight);
  auto weight_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          weight_f32, Offset{0},
          loom::type::indices{weight_row + Index{1}, Index{2048}});
  auto logits_f32 = loom::buffer::cast<float>(logits);
  auto logits_view =
      loom::buffer::view<loom::type::dynamic, 256>(
          logits_f32, Offset{0}, loom::type::indices{capacity});
  auto gate_f32 = loom::buffer::cast<float>(shared_gate);
  auto gate_view = loom::buffer::view<loom::type::dynamic>(
      gate_f32, Offset{0}, loom::type::indices{capacity});
  Index chunks = Index{2048} / (lane_width * Index{8});
  Float8 zero = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index first = Index{0}; first < end; first = first + Index{4}) {
    Index last = end - Index{1};
    Index t0 = first;
    Index t1 = loom::index::min(first + Index{1}, last);
    Index t2 = loom::index::min(first + Index{2}, last);
    Index t3 = loom::index::min(first + Index{3}, last);
    loom::assume(loom::predicate::ge(t0, 0) &&
                 loom::predicate::lt(t0, capacity));
    loom::assume(loom::predicate::ge(t1, 0) &&
                 loom::predicate::lt(t1, capacity));
    loom::assume(loom::predicate::ge(t2, 0) &&
                 loom::predicate::lt(t2, capacity));
    loom::assume(loom::predicate::ge(t3, 0) &&
                 loom::predicate::lt(t3, capacity));
    Float8 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    for (Index k = Index{0}; k < chunks; k = k + Index{1}) {
      Index col = k * (lane_width * Index{8}) + lane * Index{8};
      loom::assume(loom::predicate::ge(col, 0));
      Float8 wv = loom::vector::load<Float8>(
          weight_view, loom::type::indices{weight_row, col});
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
    float s0 = loom::template_apply<qwen4_reduce_sum>(
        loom::vector::reduce::addf(a0, 0.0f));
    float s1 = loom::template_apply<qwen4_reduce_sum>(
        loom::vector::reduce::addf(a1, 0.0f));
    float s2 = loom::template_apply<qwen4_reduce_sum>(
        loom::vector::reduce::addf(a2, 0.0f));
    float s3 = loom::template_apply<qwen4_reduce_sum>(
        loom::vector::reduce::addf(a3, 0.0f));
    if (lane == Index{0}) {
      if (first < end) {
        if (is_route) {
          loom::view::store(s0, logits_view, first, row);
        } else {
          float sigmoid = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s0));
          loom::view::store(sigmoid, gate_view, first);
        }
      }
      if (first + Index{1} < end) {
        if (is_route) {
          loom::view::store(s1, logits_view, first + Index{1}, row);
        } else {
          float sigmoid = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s1));
          loom::view::store(sigmoid, gate_view, first + Index{1});
        }
      }
      if (first + Index{2} < end) {
        if (is_route) {
          loom::view::store(s2, logits_view, first + Index{2}, row);
        } else {
          float sigmoid = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s2));
          loom::view::store(sigmoid, gate_view, first + Index{2});
        }
      }
      if (first + Index{3} < end) {
        if (is_route) {
          loom::view::store(s3, logits_view, first + Index{3}, row);
        } else {
          float sigmoid = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s3));
          loom::view::store(sigmoid, gate_view, first + Index{3});
        }
      }
    }
  }
}

static loom::kernel::configuration configure_router_select(Index count) {
  Index capped = loom::index::min(loom::index::max(count, Index{1}),
                                  Index{64});
  return {{loom::index::cast<unsigned>(capped), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_router_select), loom::symbol("qwen4_router_select")]]
void qwen4_router_select_kernel(Bytes span, Bytes logits, Bytes ids,
                                Bytes weights) {
  Index capacity = flash_next_token_count;
  Index end = qwen4_live_count(span, capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto logits_f32 = loom::buffer::cast<float>(logits);
  auto ids_i32 = loom::buffer::cast<int>(ids);
  auto weights_f32 = loom::buffer::cast<float>(weights);
  auto logits_view =
      loom::buffer::view<loom::type::dynamic, 256>(
          logits_f32, Offset{0}, loom::type::indices{capacity});
  auto ids_view =
      loom::buffer::view<loom::type::dynamic, 8>(
          ids_i32, Offset{0}, loom::type::indices{capacity});
  auto weights_view =
      loom::buffer::view<loom::type::dynamic, 8>(
          weights_f32, Offset{0}, loom::type::indices{capacity});
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  float neg_inf = -__builtin_inff();
  if (lane_width == Index{1}) {
    for (Index token = worker; token < end; token = token + workers) {
      loom::assume(loom::predicate::ge(token, 0) &&
                   loom::predicate::lt(token, capacity));
      for (Index rank = Index{0}; rank < Index{8}; rank = rank + Index{1}) {
        loom::assume(loom::predicate::range(rank, 0, 7));
        float best = neg_inf;
        int best_id = 2147483647;
        for (Index e = Index{0}; e < Index{256}; e = e + Index{1}) {
          loom::assume(loom::predicate::range(e, 0, 255));
          float value = loom::view::load(logits_view, token, e);
          int id = loom::index::cast<int>(e);
          bool better = value > best || (value == best && id < best_id);
          if (better) {
            best = value;
            best_id = id;
          }
        }
        Index chosen = loom::index::cast(best_id);
        loom::assume(loom::predicate::range(chosen, 0, 255));
        loom::view::store(best_id, ids_view, token, rank);
        loom::view::store(best, weights_view, token, rank);
        loom::view::store(neg_inf, logits_view, token, chosen);
      }
      float maximum = loom::view::load(weights_view, token, Index{0});
      float sum = 0.0f;
      for (Index rank = Index{0}; rank < Index{8}; rank = rank + Index{1}) {
        float score = loom::view::load(weights_view, token, rank);
        float exponential =
            loom::scalar::approximate::expf(score - maximum);
        loom::view::store(exponential, weights_view, token, rank);
        sum = sum + exponential;
      }
      for (Index rank = Index{0}; rank < Index{8}; rank = rank + Index{1}) {
        float exponential = loom::view::load(weights_view, token, rank);
        loom::view::store(exponential / sum, weights_view, token, rank);
      }
    }
    return;
  }
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, Index{32}));
  Index base = lane * Index{8};
  loom::assume(loom::predicate::ge(base, 0) &&
               loom::predicate::lt(base, Index{256}));
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, capacity));
    float s0 = loom::view::load(logits_view, token, base);
    float s1 = loom::view::load(logits_view, token, base + Index{1});
    float s2 = loom::view::load(logits_view, token, base + Index{2});
    float s3 = loom::view::load(logits_view, token, base + Index{3});
    float s4 = loom::view::load(logits_view, token, base + Index{4});
    float s5 = loom::view::load(logits_view, token, base + Index{5});
    float s6 = loom::view::load(logits_view, token, base + Index{6});
    float s7 = loom::view::load(logits_view, token, base + Index{7});
    for (Index rank = Index{0}; rank < Index{8}; rank = rank + Index{1}) {
      loom::assume(loom::predicate::range(rank, 0, 7));
      float best = s0;
      unsigned int best_id = loom::index::cast<unsigned int>(base);
      if (s1 > best || (s1 == best && loom::index::cast<unsigned int>(base + Index{1}) < best_id)) {
        best = s1; best_id = loom::index::cast<unsigned int>(base + Index{1});
      }
      if (s2 > best || (s2 == best && loom::index::cast<unsigned int>(base + Index{2}) < best_id)) {
        best = s2; best_id = loom::index::cast<unsigned int>(base + Index{2});
      }
      if (s3 > best || (s3 == best && loom::index::cast<unsigned int>(base + Index{3}) < best_id)) {
        best = s3; best_id = loom::index::cast<unsigned int>(base + Index{3});
      }
      if (s4 > best || (s4 == best && loom::index::cast<unsigned int>(base + Index{4}) < best_id)) {
        best = s4; best_id = loom::index::cast<unsigned int>(base + Index{4});
      }
      if (s5 > best || (s5 == best && loom::index::cast<unsigned int>(base + Index{5}) < best_id)) {
        best = s5; best_id = loom::index::cast<unsigned int>(base + Index{5});
      }
      if (s6 > best || (s6 == best && loom::index::cast<unsigned int>(base + Index{6}) < best_id)) {
        best = s6; best_id = loom::index::cast<unsigned int>(base + Index{6});
      }
      if (s7 > best || (s7 == best && loom::index::cast<unsigned int>(base + Index{7}) < best_id)) {
        best = s7; best_id = loom::index::cast<unsigned int>(base + Index{7});
      }
      float max_val = loom::template_apply<qwen4_reduce_max>(best);
      unsigned int candidate =
          best == max_val ? best_id : 4294967295u;
      unsigned int chosen =
          loom::template_apply<qwen4_reduce_min_ui>(candidate);
      if (chosen >= loom::index::cast<unsigned int>(base) &&
          chosen < loom::index::cast<unsigned int>(base + Index{8})) {
        Index offset = static_cast<Index>(chosen) - base;
        if (offset == Index{0}) s0 = neg_inf;
        if (offset == Index{1}) s1 = neg_inf;
        if (offset == Index{2}) s2 = neg_inf;
        if (offset == Index{3}) s3 = neg_inf;
        if (offset == Index{4}) s4 = neg_inf;
        if (offset == Index{5}) s5 = neg_inf;
        if (offset == Index{6}) s6 = neg_inf;
        if (offset == Index{7}) s7 = neg_inf;
      }
      if (lane == Index{0}) {
        Index chosen_index = static_cast<Index>(chosen);
        loom::assume(loom::predicate::range(chosen_index, 0, 255));
        int chosen_word = loom::index::cast<int>(chosen_index);
        loom::view::store(chosen_word, ids_view, token, rank);
        loom::view::store(max_val, weights_view, token, rank);
        loom::view::store(neg_inf, logits_view, token, chosen_index);
      }
    }
    if (lane == Index{0}) {
      float maximum = loom::view::load(weights_view, token, Index{0});
      float sum = 0.0f;
      for (Index rank = Index{0}; rank < Index{8}; rank = rank + Index{1}) {
        float score = loom::view::load(weights_view, token, rank);
        float exponential =
            loom::scalar::approximate::expf(score - maximum);
        loom::view::store(exponential, weights_view, token, rank);
        sum = sum + exponential;
      }
      for (Index rank = Index{0}; rank < Index{8}; rank = rank + Index{1}) {
        float exponential = loom::view::load(weights_view, token, rank);
        loom::view::store(exponential / sum, weights_view, token, rank);
      }
    }
  }
}

// --- Expert grouping and cache route planning ---------------------------

static loom::kernel::configuration configure_one_256() {
  return {{1u, 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_one_256), loom::symbol("qwen4_expert_routes_local")]]
void qwen4_expert_routes_local_kernel(Index record_rows_arg, Bytes epoch,
                                      Bytes ids, Bytes ranks, Bytes tasks) {
  loom::assume(loom::predicate::range(record_rows_arg, 4, 256));
  Index record_rows = record_rows_arg;
  Index capacity = flash_next_token_count;
  Index tokens = qwen4_live_count(epoch, capacity);
  expert_routes_group(capacity, tokens, Index{8}, Index{256}, record_rows, ids,
                      ranks, tasks);
}

// Copy of the preview workgroup MRU planner with an explicit directory slice
// origin in the workspace root.
[[loom::inline]]
static void qwen4_cache_plan_at(Index keys, Index retained_arg, Bytes workspace,
                                Offset state_origin,
                                loom::type::view<loom::type::shape<loom::type::dynamic>, int>
                                    counts) {
  Index rank = static_cast<Index>(loom::kernel::workitem::id.x);
  int rank_word = loom::index::cast<int>(rank);
  Offset c0_offset{0};
  Offset records_origin = state_origin + Offset{8};
  Offset word_bytes{4};
  Offset size = loom::index::scale(keys, word_bytes);
  Offset fills_origin = records_origin + size;
  auto state_i32 = loom::buffer::cast<int>(workspace);
  auto header = loom::buffer::view<2>(state_i32, state_origin, {});
  auto entries = loom::buffer::view<loom::type::dynamic>(
      state_i32, records_origin, loom::type::indices{keys});
  auto fills = loom::buffer::view<loom::type::dynamic>(
      state_i32, fills_origin, loom::type::indices{keys});
  loom::assume(loom::predicate::range(retained_arg, 0, keys));
  Index retained = retained_arg;
  int capacity = loom::index::cast<int>(retained);
  int c0 = 0;
  int c1 = 1;
  unsigned int shift = 10u;
  unsigned int mask = 1023u;
  unsigned int tag = 1048576u;
  unsigned int high = 20u;
  bool ready = loom::view::load(header, Index{0}) != c0;
  int key = rank_word;
  int prior = rank_word;
  bool valid = false;
  if (ready) {
    int entry = loom::view::load(entries, rank);
    unsigned int entry_u = static_cast<unsigned int>(entry);
    unsigned int mapped = entry_u & mask;
    unsigned int upper = entry_u >> shift;
    unsigned int slot = upper & mask;
    bool present = entry_u >= tag;
    key = static_cast<int>(mapped);
    prior = static_cast<int>(slot);
    valid = present;
  }
  Index entry_index = loom::index::cast(key);
  loom::assume(loom::predicate::ge(entry_index, 0) &&
               loom::predicate::lt(entry_index, keys));
  Index id = entry_index;
  int uses = loom::view::load(counts, id);
  bool active = uses != c0;
  unsigned int rank_u = static_cast<unsigned int>(rank_word);
  unsigned int capacity_u = static_cast<unsigned int>(capacity);
  bool inside = rank_u < capacity_u;
  unsigned int within = inside ? 1u : 0u;
  unsigned int miss_bit = valid ? 0u : tag;
  unsigned int inside_bit = within << shift;
  unsigned int bits = miss_bit | inside_bit;
  unsigned int bits1 = bits | 1u;
  unsigned int delta = active ? bits1 : 0u;
  unsigned int prefix =
      loom::kernel::workgroup::scan::addi<loom::kernel::scan_mode::exclusive>(
          delta);
  unsigned int summary = loom::kernel::workgroup::reduce::addi(delta);
  unsigned int wanted = summary & mask;
  unsigned int tmp = summary >> shift;
  unsigned int pinned = tmp & mask;
  unsigned int miss_count = summary >> high;
  unsigned int before = prefix & mask;
  unsigned int unused = rank_u - before;
  unsigned int deferred = wanted + unused;
  unsigned int ordered = active ? before : deferred;
  Index index_value = loom::index::cast(ordered);
  loom::assume(loom::predicate::ge(index_value, 0) &&
               loom::predicate::lt(index_value, keys));
  Index next = index_value;
  bool outside = ordered >= capacity_u;
  bool evicted = inside && outside;
  auto* released_storage =
      loom::buffer::alloca<int, loom::memory_space::workgroup, 16>(keys);
  auto released_root = loom::buffer::root(released_storage);
  auto released_i32 = loom::buffer::cast<int>(released_root);
  auto released = loom::buffer::view<loom::type::dynamic>(
      released_i32, c0_offset, loom::type::indices{keys});
  if (evicted) {
    unsigned int start = wanted > capacity_u ? wanted : capacity_u;
    unsigned int ordinal = ordered - start;
    unsigned int arriving = pinned + ordinal;
    Index arriving_index = loom::index::cast(arriving);
    loom::assume(loom::predicate::ge(arriving_index, 0) &&
                 loom::predicate::lt(arriving_index, keys));
    Index owner = arriving_index;
    loom::view::store(prior, released, owner);
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  loom::kernel::barrier<loom::memory_space::global,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  bool unchanged = inside || outside;
  int selected = 0;
  if (unchanged) {
    selected = outside ? static_cast<int>(ordered) : prior;
  } else {
    selected = loom::view::load(released, next);
  }
  unsigned int selected_u = static_cast<unsigned int>(selected);
  unsigned int key_u = static_cast<unsigned int>(key);
  unsigned int value = selected_u << shift;
  unsigned int pair = value | key_u;
  int bias = 0;
  unsigned int physical = static_cast<unsigned int>(bias) + selected_u;
  bool retained_physical = !outside;
  (void)retained_physical;
  bool write = delta >= tag;
  if (write) {
    unsigned int fill_word = prefix >> high;
    Index fill_index = loom::index::cast(fill_word);
    loom::assume(loom::predicate::ge(fill_index, 0) &&
                 loom::predicate::lt(fill_index, keys));
    Index fill = fill_index;
    unsigned int slot_bits = physical << shift;
    unsigned int request = slot_bits | key_u;
    loom::view::store(static_cast<int>(request), fills, fill);
  }
  bool retaining = valid || active;
  int flag = retaining ? static_cast<int>(tag) : c0;
  int installed = outside ? c0 : flag;
  unsigned int record = pair | static_cast<unsigned int>(installed);
  loom::view::store(static_cast<int>(record), entries, next);
  loom::view::store(static_cast<int>(physical), counts, id);
  bool leader = rank_word == c0;
  if (leader) {
    bool complete = miss_count == 0u;
    int committed = complete ? c1 : c0;
    loom::view::store(committed, header, Index{0});
    loom::view::store(static_cast<int>(miss_count), header, Index{1});
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
}

[[loom::kernel(configure_one_256), loom::symbol("qwen4_cache_routes_local")]]
void qwen4_cache_routes_local_kernel(Bytes workspace, Offset state_origin,
                                     Bytes epoch, Bytes ids, Bytes ranks,
                                     Bytes tasks) {
  Index capacity = flash_next_token_count;
  Index tokens = qwen4_live_count(epoch, capacity);
  Index keys = Index{256};
  Index selected = Index{8};
  Index record_rows = (flash_next_dot_packet == Index{0}) ? Index{64} : Index{4};
  Offset origin{0};
  Offset scratch_bytes = loom::index::scale(keys, Offset{4});
  auto* scratch_ptr =
      loom::buffer::alloca<int, loom::memory_space::workgroup, 16>(keys);
  auto scratch_root = loom::buffer::root(scratch_ptr);
  auto scratch_i32 = loom::buffer::cast<int>(scratch_root);
  auto counts = loom::buffer::view<loom::type::dynamic>(
      scratch_i32, origin, loom::type::indices{keys});
  bool grouped = true;
  expert_routes_count(capacity, tokens, selected, keys, ids, grouped, ranks,
                      counts);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  int population = loom::view::load(counts, thread);
  qwen4_cache_plan_at(keys, qwen4_retained, workspace, state_origin, counts);
  int physical = loom::view::load(counts, thread);
  expert_routes_publish(capacity, tokens, selected, keys, record_rows, ids,
                        ranks, tasks, population, physical);
  (void)origin;
}

// --- Cache fill and commit ----------------------------------------------

[[loom::inline]]
static void qwen4_copy_span(ConstBytes source, Offset from, Bytes dest, Offset to,
                            Index words) {
  auto input_i32 = loom::buffer::cast<const int>(source);
  auto output_i32 = loom::buffer::cast<int>(dest);
  auto input = loom::buffer::view<loom::type::dynamic>(
      input_i32, from, loom::type::indices{words});
  auto output = loom::buffer::view<loom::type::dynamic>(
      output_i32, to, loom::type::indices{words});
  loom::assume(loom::predicate::ge(words, Index{4}));
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));
  Index c4{4};
  Index start = thread * c4;
  Index step{1024};
  Index blocks = words >> Index{10};
  for (Index b = Index{0}; b < blocks; b = b + Index{1}) {
    Index raw = loom::index::madd(b, step, start);
    Index i = loom::index::min(raw, words - c4);
    loom::assume(loom::predicate::ge(i, 0));
    Int4 v = loom::vector::load<Int4>(input, loom::type::indices{i});
    loom::vector::store(v, output, loom::type::indices{i});
  }
  for (Index w = blocks * step + thread; w < words; w = w + Index{256}) {
    loom::assume(loom::predicate::ge(w, 0) &&
                 loom::predicate::lt(w, words));
    int value = loom::view::load(input, w);
    loom::view::store(value, output, w);
  }
}

[[loom::inline]]
static void qwen4_copy_tile(ConstBytes source, Bytes dest, Index key, Index slot,
                            Index tile, Offset bytes, Offset base) {
  Index span = loom::index::cast(bytes);
  Index width{16384};
  Offset tile_bytes{16384};
  Index tiles = span / width;
  Index tail = span % width;
  Offset a = loom::index::scale(key, bytes);
  Offset b = base + loom::index::scale(slot, bytes);
  Offset c = loom::index::scale(tile, tile_bytes);
  Offset from = a + c;
  Offset to = b + c;
  bool is_full = loom::index::ult(tile, tiles);
  if (is_full) {
    qwen4_copy_span(source, from, dest, to, Index{4096});
  } else {
    bool last = tile == tiles;
    if (last) {
      Index c4{4};
      Index words = tail / c4;
      qwen4_copy_span(source, from, dest, to, words);
    }
  }
}

static loom::kernel::configuration configure_cache_fill() {
  // One 16 KiB transfer tile spans the complete packed expert record,
  // including the final 256-byte F32 block-scale tail.
  return {{65u, 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_cache_fill), loom::symbol("qwen4_cache_fill_local")]]
void qwen4_cache_fill_local_kernel(Offset state_origin, Offset gate_origin,
                                   Offset up_origin, Offset down_origin,
                                   Offset gate_bytes, Offset down_bytes,
                                   Bytes workspace, ConstBytes src_g,
                                   ConstBytes src_u, ConstBytes src_d,
                                   Bytes spill_g, Bytes spill_u, Bytes spill_d,
                                   Index split_arg) {
  Index keys = Index{256};
  Index slots = Index{256};
  Index gate_b = loom::index::cast(gate_bytes);
  Index down_b = loom::index::cast(down_bytes);
  auto state_i32 = loom::buffer::cast<int>(workspace);
  auto header = loom::buffer::view<2>(state_i32, state_origin, {});
  int loaded = loom::view::load(header, Index{1});
  Index value = loom::index::cast(loaded);
  loom::assume(loom::predicate::range(value, 0, keys));
  Index misses = value;
  Offset record_origin = state_origin + Offset{8};
  Offset word_bytes{4};
  Offset size = loom::index::scale(keys, word_bytes);
  Offset fills_origin = record_origin + size;
  auto entries = loom::buffer::view<loom::type::dynamic>(
      state_i32, fills_origin, loom::type::indices{keys});
  Index g = loom::index::cast(gate_bytes);
  Index u = loom::index::cast(gate_bytes);
  Index d = loom::index::cast(down_bytes);
  Index gate_up = loom::index::max(g, u);
  Index span = loom::index::max(gate_up, d);
  Index bias{16383};
  Index width{16384};
  Index rounded = span + bias;
  Index stride = rounded / width;
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index split = split_arg;
  (void)slots;
  (void)gate_b;
  (void)down_b;
  for (Index row = Index{0}; row < misses; row = row + Index{1}) {
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, keys));
    unsigned int mask = 1023u;
    unsigned int shift = 10u;
    int pair = loom::view::load(entries, row);
    unsigned int pair_u = static_cast<unsigned int>(pair);
    unsigned int low = pair_u & mask;
    unsigned int upper = pair_u >> shift;
    Index key0 = loom::index::cast(static_cast<int>(low));
    Index slot0 = loom::index::cast(static_cast<int>(upper));
    loom::assume(loom::predicate::ge(key0, 0) &&
                 loom::predicate::lt(key0, keys));
    loom::assume(loom::predicate::ge(slot0, 0) &&
                 loom::predicate::lt(slot0, slots));
    ExpertBankSlotResult bank = expert_bank_slot(slot0, slots, split);
    Index slot = bank.local;
    bool temporary = bank.temporary;
    for (Index tile = worker; tile < stride; tile = tile + workers) {
      loom::assume(loom::predicate::ge(tile, 0) &&
                   loom::predicate::lt(tile, stride));
      if (temporary) {
        qwen4_copy_tile(src_g, spill_g, key0, slot, tile, gate_bytes, Offset{0});
        qwen4_copy_tile(src_u, spill_u, key0, slot, tile, gate_bytes, Offset{0});
        qwen4_copy_tile(src_d, spill_d, key0, slot, tile, down_bytes, Offset{0});
      } else {
        qwen4_copy_tile(src_g, workspace, key0, slot, tile, gate_bytes,
                        gate_origin);
        qwen4_copy_tile(src_u, workspace, key0, slot, tile, gate_bytes,
                        up_origin);
        qwen4_copy_tile(src_d, workspace, key0, slot, tile, down_bytes,
                        down_origin);
      }
    }
  }
}

[[loom::kernel(configure_one_256), loom::symbol("qwen4_cache_commit")]]
void qwen4_cache_commit_kernel(Bytes workspace, Offset state_origin,
                               bool commit) {
  Index tx = static_cast<Index>(loom::kernel::workitem::id.x);
  Index gx = static_cast<Index>(loom::kernel::workgroup::id.x);
  if (commit && tx == Index{0} && gx == Index{0}) {
    auto state_i32 = loom::buffer::cast<int>(workspace);
    auto header = loom::buffer::view<2>(state_i32, state_origin, {});
    loom::view::store(1, header, Index{0});
  }
}

// --- Expert combine ------------------------------------------------------

static loom::kernel::configuration configure_combine(Index workload_count) {
  (void)workload_count;
  return {{1u, 64u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_combine), loom::symbol("qwen4_experts_combine_local")]]
void qwen4_experts_combine_kernel(bool commit, Offset state_origin,
                                  Bytes workspace, Bytes span, Bytes down,
                                  Bytes weights, Bytes shared, Bytes gate,
                                  Bytes output) {
  if (commit) {
    Index tx = static_cast<Index>(loom::kernel::workitem::id.x);
    Index ty = static_cast<Index>(loom::kernel::workitem::id.y);
    Index gx = static_cast<Index>(loom::kernel::workgroup::id.x);
    Index gy = static_cast<Index>(loom::kernel::workgroup::id.y);
    bool leader = tx == Index{0} && ty == Index{0} && gx == Index{0} &&
                  gy == Index{0};
    if (leader) {
      auto state_i32 = loom::buffer::cast<int>(workspace);
      auto header = loom::buffer::view<2>(state_i32, state_origin, {});
      loom::view::store(1, header, Index{0});
    }
  }
  Index capacity = flash_next_token_count;
  Index end = qwen4_live_count(span, capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index feature = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(feature, 0, 255));
  auto down_bf16 = loom::buffer::cast<const BFloat>(down);
  auto routed_view =
      loom::buffer::view<loom::type::dynamic, 8, 256, 8>(
          down_bf16, Offset{0}, loom::type::indices{capacity});
  auto weights_f32 = loom::buffer::cast<const float>(weights);
  auto weights_view =
      loom::buffer::view<loom::type::dynamic, 8>(weights_f32, Offset{0},
                                                 loom::type::indices{capacity});
  auto shared_bf16 = loom::buffer::cast<const BFloat>(shared);
  auto shared_view =
      loom::buffer::view<loom::type::dynamic, 256, 8>(
          shared_bf16, Offset{0}, loom::type::indices{capacity});
  auto gate_f32 = loom::buffer::cast<const float>(gate);
  auto gate_view = loom::buffer::view<loom::type::dynamic>(
      gate_f32, Offset{0}, loom::type::indices{capacity});
  auto output_bf16 = loom::buffer::cast<BFloat>(output);
  auto output_view =
      loom::buffer::view<loom::type::dynamic, 256, 8>(
          output_bf16, Offset{0}, loom::type::indices{capacity});
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    Float8 routed = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index slot = Index{0}; slot < Index{8}; slot = slot + Index{1}) {
      BFloat8 stored = loom::vector::load<BFloat8>(
          routed_view, loom::type::indices{token, slot, feature, Index{0}});
      Float8 values = loom::convert<Float8>(stored);
      float wt = loom::view::load(weights_view, token, slot);
      Float8 wv = wt;
      routed = values * wv + routed;
    }
    BFloat8 shared_stored = loom::vector::load<BFloat8>(
        shared_view, loom::type::indices{token, feature, Index{0}});
    Float8 shared_values = loom::convert<Float8>(shared_stored);
    float gate_value = loom::view::load(gate_view, token);
    Float8 gate_vector = gate_value;
    Float8 sum = shared_values * gate_vector + routed;
    BFloat8 packed = loom::convert<BFloat8>(sum);
    loom::vector::store(packed, output_view,
                        loom::type::indices{token, feature, Index{0}});
  }
}

// --- Command programs ---------------------------------------------------

[[loom::command_program, loom::symbol("qwen4_decode_route")]]
void qwen4_decode_route_command(Index workload_count, Index layer,
                                [[loom::launch]] Bytes parameters, Bytes span,
                                Bytes input, Bytes ids, Bytes weights,
                                Bytes shared_gate) {
  Index tokens = flash_next_token_count;
  Offset logits_bytes = loom::index::scale(tokens, Offset{1024});
  auto* logits_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      logits_bytes);
  Bytes logits = loom::buffer::root(logits_ptr);
  auto router_view = loom::command::parameter<loom::type::shape<256, 2048>,
                                              const float>(
      parameters,
      "widen/model.language_model.layers.{}.mlp.gate.weight", layer);
  auto shared_view = loom::command::parameter<loom::type::shape<2048>,
                                              const float>(
      parameters,
      "widen/model.language_model.layers.{}.mlp.shared_expert_gate.weight",
      layer);
  auto router_base = loom::command::base(router_view);
  auto shared_base = loom::command::base(shared_view);
  auto router_bytes = loom::buffer::cast<const unsigned char>(router_base);
  auto shared_bytes = loom::buffer::cast<const unsigned char>(shared_base);
  loom::kernel::launch<qwen4_router_project_kernel>(
      loom::kernel::workload(workload_count), span, input, router_bytes,
      shared_bytes, logits, shared_gate);
  loom::kernel::launch<qwen4_router_select_kernel>(
      loom::kernel::workload(workload_count), span, logits, ids, weights);
}

[[loom::command_program, loom::symbol("qwen4_decode_experts")]]
void qwen4_decode_experts_command(Index workload_count, Index layer,
                                  bool cached,
                                  [[loom::launch]] Bytes parameters,
                                  Bytes routed, Bytes workspace, Bytes span,
                                  Bytes input, Bytes ids, Bytes weights,
                                  Bytes shared_gate, Bytes output) {
  Index tokens = flash_next_token_count;
  Index verification = flash_next_verification_width;
  QwenExpertRecords records =
      loom::template_apply<qwen_expert_records>(tokens, verification);
  Index record_rows = records.rows;
  ExpertExtentLocal task_extent = qwen4_task_extent(tokens, record_rows);
  auto* tasks_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      task_extent.bytes);
  Bytes tasks = loom::buffer::root(tasks_ptr);
  Offset ranks_bytes = loom::index::scale(tokens, Offset{32});
  auto* ranks_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      ranks_bytes);
  Bytes ranks = loom::buffer::root(ranks_ptr);
  Offset hidden_bytes = loom::index::scale(tokens, Offset{8192});
  auto* hidden_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      hidden_bytes);
  Bytes hidden = loom::buffer::root(hidden_ptr);
  Offset down_bytes = loom::index::scale(tokens, Offset{32768});
  auto* down_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      down_bytes);
  Bytes down = loom::buffer::root(down_ptr);
  Offset shared_hidden_bytes = loom::index::scale(tokens, Offset{1024});
  auto* shared_hidden_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(
          shared_hidden_bytes);
  Bytes shared_hidden = loom::buffer::root(shared_hidden_ptr);
  Offset shared_bytes = loom::index::scale(tokens, Offset{4096});
  auto* shared_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      shared_bytes);
  Bytes shared = loom::buffer::root(shared_ptr);

  QwenExpertLayout layout = qwen_expert_layout(layer);
  Index gate_format = layout.gate_format;
  Index down_format = layout.down_format;
  Index gate_extent = layout.gate_bytes;
  Index down_extent = layout.down_bytes;
  auto gate_bank = loom::command::parameter<
      loom::type::shape<256, Qwen4ExpertRecordBytes>, const unsigned char>(
      routed, "gate/model.language_model.layers.{}.mlp.experts.", layer);
  auto up_bank = loom::command::parameter<
      loom::type::shape<256, Qwen4ExpertRecordBytes>, const unsigned char>(
      routed, "up/model.language_model.layers.{}.mlp.experts.", layer);
  auto down_bank = loom::command::parameter<
      loom::type::shape<256, Qwen4ExpertRecordBytes>, const unsigned char>(
      routed, "down/model.language_model.layers.{}.mlp.experts.", layer);
  auto gate_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(gate_bank));
  auto up_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(up_bank));
  auto down_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(down_bank));

  auto gate_shared_view = loom::command::parameter<loom::type::shape<512, 2048>,
                                                   const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.mlp.shared_expert.gate_proj.weight",
      layer);
  auto up_shared_view = loom::command::parameter<loom::type::shape<512, 2048>,
                                                 const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.mlp.shared_expert.up_proj.weight",
      layer);
  auto down_shared_view = loom::command::parameter<loom::type::shape<2048, 512>,
                                                   const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.mlp.shared_expert.down_proj.weight",
      layer);
  auto gate_shared = loom::buffer::cast<const unsigned char>(
      loom::command::base(gate_shared_view));
  auto up_shared = loom::buffer::cast<const unsigned char>(
      loom::command::base(up_shared_view));
  auto down_shared = loom::buffer::cast<const unsigned char>(
      loom::command::base(down_shared_view));

  Index host = qwen4_host_layers;
  Index retained = qwen4_retained;
  QwenCacheExtent cache = qwen_cache_extent(host, retained);
  Index cached_layers = cache.layers;
  Offset directory_size = cache.directory_stride;
  Offset directories = cache.directory_bytes;
  Offset bank_bytes = cache.bank_bytes;
  Index packet = qwen38_packet_capacity;
  Index end_layer = Index{40};
  Index first = end_layer - cached_layers;
  PleCacheLayout ple_layout = qwen_ple_cache_layout_shared(packet);
  Offset cache_begin = ple_layout.total;
  Offset state_origin = Offset{0};
  Offset gate_origin = Offset{0};
  Offset up_origin = Offset{0};
  Offset down_origin = Offset{0};
  Offset overflow_bytes = loom::offset::cast(0);
  if (cached) {
    Index ordinal = layer - first;
    state_origin = cache_begin + loom::index::scale(ordinal, directory_size);
    // bank placement: ordinal * retained * extent
    Offset previous =
        loom::index::scale(ordinal * retained, Offset{Qwen4ExpertRecordBytes});
    Offset base_banks = cache_begin + directories;
    gate_origin = base_banks + previous;
    up_origin = gate_origin + bank_bytes;
    down_origin = up_origin + bank_bytes;
    overflow_bytes = qwen_overflow_bytes(tokens, retained);
  }
  bool need_spill = overflow_bytes != Offset{0};
  Offset spill_alloc = need_spill ? overflow_bytes : Offset{16};
  auto* spill_g_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      spill_alloc);
  auto* spill_u_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      spill_alloc);
  auto* spill_d_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      spill_alloc);
  Bytes spill_g = loom::buffer::root(spill_g_ptr);
  Bytes spill_u = loom::buffer::root(spill_u_ptr);
  Bytes spill_d = loom::buffer::root(spill_d_ptr);
  (void)down_extent;
  (void)gate_extent;

  if (cached) {
    loom::kernel::launch<qwen4_cache_routes_local_kernel>(
        workspace, state_origin, span, ids, ranks, tasks);
    loom::kernel::launch<qwen4_cache_fill_local_kernel>(
        state_origin, gate_origin, up_origin, down_origin,
        Offset{Qwen4ExpertRecordBytes}, Offset{Qwen4ExpertRecordBytes},
        workspace, gate_base, up_base, down_base, spill_g, spill_u, spill_d,
        retained);
    bool enabled = true;
    loom::kernel::launch<qwen4_gate_up_at_kernel>(
        loom::kernel::workload(enabled), gate_format, input, tasks, workspace,
        gate_origin, up_origin, hidden, retained, spill_g, spill_u);
    loom::kernel::launch<qwen4_down_at_kernel>(
        loom::kernel::workload(enabled), down_format, hidden, tasks, workspace,
        down_origin, down, retained, spill_d);
  } else {
    Index record_rows_for_routes = record_rows;
    loom::kernel::launch<qwen4_expert_routes_local_kernel>(
        record_rows_for_routes, span, ids, ranks, tasks);
    bool enabled = true;
    bool integer = false;
    Index copies = Index{1};
    Index channels = Index{512};
    Bytes input_codes = loom::template_apply<qwen_integer_input>(
        integer, workload_count, tokens, copies, channels, span, input);
    loom::kernel::launch<qwen4_gate_up_kernel>(
        loom::kernel::workload(enabled), gate_format, input_codes, tasks,
        gate_base, up_base, hidden, Index{256}, gate_base, up_base);
    Index selected = Index{8};
    Bytes hidden_codes = loom::template_apply<qwen_integer_input>(
        integer, workload_count, tokens, selected, channels, span, hidden);
    loom::kernel::launch<qwen4_down_kernel>(
        loom::kernel::workload(enabled), down_format, hidden_codes, tasks,
        down_base, down, Index{256}, down_base);
  }

  loom::command::launch<qwen4_shared_gate_up_command>(
      workload_count, span, input, gate_shared, up_shared, shared_hidden);
  bool expanded = false;
  loom::command::launch<qwen4_dense_command>(
      workload_count, Index{512}, Index{2048}, expanded, span, shared_hidden,
      down_shared, shared);

  bool commit = cached && (retained != Index{0});
  loom::kernel::launch<qwen4_experts_combine_kernel>(
      loom::kernel::workload(workload_count), commit, state_origin, workspace,
      span, down, weights, shared, shared_gate, output);
}
