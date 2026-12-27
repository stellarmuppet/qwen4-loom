// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Output embedding, final hyper-connection mixer, BF16 lm_head vocabulary
// projection (248,320 rows), requested output-row selection, and greedy or
// seeded Philox sampling via the shared motif sampling templates.

#include "model_math.h"

#include "../../motif/motif.h"

#include <loomcxx/target.h>

#include <loomcxx/target.h>

// --- Local geometry helpers ---------------------------------------------

[[loom::pure, loom::inline]]
static Index qwen4_head_workers(Index desired, Index minimum, Index maximum) {
  Index bounded = loom::index::min(desired, maximum);
  return loom::index::max(bounded, minimum);
}

[[loom::pure, loom::inline]]
static Index qwen4_head_grid_workers(Index work, Index per_worker) {
  Index rounding = per_worker - Index{1};
  Index rounded = work + rounding;
  Index needed = rounded / per_worker;
  Index capped = loom::index::min(needed, Index{1024});
  return loom::index::max(capped, Index{1});
}

[[loom::inline]]
static Index qwen4_head_live_tokens(Bytes epoch, Index capacity) {
  auto header = loom::buffer::view<3>(loom::buffer::cast<int>(epoch), {});
  int word = loom::view::load(header, Index{0});
  Index value = loom::index::cast(word);
  loom::assume(loom::predicate::range(value, 0, capacity));
  return value;
}

[[loom::pure, loom::inline]]
static Index qwen4_head_output_capacity() {
  Index spans = flash_next_span_capacity;
  Index width = flash_next_verification_width;
  bool ordinary = width == Index{0};
  Index outputs = ordinary ? Index{1} : width;
  Index count = spans * outputs;
  Index tokens = flash_next_token_count;
  return loom::index::ult(count, tokens) ? count : tokens;
}

[[loom::inline]]
static Index qwen4_head_selected_count(Bytes epoch) {
  auto header = loom::buffer::view<3>(loom::buffer::cast<int>(epoch), {});
  int word = loom::view::load(header, Index{2});
  Index value = loom::index::cast(word);
  Index capacity = qwen4_head_output_capacity();
  loom::assume(loom::predicate::range(value, 0, capacity));
  return value;
}

// --- Embedding -----------------------------------------------------------

static loom::kernel::configuration configure_embedding() {
  return {{256u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_embedding), loom::symbol("qwen4_embedding_rows")]]
void qwen_sparse_embed_kernel(Bytes epoch, Bytes token_ids, ConstBytes weight,
                              Bytes residual) {
  Index capacity = flash_next_token_count;
  Index end = qwen4_head_live_tokens(epoch, capacity);
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index total = end * Index{256};
  auto tokens_i32 = loom::buffer::cast<const int>(token_ids);
  auto token_view = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, Offset{0}, loom::type::indices{capacity});
  auto table_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto table = loom::buffer::view<248320, 256, 8>(table_bf16, Offset{0}, {});
  auto out_bf16 = loom::buffer::cast<BFloat>(residual);
  auto out_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      out_bf16, Offset{0}, loom::type::indices{capacity});
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / Index{256};
    Index packet = task % Index{256};
    Index channel = packet * Index{8};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, capacity));
    int id_word = loom::view::load(token_view, token);
    Index id = loom::index::cast(id_word);
    loom::assume(loom::predicate::range(id, 0, 248319));
    BFloat8 packed = loom::vector::load<BFloat8>(
        table, loom::type::indices{id, packet, Index{0}});
    for (Index stream = Index{0}; stream < Index{4}; stream = stream + Index{1}) {
      loom::vector::store(packed, out_view,
                          loom::type::indices{token, stream, channel});
    }
  }
}

static loom::kernel::configuration configure_dflash_embed(Index count) {
  Index workers = qwen4_head_workers(count, Index{1}, Index{256});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_dflash_embed), loom::symbol("dflash_embed")]]
void dflash_embed_kernel(Index capacity, Bytes epoch, ConstBytes input,
                         ConstBytes weight, Bytes output) {
  Index live = qwen4_head_live_tokens(epoch, capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index packets = Index{256};
  auto tokens_i32 = loom::buffer::cast<const int>(input);
  auto tokens = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, Offset{0}, loom::type::indices{capacity});
  auto table = loom::buffer::view<248320, 256, 8>(
      loom::buffer::cast<const BFloat>(weight), Offset{0}, {});
  auto result = loom::buffer::view<loom::type::dynamic, loom::type::dynamic, 8>(
      loom::buffer::cast<float>(output), Offset{0},
      loom::type::indices{capacity, packets});
  for (Index row = worker; row < live; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, live));
    int word = loom::view::load(tokens, row);
    Index id = loom::index::cast(word);
    loom::assume(loom::predicate::range(id, 0, 248319));
    for (Index packet = Index{0}; packet < packets;
         packet = packet + Index{1}) {
      BFloat8 raw = loom::vector::load<BFloat8>(
          table, loom::type::indices{id, packet, Index{0}});
      Float8 wide = loom::convert<Float8>(raw);
      loom::vector::store(wide, result,
                          loom::type::indices{row, packet, Index{0}});
    }
  }
}

[[loom::command_program, loom::symbol("qwen4_embedding")]]
void qwen4_embedding_command(bool draft, Index count,
                             [[loom::launch]] Bytes parameters, Bytes epoch,
                             Bytes input, Bytes output) {
  auto table_view = loom::command::parameter<loom::type::shape<248320, 2048>,
                                             const BFloat>(
      parameters, "model.language_model.embed_tokens.weight");
  auto table_base = loom::command::base(table_view);
  auto table = loom::buffer::cast<const unsigned char>(table_base);
  if (draft) {
    loom::kernel::launch<dflash_embed_kernel>(
        loom::kernel::workload(count), count, epoch, input, table, output);
  } else {
    loom::kernel::launch<qwen_sparse_embed_kernel>(epoch, input, table,
                                                   output);
  }
}

// --- Output row selection ------------------------------------------------

static loom::kernel::configuration configure_select_rows(Index output_count) {
  Index workers = qwen4_head_workers(output_count, Index{1}, Index{256});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_select_rows),
  loom::symbol("flash_next_select_output_rows")]]
void flash_next_select_output_rows_kernel(Bytes epoch, ConstBytes residual,
                                          Bytes head_epoch, Bytes selected) {
  Index count = qwen4_head_selected_count(epoch);
  Index capacity = flash_next_token_count;
  Index rows = qwen4_head_output_capacity();
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  if (worker == Index{0}) {
    auto header = loom::buffer::view<3>(loom::buffer::cast<int>(head_epoch), {});
    int count_word = loom::index::cast<int>(count);
    loom::view::store(count_word, header, Index{0});
  }
  Index packet_capacity = qwen38_packet_capacity;
  Offset selection_origin = qwen38_packet_selection_origin(packet_capacity);
  auto epoch_i32 = loom::buffer::cast<const int>(epoch);
  auto selections = loom::buffer::view<loom::type::dynamic>(
      epoch_i32, selection_origin, loom::type::indices{packet_capacity});
  auto residual_bf16 = loom::buffer::cast<const BFloat>(residual);
  auto selected_bf16 = loom::buffer::cast<BFloat>(selected);
  Index chunks = Index{1024};
  auto input_view = loom::buffer::view<loom::type::dynamic, 1024, 8>(
      residual_bf16, Offset{0}, loom::type::indices{capacity});
  auto output_view = loom::buffer::view<loom::type::dynamic, 1024, 8>(
      selected_bf16, Offset{0}, loom::type::indices{rows});
  for (Index row = worker; row < count; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, packet_capacity));
    int source_word = loom::view::load(selections, row);
    Index source = loom::index::cast(source_word);
    loom::assume(loom::predicate::ge(source, 0) &&
                 loom::predicate::lt(source, capacity));
    for (Index chunk = Index{0}; chunk < chunks; chunk = chunk + Index{1}) {
      BFloat8 values = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{source, chunk, Index{0}});
      loom::vector::store(values, output_view,
                          loom::type::indices{row, chunk, Index{0}});
    }
  }
}

// --- Final hyper-connection mixer ---------------------------------------

struct HeadHcBatch4 {
  float v0;
  float v1;
  float v2;
  float v3;
};

[[loom::inline]]
static HeadHcBatch4 head_hc_dot4(Index width, Index row, Index first, Index end,
                                 ConstBytes input, ConstBytes weight,
                                 Index input_rows, Index lane,
                                 Index lane_width) {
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
  loom::assume(loom::predicate::ge(row, 0));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{input_rows, width});
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, width});
  Index chunks = width / (lane_width * Index{8});
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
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

static loom::kernel::configuration configure_final_normalize(Index row_capacity,
                                                             Index active_rows) {
  (void)active_rows;
  Index workers = loom::index::min(loom::index::max(row_capacity, Index{1}),
                                   Index{256});
  return {{loom::index::cast<unsigned>(workers),
           loom::index::cast<unsigned>(Index{4}), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_final_normalize),
  loom::symbol("qwen4_final_hc_normalize")]]
void qwen4_final_hc_normalize_kernel(Index row_capacity, Index active_rows,
                                     Bytes epoch, ConstBytes selected,
                                     ConstBytes gamma, Bytes normalized) {
  (void)active_rows;
  Index end = qwen4_head_live_tokens(epoch, row_capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index stream = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  auto selected_bf16 = loom::buffer::cast<const BFloat>(selected);
  auto gamma_f32 = loom::buffer::cast<const float>(gamma);
  auto out_bf16 = loom::buffer::cast<BFloat>(normalized);
  auto input_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      selected_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto output_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      out_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto gamma_view = loom::buffer::view<4, 2048>(gamma_f32, Offset{0}, {});
  loom::assume(loom::predicate::ge(stream, 0) &&
               loom::predicate::lt(stream, Index{4}));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, row_capacity));
    Float8 sum_vec = Float8{0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f};
    for (Index chunk = lane; chunk < Index{256}; chunk = chunk + lane_width) {
      Index ch = chunk * Index{8};
      loom::assume(loom::predicate::ge(ch, 0) &&
                   loom::predicate::le(ch, Index{2040}));
      BFloat8 stored = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{token, stream, ch});
      Float8 values = loom::convert<Float8>(stored);
      sum_vec = loom::vector::fmaf(values, values, sum_vec);
    }
    float local = loom::vector::reduce::addf(sum_vec, 0.0f);
    float total = loom::template_apply<qwen4_reduce_sum>(local);
    float mean = total / 2048.0f;
    float inverse =
        loom::scalar::approximate::rsqrtf(mean + 9.9999999999999995e-07f);
    Float8 inverse_vec = inverse;
    for (Index chunk = lane; chunk < Index{256}; chunk = chunk + lane_width) {
      Index ch = chunk * Index{8};
      loom::assume(loom::predicate::ge(ch, 0) &&
                   loom::predicate::le(ch, Index{2040}));
      BFloat8 stored = loom::vector::load<BFloat8>(
          input_view, loom::type::indices{token, stream, ch});
      Float8 values = loom::convert<Float8>(stored);
      Float8 scales = loom::vector::load<Float8>(
          gamma_view, loom::type::indices{stream, ch});
      Float8 out = (values * inverse_vec) * scales;
      BFloat8 packed = loom::convert<BFloat8>(out);
      loom::vector::store(
          packed, output_view, loom::type::indices{token, stream, ch});
    }
  }
}

static loom::kernel::configuration configure_final_down(Index row_capacity,
                                                        Index active_rows) {
  (void)active_rows;
  (void)row_capacity;
  return {{loom::index::cast<unsigned>(Index{256}),
           loom::index::cast<unsigned>(Index{4}), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_final_down), loom::symbol("qwen4_final_hc_down")]]
void qwen4_final_hc_down_kernel(Index row_capacity, Index active_rows,
                                Bytes epoch, ConstBytes normalized,
                                ConstBytes weight, Bytes lowrank) {
  (void)active_rows;
  Index end = qwen4_head_live_tokens(epoch, row_capacity);
  Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  auto rank_bf16 = loom::buffer::cast<BFloat>(lowrank);
  auto rank_view = loom::buffer::view<loom::type::dynamic, 256>(
      rank_bf16, Offset{0}, loom::type::indices{row_capacity});
  // The final mixer contracts the four normalized streams as one 8192-wide
  // row; the normalized buffer is already stream-major contiguous.
  loom::assume(loom::predicate::ge(row, 0) &&
               loom::predicate::lt(row, Index{256}));
  for (Index first = worker * Index{4}; first < end;
       first = first + workers * Index{4}) {
    loom::assume(loom::predicate::ge(first, 0) &&
                 loom::predicate::lt(first, row_capacity));
    HeadHcBatch4 p = head_hc_dot4(Index{8192}, row, first, end, normalized,
                                  weight, row_capacity, lane, lane_width);
    float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
    float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
    float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
    float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
    if (lane == Index{0}) {
      if (first < end) {
        float scaled = s0 * 0.25f;
        float silu = scaled / (1.0f + loom::scalar::approximate::expf(-scaled));
        loom::view::store(static_cast<BFloat>(silu), rank_view, first, row);
      }
      if (first + Index{1} < end) {
        float scaled = s1 * 0.25f;
        float silu = scaled / (1.0f + loom::scalar::approximate::expf(-scaled));
        loom::view::store(static_cast<BFloat>(silu), rank_view,
                          first + Index{1}, row);
      }
      if (first + Index{2} < end) {
        float scaled = s2 * 0.25f;
        float silu = scaled / (1.0f + loom::scalar::approximate::expf(-scaled));
        loom::view::store(static_cast<BFloat>(silu), rank_view,
                          first + Index{2}, row);
      }
      if (first + Index{3} < end) {
        float scaled = s3 * 0.25f;
        float silu = scaled / (1.0f + loom::scalar::approximate::expf(-scaled));
        loom::view::store(static_cast<BFloat>(silu), rank_view,
                          first + Index{3}, row);
      }
    }
  }
}

static loom::kernel::configuration configure_final_up(Index row_capacity,
                                                      Index active_rows) {
  (void)row_capacity;
  (void)active_rows;
  return {{loom::index::cast<unsigned>(Index{2048}), 1u, 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_final_up), loom::symbol("qwen4_final_hc_up_mix")]]
void qwen4_final_hc_up_mix_kernel(Index row_capacity, Index active_rows,
                                  Bytes epoch, ConstBytes normalized,
                                  ConstBytes lowrank, ConstBytes weight,
                                  Bytes mixed) {
  (void)active_rows;
  Index end = qwen4_head_live_tokens(epoch, row_capacity);
  Index feature = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index lane_width = loom::template_apply<qwen4_lane_size>();
  auto norm_bf16 = loom::buffer::cast<const BFloat>(normalized);
  auto rank_bf16 = loom::buffer::cast<const BFloat>(lowrank);
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto mixed_bf16 = loom::buffer::cast<BFloat>(mixed);
  auto norm_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      norm_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto rank_view = loom::buffer::view<loom::type::dynamic, 256>(
      rank_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto mixed_view = loom::buffer::view<loom::type::dynamic, 2048>(
      mixed_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto weight_view = loom::buffer::view<8192, 256>(weight_bf16, Offset{0}, {});
  loom::assume(loom::predicate::ge(feature, 0) &&
               loom::predicate::lt(feature, Index{2048}));
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, lane_width));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  for (Index first = Index{0}; first < end; first = first + Index{4}) {
    Index last = end - Index{1};
    Index t0 = first;
    Index t1 = loom::index::min(first + Index{1}, last);
    Index t2 = loom::index::min(first + Index{2}, last);
    Index t3 = loom::index::min(first + Index{3}, last);
    loom::assume(loom::predicate::ge(t0, 0) &&
                 loom::predicate::lt(t0, row_capacity));
    loom::assume(loom::predicate::ge(t1, 0) &&
                 loom::predicate::lt(t1, row_capacity));
    loom::assume(loom::predicate::ge(t2, 0) &&
                 loom::predicate::lt(t2, row_capacity));
    loom::assume(loom::predicate::ge(t3, 0) &&
                 loom::predicate::lt(t3, row_capacity));
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (Index stream = Index{0}; stream < Index{4}; stream = stream + Index{1}) {
      Index weight_row = stream * Index{2048} + feature;
      loom::assume(loom::predicate::ge(weight_row, 0) &&
                   loom::predicate::lt(weight_row, Index{8192}));
      Float4 p0 = zero, p1 = zero, p2 = zero, p3 = zero;
      for (Index chunk = lane; chunk < Index{32};
           chunk = chunk + lane_width) {
        Index col = chunk * Index{8};
        loom::assume(loom::predicate::ge(col, 0) &&
                     loom::predicate::le(col, Index{248}));
        BFloat8 wv = loom::vector::load<BFloat8>(
            weight_view, loom::type::indices{weight_row, col});
        BFloat8 x0 = loom::vector::load<BFloat8>(
            rank_view, loom::type::indices{t0, col});
        p0 = loom::vector::dot2f(x0, wv, p0);
        if (first + Index{1} < end) {
          BFloat8 x1 = loom::vector::load<BFloat8>(
              rank_view, loom::type::indices{t1, col});
          p1 = loom::vector::dot2f(x1, wv, p1);
        }
        if (first + Index{2} < end) {
          BFloat8 x2 = loom::vector::load<BFloat8>(
              rank_view, loom::type::indices{t2, col});
          p2 = loom::vector::dot2f(x2, wv, p2);
        }
        if (first + Index{3} < end) {
          BFloat8 x3 = loom::vector::load<BFloat8>(
              rank_view, loom::type::indices{t3, col});
          p3 = loom::vector::dot2f(x3, wv, p3);
        }
      }
      float s0 = loom::template_apply<qwen4_reduce_sum>(
          loom::vector::reduce::addf(p0, 0.0f));
      float s1 = loom::template_apply<qwen4_reduce_sum>(
          loom::vector::reduce::addf(p1, 0.0f));
      float s2 = loom::template_apply<qwen4_reduce_sum>(
          loom::vector::reduce::addf(p2, 0.0f));
      float s3 = loom::template_apply<qwen4_reduce_sum>(
          loom::vector::reduce::addf(p3, 0.0f));
      if (lane == Index{0}) {
        if (first < end) {
          float gate = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s0));
          float value = static_cast<float>(
              loom::view::load(norm_view, t0, stream, feature));
          c0 = c0 + gate * value;
        }
        if (first + Index{1} < end) {
          float gate = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s1));
          float value = static_cast<float>(
              loom::view::load(norm_view, t1, stream, feature));
          c1 = c1 + gate * value;
        }
        if (first + Index{2} < end) {
          float gate = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s2));
          float value = static_cast<float>(
              loom::view::load(norm_view, t2, stream, feature));
          c2 = c2 + gate * value;
        }
        if (first + Index{3} < end) {
          float gate = 1.0f /
              (1.0f + loom::scalar::approximate::expf(-s3));
          float value = static_cast<float>(
              loom::view::load(norm_view, t3, stream, feature));
          c3 = c3 + gate * value;
        }
      }
    }
    if (lane == Index{0}) {
      if (first < end) {
        loom::view::store(static_cast<BFloat>(c0 * 0.25f), mixed_view,
                          t0, feature);
      }
      if (first + Index{1} < end) {
        loom::view::store(static_cast<BFloat>(c1 * 0.25f), mixed_view,
                          t1, feature);
      }
      if (first + Index{2} < end) {
        loom::view::store(static_cast<BFloat>(c2 * 0.25f), mixed_view,
                          t2, feature);
      }
      if (first + Index{3} < end) {
        loom::view::store(static_cast<BFloat>(c3 * 0.25f), mixed_view,
                          t3, feature);
      }
    }
  }
}

// --- Vocabulary projection and sampling ---------------------------------

struct Qwen4VocabBatch8 {
  float v0;
  float v1;
  float v2;
  float v3;
  float v4;
  float v5;
  float v6;
  float v7;
};

struct Qwen4VocabBatch4 {
  float v0;
  float v1;
  float v2;
  float v3;
};

[[loom::inline]]
static Qwen4VocabBatch8 qwen4_vocab_cohort8(Index row, Index first, Index end,
                                            ConstBytes input, ConstBytes weight,
                                            Index lane, Index group_size) {
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  loom::assume(loom::predicate::ge(first, 0) &&
               loom::predicate::lt(first, end));
  constexpr Index kWidth = Index{2048};
  constexpr Index kInputs = Index{2048};
  Index count = kWidth / (group_size * Index{8});
  Index last = end - Index{1};
  Index t0 = first;
  Index t1 = loom::index::min(first + Index{1}, last);
  Index t2 = loom::index::min(first + Index{2}, last);
  Index t3 = loom::index::min(first + Index{3}, last);
  Index t4 = loom::index::min(first + Index{4}, last);
  Index t5 = loom::index::min(first + Index{5}, last);
  Index t6 = loom::index::min(first + Index{6}, last);
  Index t7 = loom::index::min(first + Index{7}, last);
  loom::assume(loom::predicate::ge(last, 0) && loom::predicate::lt(last, end));
  loom::assume(loom::predicate::ge(t0, 0) && loom::predicate::lt(t0, end));
  loom::assume(loom::predicate::ge(t1, 0) && loom::predicate::lt(t1, end));
  loom::assume(loom::predicate::ge(t2, 0) && loom::predicate::lt(t2, end));
  loom::assume(loom::predicate::ge(t3, 0) && loom::predicate::lt(t3, end));
  loom::assume(loom::predicate::ge(t4, 0) && loom::predicate::lt(t4, end));
  loom::assume(loom::predicate::ge(t5, 0) && loom::predicate::lt(t5, end));
  loom::assume(loom::predicate::ge(t6, 0) && loom::predicate::lt(t6, end));
  loom::assume(loom::predicate::ge(t7, 0) && loom::predicate::lt(t7, end));
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, Offset{0}, loom::type::indices{end, kInputs});
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, kInputs});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  Float4 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  Float4 a4 = zero, a5 = zero, a6 = zero, a7 = zero;
  Index lane_column = lane * Index{8};
  for (Index k = Index{0}; k < count; k = k + Index{1}) {
    Index col = k * (group_size * Index{8}) + lane_column;
    BFloat8 w = loom::vector::load<BFloat8>(weight_view,
                                            loom::type::indices{row, col});
    BFloat8 x0 = loom::vector::load<BFloat8>(input_view,
                                             loom::type::indices{t0, col});
    a0 = loom::vector::dot2f(x0, w, a0);
    if (first + Index{1} < end) {
      BFloat8 x1 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t1, col});
      a1 = loom::vector::dot2f(x1, w, a1);
    }
    if (first + Index{2} < end) {
      BFloat8 x2 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t2, col});
      a2 = loom::vector::dot2f(x2, w, a2);
    }
    if (first + Index{3} < end) {
      BFloat8 x3 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t3, col});
      a3 = loom::vector::dot2f(x3, w, a3);
    }
    if (first + Index{4} < end) {
      BFloat8 x4 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t4, col});
      a4 = loom::vector::dot2f(x4, w, a4);
    }
    if (first + Index{5} < end) {
      BFloat8 x5 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t5, col});
      a5 = loom::vector::dot2f(x5, w, a5);
    }
    if (first + Index{6} < end) {
      BFloat8 x6 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t6, col});
      a6 = loom::vector::dot2f(x6, w, a6);
    }
    if (first + Index{7} < end) {
      BFloat8 x7 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t7, col});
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

[[loom::inline]]
static Qwen4VocabBatch4 qwen4_vocab_cohort4(Index row, Index first, Index end,
                                            ConstBytes input, ConstBytes weight,
                                            Index lane, Index group_size) {
  loom::assume(loom::predicate::ge(lane, 0) &&
               loom::predicate::lt(lane, group_size));
  loom::assume(loom::predicate::ge(first, 0) &&
               loom::predicate::lt(first, end));
  constexpr Index kInputs = Index{2048};
  Index count = kInputs / (group_size * Index{8});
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
      input_bf16, Offset{0}, loom::type::indices{end, kInputs});
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto weight_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight_bf16, Offset{0}, loom::type::indices{row + Index{1}, kInputs});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};
  Float4 a0 = zero, a1 = zero, a2 = zero, a3 = zero;
  Index lane_column = lane * Index{8};
  for (Index k = Index{0}; k < count; k = k + Index{1}) {
    Index col = k * (group_size * Index{8}) + lane_column;
    BFloat8 w = loom::vector::load<BFloat8>(weight_view,
                                            loom::type::indices{row, col});
    BFloat8 x0 = loom::vector::load<BFloat8>(input_view,
                                             loom::type::indices{t0, col});
    a0 = loom::vector::dot2f(x0, w, a0);
    if (first + Index{1} < end) {
      BFloat8 x1 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t1, col});
      a1 = loom::vector::dot2f(x1, w, a1);
    }
    if (first + Index{2} < end) {
      BFloat8 x2 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t2, col});
      a2 = loom::vector::dot2f(x2, w, a2);
    }
    if (first + Index{3} < end) {
      BFloat8 x3 = loom::vector::load<BFloat8>(input_view,
                                               loom::type::indices{t3, col});
      a3 = loom::vector::dot2f(x3, w, a3);
    }
  }
  return {loom::vector::reduce::addf(a0, 0.0f),
          loom::vector::reduce::addf(a1, 0.0f),
          loom::vector::reduce::addf(a2, 0.0f),
          loom::vector::reduce::addf(a3, 0.0f)};
}

[[loom::inline]]
static void qwen4_store_vocab_logit(bool expanded, Bytes output, Index rows,
                                    Index token, Index column, float sum) {
  loom::assume(loom::predicate::ge(token, 0) &&
               loom::predicate::lt(token, rows));
  if (expanded) {
    auto out_f32 = loom::buffer::cast<float>(output);
    auto scores = loom::buffer::view<loom::type::dynamic, 248320>(
        out_f32, Offset{0}, loom::type::indices{rows});
    BFloat packed = static_cast<BFloat>(sum);
    loom::view::store(static_cast<float>(packed), scores, token, column);
  } else {
    auto out_bf16 = loom::buffer::cast<BFloat>(output);
    auto scores = loom::buffer::view<loom::type::dynamic, 248320>(
        out_bf16, Offset{0}, loom::type::indices{rows});
    BFloat packed = static_cast<BFloat>(sum);
    loom::view::store(packed, scores, token, column);
  }
}

static loom::kernel::configuration configure_vocabulary() {
  Index rows = qwen4_head_output_capacity();
  Index batch_size = rows > Index{4} ? Index{8} : Index{4};
  Index columns = Index{248320};
  Index batches = (rows + batch_size - Index{1}) / batch_size;
  Index panels = batches * columns;
  Index units = loom::target::execution::unit_count();
  Index budget = units * Index{32};
  Index workers = loom::index::min(panels, budget);
  unsigned lane_width = loom::target::subgroup::size();
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {lane_width, 1u, 1u}};
}

[[loom::kernel(configure_vocabulary), loom::symbol("flash_next_vocabulary")]]
void flash_next_vocabulary_kernel(bool expanded, Bytes epoch, ConstBytes input,
                                  ConstBytes weight, Bytes output) {
  Index rows = qwen4_head_output_capacity();
  Index count = qwen4_head_live_tokens(epoch, rows);
  Index columns = Index{248320};
  Index batch_size = rows > Index{4} ? Index{8} : Index{4};
  Index batches = (count + batch_size - Index{1}) / batch_size;
  Index panels = batches * columns;
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  for (Index panel = worker; panel < panels; panel = panel + workers) {
    Index batch = panel / columns;
    Index column = panel % columns;
    Index first = batch * batch_size;
    if (batch_size == Index{8}) {
      Qwen4VocabBatch8 p = qwen4_vocab_cohort8(column, first, count, input,
                                               weight, lane, group_size);
      if (first + Index{1} >= count) {
        float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
        if (lane == Index{0}) {
          qwen4_store_vocab_logit(expanded, output, rows, first, column, s0);
        }
        continue;
      }
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
      float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
      float s4 = loom::template_apply<qwen4_reduce_sum>(p.v4);
      float s5 = loom::template_apply<qwen4_reduce_sum>(p.v5);
      float s6 = loom::template_apply<qwen4_reduce_sum>(p.v6);
      float s7 = loom::template_apply<qwen4_reduce_sum>(p.v7);
      if (lane == Index{0}) {
        if (first < count) qwen4_store_vocab_logit(expanded, output, rows, first, column, s0);
        if (first + Index{1} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{1}, column, s1);
        if (first + Index{2} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{2}, column, s2);
        if (first + Index{3} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{3}, column, s3);
        if (first + Index{4} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{4}, column, s4);
        if (first + Index{5} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{5}, column, s5);
        if (first + Index{6} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{6}, column, s6);
        if (first + Index{7} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{7}, column, s7);
      }
    } else {
      Qwen4VocabBatch4 p = qwen4_vocab_cohort4(column, first, count, input,
                                               weight, lane, group_size);
      if (first + Index{1} >= count) {
        float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
        if (lane == Index{0}) {
          qwen4_store_vocab_logit(expanded, output, rows, first, column, s0);
        }
        continue;
      }
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
      float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
      if (lane == Index{0}) {
        if (first < count) qwen4_store_vocab_logit(expanded, output, rows, first, column, s0);
        if (first + Index{1} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{1}, column, s1);
        if (first + Index{2} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{2}, column, s2);
        if (first + Index{3} < count) qwen4_store_vocab_logit(expanded, output, rows, first + Index{3}, column, s3);
      }
    }
  }
}

static loom::kernel::configuration configure_draft_vocabulary() {
  Index rows = qwen4_head_output_capacity();
  QwenDraftDomain domain = qwen4_draft_domain();
  Index batch_size = rows > Index{4} ? Index{8} : Index{4};
  Index batches = (rows + batch_size - Index{1}) / batch_size;
  Index panels = batches * domain.stride;
  Index units = loom::target::execution::unit_count();
  Index budget = units * Index{32};
  Index workers = loom::index::min(panels, budget);
  unsigned lane_width = loom::target::subgroup::size();
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {lane_width, 1u, 1u}};
}

[[loom::kernel(configure_draft_vocabulary),
  loom::symbol("flash_next_draft_vocabulary")]]
void flash_next_draft_vocabulary_kernel(Bytes epoch, ConstBytes input,
                                        ConstBytes weight, Bytes output) {
  Index rows = qwen4_head_output_capacity();
  Index count = qwen4_head_live_tokens(epoch, rows);
  QwenDraftDomain domain = qwen4_draft_domain();
  Index columns = domain.stride;
  Index batch_size = rows > Index{4} ? Index{8} : Index{4};
  Index batches = (count + batch_size - Index{1}) / batch_size;
  Index panels = batches * columns;
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index group_size = loom::template_apply<qwen4_lane_size>();
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto scores = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      out_bf16, Offset{0}, loom::type::indices{rows, columns});
  for (Index panel = worker; panel < panels; panel = panel + workers) {
    Index batch = panel / columns;
    Index column = panel - batch * columns;
    Index first = batch * batch_size;
    Index weight_row = qwen4_draft_token_id(column);
    if (batch_size == Index{8}) {
      Qwen4VocabBatch8 p = qwen4_vocab_cohort8(
          weight_row, first, count, input, weight, lane, group_size);
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
      float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
      float s4 = loom::template_apply<qwen4_reduce_sum>(p.v4);
      float s5 = loom::template_apply<qwen4_reduce_sum>(p.v5);
      float s6 = loom::template_apply<qwen4_reduce_sum>(p.v6);
      float s7 = loom::template_apply<qwen4_reduce_sum>(p.v7);
      if (lane == Index{0}) {
        if (first < count)
          loom::view::store(static_cast<BFloat>(s0), scores, first, column);
        if (first + Index{1} < count)
          loom::view::store(static_cast<BFloat>(s1), scores,
                            first + Index{1}, column);
        if (first + Index{2} < count)
          loom::view::store(static_cast<BFloat>(s2), scores,
                            first + Index{2}, column);
        if (first + Index{3} < count)
          loom::view::store(static_cast<BFloat>(s3), scores,
                            first + Index{3}, column);
        if (first + Index{4} < count)
          loom::view::store(static_cast<BFloat>(s4), scores,
                            first + Index{4}, column);
        if (first + Index{5} < count)
          loom::view::store(static_cast<BFloat>(s5), scores,
                            first + Index{5}, column);
        if (first + Index{6} < count)
          loom::view::store(static_cast<BFloat>(s6), scores,
                            first + Index{6}, column);
        if (first + Index{7} < count)
          loom::view::store(static_cast<BFloat>(s7), scores,
                            first + Index{7}, column);
      }
    } else {
      Qwen4VocabBatch4 p = qwen4_vocab_cohort4(
          weight_row, first, count, input, weight, lane, group_size);
      float s0 = loom::template_apply<qwen4_reduce_sum>(p.v0);
      float s1 = loom::template_apply<qwen4_reduce_sum>(p.v1);
      float s2 = loom::template_apply<qwen4_reduce_sum>(p.v2);
      float s3 = loom::template_apply<qwen4_reduce_sum>(p.v3);
      if (lane == Index{0}) {
        if (first < count)
          loom::view::store(static_cast<BFloat>(s0), scores, first, column);
        if (first + Index{1} < count)
          loom::view::store(static_cast<BFloat>(s1), scores,
                            first + Index{1}, column);
        if (first + Index{2} < count)
          loom::view::store(static_cast<BFloat>(s2), scores,
                            first + Index{2}, column);
        if (first + Index{3} < count)
          loom::view::store(static_cast<BFloat>(s3), scores,
                            first + Index{3}, column);
      }
    }
  }
}

[[loom::command_program, loom::symbol("qwen4_vocabulary")]]
void qwen4_vocabulary_command(bool draft, bool expanded,
                              [[loom::launch]] Bytes parameters, Bytes epoch,
                              Bytes input, Bytes output) {
  auto table_view = loom::command::parameter<loom::type::shape<248320, 2048>,
                                             const BFloat>(
      parameters, "lm_head.weight");
  auto table_base = loom::command::base(table_view);
  auto table = loom::buffer::cast<const unsigned char>(table_base);
  if (draft) {
    (void)expanded;
    loom::kernel::launch<flash_next_draft_vocabulary_kernel>(epoch, input,
                                                             table, output);
  } else {
    loom::kernel::launch<flash_next_vocabulary_kernel>(
        expanded, epoch, input, table, output);
  }
}

[[loom::command_program, loom::symbol("qwen4_output_projection")]]
void qwen4_output_projection_command(bool expanded,
                                     [[loom::launch]] Bytes parameters,
                                     Bytes epoch, Bytes input, Bytes output) {
  bool draft = false;
  loom::command::launch<qwen4_vocabulary_command>(draft, expanded, parameters,
                                                  epoch, input, output);
}

static loom::kernel::configuration configure_sample(Index output_count) {
  Index workers = qwen4_head_workers(output_count, Index{1}, Index{256});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_sample), loom::symbol("flash_next_sample")]]
void flash_next_sample_kernel(Bytes epoch, Bytes logits, Bytes output) {
  Index capacity = qwen4_head_output_capacity();
  Index count = qwen4_head_selected_count(epoch);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));
  Index packet_capacity = qwen38_packet_capacity;
  Offset identity_origin = qwen38_packet_identity_origin(packet_capacity);
  Offset policy_begin = qwen38_packet_policy_origin(packet_capacity);
  auto epoch_i32 = loom::buffer::cast<const int>(epoch);
  auto identities = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, identity_origin, loom::type::indices{packet_capacity});
  auto epoch_i64 = loom::buffer::cast<long long>(epoch);
  auto output_i32 = loom::buffer::cast<int>(output);
  auto outputs = loom::buffer::view<loom::type::dynamic>(
      output_i32, Offset{0}, loom::type::indices{capacity});
  for (Index row = worker; row < count; row = row + workers) {
    loom::assume(loom::predicate::ge(row, 0) &&
                 loom::predicate::lt(row, packet_capacity));
    int owner_word = loom::view::load(identities, row, Index{0});
    int position_word = loom::view::load(identities, row, Index{1});
    Index owner = loom::index::cast(owner_word);
    loom::assume(loom::predicate::ge(owner, 0) &&
                 loom::predicate::lt(owner, packet_capacity));
    long long position = static_cast<unsigned int>(position_word);
    Offset policy_origin =
        policy_begin + loom::index::scale(owner, Offset{24});
    auto floats = loom::buffer::view<6>(loom::buffer::cast<const float>(epoch),
                                        policy_origin, {});
    auto words = loom::buffer::view<6>(epoch_i32, policy_origin, {});
    float temperature = loom::view::load(floats, Index{0});
    float top_p = loom::view::load(floats, Index{1});
    int top_k = loom::view::load(words, Index{2});
    int flags = loom::view::load(words, Index{3});
    Offset seed_origin = policy_origin + Offset{16};
    auto seeds = loom::buffer::view<1>(epoch_i64, seed_origin, {});
    long long seed = loom::view::load(seeds, Index{0});
    int tool_bit = 2;
    int zero = 0;
    int none = -1;
    int tool_open = 248058;
    int permission = flags & tool_bit;
    bool disabled = permission != zero;
    int excluded = disabled ? tool_open : none;
    Offset logits_origin = loom::index::scale(row, Offset{496640});
    Index columns = Index{248077};
    bool bf16_storage = true;
    int selected = loom::template_apply<sampling_categorical_excluding>(
        bf16_storage, columns, logits, logits_origin, excluded, temperature,
        top_p, top_k, seed, position);
    if (thread == Index{0}) {
      loom::view::store(selected, outputs, row);
    }
    loom::kernel::workgroup::barrier();
  }
}

// --- Decode output composition ------------------------------------------

[[loom::command_program, loom::symbol("qwen4_decode_output")]]
void qwen4_decode_output_command([[loom::launch]] Bytes parameters,
                                  Bytes epoch, Bytes residual, Bytes outputs) {
  Index rows = qwen4_head_output_capacity();
  // Command schedules cannot read buffer counts, so launch the capacity; each
  // kernel bounds its work by the live selected count in the epoch/head header.
  Index count = rows;
  Offset residual_stride = Offset{16384};
  Offset logit_stride = Offset{496640};
  Offset residual_bytes = loom::index::scale(rows, residual_stride);
  Offset logit_bytes = loom::index::scale(rows, logit_stride);
  Offset hidden_bytes = loom::index::scale(rows, Offset{4096});
  Offset rank_bytes = loom::index::scale(rows, Offset{512});
  Offset normalized_bytes = loom::index::scale(rows, Offset{16384});
  auto* selected_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      residual_bytes);
  Bytes selected = loom::buffer::root(selected_ptr);
  auto* head_epoch_ptr = loom::buffer::alloca<loom::memory_space::global, 16>(
      Offset{16});
  Bytes head_epoch = loom::buffer::root(head_epoch_ptr);
  auto* logits_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      logit_bytes);
  Bytes logits = loom::buffer::root(logits_ptr);
  auto* hidden_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      hidden_bytes);
  Bytes hidden = loom::buffer::root(hidden_ptr);
  auto* lowrank_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      rank_bytes);
  Bytes lowrank = loom::buffer::root(lowrank_ptr);
  auto* normalized_ptr = loom::buffer::alloca<loom::memory_space::global, 256>(
      normalized_bytes);
  Bytes normalized = loom::buffer::root(normalized_ptr);

  auto gamma_view = loom::command::parameter<loom::type::shape<4, 2048>,
                                             const float>(
      parameters,
      "gamma/model.language_model.hyper_connection_mixer.hc_norm.weight");
  auto down_view = loom::command::parameter<loom::type::shape<256, 8192>,
                                            const BFloat>(
      parameters,
      "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
  auto up_view = loom::command::parameter<loom::type::shape<8192, 256>,
                                          const BFloat>(
      parameters,
      "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
  auto gamma_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(gamma_view));
  auto down_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(down_view));
  auto up_base = loom::buffer::cast<const unsigned char>(
      loom::command::base(up_view));

  loom::kernel::launch<flash_next_select_output_rows_kernel>(
      loom::kernel::workload(count), epoch, residual, head_epoch, selected);
  loom::kernel::launch<qwen4_final_hc_normalize_kernel>(
      loom::kernel::workload(rows, count), rows, count, head_epoch, selected,
      gamma_base, normalized);
  loom::kernel::launch<qwen4_final_hc_down_kernel>(
      loom::kernel::workload(rows, count), rows, count, head_epoch, normalized,
      down_base, lowrank);
  loom::kernel::launch<qwen4_final_hc_up_mix_kernel>(
      loom::kernel::workload(rows, count), rows, count, head_epoch, normalized,
      lowrank, up_base, hidden);
  bool draft = false;
  bool expanded = false;
  loom::command::launch<qwen4_vocabulary_command>(
      draft, expanded, parameters, head_epoch, hidden, logits);
  loom::kernel::launch<flash_next_sample_kernel>(
      loom::kernel::workload(count), epoch, logits, outputs);
}
