// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Output embedding, final hyper-connection mixer, BF16 lm_head vocabulary
// projection (248,320 rows), requested output-row selection, and greedy or
// seeded Philox sampling via the shared motif sampling templates.

#include "model_math.h"

#include "../../motif/motif.h"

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

[[loom::command_program, loom::symbol("qwen4_embedding")]]
void qwen4_embedding_command(bool draft, Index count,
                             [[loom::launch]] Bytes parameters, Bytes epoch,
                             Bytes input, Bytes output) {
  (void)draft;
  (void)count;
  auto table_view = loom::command::parameter<loom::type::shape<248320, 2048>,
                                             const BFloat>(
      parameters, "model.language_model.embed_tokens.weight");
  auto table_base = loom::command::base(table_view);
  auto table = loom::buffer::cast<const unsigned char>(table_base);
  loom::kernel::launch<qwen_sparse_embed_kernel>(epoch, input, table, output);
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

static loom::kernel::configuration configure_final_mixer(Index row_capacity,
                                                         Index active_rows) {
  (void)row_capacity;
  Index workers = qwen4_head_workers(active_rows * Index{4}, Index{1},
                                     Index{256});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_final_mixer), loom::symbol("qwen4_final_hc_normalize")]]
void qwen4_final_hc_normalize_kernel(Index row_capacity, Index active_rows,
                                     Bytes epoch, ConstBytes selected,
                                     ConstBytes gamma, Bytes normalized) {
  (void)active_rows;
  Index end = qwen4_head_live_tokens(epoch, row_capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto selected_bf16 = loom::buffer::cast<const BFloat>(selected);
  auto gamma_f32 = loom::buffer::cast<const float>(gamma);
  auto out_bf16 = loom::buffer::cast<BFloat>(normalized);
  auto input_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      selected_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto output_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      out_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto gamma_view = loom::buffer::view<4, 2048>(gamma_f32, Offset{0}, {});
  Index tasks = end * Index{4};
  Index last_task = tasks - Index{1};
  for (Index task = worker; task < tasks; task = task + workers) {
    loom::assume(loom::predicate::range(task, 0, last_task));
    Index token = task / Index{4};
    Index stream = task % Index{4};
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, row_capacity));
    loom::assume(loom::predicate::range(stream, 0, 3));
    float total = 0.0f;
    for (Index ch = Index{0}; ch < Index{2048}; ch = ch + Index{1}) {
      loom::assume(loom::predicate::range(ch, 0, 2047));
      auto raw = loom::view::load(input_view, token, stream, ch);
      float value = static_cast<float>(raw);
      total = total + value * value;
    }
    float mean = total / 2048.0f;
    float inverse = loom::scalar::approximate::rsqrtf(mean + 9.9999999999999995e-07f);
    for (Index ch = Index{0}; ch < Index{2048}; ch = ch + Index{1}) {
      loom::assume(loom::predicate::range(ch, 0, 2047));
      auto raw = loom::view::load(input_view, token, stream, ch);
      float value = static_cast<float>(raw);
      float scale = loom::view::load(gamma_view, stream, ch);
      float out_value = value * inverse * scale;
      loom::view::store(static_cast<BFloat>(out_value), output_view, token,
                        stream, ch);
    }
  }
}

[[loom::kernel(configure_final_mixer), loom::symbol("qwen4_final_hc_down")]]
void qwen4_final_hc_down_kernel(Index row_capacity, Index active_rows,
                                Bytes epoch, ConstBytes normalized,
                                ConstBytes weight, Bytes lowrank) {
  (void)active_rows;
  Index end = qwen4_head_live_tokens(epoch, row_capacity);
  Index total = end * Index{256};
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto norm_bf16 = loom::buffer::cast<const BFloat>(normalized);
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto rank_bf16 = loom::buffer::cast<BFloat>(lowrank);
  auto norm_view = loom::buffer::view<loom::type::dynamic, 4, 2048>(
      norm_bf16, Offset{0}, loom::type::indices{row_capacity});
  auto rank_view = loom::buffer::view<loom::type::dynamic, 256>(
      rank_bf16, Offset{0}, loom::type::indices{row_capacity});
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / Index{256};
    Index row = task % Index{256};
    auto weight_view =
        loom::buffer::view<loom::type::dynamic, 8192>(
            weight_bf16, Offset{0}, loom::type::indices{row + Index{1}});
    float dot = 0.0f;
    for (Index c = Index{0}; c < Index{8192}; c = c + Index{1}) {
      Index stream = c / Index{2048};
      Index feature = c % Index{2048};
      auto raw = loom::view::load(norm_view, token, stream, feature);
      float x = static_cast<float>(raw);
      float w = static_cast<float>(loom::view::load(weight_view, row, c));
      dot = dot + x * w;
    }
    float scaled = dot * 0.25f;
    float silu = scaled / (1.0f + loom::scalar::approximate::expf(-scaled));
    loom::view::store(static_cast<BFloat>(silu), rank_view, token, row);
  }
}

[[loom::kernel(configure_final_mixer), loom::symbol("qwen4_final_hc_up_mix")]]
void qwen4_final_hc_up_mix_kernel(Index row_capacity, Index active_rows,
                                  Bytes epoch, ConstBytes normalized,
                                  ConstBytes lowrank, ConstBytes weight,
                                  Bytes mixed) {
  (void)active_rows;
  Index end = qwen4_head_live_tokens(epoch, row_capacity);
  Index total = end * Index{2048};
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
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
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / Index{2048};
    Index feature = task % Index{2048};
    float total_terms = 0.0f;
    for (Index stream = Index{0}; stream < Index{4}; stream = stream + Index{1}) {
      Index row = stream * Index{2048} + feature;
      auto weight_view =
          loom::buffer::view<loom::type::dynamic, 256>(
              weight_bf16, Offset{0},
              loom::type::indices{row + Index{1}});
      float dot = 0.0f;
      for (Index r = Index{0}; r < Index{256}; r = r + Index{1}) {
        auto raw = loom::view::load(rank_view, token, r);
        float x = static_cast<float>(raw);
        float w = static_cast<float>(loom::view::load(weight_view, row, r));
        dot = dot + x * w;
      }
      float gate = 1.0f / (1.0f + loom::scalar::approximate::expf(-dot));
      auto raw_norm = loom::view::load(norm_view, token, stream, feature);
      float value = gate * static_cast<float>(raw_norm);
      total_terms = total_terms + value;
    }
    float mean = total_terms * 0.25f;
    loom::view::store(static_cast<BFloat>(mean), mixed_view, token, feature);
  }
}

// --- Vocabulary projection and sampling ---------------------------------

static loom::kernel::configuration configure_vocabulary() {
  return {{256u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_vocabulary), loom::symbol("flash_next_vocabulary")]]
void flash_next_vocabulary_kernel(bool expanded, Bytes epoch, ConstBytes input,
                                  ConstBytes weight, Bytes output) {
  Index rows = qwen4_head_output_capacity();
  Index count = qwen4_head_live_tokens(epoch, rows);
  Index total = count * Index{248320};
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  auto input_bf16 = loom::buffer::cast<const BFloat>(input);
  auto weight_bf16 = loom::buffer::cast<const BFloat>(weight);
  auto out_bf16 = loom::buffer::cast<BFloat>(output);
  auto out_f32 = loom::buffer::cast<float>(output);
  for (Index task = global; task < total; task = task + stride) {
    loom::assume(loom::predicate::ge(task, 0) && loom::predicate::lt(task, total));
    Index token = task / Index{248320};
    Index row = task % Index{248320};
    auto input_view =
        loom::buffer::view<loom::type::dynamic, 2048>(
            input_bf16, Offset{0},
            loom::type::indices{token + Index{1}});
    auto weight_view =
        loom::buffer::view<loom::type::dynamic, 2048>(
            weight_bf16, Offset{0},
            loom::type::indices{row + Index{1}});
    float sum = 0.0f;
    for (Index c = Index{0}; c < Index{2048}; c = c + Index{1}) {
      auto raw = loom::view::load(input_view, token, c);
      float x = static_cast<float>(raw);
      float w = static_cast<float>(loom::view::load(weight_view, row, c));
      sum = sum + x * w;
    }
    BFloat packed = static_cast<BFloat>(sum);
    if (expanded) {
      auto scores =
          loom::buffer::view<loom::type::dynamic, 248320>(
              out_f32, Offset{0}, loom::type::indices{rows});
      float score = static_cast<float>(packed);
      loom::view::store(score, scores, token, row);
    } else {
      auto scores =
          loom::buffer::view<loom::type::dynamic, 248320>(
              out_bf16, Offset{0}, loom::type::indices{rows});
      loom::view::store(packed, scores, token, row);
    }
  }
}

[[loom::command_program, loom::symbol("qwen4_vocabulary")]]
void qwen4_vocabulary_command(bool draft, bool expanded,
                              [[loom::launch]] Bytes parameters, Bytes epoch,
                              Bytes input, Bytes output) {
  (void)draft;
  auto table_view = loom::command::parameter<loom::type::shape<248320, 2048>,
                                             const BFloat>(
      parameters, "lm_head.weight");
  auto table_base = loom::command::base(table_view);
  auto table = loom::buffer::cast<const unsigned char>(table_base);
  loom::kernel::launch<flash_next_vocabulary_kernel>(expanded, epoch, input,
                                                      table, output);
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
