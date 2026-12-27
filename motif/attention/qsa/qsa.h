// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared QSA (Qwen Sparse Attention) motif and service declarations.
// Layouts, record formats, and numerical boundaries follow the archived
// preview Loom programs (MIT) and docs/porting-notes.md.

#ifndef QWEN4_LOOM_QSA_H_
#define QWEN4_LOOM_QSA_H_

#include "../../motif.h"

#include "../../../program/model/model.h"

#include <loomcxx/atomic.h>
#include <loomcxx/buffer.h>
#include <loomcxx/command.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

using QsaFloat8 = float __attribute__((ext_vector_type(8)));
using QsaUInt4Vector = loom::type::vector<loom::type::shape<4>, unsigned>;
using QsaMask4 = loom::type::vector<loom::type::shape<4>, bool>;
using QsaMask8 = loom::type::vector<loom::type::shape<8>, bool>;
using QsaIntView = loom::type::view<loom::type::shape<loom::type::dynamic>, int>;
using QsaStatic4View = loom::type::view<loom::type::shape<4>, int>;
using QsaStatic2052View = loom::type::view<loom::type::shape<2052>, int>;
using QsaOutput512View = loom::type::view<loom::type::shape<512>, int>;
using QsaIdsView =
    loom::type::view<loom::type::shape<loom::type::dynamic, 512>, int>;

struct QsaCohortViews {
  QsaStatic4View header;
  QsaStatic2052View records;
};

struct QsaCohortBinding {
  Index begin;
  Index length;
  Index row;
  Index position;
};

struct QsaScoreLayout {
  Index rows;
  Offset output_bytes;
  Offset workspace_bytes;
};

struct QsaRotaryCoefficients {
  std::bfloat16_t sine;
  std::bfloat16_t cosine;
};

struct QsaIndexProjectionRows {
  Index dots;
  Index matrix;
};

struct QsaSplitCombineResult {
  float maximum;
  float denominator;
  QsaFloat8 accumulated;
};

struct QsaEndpointResult {
  Offset token_history;
  Offset convolution;
  Offset tail_base;
  Offset tail_stride;
  Offset coordinates;
  Offset extent;
};

struct QsaCaptureLayout {
  Offset transition;
  Offset ple;
  Offset keys;
  Offset ids;
  Offset total;
};

struct QsaRowState {
  Offset reader;
  Offset writer;
};

struct QsaTokenBinding {
  Index position;
  Index row;
  Index begin;
  Index first;
};

// --- Sequence helpers from work.cxx / pages.cxx ----------------------------

[[loom::symbol("flash_next_token_binding")]] QsaTokenBinding
qsa_flash_next_token_binding(Bytes mapping, Index token);

[[loom::symbol("flash_next_token_rotary")]] Index
qsa_flash_next_token_rotary(Bytes mapping, Index token);

[[loom::symbol("flash_next_token_coordinate")]] Index
qsa_flash_next_token_coordinate(Index mixed, bool remapped,
                                Index source_capacity, Index origin_capacity,
                                Bytes mapping, Bytes inputs, Bytes origins,
                                Index token, Index lane);

[[loom::symbol("flash_next_physical_token")]] Index
qsa_flash_next_physical_token(Bytes rows, Index row, Index position);

[[loom::symbol("flash_next_cache_origin")]] Offset
qsa_flash_next_cache_origin(Bytes rows, Index row, Offset plane_origin);

[[loom::symbol("flash_next_row_state")]] QsaRowState
qsa_flash_next_row_state(Bytes rows, Index row, Index position,
                         Offset layer_origin);

[[loom::symbol("flash_next_input_coordinate")]] Index
qsa_flash_next_input_coordinate(Index mixed, bool remapped,
                                Index source_capacity, Index origin_capacity,
                                Index begin, Index relative, Index linear,
                                Index lane, Bytes inputs, Bytes origins);

[[loom::command_program, loom::symbol("flash_next_capture_inputs")]] void
qsa_flash_next_capture_inputs(bool neural_enabled, Offset prefix_bytes,
                              Offset row_bytes, [[loom::launch]] Bytes epoch,
                              Bytes input, Bytes capture);

// --- QSA geometry / service helpers ---------------------------------------

[[loom::pure, loom::symbol("qwen_sparse.endpoint")]] QsaEndpointResult
qsa_sparse_endpoint();

[[loom::pure, loom::symbol("qwen_sparse.capture_layout")]] QsaCaptureLayout
qsa_sparse_capture_layout();

QsaRotaryCoefficients qsa_rotary_coefficients(Index position,
                                              Index pair_arg);

// Core centered-RMS normalization + rotary transform over an already-formed
// F32 weight view. This accepts either a parameter-slice view or a view built
// from a raw buffer so callers keep the precise gamma slice they loaded.
template <class WeightView>
[[loom::inline]] void qsa_normalize_rotate_axes_weighted(
    Index width_arg, Index position0, Index position1, Index position2,
    Bytes input, Offset input_origin, WeightView weights, Bytes output,
    Offset output_origin, Index output_group_stride) {
  Index width = width_arg;
  loom::assume(loom::predicate::range(width, 128, 256));
  loom::assume(loom::predicate::multiple_of(width, 32));
  Index c0{0};
  Index c1{1};
  Index c16{16};
  auto input_bf16 = loom::buffer::cast<const std::bfloat16_t>(input);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  auto inputs = loom::buffer::view<loom::type::dynamic>(
      input_bf16, input_origin, loom::type::indices{width});
  Index groups = width / c16;
  Index output_extent = groups * output_group_stride;
  auto outputs = loom::buffer::view<loom::type::dynamic>(
      output_bf16, output_origin, loom::type::indices{output_extent});
  float sum = 0.0f;
  for (Index channel = c0; channel < width; channel = channel + c1) {
    auto packed = loom::view::load(inputs, channel);
    float value = static_cast<float>(packed);
    sum = loom::scalar::fmaf(value, value, sum);
  }
  float width_f32 =
      static_cast<float>(loom::index::cast<unsigned int>(width));
  float mean = sum / width_f32;
  float epsilon = 9.9999999999999995e-07f;
  float biased = mean + epsilon;
  float inverse = loom::scalar::approximate::rsqrtf(biased);
  for (Index channel = c0; channel < width; channel = channel + c1) {
    auto packed = loom::view::load(inputs, channel);
    float value = static_cast<float>(packed);
    float gamma = loom::view::load(weights, channel);
    float unit = value * inverse;
    float scaled = unit * gamma;
    std::bfloat16_t normalized = static_cast<std::bfloat16_t>(scaled);
    Index group_index = channel / c16;
    Index component = channel % c16;
    Index destination = group_index * output_group_stride + component;
    loom::view::store(normalized, outputs, destination);
  }
  if (loom::index::uge(width, Index{64})) {
    for (Index pair = c0; pair < Index{32}; pair = pair + c1) {
      Index low_channel = pair;
      Index high_channel = pair + Index{32};
      Index low_group = low_channel / c16;
      Index low_component = low_channel % c16;
      Index high_group = high_channel / c16;
      Index high_component = high_channel % c16;
      Index low_dest = low_group * output_group_stride + low_component;
      Index high_dest = high_group * output_group_stride + high_component;
      auto low_word = loom::view::load(outputs, low_dest);
      auto high_word = loom::view::load(outputs, high_dest);
      float low = static_cast<float>(low_word);
      float high = static_cast<float>(high_word);
      Index axis = pair % Index{3};
      Index axis_position = position0;
      if (axis == Index{1}) {
        axis_position = position1;
      } else if (axis == Index{2}) {
        axis_position = position2;
      }
      QsaRotaryCoefficients coefficients =
          qsa_rotary_coefficients(axis_position, pair);
      float sine = static_cast<float>(coefficients.sine);
      float cosine = static_cast<float>(coefficients.cosine);
      float low_cosine = low * cosine;
      float high_sine = high * sine;
      float high_cosine = high * cosine;
      float low_sine = low * sine;
      float rotated_low = low_cosine - high_sine;
      float rotated_high = high_cosine + low_sine;
      std::bfloat16_t low_packed =
          static_cast<std::bfloat16_t>(rotated_low);
      std::bfloat16_t high_packed =
          static_cast<std::bfloat16_t>(rotated_high);
      loom::view::store(low_packed, outputs, low_dest);
      loom::view::store(high_packed, outputs, high_dest);
    }
  }
}

Index qsa_group_coordinate(
    Index mixed, bool remapped, Index source_capacity, Index origin_capacity,
    Offset coordinate_origin, Index logical, Index first, Index source_first,
    Index begin, Index row, Index axis_arg, Bytes inputs, Bytes origins,
    Bytes rows, Bytes arena);

void qsa_normalize_rotate(Index width_arg, Index position, Bytes input,
                          Offset input_origin, ConstBytes weight, Bytes output,
                          Offset output_origin, Index output_group_stride);

void qsa_normalize_rotate_axes(Index width_arg, Index position0,
                               Index position1, Index position2, Bytes input,
                               Offset input_origin, ConstBytes weight,
                               Bytes output, Offset output_origin,
                               Index output_group_stride);

[[loom::pure]] Index qsa_cohort_capacity();

[[loom::readonly]] Index qsa_cohort_extent(Bytes epoch);

QsaCohortBinding qsa_cohort_binding(Bytes epoch, Index group);

[[loom::symbol("qsa.cohort.merge")]] void qsa_cohort_merge(
    Index tokens, QsaIdsView ids, Index begin, Index query_count, Index row,
    Index position, Index group, Bytes cohorts);

[[loom::pure, loom::symbol("qsa.cohort.bytes")]] Offset qsa_cohort_bytes();

[[loom::pure, loom::symbol("qsa.cohort.views")]] QsaCohortViews
qsa_cohort_views(Bytes cohorts, Index group);

[[loom::pure, loom::symbol("qsa.cohort.id")]] int qsa_cohort_id(int record);

[[loom::pure, loom::symbol("qsa.cohort.record")]] int qsa_cohort_record(
    int id, int count0, int count1, int count2, int count3);

[[loom::pure, loom::symbol("qsa.cohort.visible")]] bool qsa_cohort_visible(
    int record, Index member);

[[loom::pure, loom::symbol("qsa.cohort.members")]] QsaMask4
qsa_cohort_members(int record);

[[loom::pure, loom::symbol("qsa.cohort.score_mask")]] QsaMask8
qsa_cohort_score_mask(QsaUInt4Vector records, Index query, Index parity);

[[loom::pure, loom::symbol("qsa.select.threads")]] Index
qsa_select_threads(Index queries);

[[loom::symbol("qsa.select")]] void qsa_select(Index blocks, QsaIntView scores,
                                               Index complete,
                                               QsaOutput512View output);

[[loom::pure, loom::symbol("qsa.split.bytes")]] Offset qsa_split_bytes(
    Index queries, Index heads);

void qsa_split_partial(Index tokens, Index heads, Index token, Index position,
                       Index capacity, Index pool, Bytes pages,
                       Offset map_origin, Bytes arena, Offset key_base,
                       Offset value_base, Bytes queries, Bytes selected_blocks,
                       Bytes output);

void qsa_split_partial_tile(Index tokens, Index heads, Index head, Index split,
                            Index token, Index position, Index partial_rows,
                            Index capacity, Index pool, Bytes pages,
                            Offset map_origin, Bytes arena, Offset key_base,
                            Offset value_base, Bytes queries,
                            Bytes selected_blocks, Bytes output);

void qsa_split_merge(Index tokens, Index heads, Index token, Bytes query_gate,
                     Bytes partial_buffer, Bytes output);

void qsa_split_merge_tile(Index tokens, Index heads, Index head, Index token,
                          Index partial_rows, Bytes query_gate,
                          Bytes partial_buffer, Bytes output);

[[loom::symbol("qsa.matrix.apply")]] void qsa_matrix_apply(
    Index tokens, Index heads, Index begin, Index length, Index count,
    QsaStatic2052View descriptors, Index capacity, Index pool, Bytes pages,
    Offset map_origin, Bytes arena, Offset key_base, Offset value_base,
    Bytes queries, Bytes gates, Bytes output);

void qsa_matrix_apply_head(Index tokens, Index heads, Index head_index,
                           Index begin, Index length, Index count,
                           QsaStatic2052View descriptors, Index capacity,
                           Index pool, Bytes pages, Offset map_origin,
                           Bytes arena, Offset key_base, Offset value_base,
                           Bytes queries, Bytes gates, Bytes output);

void qsa_matrix_apply_query_head(
    Index tokens, Index heads, Index query_head, Index begin, Index length,
    Index count, QsaStatic2052View descriptors, Index capacity, Index pool,
    Bytes pages, Offset map_origin, Bytes arena, Offset key_base,
    Offset value_base, Bytes queries, Bytes gates, Bytes output);

[[loom::pure, loom::symbol("qsa.cohort.attention.workers")]] Index
qsa_cohort_attention_workers(Index cohort_tokens);

// --- Selection / score geometry -------------------------------------------

[[loom::pure, loom::symbol("qsa_score_layout")]] QsaScoreLayout
qsa_score_layout(Index tokens_arg, Index context_arg)
    [[loom::where(loom::predicate::range(tokens_arg, 1, 32768) &&
                  loom::predicate::range(context_arg, 64, 262144) &&
                  loom::predicate::multiple_of(context_arg, 64))]];

[[loom::pure, loom::symbol("qsa_tile_rows")]] Index qsa_tile_rows(
    Index end, Index begin, Index capacity);

[[loom::pure, loom::symbol("qsa_index_projection_rows")]] QsaIndexProjectionRows
qsa_index_projection_rows(Index count);

// --- Apply helpers used by kernel entries and epoch pipeline wrappers -------

void qsa_append_kv_apply(Offset key_origin, Offset value_origin, Bytes span,
                         Bytes mapping, Bytes rows, Bytes keys, Bytes values,
                         ConstBytes weight, Bytes arena);

void qsa_append_kv_mixed_apply(Index source_capacity, Index origin_capacity,
                               Bytes inputs, Bytes origins, Offset key_origin,
                               Offset value_origin, Bytes span, Bytes mapping,
                               Bytes rows, Bytes keys, Bytes values,
                               ConstBytes weight, Bytes arena);

void qsa_append_kv_remapped_apply(Index source_capacity, Index origin_capacity,
                                  Bytes inputs, Bytes origins, Offset key_origin,
                                  Offset value_origin, Bytes span,
                                  Bytes mapping, Bytes rows, Bytes keys,
                                  Bytes values, ConstBytes weight, Bytes arena);

void qsa_index_dot_apply(Index count, Index width_arg, ConstBytes input,
                         ConstBytes weight, Bytes output);

void qsa_index_matrix_apply(Index width_arg, Bytes span, ConstBytes input,
                            ConstBytes weight, Bytes output);

void qsa_prepare_queries_apply(Index width, Index heads, Index head_stride,
                               Bytes span, Bytes mapping, Bytes input,
                               ConstBytes weight, Bytes output);

void qsa_prepare_queries_mixed_apply(Index source_capacity,
                                     Index origin_capacity, Bytes inputs,
                                     Bytes origins, Index width, Index heads,
                                     Index head_stride, Bytes span,
                                     Bytes mapping, Bytes input, ConstBytes weight,
                                     Bytes output);

void qsa_prepare_queries_remapped_apply(Index source_capacity,
                                        Index origin_capacity, Bytes inputs,
                                        Bytes origins, Index width, Index heads,
                                        Index head_stride, Bytes span,
                                        Bytes mapping, Bytes input,
                                        ConstBytes weight, Bytes output);

void qsa_pool_blocks_apply(Offset tail_origin, Bytes epoch, Bytes mapping,
                           Bytes rows, Bytes raw, Bytes arena, Bytes pooled);

void qsa_prepare_blocks_apply(Offset coordinate_origin, Offset index_origin,
                              Bytes epoch, Bytes mapping, Bytes rows,
                              Bytes pooled, ConstBytes weight, Bytes arena,
                              Bytes working);

void qsa_prepare_blocks_mixed_apply(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Offset coordinate_origin, Offset index_origin, Bytes epoch, Bytes mapping,
    Bytes rows, Bytes pooled, ConstBytes weight, Bytes arena, Bytes working);

void qsa_prepare_blocks_remapped_apply(
    Index source_capacity, Index origin_capacity, Bytes inputs, Bytes origins,
    Offset coordinate_origin, Offset index_origin, Bytes epoch, Bytes mapping,
    Bytes rows, Bytes pooled, ConstBytes weight, Bytes arena, Bytes working);

void qsa_publish_tail_apply(Offset tail_origin, Bytes epoch, Bytes rows,
                            Bytes raw, Bytes arena);

void qsa_publish_coordinates_apply(Index source_capacity, Index origin_capacity,
                                   Offset coordinate_origin, Bytes inputs,
                                   Bytes origins, Offset tail_origin,
                                   Bytes epoch, Bytes rows, Bytes raw,
                                   Bytes arena);

void qsa_publish_coordinates_mixed_apply(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena);

void qsa_publish_coordinates_remapped_apply(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena);

void qsa_publish_coordinates_commit_apply(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes raw, Bytes arena);

[[loom::symbol("qsa_publish_tail_commit_at")]]
void qsa_publish_tail_commit_at(Offset tail_origin, Bytes epoch, Bytes rows,
                                Bytes capture, Offset raw_origin,
                                Bytes arena);

[[loom::symbol("qsa_publish_coordinates_commit_at")]]
void qsa_publish_coordinates_commit_at(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes capture, Offset raw_origin, Bytes arena);

void qsa_merge_cohorts_apply(Bytes epoch, Bytes selected, Bytes cohorts);

void qsa_cohort_attention_apply(Offset key_origin, Offset value_origin,
                                Bytes epoch, Bytes rows, Bytes queries,
                                Bytes gates, Bytes arena, Bytes cohorts,
                                Bytes output);

void qsa_score_blocks_apply(Index query_begin_arg, Offset index_origin,
                            Bytes span, Bytes mapping, Bytes rows,
                            Bytes queries, Bytes arena, Bytes scores);

void qsa_score_tiled_apply(Index query_begin_arg, Offset index_origin,
                           Bytes span, Bytes mapping, Bytes rows,
                           Bytes queries, Bytes arena, Bytes scores);

void qsa_select_blocks_apply(Index query_begin_arg, Bytes span, Bytes mapping,
                             Bytes scores, Bytes selected);

void qsa_attention_partial_apply(Index query_count, Offset key_origin,
                                 Offset value_origin, Bytes span, Bytes mapping,
                                 Bytes rows, Bytes queries, Bytes arena,
                                 Bytes selected_blocks, Bytes output);

void qsa_attention_merge_apply(Index query_count, Bytes span, Bytes query_gate,
                               Bytes partial_buffer, Bytes output);

// --- Command templates are declared in program/model/model.h --------------

#endif  // QWEN4_LOOM_QSA_H_
