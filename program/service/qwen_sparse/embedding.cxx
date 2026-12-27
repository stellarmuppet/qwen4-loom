// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 BF16 vocabulary and projected-feature embedding into four BF16
// residual streams. Translated from the Qwen4 preview
// program/text/qwen_sparse/embedding.loom
// (Copyright 2026 AMD ROCm Software, MIT). The native provider for
// qwen_sparse.embedding.load lives in program/model/linear.cxx.

#include <loomcxx/numeric.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>

#include "../service.h"
#include "../../model/ple.h"

LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.embedding")
void qwen_sparse_embedding_template(Index streams, Index mixed, bool remapped,
                                    Index source_capacity, Bytes mapping,
                                    Bytes origins, Bytes span, Bytes token_ids,
                                    Bytes weight, Bytes residual);

[[loom::device, loom::symbol("qwen4_embedding_row_direct")]]
BFloat8 qwen4_embedding_row_direct(Bytes weight, Index id, Index packet) {
  auto table_bf16 = loom::buffer::cast<const std::bfloat16_t>(weight);
  auto table = loom::buffer::view<248320, 256, 8>(
      table_bf16, Offset{0}, {});
  return loom::vector::load<BFloat8>(
      table, loom::type::indices{id, packet, Index{0}});
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_sparse_embedding_template)
void flash_next_embedding_body(Index streams_value, Index mixed_value,
                               bool remapped, Index source_capacity_value,
                               Bytes mapping, Bytes origins, Bytes span,
                               Bytes token_ids, Bytes weight, Bytes residual) {
  Index streams = streams_value;
  Index mixed = mixed_value;
  Index source_capacity = source_capacity_value;
  Bytes ids_buffer = loom::buffer::assume::noalias(token_ids);
  Bytes weight_buffer = loom::buffer::assume::noalias(weight);
  Bytes residual_buffer = loom::buffer::assume::noalias(residual);
  Index tokens = flash_next_token_count;
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index end = read_epoch_token_count(span, tokens);
  Index last_token = tokens - Index{1};
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index c0{0};
  Index c1{1};
  Index c8{8};
  Index packets = hidden / c8;
  Index last_channel = hidden - c8;
  Offset origin{0};
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(residual_buffer);
  auto output = loom::buffer::view<loom::type::dynamic,
                                   loom::type::dynamic,
                                   loom::type::dynamic>(
      output_bf16, origin, loom::type::indices{tokens, streams, hidden});
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::range(token, 0, last_token));
    Index source_index = token;
    if (remapped) {
      auto mapping_i32 = loom::buffer::cast<int>(mapping);
      auto bindings = loom::buffer::view<loom::type::dynamic, 4>(
          mapping_i32, origin, loom::type::indices{tokens});
      int begin_word = loom::view::load(bindings, token, Index{2});
      Index begin_value = loom::index::cast(begin_word);
      loom::assume(loom::predicate::range(begin_value, 0, 32767) &&
                   loom::predicate::lt(begin_value, tokens));
      Index begin = begin_value;
      auto origins_i32 = loom::buffer::cast<int>(origins);
      auto source_map = loom::buffer::view<loom::type::dynamic>(
          origins_i32, origin, loom::type::indices{tokens});
      int source_word = loom::view::load(source_map, begin);
      Index source_begin = loom::index::cast(source_word);
      Index relative = token - begin;
      source_index = source_begin + relative;
    }
    loom::assume(loom::predicate::ge(source_index, 0) &&
                 loom::predicate::lt(source_index, source_capacity));
    Index record = source_index;
    int id_i32 =
        qwen38_input_token(mixed, source_capacity, ids_buffer, record);
    Offset feature_origin =
        qwen38_input_feature(mixed, source_capacity, ids_buffer, record);
    bool has_feature = feature_origin != origin;
    Index id0 = loom::index::cast(id_i32);
    loom::assume(loom::predicate::range(id0, 0, 248319));
    Index id = id0;
    if (has_feature) {
      auto features_i32 = loom::buffer::cast<float>(ids_buffer);
      auto features = loom::buffer::view<loom::type::dynamic>(
          features_i32, feature_origin, loom::type::indices{hidden});
      for (Index packet = c0; packet < packets; packet = packet + c1) {
        Index channel = packet * c8;
        loom::assume(loom::predicate::range(channel, 0, last_channel));
        Float8 value = loom::vector::load<Float8>(
            features, loom::type::indices{channel});
        BFloat8 packed = loom::convert<BFloat8>(value);
        for (Index stream = c0; stream < streams; stream = stream + c1) {
          loom::vector::store(packed, output,
                              loom::type::indices{token, stream, channel});
        }
      }
    } else {
      for (Index packet = c0; packet < packets; packet = packet + c1) {
        Index channel = packet * c8;
        loom::assume(loom::predicate::range(channel, 0, last_channel));
        BFloat8 packed =
            qwen4_embedding_row_direct(weight_buffer, id, packet);
        for (Index stream = c0; stream < streams; stream = stream + c1) {
          loom::vector::store(packed, output,
                              loom::type::indices{token, stream, channel});
        }
      }
    }
  }
}

static loom::kernel::configuration configure_embedding() {
  Index tokens = flash_next_token_count;
  Index groups = loom::index::min(tokens, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_embedding), loom::symbol("qwen_sparse_embed")]]
void qwen_sparse_embed(Bytes span, Bytes token_ids, Bytes weight,
                       Bytes residual) {
  Index streams{4};
  Index mixed = runner_qwen38_mixed_inputs;
  Index capacity = flash_next_token_count;
  bool remapped = false;
  loom::template_apply<qwen_sparse_embedding_template>(
      streams, mixed, remapped, capacity, span, span, span, token_ids, weight,
      residual);
}
