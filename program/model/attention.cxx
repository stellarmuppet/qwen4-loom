// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen Sparse Attention projection hooks. Native dense and indexer weights
// are BF16; the indexer reads its raw Q then K packed 640x2048 bank directly,
// while attention projections use the prepared BF16 panel layout. Norm
// coefficients are prepared F32 gamma/ vectors and are read directly by the
// QSA service kernels from the same parameter keys.

#include "model_math.h"

// --- Indexer projection hooks -------------------------------------------

[[loom::command_program, loom::symbol("qwen4_qsa_index_key")]]
void qwen4_qsa_index_key_command(Index workload_count, Index layer,
                                 [[loom::launch]] Bytes parameters, Bytes span,
                                 Bytes input, Bytes index_key_raw) {
  auto bank = loom::command::parameter<loom::type::shape<640, 2048>,
                                       const BFloat>(parameters,
                                                     "model.language_model.layers.{}.self_attn.indexer.index_qk_proj.weight",
                                                     layer);
  auto key_view = loom::view::subview<128, 2048>(
      bank, loom::type::indices{Index{512}, Index{0}}, {});
  auto key_base = loom::command::base(key_view);
  auto key_bytes = loom::buffer::cast<const unsigned char>(key_base);
  loom::command::launch<qsa_index_projection_command>(
      workload_count, Index{128}, span, input, key_bytes, index_key_raw);
}

[[loom::command_program, loom::symbol("qwen4_qsa_index_query")]]
void qwen4_qsa_index_query_command(Index workload_count, Index layer,
                                   [[loom::launch]] Bytes parameters,
                                   Bytes span, Bytes input,
                                   Bytes index_query_raw) {
  auto bank = loom::command::parameter<loom::type::shape<640, 2048>,
                                       const BFloat>(parameters,
                                                     "model.language_model.layers.{}.self_attn.indexer.index_qk_proj.weight",
                                                     layer);
  auto query_view = loom::view::subview<512, 2048>(
      bank, loom::type::indices{Index{0}, Index{0}}, {});
  auto query_base = loom::command::base(query_view);
  auto query_bytes = loom::buffer::cast<const unsigned char>(query_base);
  loom::command::launch<qsa_index_projection_command>(
      workload_count, Index{512}, span, input, query_bytes,
      index_query_raw);
}

// --- Attention projection hooks -----------------------------------------

[[loom::command_program, loom::symbol("qwen4_qsa_kv")]]
void qwen4_qsa_kv_command(Index workload_count, Index layer,
                          [[loom::launch]] Bytes parameters, Bytes span,
                          Bytes input, Bytes keys, Bytes values) {
  auto key_view = loom::command::parameter<loom::type::shape<512, 2048>,
                                           const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.self_attn.k_proj.weight", layer);
  auto value_view = loom::command::parameter<loom::type::shape<512, 2048>,
                                             const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.self_attn.v_proj.weight", layer);
  auto key_base = loom::command::base(key_view);
  auto value_base = loom::command::base(value_view);
  auto key_bytes = loom::buffer::cast<const unsigned char>(key_base);
  auto value_bytes = loom::buffer::cast<const unsigned char>(value_base);
  Bytes prepared = loom::template_apply<qwen_dense_input>(
      workload_count, Index{2048}, false, span, input);
  bool expanded = false;
  loom::command::launch<qwen4_dense_prepared_command>(
      workload_count, Index{2048}, Index{512}, expanded, span, input, prepared,
      key_bytes, keys);
  loom::command::launch<qwen4_dense_prepared_command>(
      workload_count, Index{2048}, Index{512}, expanded, span, input, prepared,
      value_bytes, values);
}

[[loom::command_program, loom::symbol("qwen4_qsa_query")]]
void qwen4_qsa_query_command(Index workload_count, Index layer,
                             [[loom::launch]] Bytes parameters, Bytes span,
                             Bytes input, Bytes query_gate) {
  auto query_view = loom::command::parameter<loom::type::shape<8192, 2048>,
                                             const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.self_attn.q_proj.weight", layer);
  auto query_base = loom::command::base(query_view);
  auto query_bytes = loom::buffer::cast<const unsigned char>(query_base);
  bool expanded = false;
  loom::command::launch<qwen4_dense_command>(
      workload_count, Index{2048}, Index{8192}, expanded, span, input,
      query_bytes, query_gate);
}

[[loom::command_program, loom::symbol("qwen4_qsa_output")]]
void qwen4_qsa_output_command(Index workload_count, Index layer,
                              [[loom::launch]] Bytes parameters, Bytes span,
                              Bytes workspace, Bytes output) {
  auto output_view = loom::command::parameter<loom::type::shape<2048, 4096>,
                                              const BFloat>(
      parameters,
      "panels/model.language_model.layers.{}.self_attn.o_proj.weight", layer);
  auto output_base = loom::command::base(output_view);
  auto output_bytes = loom::buffer::cast<const unsigned char>(output_base);
  bool expanded = false;
  loom::command::launch<qwen4_dense_command>(
      workload_count, Index{4096}, Index{2048}, expanded, span, workspace,
      output_bytes, output);
}
