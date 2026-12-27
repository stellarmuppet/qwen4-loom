// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 four-stream hyper-connection attention/FFN mixer composition,
// embedding wrapper, and start/join command programs.  Native checkpoints
// store the mixer matrices row-major in BF16 under their original keys and
// prepare the centered norm gamma in F32 (gamma/).  Loom C++ currently
// restricts command.parameter/command.launch to command_program bodies, so
// the preview template wrappers are exposed as command programs with the
// same exported names and payloads; their parameter binding layout follows
// the preview qwen4.mixer template for the native checkpoint.

#include "qwen4_recurrent.h"

#include <loomcxx/buffer.h>
#include <loomcxx/command.h>
#include <loomcxx/view.h>

#include <stdfloat>

using GammaView = loom::type::view<loom::type::shape<4, 2048>, const float>;
using DynBytesView =
    loom::type::view<loom::type::shape<loom::type::dynamic>,
                     const signed char>;

static constexpr long long kMixHidden = 2048;
static constexpr long long kMixStreams = 4;
static constexpr long long kMixPlaneElements = 2097152;
static constexpr long long kMixInjectElements = 32768;

[[loom::command_program, loom::symbol("qwen4_mix")]]
void qwen4_mix(Index workload_count, [[loom::launch]] Bytes epoch,
               Bytes normalized, Bytes injection, Bytes mixed, ConstBytes down,
               ConstBytes up, ConstBytes weight) {
  Index tokens = flash_next_token_count;
  Offset rank_stride{512};
  Offset rank_bytes = loom::index::scale(tokens, rank_stride);
  auto* rank_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(rank_bytes);
  Bytes rank = loom::buffer::root(rank_scratch);
  ConstBytes normalized_const =
      loom::buffer::cast<const unsigned char>(normalized);
  ConstBytes rank_const = loom::buffer::cast<const unsigned char>(rank);
  [[loom::serial]] {
    loom::command::launch<qwen4_hc_down_inject_packed_op>(
        workload_count, epoch, normalized_const, down, weight, rank, injection);
  }
  Index mode = flash_next_dot_packet;
  Index c0{0};
  bool matrix = mode == c0;
  if (matrix) {
    loom::command::launch<qwen4_hc_matrix_up_op>(
        workload_count, epoch, normalized_const, rank_const, up, mixed);
  } else {
    bool enabled = true;
    loom::command::launch<qwen4_hc_up_mix_op>(
        enabled, workload_count, tokens, epoch, normalized_const, rank_const,
        up, mixed);
  }
}

[[loom::command_program, loom::symbol("qwen4_decode_embedding")]]
void qwen4_decode_embedding([[loom::launch]] Bytes parameters, Bytes prefix,
                            Bytes epoch, Bytes input_tokens, Bytes residual) {
  bool draft = false;
  Index tokens = flash_next_token_count;
  loom::command::launch<qwen4_embedding_command>(draft, tokens, prefix, epoch,
                                               input_tokens, residual);
}

[[loom::command_program, loom::symbol("qwen4_decode_start")]]
void qwen4_decode_start(Index workload_count, Index layer,
                        [[loom::launch]] Bytes parameters, Bytes epoch,
                        Bytes input, Bytes injection, Bytes mixed) {
  Index plane_bytes = qwen4_projection_bytes(Index{kMixPlaneElements});
  Index inject_bytes = qwen4_projection_bytes(Index{kMixInjectElements});
  auto gamma = loom::command::parameter<loom::type::shape<4, 2048>,
                                        const float>(
      parameters,
      "gamma/model.language_model.layers.{}.attn_hyper_connection.hc_norm.weight",
      layer);
  auto down = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, plane_bytes,
      "model.language_model.layers.{}.attn_hyper_connection.input_mix_weight_down.weight",
      layer);
  auto up = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, plane_bytes,
      "model.language_model.layers.{}.attn_hyper_connection.input_mix_weight_up.weight",
      layer);
  auto block = loom::command::parameter<
      loom::type::shape<loom::type::dynamic>, const signed char>(
      parameters, inject_bytes,
      "model.language_model.layers.{}.attn_hyper_connection.block_inject_weight.weight",
      layer);
  ConstBytes gamma_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(gamma));
  ConstBytes down_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(down));
  ConstBytes up_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(up));
  ConstBytes block_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(block));
  Index tokens = flash_next_token_count;
  Offset normalized_stride{16384};
  Offset normalized_bytes =
      loom::index::scale(tokens, normalized_stride);
  auto* normalized_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(normalized_bytes);
  Bytes normalized = loom::buffer::root(normalized_scratch);
  ConstBytes input_const = loom::buffer::cast<const unsigned char>(input);
  bool enabled = true;
  [[loom::serial]] {
    loom::command::launch<qwen4_hc_normalize_op>(
        enabled, workload_count, tokens, epoch, input_const, gamma_base,
        normalized);
    loom::command::launch<qwen4_mix>(workload_count, epoch, normalized,
                                     injection, mixed, down_base, up_base,
                                     block_base);
  }
}

[[loom::command_program, loom::symbol("qwen4_decode_join")]]
void qwen4_decode_join(Index workload_count, Index layer, bool ffn,
                       bool allow_quantized,
                       [[loom::launch]] Bytes parameters, Bytes epoch,
                       Bytes input, Bytes projected, Bytes old_injection,
                       Bytes output, Bytes injection, Bytes mixed) {
  Index plane_bytes = qwen4_projection_bytes(Index{kMixPlaneElements});
  Index inject_bytes = qwen4_projection_bytes(Index{kMixInjectElements});
  GammaView gamma;
  DynBytesView down;
  DynBytesView up;
  DynBytesView block;
  if (ffn) {
    gamma = loom::command::parameter<loom::type::shape<4, 2048>,
                                     const float>(
        parameters,
        "gamma/model.language_model.layers.{}.mlp_hyper_connection.hc_norm.weight",
        layer);
    down = loom::command::parameter<
        loom::type::shape<loom::type::dynamic>, const signed char>(
        parameters, plane_bytes,
        "model.language_model.layers.{}.mlp_hyper_connection.input_mix_weight_down.weight",
        layer);
    up = loom::command::parameter<
        loom::type::shape<loom::type::dynamic>, const signed char>(
        parameters, plane_bytes,
        "model.language_model.layers.{}.mlp_hyper_connection.input_mix_weight_up.weight",
        layer);
    block = loom::command::parameter<
        loom::type::shape<loom::type::dynamic>, const signed char>(
        parameters, inject_bytes,
        "model.language_model.layers.{}.mlp_hyper_connection.block_inject_weight.weight",
        layer);
  } else {
    gamma = loom::command::parameter<loom::type::shape<4, 2048>,
                                     const float>(
        parameters,
        "gamma/model.language_model.layers.{}.attn_hyper_connection.hc_norm.weight",
        layer);
    down = loom::command::parameter<
        loom::type::shape<loom::type::dynamic>, const signed char>(
        parameters, plane_bytes,
        "model.language_model.layers.{}.attn_hyper_connection.input_mix_weight_down.weight",
        layer);
    up = loom::command::parameter<
        loom::type::shape<loom::type::dynamic>, const signed char>(
        parameters, plane_bytes,
        "model.language_model.layers.{}.attn_hyper_connection.input_mix_weight_up.weight",
        layer);
    block = loom::command::parameter<
        loom::type::shape<loom::type::dynamic>, const signed char>(
        parameters, inject_bytes,
        "model.language_model.layers.{}.attn_hyper_connection.block_inject_weight.weight",
        layer);
  }
  ConstBytes gamma_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(gamma));
  ConstBytes down_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(down));
  ConstBytes up_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(up));
  ConstBytes block_base =
      loom::buffer::cast<const unsigned char>(loom::command::base(block));
  Index tokens = flash_next_token_count;
  Offset normalized_stride{16384};
  Offset normalized_bytes =
      loom::index::scale(tokens, normalized_stride);
  auto* normalized_scratch =
      loom::buffer::alloca<loom::memory_space::global, 256>(normalized_bytes);
  Bytes normalized = loom::buffer::root(normalized_scratch);
  ConstBytes input_const = loom::buffer::cast<const unsigned char>(input);
  ConstBytes projected_const =
      loom::buffer::cast<const unsigned char>(projected);
  ConstBytes old_injection_const =
      loom::buffer::cast<const unsigned char>(old_injection);
  (void)allow_quantized;
  [[loom::serial]] {
    loom::command::launch<qwen4_hc_combine_normalize_op>(
        workload_count, epoch, input_const, projected_const,
        old_injection_const, gamma_base, output, normalized);
    loom::command::launch<qwen4_mix>(workload_count, epoch, normalized,
                                     injection, mixed, down_base, up_base,
                                     block_base);
  }
}
