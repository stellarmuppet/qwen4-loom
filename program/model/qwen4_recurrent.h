// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen4 hyper-connection / Gated DeltaNet declarations used across the
// model command translation units.  Kernel entry points stay in the service
// translation units; command programs call them through the command wrappers
// declared here because Loom C++ compiles configured kernels per translation
// unit and does not currently expose cross-TU kernel declarations.

#ifndef QWEN4_LOOM_RECURRENT_H_
#define QWEN4_LOOM_RECURRENT_H_

#include "../service/service.h"

#include <loomcxx/command.h>
#include <loomcxx/template.h>
#include <loomcxx/view.h>

#include <stdfloat>

// --- Hyper-connection kernel wrappers ------------------------------------

[[loom::command_program, loom::symbol("qwen4_hc_normalize_op")]]
void qwen4_hc_normalize_op(bool neural_enabled, Index row_capacity,
                           Index capacity_argument, [[loom::launch]] Bytes span_arg,
                           ConstBytes residual_arg, ConstBytes gamma_arg,
                           Bytes normalized_arg);

[[loom::command_program, loom::symbol("qwen4_hc_down_op")]]
void qwen4_hc_down_op(Index active_rows, Index capacity,
                      [[loom::launch]] Bytes epoch, ConstBytes input,
                      ConstBytes weight, Bytes output);

[[loom::command_program, loom::symbol("qwen4_hc_down_inject_op")]]
void qwen4_hc_down_inject_op(Index active_rows, [[loom::launch]] Bytes span,
                             ConstBytes normalized, ConstBytes down_weight,
                             ConstBytes injection_weight, Bytes lowrank,
                             Bytes injection);

[[loom::command_program, loom::symbol("qwen4_hc_down_inject_packed_op")]]
void qwen4_hc_down_inject_packed_op(
    Index active_rows, [[loom::launch]] Bytes span, ConstBytes normalized,
    ConstBytes down_weight, ConstBytes injection_weight, Bytes lowrank,
    Bytes injection);

[[loom::command_program, loom::symbol("qwen4_hc_inject_only_op")]]
void qwen4_hc_inject_only_op(bool neural_enabled, [[loom::launch]] Bytes span,
                             ConstBytes normalized, ConstBytes down_weight,
                             ConstBytes injection_weight, ConstBytes lowrank,
                             Bytes injection);

[[loom::command_program, loom::symbol("qwen4_hc_inject_only_packed_op")]]
void qwen4_hc_inject_only_packed_op(
    bool neural_enabled, [[loom::launch]] Bytes span, ConstBytes normalized,
    ConstBytes down_weight, ConstBytes injection_weight, ConstBytes lowrank,
    Bytes injection);

[[loom::command_program, loom::symbol("qwen4_hc_up_mix_op")]]
void qwen4_hc_up_mix_op(bool neural_enabled, Index row_capacity,
                        Index capacity_argument, [[loom::launch]] Bytes span,
                        ConstBytes normalized, ConstBytes lowrank,
                        ConstBytes weight, Bytes mixed);

[[loom::command_program, loom::symbol("qwen4_hc_matrix_up_op")]]
void qwen4_hc_matrix_up_op(Index active_rows,
                           [[loom::launch]] Bytes span, ConstBytes normalized,
                           ConstBytes input, ConstBytes weight, Bytes output);

[[loom::command_program, loom::symbol("qwen4_hc_combine_op")]]
void qwen4_hc_combine_op(bool neural_enabled, [[loom::launch]] Bytes span,
                         ConstBytes residual, ConstBytes projected,
                         ConstBytes injection, Bytes output);

[[loom::command_program, loom::symbol("qwen4_hc_combine_normalize_op")]]
void qwen4_hc_combine_normalize_op(
    Index live_rows, [[loom::launch]] Bytes span, ConstBytes residual,
    ConstBytes projected, ConstBytes injection, ConstBytes gamma, Bytes output,
    Bytes normalized);

// --- GDN kernel wrappers -------------------------------------------------

[[loom::command_program, loom::symbol("qwen4_gdn_convolve_op")]]
void qwen4_gdn_convolve_op(
    Index active_spans, Index row_capacity, Offset layer_origin,
    [[loom::launch]] Bytes span_arg, Bytes origins_arg, ConstBytes qkv_arg,
    ConstBytes weight_arg, Bytes history_arg, Bytes convolved_arg,
    Bytes norm_arg);

[[loom::command_program, loom::symbol("qwen4_gdn_recur_op")]]
void qwen4_gdn_recur_op(
    Index span_count, Offset layer_origin, [[loom::launch]] Bytes span_arg,
    Bytes origins_arg, ConstBytes qkv_arg, ConstBytes norm_arg,
    ConstBytes alpha_arg, ConstBytes beta_arg, ConstBytes a_arg,
    ConstBytes bias_arg, Bytes state_arg, Bytes output_arg);

[[loom::command_program, loom::symbol("qwen4_gdn_gate_op")]]
void qwen4_gdn_gate_op(Index live_rows, [[loom::launch]] Bytes span_arg,
                       ConstBytes raw_arg, ConstBytes z_arg,
                       ConstBytes weight_arg, Bytes output_arg);

// --- External model commands shared with the projection/head modules ------

[[loom::command_program, loom::symbol("flash_next_capture_inputs")]]
void flash_next_capture_inputs(bool neural_enabled, Offset prefix_bytes,
                               Offset row_bytes, [[loom::launch]] Bytes epoch,
                               Bytes input, Bytes capture);

[[loom::command_program, loom::symbol("qwen_sparse_commit_gdn")]]
void qwen_sparse_commit_gdn(Index ordinal,
                            [[loom::launch]] ConstBytes conv_weight,
                            ConstBytes a, ConstBytes bias, Bytes capture,
                            Bytes replay, Bytes rows, Bytes state);

[[loom::command_program, loom::symbol("qwen4_copy_bytes_op")]]
void qwen4_copy_bytes_op(Offset src_origin, Offset dst_origin, Offset length,
                         [[loom::launch]] Bytes src, Bytes dst);

// Command programs exported by mix.cxx/recurrent.cxx for the decoder.
[[loom::command_program, loom::symbol("qwen4_mix")]]
void qwen4_mix(Index workload_count, [[loom::launch]] Bytes epoch,
               Bytes normalized, Bytes injection, Bytes mixed,
               ConstBytes down, ConstBytes up, ConstBytes weight);

[[loom::command_program, loom::symbol("qwen4_decode_embedding")]]
void qwen4_decode_embedding([[loom::launch]] Bytes parameters, Bytes prefix,
                            Bytes epoch, Bytes input_tokens, Bytes residual);

[[loom::command_program, loom::symbol("qwen4_decode_start")]]
void qwen4_decode_start(Index workload_count, Index layer,
                        [[loom::launch]] Bytes parameters, Bytes epoch,
                        Bytes input, Bytes injection, Bytes mixed);

[[loom::command_program, loom::symbol("qwen4_decode_join")]]
void qwen4_decode_join(Index workload_count, Index layer, bool ffn,
                       bool allow_quantized, [[loom::launch]] Bytes parameters,
                       Bytes epoch, Bytes input, Bytes projected,
                       Bytes old_injection, Bytes output, Bytes injection,
                       Bytes mixed);

[[loom::command_program, loom::symbol("qwen4_decode_recurrent")]]
void qwen4_decode_recurrent(Index workload_count, Index span_count,
                            Index layer, Offset state_origin,
                            [[loom::launch]] Bytes parameters, Bytes span,
                            Bytes input, Bytes rows, Bytes arena, Bytes output,
                            Bytes capture);

[[loom::command_program, loom::symbol("qwen4_commit_gdn")]]
void qwen4_commit_gdn(Index layer, Index ordinal, [[loom::launch]] Bytes parameters,
                      Bytes capture, Bytes replay, Bytes rows, Bytes state);

#endif  // QWEN4_LOOM_RECURRENT_H_
