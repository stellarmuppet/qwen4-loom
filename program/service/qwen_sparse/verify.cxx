// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Target-authoritative speculative verification, accepted-prefix publication,
// retained-state commit, and continuation dispatch. Ported from the archived
// preview program/text/qwen_sparse/verify.loom, replay.loom, and
// kernel/sequence/qwen3_8/accept.loom (Copyright 2026 AMD ROCm Software, MIT).

#include "../service.h"
#include "../../../motif/attention/qsa/qsa.h"

[[loom::command_program, loom::symbol("qwen4_commit_gdn")]]
void qwen4_commit_gdn(Index layer, Index ordinal,
                      [[loom::launch]] Bytes parameters, Bytes capture,
                      Bytes replay, Bytes rows, Bytes state);

#include <loomcxx/command.h>
#include <loomcxx/scalar.h>

// --- External service helpers defined in other translation units ----------

[[loom::symbol("flash_next_capture_ids_apply")]]
void flash_next_capture_ids_apply(Bytes epoch, Bytes input, Bytes capture,
                                  Offset capture_origin);

[[loom::symbol("flash_next_commit_ple_history_apply")]]
void flash_next_commit_ple_history_apply(Offset history_origin,
                                         Offset capture_origin, Bytes epoch,
                                         Bytes rows, Bytes capture,
                                         Bytes arena);

[[loom::symbol("qwen4_ple_publish_history_commit_at")]]
void qwen4_ple_publish_history_commit_at(Offset history_origin, Bytes span,
                                         Bytes origins, Bytes capture,
                                         Offset ids_origin, Bytes arena);

[[loom::command_program, loom::symbol("flash_next_body_range")]]
void flash_next_body_range_command(bool outputs_only, Index begin_layer,
                                   Index end_layer, bool stream,
                                   [[loom::launch]] Bytes parameters,
                                   Bytes cold, Bytes residual, Bytes epoch,
                                   Bytes rows, Bytes state,
                                   Bytes input_tokens, Bytes capture);

[[loom::command_program, loom::symbol("qwen38_accept_spans_command")]]
void qwen38_accept_spans_command(Index mixed_inputs, Index width,
                                 Index token_capacity, Index packet_capacity,
                                 bool compact, [[loom::launch]] Bytes epoch,
                                 Bytes inputs, Bytes predictions,
                                 Bytes committed, Bytes replay,
                                 Bytes results);

// --- Verification capture ID proxy ----------------------------------------

static loom::kernel::configuration configure_capture_ids_proxy() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_capture_ids_proxy),
  loom::symbol("flash_next_capture_ids_verify")]]
void flash_next_capture_ids_verify(Bytes epoch, Bytes input, Bytes capture,
                                   Offset capture_origin) {
  flash_next_capture_ids_apply(epoch, input, capture, capture_origin);
}

// --- PLE history commit proxies -------------------------------------------

static loom::kernel::configuration configure_commit_ple_proxy() {
  QwenDimensions dims = qwen_dimensions();
  Index groups = dims.hidden / Index{128};
  Index span_capacity = flash_next_span_capacity;
  Index spans = loom::index::min(span_capacity, Index{16});
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(spans), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_commit_ple_proxy),
  loom::symbol("flash_next_commit_ple_history_verify")]]
void flash_next_commit_ple_history_verify(Offset history_origin,
                                          Offset capture_origin, Bytes epoch,
                                          Bytes rows, Bytes capture,
                                          Bytes arena) {
  flash_next_commit_ple_history_apply(history_origin, capture_origin, epoch,
                                      rows, capture, arena);
}

static loom::kernel::configuration configure_publish_ple_proxy() {
  Index span_capacity = flash_next_span_capacity;
  Index spans = span_worker_count(span_capacity);
  return {{loom::index::cast<unsigned>(spans), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_publish_ple_proxy),
  loom::symbol("flash_next_ple_publish_history_commit_verify")]]
void flash_next_ple_publish_history_commit_verify(Offset history_origin,
                                                  Bytes epoch, Bytes rows,
                                                  Bytes capture,
                                                  Offset ids_origin,
                                                  Bytes arena) {
  qwen4_ple_publish_history_commit_at(history_origin, epoch, rows, capture,
                                      ids_origin, arena);
}

// --- QSA commit proxies ----------------------------------------------------

static loom::kernel::configuration configure_qsa_commit_proxy() {
  return {{1u, 1u, 1u}, {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_qsa_commit_proxy),
  loom::symbol("qsa_publish_tail_commit_verify")]]
void qsa_publish_tail_commit_verify(Offset tail_origin, Bytes epoch,
                                    Bytes rows, Bytes capture,
                                    Offset raw_origin, Bytes arena) {
  qsa_publish_tail_commit_at(tail_origin, epoch, rows, capture, raw_origin,
                             arena);
}

[[loom::kernel(configure_qsa_commit_proxy),
  loom::symbol("qsa_publish_coordinates_commit_verify")]]
void qsa_publish_coordinates_commit_verify(
    Index source_capacity, Index origin_capacity, Offset coordinate_origin,
    Bytes inputs, Bytes origins, Offset tail_origin, Bytes epoch, Bytes rows,
    Bytes capture, Offset raw_origin, Bytes arena) {
  qsa_publish_coordinates_commit_at(
      source_capacity, origin_capacity, coordinate_origin, inputs, origins,
      tail_origin, epoch, rows, capture, raw_origin, arena);
}

// --- Commit retained target state -----------------------------------------

[[loom::command_program, loom::symbol("flash_next_commit_state")]]
void flash_next_commit_state_command([[loom::launch]] Bytes parameters,
                                     Bytes prefix_parameters, Bytes capture,
                                     Bytes replay, Bytes rows, Bytes state,
                                     Bytes inputs) {
  QwenStack stack = qwen_stack();
  Index groups = stack.groups;
  Index c1{1};
  Index c2{2};
  Index c3{3};
  Index c4{4};
  // Layer zero belongs to the independent prefix domain; the remaining GDN
  // layers replay from their captured transitions.
  [[loom::unroll]] for (Index group = Index{0}; group < groups;
                        group = group + Index{1}) {
    [[loom::unroll]] for (Index local = Index{0}; local < Index{3};
                          local = local + Index{1}) {
      Index layer = group * c4 + local;
      Index ordinal = group * c3 + local;
      if (layer == Index{0}) {
        loom::command::launch<qwen4_commit_gdn>(
            layer, ordinal, prefix_parameters, capture, replay, rows, state);
      } else {
        loom::command::launch<qwen4_commit_gdn>(
            layer, ordinal, parameters, capture, replay, rows, state);
      }
    }
  }
  QsaCaptureLayout layout = qsa_sparse_capture_layout();
  QsaEndpointResult endpoint = qsa_sparse_endpoint();
  CaptureShape shape = capture_shape();
  Index capacity = shape.capacity;
  Offset ple_origin = loom::index::scale(capacity, layout.ple);
  Offset ids_origin = loom::index::scale(capacity, layout.ids);
  Offset qsa_base = loom::index::scale(capacity, layout.keys);
  Offset raw_stride{256};
  Offset qsa_bytes = loom::index::scale(capacity, raw_stride);
  Index final_ordinal = groups - c1;
  loom::kernel::launch<flash_next_ple_publish_history_commit_verify>(
      endpoint.token_history, replay, rows, capture, ids_origin, state);
  loom::kernel::launch<flash_next_commit_ple_history_verify>(
      endpoint.convolution, ple_origin, replay, rows, capture, state);
  [[loom::unroll]] for (Index ordinal = Index{0}; ordinal < groups;
                        ordinal = ordinal + Index{1}) {
    Offset raw_relative = loom::index::scale(ordinal, qsa_bytes);
    Offset raw_origin = qsa_base + raw_relative;
    Offset tail_relative = loom::index::scale(ordinal, endpoint.tail_stride);
    Offset tail_origin = endpoint.tail_base + tail_relative;
    if (ordinal == final_ordinal) {
      Index source_capacity = flash_next_token_count;
      loom::kernel::launch<qsa_publish_coordinates_commit_verify>(
          source_capacity, source_capacity, endpoint.coordinates, inputs,
          replay, tail_origin, replay, rows, capture, raw_origin, state);
    } else {
      loom::kernel::launch<qsa_publish_tail_commit_verify>(
          tail_origin, replay, rows, capture, raw_origin, state);
    }
  }
}

// --- Target verification commands -----------------------------------------

[[loom::command_program, loom::symbol("flash_next_verify_target")]]
void flash_next_verify_target_command(bool stream,
                                      [[loom::launch]] Bytes parameters,
                                      Bytes prefix_parameters, Bytes cold,
                                      Bytes residual, Bytes epoch, Bytes rows,
                                      Bytes state, Bytes input_tokens,
                                      Bytes committed, Bytes results) {
  Index mixed_inputs = runner_qwen38_mixed_inputs;
  Index tokens = flash_next_token_count;
  Index width = flash_next_verification_width;
  QsaCaptureLayout capture_layout = qsa_sparse_capture_layout();
  Offset ids_prefix = capture_layout.ids;
  Offset capture_stride = capture_layout.total;
  CaptureShape shape = capture_shape();
  Index capacity = shape.capacity;
  bool compact = shape.compact;
  Offset capture_bytes = loom::index::scale(capacity, capture_stride);
  Offset word_bytes{4};
  Offset prediction_bytes = loom::index::scale(capacity, word_bytes);
  Index packet_capacity = qwen38_packet_capacity;
  Offset header_bytes{12};
  Offset descriptor_stride{24};
  Offset descriptor_bytes = loom::index::scale(packet_capacity, descriptor_stride);
  Offset replay_bytes = header_bytes + descriptor_bytes;
  auto* capture_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(capture_bytes);
  Bytes capture = loom::buffer::root(capture_ptr);
  auto* predictions_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(prediction_bytes);
  Bytes predictions = loom::buffer::root(predictions_ptr);
  auto* replay_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(replay_bytes);
  Bytes replay = loom::buffer::root(replay_ptr);
  Offset ids_origin = loom::index::scale(capacity, ids_prefix);
  loom::kernel::launch<flash_next_capture_ids_verify>(epoch, input_tokens,
                                                      capture, ids_origin);
  bool outputs_only = false;
  Index begin = Index{0};
  QwenStack stack = qwen_stack();
  Index end = stack.groups * Index{4};
  if (stream) {
    Index split = Index{1};
    loom::command::launch<flash_next_body_range_command>(
        outputs_only, begin, split, true, prefix_parameters, cold, residual,
        epoch, rows, state, input_tokens, capture);
    loom::command::launch<flash_next_body_range_command>(
        outputs_only, split, end, true, parameters, cold, residual, epoch,
        rows, state, input_tokens, capture);
  } else {
    loom::command::launch<flash_next_body_range_command>(
        outputs_only, begin, end, false, parameters, cold, residual, epoch,
        rows, state, input_tokens, capture);
  }
  loom::template_apply<qwen4_decode_output_template>(parameters, epoch,
                                                     residual, predictions);
  loom::command::launch<qwen38_accept_spans_command>(
      mixed_inputs, width, tokens, packet_capacity, compact, epoch,
      input_tokens, predictions, committed, replay, results);
  loom::command::launch<flash_next_commit_state_command>(
      parameters, prefix_parameters, capture, replay, rows, state,
      input_tokens);
}

[[loom::command_program, loom::symbol("flash_next_verify")]]
void flash_next_verify_command([[loom::launch]] Bytes parameters,
                               Bytes residual, Bytes epoch, Bytes rows,
                               Bytes state, Bytes input_tokens,
                               Bytes committed, Bytes results) {
  bool stream = false;
  loom::command::launch<flash_next_verify_target_command>(
      stream, parameters, parameters, parameters, residual, epoch, rows,
      state, input_tokens, committed, results);
}

[[loom::command_program, loom::symbol("flash_next_verify_stream_placed")]]
void flash_next_verify_stream_placed_command(
    [[loom::launch]] Bytes parameters, Bytes prefix_parameters, Bytes cold,
    Bytes residual, Bytes epoch, Bytes rows, Bytes state, Bytes input_tokens,
    Bytes committed, Bytes results);

[[loom::command_program, loom::symbol("flash_next_verify_stream")]]
void flash_next_verify_stream_command([[loom::launch]] Bytes parameters,
                                      Bytes prefix_parameters, Bytes residual,
                                      Bytes epoch, Bytes rows, Bytes state,
                                      Bytes input_tokens, Bytes committed,
                                      Bytes results) {
  loom::command::launch<flash_next_verify_stream_placed_command>(
      parameters, prefix_parameters, parameters, residual, epoch, rows, state,
      input_tokens, committed, results);
}

[[loom::command_program, loom::symbol("flash_next_verify_stream_placed")]]
void flash_next_verify_stream_placed_command(
    [[loom::launch]] Bytes parameters, Bytes prefix_parameters, Bytes cold,
    Bytes residual, Bytes epoch, Bytes rows, Bytes state, Bytes input_tokens,
    Bytes committed, Bytes results) {
  bool stream = true;
  loom::command::launch<flash_next_verify_target_command>(
      stream, parameters, prefix_parameters, cold, residual, epoch, rows,
      state, input_tokens, committed, results);
}

