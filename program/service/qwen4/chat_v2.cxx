// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 text-v2 service ABI wrappers.

#include "../service.h"

PrepareInputResult prepare_input_qwen(Bytes text, Bytes markers,
                                      long long marker_count, int format,
                                      int boundary, long long capacity);
ChatBeginResult chat_begin_qwen(Bytes request, Bytes tools);
ChatMessageResult chat_message_qwen(
    Bytes raw, Bytes role, Bytes content, Bytes parts, Bytes frames,
    Bytes reasoning, Bytes calls, long long state, long long ordinal,
    long long fields, long long part_count);
ChatEndResult chat_end_qwen(long long state);
OutputNextResult output_next_qwen(Bytes response, long long previous,
                                  long long state, int phase, Bytes controls);
Bytes parse_tools_export(Bytes schemas, Bytes response, Bytes controls,
                         long long truncated, long long base);
RenderToolResult render_tool_qwen(Bytes name, Bytes raw_arguments,
                                  long long ordinal);
CompleteTextResult complete_text_export(
    Bytes prompt, Bytes response, Bytes content, Bytes reasoning, Bytes tools,
    long long initial_state, long long final_state);
ReasoningResult chat_reasoning_qwen();
ImageLimitsResult chat_image_limits_qwen();

PrepareInputResult text_prepare_input_v2(Bytes text, Bytes markers,
                                         long long marker_count, int format,
                                         int boundary, long long capacity) {
  return prepare_input_qwen(text, markers, marker_count, format, boundary,
                            capacity);
}

ChatBeginResult text_chat_begin_v2(Bytes request, Bytes tools) {
  return chat_begin_qwen(request, tools);
}

ChatMessageResult text_chat_message_v2(
    Bytes raw, Bytes role, Bytes content, Bytes parts, Bytes frames,
    Bytes reasoning, Bytes calls, long long state, long long ordinal,
    long long fields, long long part_count) {
  return chat_message_qwen(raw, role, content, parts, frames, reasoning, calls,
                           state, ordinal, fields, part_count);
}

ChatEndResult text_chat_end_v2(long long state) {
  return chat_end_qwen(state);
}

OutputNextResult text_output_next_v2(Bytes response, long long previous,
                                     long long state, int phase,
                                     Bytes controls) {
  return output_next_qwen(response, previous, state, phase, controls);
}

Bytes text_parse_tools_v2(Bytes schemas, Bytes response, Bytes controls,
                          long long truncated, long long base) {
  return parse_tools_export(schemas, response, controls, truncated, base);
}

CompleteTextResult text_complete_text_v2(
    Bytes prompt, Bytes response, Bytes content, Bytes reasoning, Bytes tools,
    long long initial_state, long long final_state) {
  return complete_text_export(prompt, response, content, reasoning, tools,
                              initial_state, final_state);
}

RenderToolResult text_render_tool_v2(Bytes name, Bytes raw_arguments,
                                     long long ordinal) {
  return render_tool_qwen(name, raw_arguments, ordinal);
}

ReasoningResult text_chat_reasoning_v2() { return chat_reasoning_qwen(); }

ImageLimitsResult text_chat_image_limits_v2() { return chat_image_limits_qwen(); }
