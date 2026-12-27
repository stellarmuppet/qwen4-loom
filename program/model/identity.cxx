// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Model identity exposed to the text service.

#include <loomcxx/buffer.h>

extern const char qwen4_model_name[19] = {
    'Q', 'w', 'e', 'n', '/', 'Q', 'w', 'e', 'n', '4',
    '-', '3', '5', 'B', '-', 'A', '3', 'B', 0};

loom::type::buffer<const char> text_model_name_v2() {
  return loom::buffer::root(qwen4_model_name);
}
