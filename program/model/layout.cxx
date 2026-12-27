// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 model geometry helpers.

#include "model.h"

QwenLayers qwen_layers() {
  auto stack = loom::template_apply<qwen_stack>();
  return {stack.groups * Index{4}, stack.groups};
}
