// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Native coefficient preparation: fold centered norm (1 + gamma) and decay
// (-exp(A_log)) once, or widen ordinary BF16 coefficients exactly to F32.
// Portions adapted from the Qwen4 Loom preview prepare recipe
// (Copyright 2026 AMD ROCm Software, MIT).

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/command.h>
#include <loomcxx/kernel.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

#include <stdfloat>

static LOOM_INLINE float qwen4_fold_coefficient(float x, bool is_norm,
                                                bool is_decay) {
  if (is_decay) {
    return -loom::scalar::expf(x);
  }
  float biased = x + 1.0f;
  return is_norm ? biased : x;
}

[[loom::kernel, loom::workgroup_count(32, 1, 1),
  loom::workgroup_size(1, 1, 1),
  loom::symbol("qwen4_widen_coefficients")]]
void qwen4_widen_coefficients(loom::type::buffer<int> input,
                              loom::type::buffer<float> output) {
  Offset origin{0};
  Offset payload{8};
  auto header = loom::buffer::view<2>(input, {});
  int size = loom::view::load(header, Index{0});
  int kind = loom::view::load(header, Index{1});
  Index elements = loom::index::cast(size);
  loom::assume(loom::predicate::range(elements, 1, 524288));
  auto input_bf16 = loom::buffer::cast<std::bfloat16_t>(input);
  auto source = loom::buffer::view<loom::type::dynamic>(
      input_bf16, payload, loom::type::indices{elements});
  auto target = loom::buffer::view<loom::type::dynamic>(
      output, origin, loom::type::indices{elements});
  bool is_norm = kind == 1;
  bool is_decay = kind == 2;
  Index global = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index i = global; i < elements; i = i + stride) {
    auto input_value = loom::view::load(source, i);
    float x = static_cast<float>(input_value);
    float y = qwen4_fold_coefficient(x, is_norm, is_decay);
    loom::view::store(y, target, i);
  }
}

[[loom::command_program, loom::symbol("qwen4_widen")]]
void qwen4_widen_command([[loom::launch]] loom::type::buffer<float> output,
                         loom::type::buffer<int> input) {
  loom::kernel::launch<qwen4_widen_coefficients>(input, output);
}
