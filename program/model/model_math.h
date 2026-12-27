// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared numeric carrier types and cross-component helper declarations.

#ifndef QWEN4_LOOM_MODEL_MATH_H_
#define QWEN4_LOOM_MODEL_MATH_H_

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

[[loom::readonly, loom::symbol("qwen4_fp8_block_scale")]] float
qwen4_fp8_block_scale(ConstBytes weight, Offset record_origin,
                      Index out_block, Index in_block, Index in_blocks);

// Shared carrier aliases live in model.h; this header retains the historical
// include point for translation units that include model_math.h only.

#endif  // QWEN4_LOOM_MODEL_MATH_H_
