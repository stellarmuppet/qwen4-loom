// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Native E4M3FN block-scaled expert record geometry and decode helpers.
// Each routed expert projection is one 1,048,832-byte record: 1,048,576
// E4M3FN codes (row-major [outputs][inputs]) followed by 64 F32 128x128
// block multipliers (row-major [outputs/128][inputs/128]).

#include "../../program/model/model_math.h"

struct FloatingExpertExtent {
  Offset codes;
  Offset scales;
  Offset stride;
};

// Keep the preview symbol and multi-result layout for callers that resolve
// the record extent directly. Native FP8 uses the block-scaled geometry;
// the non-FP8 branch remains the BF16 record extent for completeness.
[[loom::pure, loom::inline, loom::symbol("linear_floating_expert_extent")]]
FloatingExpertExtent linear_floating_expert_extent(bool fp8, Index inputs,
                                                    Index outputs) {
  loom::assume(loom::predicate::range(inputs, 0, 2147483647));
  loom::assume(loom::predicate::range(outputs, 0, 2147483647));
  Index elements = inputs * outputs;
  Offset codes = Offset{0};
  Offset scales = Offset{0};
  Offset stride = Offset{0};
  if (fp8) {
    Index tile = Index{16384};
    Index count = elements / tile;
    Offset c4 = Offset{4};
    Offset group = Offset{16};
    Offset c2 = Offset{2};
    (void)c2;
    codes = loom::offset::cast(elements);
    scales = loom::index::scale(count, c4);
    Index groups = (count + Index{3}) / Index{4};
    Offset padded = loom::index::scale(groups, group);
    stride = codes + padded;
  } else {
    Offset c2 = Offset{2};
    codes = loom::index::scale(elements, c2);
    scales = Offset{0};
    stride = codes;
  }
  return {codes, scales, stride};
}

// One F32 multiplier from the native record's scale plane.
[[loom::readonly, loom::inline, loom::symbol("qwen4_fp8_block_scale")]]
float qwen4_fp8_block_scale(ConstBytes weight, Offset record_origin,
                            Index out_block, Index in_block,
                            Index in_blocks) {
  Offset scale_origin = record_origin + Offset{Qwen4ExpertCodesBytes};
  Index ordinal = out_block * in_blocks + in_block;
  Offset relative = loom::index::scale(ordinal, Offset{4});
  Offset origin = scale_origin + relative;
  auto scale_f32 = loom::buffer::cast<const float>(weight);
  auto view = loom::buffer::view<1>(scale_f32, origin, {});
  return loom::view::load(view, Index{0});
}

// Convert four adjacent E4M3FN codes to F32. Every finite E4M3FN value is
// exactly representable in BF16 and then in F32.
[[loom::inline, loom::symbol("qwen4_fp8_codes4_to_f32")]]
Float4 qwen4_fp8_codes4_to_f32(ConstBytes weight, Offset codes_origin,
                               Index row, Index column, Index width,
                               Index rows) {
  auto codes = loom::buffer::cast<const loom::type::float8_e4m3fn_t>(weight);
  auto matrix = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      codes, codes_origin, loom::type::indices{rows, width});
  F8x4 packed =
      loom::vector::load<F8x4>(matrix, loom::type::indices{row, column});
  Float4 values = loom::convert<Float4>(packed);
  return values;
}
