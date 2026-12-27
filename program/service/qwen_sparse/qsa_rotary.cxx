// Ported from the Qwen4 Loom preview program/text/qwen_sparse/qsa_rotary.loom
// (Copyright 2026 AMD ROCm Software). SPDX-License-Identifier: MIT
//
// Partial NeoX rotary coefficients (theta=10,000,000) with split high/low turn
// table and grouped M-RoPE coordinate selection.

#include "../service.h"

#include "../../../motif/attention/qsa/qsa.h"

#include <loomcxx/vector.h>

namespace {

using Float2 = float __attribute__((ext_vector_type(2)));

ConstBytes qsa_rotary_turns() {
  const unsigned char* data = loom::buffer::constant<16>(
      "\203\371\042\076\210\234\334\061\122\370\304\075\240\207\136\260"
      "\170\016\156\075\201\052\156\057\120\333\017\075\255\225\306\060"
      "\072\335\255\074\224\237\274\257\207\041\122\074\206\177\333\057"
      "\171\366\375\073\057\102\162\257\003\170\231\073\336\124\136\257"
      "\065\173\071\073\370\206\346\256\334\053\340\072\117\155\027\255"
      "\107\167\207\072\127\155\044\256\037\271\043\072\131\122\324\055"
      "\346\337\305\071\040\315\360\254\132\046\157\071\137\016\365\053"
      "\162\204\020\071\042\325\205\054\243\251\256\070\040\126\040\054"
      "\224\030\123\070\363\174\366\053\016\041\377\067\344\273\247\051"
      "\161\054\232\067\044\220\165\053\107\125\072\067\067\366\343\252"
      "\153\063\341\066\000\126\253\251\213\026\210\066\233\126\125\051"
      "\235\171\044\066\330\041\247\251\212\310\306\065\336\104\104\250"
      "\205\077\160\065\150\155\165\050\133\056\021\065\173\307\204\246"
      "\375\166\257\064\272\041\215\047\304\020\124\064\352\117\003\245"
      "\201\046\000\064\251\256\231\047\265\341\232\063\367\071\161\247"
      "\131\060\073\063\252\003\141\245\060\074\342\062\103\143\112\246");
  return loom::buffer::root(data);
}

}  // namespace

QsaRotaryCoefficients qsa_rotary_coefficients(Index position, Index pair_arg) {
  Index pair = pair_arg;
  loom::assume(loom::predicate::range(pair, 0, 31));
  ConstBytes table = qsa_rotary_turns();
  auto table_f32 = loom::buffer::cast<const float>(table);
  Offset origin{0};
  auto coefficients =
      loom::buffer::view<32, 2>(table_f32, origin, {});
  Float2 packed = loom::vector::load<Float2>(
      coefficients, loom::type::indices{pair, Index{0}});
  float high = packed[0];
  float low = packed[1];
  int position_i32 = loom::index::cast<int>(position);
  float position_f32 = static_cast<float>(static_cast<unsigned int>(position_i32));
  float product = position_f32 * high;
  float negative_product = -product;
  float product_error =
      loom::scalar::fmaf(position_f32, high, negative_product);
  float correction = loom::scalar::fmaf(position_f32, low, product_error);
  float whole = loom::scalar::floorf(product);
  float fraction = product - whole;
  float turns = fraction + correction;
  float sine = loom::scalar::approximate::sinturnsf(turns);
  float cosine = loom::scalar::approximate::costurnsf(turns);
  std::bfloat16_t sine_packed = static_cast<std::bfloat16_t>(sine);
  std::bfloat16_t cosine_packed = static_cast<std::bfloat16_t>(cosine);
  return {sine_packed, cosine_packed};
}

Index qsa_group_coordinate(Index mixed, bool remapped, Index source_capacity,
                           Index origin_capacity, Offset coordinate_origin,
                           Index logical, Index first, Index source_first,
                           Index begin, Index row, Index axis_arg, Bytes inputs,
                           Bytes origins, Bytes rows, Bytes arena) {
  Index axis = axis_arg;
  loom::assume(loom::predicate::range(axis, 0, 2));
  bool prior = loom::index::ult(logical, first);
  Index coordinate{0};
  if (prior) {
    QsaRowState state = qsa_flash_next_row_state(rows, row, first,
                                                 coordinate_origin);
    Offset origin{0};
    auto arena_i32 = loom::buffer::cast<int>(arena);
    auto retained = loom::buffer::view<4>(arena_i32, state.reader, {});
    int word = loom::view::load(retained, axis);
    coordinate = loom::index::cast(word);
  } else {
    Index relative = logical - first;
    Index linear = source_first + relative;
    coordinate = qsa_flash_next_input_coordinate(
        mixed, remapped, source_capacity, origin_capacity, begin, relative,
        linear, axis, inputs, origins);
  }
  return coordinate;
}
