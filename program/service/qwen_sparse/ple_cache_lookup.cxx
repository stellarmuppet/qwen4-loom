// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// PLE cached row lookup and BF16 activation expansion.
// Translated from the Qwen4 preview program/text/qwen_sparse/
// ple_cache_lookup.loom (Copyright 2026 AMD ROCm Software, MIT).

#include <loomcxx/numeric.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>

#include "../service.h"
#include "../../model/ple.h"
#include "../../../motif/cache/cache.h"

[[loom::symbol("qwen4_ple_lookup_stream_body")]]
void qwen4_ple_lookup_stream_body(Bytes span_arg, Bytes weight_arg,
                                  Bytes output_arg) {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes weight = loom::buffer::assume::noalias(weight_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  Index token_capacity = flash_next_token_count;
  Index end = read_epoch_token_count(span, token_capacity);
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index c0{0};
  Index c1{1};
  Index heads{16};
  Index width{32};
  Index channels = hidden / heads;
  Index parts = channels / width;
  Index first_token = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index token_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index last_token = token_capacity - c1;
  Index last_head = heads - c1;
  Index last_part = parts - c1;
  for (Index token = first_token; token < end; token = token + token_stride) {
    loom::assume(loom::predicate::range(token, 0, last_token));
    Offset origin{0};
    auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
    auto output_view = loom::buffer::view<loom::type::dynamic, 16,
                                          loom::type::dynamic>(
        output_bf16, origin, loom::type::indices{token_capacity, channels});
    Index packet = qwen38_packet_capacity;
    PleCacheLayout layout = qwen_ple_cache_layout_shared(packet);
    Offset mapping_origin = layout.mapping;
    Offset payload_origin = layout.payload;
    auto weight_i32 = loom::buffer::cast<int>(weight);
    auto indices = loom::buffer::view<loom::type::dynamic, 16>(
        weight_i32, mapping_origin, loom::type::indices{packet});
    loom::assume(loom::predicate::lt(token, packet));
    PleCacheDimensions dims_cache = qwen4_ple_cache_dimensions();
    Index resident_slots = dims_cache.capacity;
    Index spill_slots = token_capacity * heads;
    Index slot_limit = resident_slots + spill_slots;
    QwenPleRow row = loom::template_apply<qwen_ple_row>();
    Offset row_bytes = row.row_bytes;
    Index row_width = loom::index::cast(row_bytes);
    Index block_width = row_width / parts;
    Offset block_bytes = loom::offset::cast(block_width);
    for (Index head = c0; head <= last_head; head = head + c1) {
      int entry = loom::view::load(indices, token, head);
      Index id_value = file_row_slot(entry);
      loom::assume(loom::predicate::ge(id_value, 0) &&
                   loom::predicate::lt(id_value, slot_limit));
      Index id = id_value;
      Offset relative_row_origin = loom::index::scale(id, row_bytes);
      Offset row_origin = payload_origin + relative_row_origin;
      for (Index block = c0; block <= last_part; block = block + c1) {
        Index channel = block * width;
        Offset block_delta = loom::index::scale(block, block_bytes);
        Offset block_origin = row_origin + block_delta;
        PleBFloat32 packed =
            loom::template_apply<qwen_ple_decode>(weight, block_origin);
        loom::vector::store(packed, output_view,
                            loom::type::indices{token, head, channel});
      }
    }
  }
}

static loom::kernel::configuration configure_ple_lookup_stream() {
  Index tokens = flash_next_token_count;
  Index groups = loom::index::min(tokens, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_lookup_stream),
  loom::symbol("flash_next_ple_lookup_stream")]]
void flash_next_ple_lookup_stream(Bytes span_arg, Bytes weight_arg,
                                  Bytes output_arg) {
  qwen4_ple_lookup_stream_body(span_arg, weight_arg, output_arg);
}
