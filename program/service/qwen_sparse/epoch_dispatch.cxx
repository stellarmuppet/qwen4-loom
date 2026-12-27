// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Recorded-target dispatch with PLE request/prefix ordering for Qwen4.
// Adapted from the Qwen4 preview program/text/qwen_sparse/ple_control.loom
// (Copyright 2026 AMD ROCm Software, MIT).

#include "../service.h"

struct [[loom::import("hal", "fence")]] HalFence;
using HalFencePtr = loom::ptr<HalFence>;
using HalFenceRef = loom::ref<HalFence>;
using HalBufferRef = loom::ref<HalBuffer>;

struct ControlContextValue {
  long long packet_capacity;
  Offset provider_origin;
};

[[loom::symbol("qwen38.control_context")]] ControlContextValue control_context(
    Bytes state);
[[loom::symbol("flash_next_direct_prefix")]] int flash_next_direct_prefix(
    Bytes state, Offset provider_origin, bool mixed, int suffix);
[[loom::symbol("qwen_sparse.ple.request_layout")]] PleRequestLayout
ple_request_layout(Index tokens);

LOOM_TEMPLATE_DECL("qwen_sparse.ple.read")
HalFenceRef qwen_sparse_ple_read(int source, HalBufferPtr residual,
                                 long long payload_offset,
                                 long long payload_length, HalFencePtr wait,
                                 HalBufferPtr requests, long long records_offset,
                                 long long records_length);

[[loom::import("storage", "buffer")]] HalBufferRef request_storage(int ordinal);
[[loom::import("storage", "fill")]] long long fill_storage(
    HalBufferPtr target, long long offset, long long length, int pattern);
[[loom::import("runner")]] long long execute_6(
    int stage, HalBufferPtr b0, HalBufferPtr b1, HalBufferPtr b2,
    HalBufferPtr b3, HalBufferPtr b4, HalBufferPtr b5);
[[loom::import("runner")]] long long execute_7(
    int stage, HalBufferPtr b0, HalBufferPtr b1, HalBufferPtr b2,
    HalBufferPtr b3, HalBufferPtr b4, HalBufferPtr b5, HalBufferPtr b6);
[[loom::import("runner")]] HalFenceRef fence(long long work);
[[loom::import("runner")]] void join(HalFencePtr ready);

LOOM_TEMPLATE_DEF(epoch_target)
long long qwen4_epoch_dispatch(
    Bytes control_state, bool verify, bool mixed, int target_stage,
    int verify_stage, HalBufferPtr residual, HalBufferPtr metadata,
    HalBufferPtr origins, HalBufferPtr state, HalBufferPtr tokens,
    HalBufferPtr outputs, HalBufferPtr committed, HalBufferPtr results) {
  ControlContextValue context_value = control_context(control_state);
  long long packet_word = context_value.packet_capacity;
  loom::assume(loom::predicate::range(packet_word, 2, 32768LL));
  Index packet = loom::index::cast(packet_word);
  Offset provider_origin = context_value.provider_origin;
  auto state_i32 = loom::buffer::cast<int>(control_state);
  auto provider = loom::buffer::view<8>(state_i32, provider_origin, {});
  int ordinary_requests = loom::view::load(provider, Index{0});
  int mixed_requests = loom::view::load(provider, Index{2});
  int source = loom::view::load(provider, Index{4});
  int ordinal = loom::view::load(provider, Index{5});
  int initialized = loom::view::load(provider, Index{6});
  int request_stage = mixed ? mixed_requests : ordinary_requests;

  PleCacheLayout cache = qwen_ple_cache_layout_shared(packet);
  long long payload_offset = loom::offset::cast<long long>(cache.payload);
  Offset payload_extent = cache.mapping - cache.payload;
  long long payload_length = loom::offset::cast<long long>(payload_extent);
  bool fresh = initialized == 0;
  if (fresh) {
    // Initialize only header/directory, never resident/spill payload or the
    // activation prefix. Growth preserves this fixed root and provider state.
    long long clear_origin = loom::offset::cast<long long>(cache.header);
    Offset clear_extent = cache.payload - cache.header;
    long long clear_length = loom::offset::cast<long long>(clear_extent);
    long long cleared =
        fill_storage(residual, clear_origin, clear_length, 0);
    (void)cleared;
    QwenExpertStorage storage =
        loom::template_apply<qwen_expert_storage>(packet);
    Offset clear = storage.directory_bytes;
    bool cache_experts = clear != Offset{0};
    if (cache_experts) {
      long long begin = loom::offset::cast<long long>(cache.total);
      long long length = loom::offset::cast<long long>(clear);
      long long initialized_experts =
          fill_storage(residual, begin, length, 0);
      (void)initialized_experts;
    }
    loom::view::store(1, provider, Index{6});
  }

  HalBufferRef requests = request_storage(ordinal);
  HalBufferPtr request_pointer = requests.get();
  long long produced_work =
      execute_6(request_stage, residual, metadata, origins, state, tokens,
                request_pointer);
  HalFenceRef produced = fence(produced_work);
  HalFencePtr wait = produced.get();
  PleRequestLayout requests_layout = ple_request_layout(packet);
  Offset records_extent = requests_layout.total - requests_layout.records;
  long long records_offset =
      loom::offset::cast<long long>(requests_layout.records);
  long long records_length = loom::offset::cast<long long>(records_extent);
  HalFenceRef ready = loom::template_apply<qwen_sparse_ple_read>(
      source, residual, payload_offset, payload_length, wait, request_pointer,
      records_offset, records_length);
  produced.reset();
  requests.reset();
  HalFencePtr ready_pointer = ready.get();

  long long completion;
  if (verify) {
    // Verification owns capture, the complete target, and accepted replay.
    join(ready_pointer);
    completion = execute_7(verify_stage, residual, metadata, origins, state,
                           tokens, committed, results);
  } else {
    int prefix_stage = flash_next_direct_prefix(
        control_state, provider_origin, mixed, target_stage);
    long long prefix = execute_6(prefix_stage, residual, metadata, origins,
                                 state, tokens, outputs);
    (void)prefix;
    join(ready_pointer);
    completion = execute_6(target_stage, residual, metadata, origins, state,
                           tokens, outputs);
  }
  ready.reset();
  return completion;
}
