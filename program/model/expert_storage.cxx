// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 native FP8 routed-expert storage geometry and MRU cache extent.
// Records are copied verbatim from the checkpoint: 1,048,576 bytes of E4M3FN
// codes followed by 64 F32 block scales (256 bytes) = 1,048,832 bytes.

#include "model.h"

// A cohort can touch at most one slot per key, even with repeated routes.
// Every demanded key beyond the retained quota needs one temporary slot.
[[loom::pure, loom::inline]] Index expert_cache_overflow(Index keys,
                                                          Index retained,
                                                          Index max_routes) {
  Index active = loom::index::min(keys, max_routes);
  Index capacity = loom::index::max(retained, active);
  return capacity - retained;
}

struct ExpertCacheExtent {
  Offset stride;
  Offset directories;
  Index slots;
};

// Return the directory stride, all directory bytes, and the number of
// physical slots. Each bank needs slots times its own packed stride.
[[loom::pure, loom::inline]] ExpertCacheExtent
expert_cache_extent(Index keys, Index layers, Index retained, Index max_routes) {
  Index zero = Index{0};
  Index extra = expert_cache_overflow(keys, retained, max_routes);
  bool enabled = layers != zero;
  Index overflow = enabled ? extra : zero;
  Index slots = loom::index::madd(layers, retained, overflow);
  Index granule = Index{32};
  Offset alignment = Offset{256};
  Index rounded = keys + granule;
  Index blocks = rounded / granule;
  Offset stride = loom::index::scale(blocks, alignment);
  Offset directories = loom::index::scale(layers, stride);
  return {stride, directories, slots};
}

[[loom::pure, loom::inline]] Offset qwen_expert_extent() {
  return Offset{Qwen4ExpertRecordBytes};
}

[[loom::pure, loom::inline]] QwenExpertLayout
qwen_expert_layout(Index layer) {
  (void)layer;
  // Native only: format 0, gate/up and down share the 1,048,832-byte extent.
  return {Index{0}, Index{0}, Index{Qwen4ExpertRecordBytes},
          Index{Qwen4ExpertRecordBytes}};
}

// Return directory stride/bytes, per-projection bank bytes (all layers), and
// the combined expert-cache extent (directories + gate/up/down banks).
[[loom::pure, loom::inline]] QwenCacheExtent qwen_cache_extent(Index host,
                                                               Index retained) {
  auto zero = Index{0};
  auto active = retained != zero;
  auto layers = active ? host : zero;
  auto extent = expert_cache_extent(Index{QwenExpertsCount}, layers, retained,
                                    zero);
  auto bank = loom::index::scale(extent.slots, qwen_expert_extent());
  auto payload = loom::index::scale(Index{3}, bank);
  return {layers, extent.stride, extent.directories, bank,
          extent.directories + payload};
}
