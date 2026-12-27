// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// DFlash2 draft configuration providers and pure geometry helpers. Matches the
// archived preview program/model/Qwen/Qwen4-35B-A3B/program/config.loom and
// program/text/dflash/vocabulary.loom (MIT).

#include "model.h"

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen4_draft_geometry)
QwenDraftGeometry qwen4_draft_geometry_provider() {
  return {Index{2048}, Index{16}, Index{2}, 248077, true};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen4_draft_features)
QwenDraftFeatures qwen4_draft_features_provider() {
  return {Index{20}, Index{4}, false};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen4_draft_rotary_step)
float qwen4_draft_rotary_step_provider() {
  return -0.25184524454622376f;
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen4_draft_leading)
Index qwen4_draft_leading_provider() { return qwen4_draft_leading_tokens; }

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen4_draft_uses_dflash)
bool qwen4_draft_uses_dflash_provider() { return true; }

[[loom::pure, loom::inline, loom::symbol("dflash_domain")]]
QwenDraftDomain qwen4_draft_domain() {
  Index leading = qwen4_draft_leading_tokens;
  Index valid_suffix{33};
  Index storage_suffix{276};
  Index columns = leading + valid_suffix;
  Index stride = leading + storage_suffix;
  Index tile{4096};
  Index rounding{4095};
  Index partitions = (columns + rounding) / tile;
  return {columns, stride, partitions};
}

[[loom::pure, loom::inline, loom::symbol("dflash_token_id")]]
Index qwen4_draft_token_id(Index column) {
  Index leading = qwen4_draft_leading_tokens;
  Index first_special{248044};
  Index skip = first_special - leading;
  bool special = loom::index::uge(column, leading);
  return special ? column + skip : column;
}

[[loom::pure, loom::inline, loom::symbol("dflash.matrix")]]
QwenDraftMatrix qwen4_draft_matrix(Index inputs, Index outputs) {
  bool q8 = dflash_linear_q8;
  Index groups = inputs / Index{32};
  Index stride = q8 ? Index{34} : Index{64};
  Index k = q8 ? inputs : Index{0};
  return {k, outputs * groups * stride};
}
