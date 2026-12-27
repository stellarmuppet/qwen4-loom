// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen4 Per-Layer Embedding (PLE) configuration, template families,
// and capture layout declarations.

#ifndef QWEN4_LOOM_MODEL_PLE_H_
#define QWEN4_LOOM_MODEL_PLE_H_

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>

#include <stdfloat>

#include "model.h"

using PleBytes = loom::type::buffer<unsigned char>;
using PleBFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using PleBFloat32 = std::bfloat16_t __attribute__((ext_vector_type(32)));
using PleMatrix4 = loom::type::vector<loom::type::shape<4, 4>, float>;

struct PleCaptureLayout {
  Offset transition;
  Offset ple;
  Offset keys;
  Offset ids;
  Offset total;
};

// --- Checkpoint hash constants (preview config.loom/ple_hash.loom) --------

[[loom::config("flash_next.ple.eos"),
  loom::where(loom::predicate::range(0, 248319))]]
extern const int flash_next_ple_eos;

[[loom::config("flash_next.ple.multiplier_0"),
  loom::where(loom::predicate::range(1LL, 37143239288394LL))]]
extern const long long flash_next_ple_multiplier_0;
[[loom::config("flash_next.ple.multiplier_1"),
  loom::where(loom::predicate::range(1LL, 37143239288394LL))]]
extern const long long flash_next_ple_multiplier_1;
[[loom::config("flash_next.ple.multiplier_2"),
  loom::where(loom::predicate::range(1LL, 37143239288394LL))]]
extern const long long flash_next_ple_multiplier_2;

#define QWEN4_PLE_PRIME_CONFIG(N, PRIME, OFFSET)                          \
  [[loom::config("flash_next.ple.prime_" #N),                            \
    loom::where(loom::predicate::range(1LL, 320001536LL))]]                \
  extern const long long flash_next_ple_prime_##N;                       \
  [[loom::config("flash_next.ple.offset_" #N),                           \
    loom::where(loom::predicate::range(0, 320001535))]]                  \
  extern const int flash_next_ple_offset_##N;

QWEN4_PLE_PRIME_CONFIG(0, 10000019, 0)
QWEN4_PLE_PRIME_CONFIG(1, 10000079, 10000019)
QWEN4_PLE_PRIME_CONFIG(2, 10000103, 20000098)
QWEN4_PLE_PRIME_CONFIG(3, 10000121, 30000201)
QWEN4_PLE_PRIME_CONFIG(4, 10000139, 40000322)
QWEN4_PLE_PRIME_CONFIG(5, 10000141, 50000461)
QWEN4_PLE_PRIME_CONFIG(6, 10000169, 60000602)
QWEN4_PLE_PRIME_CONFIG(7, 10000189, 70000771)
QWEN4_PLE_PRIME_CONFIG(8, 10000223, 80000960)
QWEN4_PLE_PRIME_CONFIG(9, 10000229, 90001183)
QWEN4_PLE_PRIME_CONFIG(10, 10000247, 100001412)
QWEN4_PLE_PRIME_CONFIG(11, 10000253, 110001659)
QWEN4_PLE_PRIME_CONFIG(12, 10000261, 120001912)
QWEN4_PLE_PRIME_CONFIG(13, 10000271, 130002173)
QWEN4_PLE_PRIME_CONFIG(14, 10000303, 140002444)
QWEN4_PLE_PRIME_CONFIG(15, 10000339, 150002747)
#undef QWEN4_PLE_PRIME_CONFIG

// --- Model template families ---------------------------------------------

[[loom::pure]]
[[loom::symbol("qwen_sparse.capture_layout")]]
PleCaptureLayout qwen_capture_layout();

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_sparse.ple.decode")
PleBFloat32 qwen_ple_decode(PleBytes weight, Offset block_origin);

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_sparse.ple.taps")
PleMatrix4 qwen_ple_taps(loom::type::buffer<const std::bfloat16_t> weight, Index channel);

// --- Cross-module layout providers ------------------------------

[[loom::pure]] [[loom::symbol("qwen_sparse.ple.request_layout")]]
PleRequestLayout qwen4_ple_request_layout(Index tokens);

struct PleCacheDimensions {
  Index capacity;
  Index ways;
};

[[loom::pure]] [[loom::symbol("qwen_sparse.ple.cache_dimensions")]]
PleCacheDimensions qwen4_ple_cache_dimensions();


#endif  // QWEN4_LOOM_MODEL_PLE_H_
