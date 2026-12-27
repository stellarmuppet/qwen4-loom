// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 Per-Layer Embedding (PLE) n-gram hashing and file-window cache
// layout. Native BF16 table: 128 shards of 1,250,028 rows x 256 bytes.
// Hash constants match the pinned contract in docs/porting-notes.md.

#include <loomcxx/command.h>
#include <loomcxx/numeric.h>
#include <loomcxx/target.h>

#include "ple.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::pure, loom::inline]]
Index qwen4_align256(Index value) {
  return ((value + Index{255}) / Index{256}) * Index{256};
}

[[loom::pure, loom::inline]]
Index qwen4_align64(Index value) {
  return ((value + Index{63}) / Index{64}) * Index{64};
}

[[loom::pure, loom::inline]]
Offset qwen4_offset(Index value) {
  loom::assume(loom::predicate::range(value, 0, 2147483647LL));
  return loom::offset::cast(value);
}

// PLE n-gram hash: unsigned remainder of the mixed 64-bit products.
[[loom::pure, loom::inline, loom::symbol("qwen4_ple_hash_row")]]
int qwen4_ple_hash_row(unsigned long long mixed, unsigned long long prime,
                       int offset) {
  unsigned long long remainder = mixed % prime;
  int value = static_cast<int>(remainder);
  return value + offset;
}

// Combine current/previous/older ids into the bigram and trigram mixed words.
[[loom::pure, loom::inline, loom::symbol("qwen4_ple_bigram")]]
unsigned long long qwen4_ple_bigram(int current, int previous) {
  unsigned long long cur = static_cast<unsigned long long>(current);
  unsigned long long prev = static_cast<unsigned long long>(previous);
  unsigned long long a = cur * 23703573157769ULL;
  unsigned long long b = prev * 20109073645365ULL;
  return a ^ b;
}

[[loom::pure, loom::inline, loom::symbol("qwen4_ple_trigram")]]
unsigned long long qwen4_ple_trigram(unsigned long long bigram, int older) {
  unsigned long long old = static_cast<unsigned long long>(older);
  return bigram ^ (old * 8052911324071ULL);
}

// One workgroup/token is enough for the scalar reference hash; the production
// path widens this over tokens. Tokens are i32 in [0, 248319], history is
// [older, newer] and updated in place to the new retained pair.
static loom::kernel::configuration configure_ple_hash(Index count) {
  (void)count;
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_hash), loom::symbol("qwen4_ple_hash")]]
void qwen4_ple_hash(Bytes tokens_arg, Bytes history_arg, Bytes rows_arg,
                    Index count_arg) {
  Bytes tokens = loom::buffer::assume::noalias(tokens_arg);
  Bytes rows = loom::buffer::assume::noalias(rows_arg);
  Index count = count_arg;
  loom::assume(loom::predicate::range(count, 1, 32768));
  auto tokens_i32 = loom::buffer::cast<int>(tokens);
  auto history_i32 = loom::buffer::cast<int>(history_arg);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  Offset origin{0};
  auto token_view = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, origin, loom::type::indices{count});
  auto history_view = loom::buffer::view<2>(history_i32, origin, {});
  auto row_view = loom::buffer::view<loom::type::dynamic, 16>(
      rows_i32, origin, loom::type::indices{count});
  int ret_older = loom::view::load(history_view, Index{0});
  int ret_newer = loom::view::load(history_view, Index{1});
  int eos = 248044;
  for (Index token = Index{0}; token < count; token = token + Index{1}) {
    loom::assume(loom::predicate::range(token, 0, 32767));
    int current = loom::view::load(token_view, token);
    loom::assume(loom::predicate::range(current, 0, Qwen4Vocab - 1));
    int previous = ret_newer;
    if (token > Index{0}) {
      previous = loom::view::load(token_view, token - Index{1});
    }
    int older = ret_older;
    if (token == Index{0}) {
      older = ret_older;
    } else if (token == Index{1}) {
      older = ret_newer;
    } else {
      older = loom::view::load(token_view, token - Index{2});
    }
    if (previous == eos) {
      older = eos;
    }
    unsigned long long bigram = qwen4_ple_bigram(current, previous);
    unsigned long long trigram = qwen4_ple_trigram(bigram, older);
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000019ULL, 0), row_view, token, Index{0});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000079ULL, 10000019), row_view, token,
        Index{1});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000103ULL, 20000098), row_view, token,
        Index{2});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000121ULL, 30000201), row_view, token,
        Index{3});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000139ULL, 40000322), row_view, token,
        Index{4});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000141ULL, 50000461), row_view, token,
        Index{5});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000169ULL, 60000602), row_view, token,
        Index{6});
    loom::view::store(
        qwen4_ple_hash_row(bigram, 10000189ULL, 70000771), row_view, token,
        Index{7});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000223ULL, 80000960), row_view, token,
        Index{8});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000229ULL, 90001183), row_view, token,
        Index{9});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000247ULL, 100001412), row_view, token,
        Index{10});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000253ULL, 110001659), row_view, token,
        Index{11});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000261ULL, 120001912), row_view, token,
        Index{12});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000271ULL, 130002173), row_view, token,
        Index{13});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000303ULL, 140002444), row_view, token,
        Index{14});
    loom::view::store(
        qwen4_ple_hash_row(trigram, 10000339ULL, 150002747), row_view, token,
        Index{15});
  }
  // Retained history after the sequence: last two tokens, or (retained newer,
  // token0) for a one-token sequence.
  if (count == Index{1}) {
    loom::view::store(ret_newer, history_view, Index{0});
    loom::view::store(loom::view::load(token_view, Index{0}), history_view,
                      Index{1});
  } else {
    loom::view::store(loom::view::load(token_view, count - Index{2}),
                      history_view, Index{0});
    loom::view::store(loom::view::load(token_view, count - Index{1}),
                      history_view, Index{1});
  }
}

// --- PLE file-window cache layout ----------------------------------------

// Layout shared by storage preparation and device consumers: prefix (optional
// residual), header (16 B: live count + generation), directory (capacity x
// i64 tags), payload (capacity + requests rows of row_bytes), mapping
// (requests x i32). Every segment is 256-byte aligned as in preview
// file_rows_layout.
[[loom::pure, loom::inline]]
PleCacheLayout qwen_ple_cache_layout_shared(Index tokens) {
  auto capacity = qwen4_ple_cache_rows;
  Index residual_bytes = tokens * Index{16384};
  Index requests = tokens * Index{16};
  Index directory_bytes = capacity * Index{8};
  Index slots = capacity + requests;
  Index payload_bytes = slots * Index{256};
  Index mapping_bytes = requests * Index{4};
  Index header = qwen4_align256(residual_bytes);
  Index directory = header + qwen4_align256(Index{16});
  Index payload = directory + qwen4_align256(directory_bytes);
  Index mapping = payload + qwen4_align256(payload_bytes);
  Index total = mapping + qwen4_align256(mapping_bytes);
  return {qwen4_offset(total), qwen4_offset(header), qwen4_offset(directory),
          qwen4_offset(payload), qwen4_offset(mapping)};
}

// A separately placed root publishes the live u64 count at zero and finite HAL
// records at a cache-line boundary (count 8 B, records requests x 64 B).
[[loom::pure, loom::inline, loom::symbol("qwen_sparse.ple.request_layout")]]
PleRequestLayout qwen4_ple_request_layout(Index tokens) {
  Index requests = tokens * Index{16};
  Index bytes = requests * Index{64};
  Index count_bytes = qwen4_align64(Index{8});
  Index records = qwen4_align64(count_bytes);
  Index total = records + qwen4_align64(bytes);
  return {qwen4_offset(total), qwen4_offset(records)};
}

// --- Pinned PLE hash config constants ------------------------------------

[[loom::config("flash_next.ple.eos"),
  loom::where(loom::predicate::range(0, 248319))]]
const int flash_next_ple_eos = 248044;

[[loom::config("flash_next.ple.multiplier_0"),
  loom::where(loom::predicate::range(1LL, 37143239288394LL))]]
const long long flash_next_ple_multiplier_0 = 23703573157769LL;
[[loom::config("flash_next.ple.multiplier_1"),
  loom::where(loom::predicate::range(1LL, 37143239288394LL))]]
const long long flash_next_ple_multiplier_1 = 20109073645365LL;
[[loom::config("flash_next.ple.multiplier_2"),
  loom::where(loom::predicate::range(1LL, 37143239288394LL))]]
const long long flash_next_ple_multiplier_2 = 8052911324071LL;

#define QWEN4_PLE_OFFSET_CONFIG(N, VALUE)                                 \
  [[loom::config("flash_next.ple.offset_" #N),                            \
    loom::where(loom::predicate::range(0, 320001535))]]                   \
  const int flash_next_ple_offset_##N = VALUE;

QWEN4_PLE_OFFSET_CONFIG(0, 0)
QWEN4_PLE_OFFSET_CONFIG(1, 10000019)
QWEN4_PLE_OFFSET_CONFIG(2, 20000098)
QWEN4_PLE_OFFSET_CONFIG(3, 30000201)
QWEN4_PLE_OFFSET_CONFIG(4, 40000322)
QWEN4_PLE_OFFSET_CONFIG(5, 50000461)
QWEN4_PLE_OFFSET_CONFIG(6, 60000602)
QWEN4_PLE_OFFSET_CONFIG(7, 70000771)
QWEN4_PLE_OFFSET_CONFIG(8, 80000960)
QWEN4_PLE_OFFSET_CONFIG(9, 90001183)
QWEN4_PLE_OFFSET_CONFIG(10, 100001412)
QWEN4_PLE_OFFSET_CONFIG(11, 110001659)
QWEN4_PLE_OFFSET_CONFIG(12, 120001912)
QWEN4_PLE_OFFSET_CONFIG(13, 130002173)
QWEN4_PLE_OFFSET_CONFIG(14, 140002444)
QWEN4_PLE_OFFSET_CONFIG(15, 150002747)
#undef QWEN4_PLE_OFFSET_CONFIG

#define QWEN4_PLE_PRIME_DEF(N, VALUE)                                     \
  [[loom::config("flash_next.ple.prime_" #N),                             \
    loom::where(loom::predicate::range(1LL, 320001536LL))]]                 \
  const long long flash_next_ple_prime_##N = VALUE;

QWEN4_PLE_PRIME_DEF(0, 10000019LL)
QWEN4_PLE_PRIME_DEF(1, 10000079LL)
QWEN4_PLE_PRIME_DEF(2, 10000103LL)
QWEN4_PLE_PRIME_DEF(3, 10000121LL)
QWEN4_PLE_PRIME_DEF(4, 10000139LL)
QWEN4_PLE_PRIME_DEF(5, 10000141LL)
QWEN4_PLE_PRIME_DEF(6, 10000169LL)
QWEN4_PLE_PRIME_DEF(7, 10000189LL)
QWEN4_PLE_PRIME_DEF(8, 10000223LL)
QWEN4_PLE_PRIME_DEF(9, 10000229LL)
QWEN4_PLE_PRIME_DEF(10, 10000247LL)
QWEN4_PLE_PRIME_DEF(11, 10000253LL)
QWEN4_PLE_PRIME_DEF(12, 10000261LL)
QWEN4_PLE_PRIME_DEF(13, 10000271LL)
QWEN4_PLE_PRIME_DEF(14, 10000303LL)
QWEN4_PLE_PRIME_DEF(15, 10000339LL)
#undef QWEN4_PLE_PRIME_DEF

// --- External service helpers and proxy kernels ---------------------------
// The C++ frontend cannot declare a bodyless kernel for cross-TU launch. Each
// service kernel therefore exposes its body as a helper and this translation
// unit owns a thin proxy kernel for the model command programs.

[[loom::pure, loom::symbol("flash_next_token_workers")]]
Index ple_token_workers(Index capacity, Index groups_per_token, Index units);

[[loom::pure, loom::symbol("flash_next_span_workers")]]
Index ple_span_workers(Index capacity);

[[loom::inline, loom::symbol("qwen4_ple_gate_normalize_body")]]
void qwen4_ple_gate_normalize_body(
    PleBytes span, PleBytes key, PleBytes value, PleBytes residual,
    loom::type::buffer<const float> key_gamma,
    loom::type::buffer<const float> query_gamma,
    loom::type::buffer<const float> conv_gamma, PleBytes gated,
    PleBytes normalized);

[[loom::inline, loom::symbol("qwen4_ple_convolve_body")]]
void qwen4_ple_convolve_body(
    Index capacity, Index verification, Offset history_origin,
    PleBytes origins, PleBytes span, PleBytes gated, PleBytes normalized,
    loom::type::buffer<const std::bfloat16_t> weight, PleBytes history,
    PleBytes residual, PleBytes output);

[[loom::symbol("qwen4_ple_cache_publish_body")]]
void qwen4_ple_cache_publish_body(PleBytes header, PleBytes directory,
                                  PleBytes mapping);

[[loom::symbol("qwen4_ple_lookup_stream_body")]]
void qwen4_ple_lookup_stream_body(PleBytes span, PleBytes weight,
                                  PleBytes output);

[[loom::symbol("qwen4_ple_publish_history_body")]]
void qwen4_ple_publish_history_body(Index capacity, Index verification,
                                    Index mixed_inputs, Offset history_origin,
                                    PleBytes span, PleBytes origins,
                                    PleBytes tokens, PleBytes arena);

[[loom::symbol("qwen4_ple_hash_ids_body")]]
void qwen4_ple_hash_ids_body(Offset history_origin, PleBytes span,
                             PleBytes mapping, PleBytes origins,
                             PleBytes tokens, PleBytes arena, PleBytes rows);

[[loom::symbol("qwen4_ple_cache_plan_body")]]
void qwen4_ple_cache_plan_body(PleBytes header, PleBytes row_ids,
                               PleBytes directory, PleBytes mapping,
                               PleBytes transfers);

[[loom::symbol("qwen4_ple_cache_begin_body")]]
void qwen4_ple_cache_begin_body(PleBytes span, PleBytes cache,
                                PleBytes transfers);

[[loom::command_program, loom::symbol("flash_next_capture_inputs")]]
void flash_next_capture_inputs(bool neural_enabled, Offset prefix_bytes,
                               Offset row_bytes,
                               [[loom::launch]] PleBytes epoch, PleBytes input,
                               PleBytes capture);

// --- PLE decode/taps templates --------------------------------------------

LOOM_TEMPLATE_DEF(qwen_ple_decode)
LOOM_DEVICE PleBFloat32 qwen4_ple_decode(PleBytes weight,
                                         Offset block_origin) {
  auto values_bf16 = loom::buffer::cast<std::bfloat16_t>(weight);
  auto view = loom::buffer::view<32>(values_bf16, block_origin, {});
  return loom::vector::load<PleBFloat32>(
      view, loom::type::indices{Index{0}});
}

LOOM_TEMPLATE_DEF(qwen_ple_taps)
LOOM_DEVICE PleMatrix4 qwen4_ple_taps(
    loom::type::buffer<const std::bfloat16_t> weight, Index channel) {
  using BFloatMatrix = loom::type::vector<loom::type::shape<4, 4>,
                                          std::bfloat16_t>;
  Offset origin{0};
  Index width{8192};
  auto view = loom::buffer::view<loom::type::dynamic, 4>(
      weight, origin, loom::type::indices{width});
  BFloatMatrix packed = loom::vector::load<BFloatMatrix>(
      view, loom::type::indices{channel, Index{0}});
  return loom::convert<PleMatrix4>(packed);
}

// --- Proxy kernels used by the model commands -----------------------------

static loom::kernel::configuration configure_ple_gate_normalize_proxy() {
  Index tokens = flash_next_token_count;
  Index workers = loom::index::min(loom::index::max(tokens, Index{1}),
                                   Index{64});
  return {{loom::index::cast<unsigned>(workers),
           loom::index::cast<unsigned>(Index{4}), 1u},
          {loom::target::subgroup::size(), 1u, 1u}};
}

[[loom::kernel(configure_ple_gate_normalize_proxy),
  loom::symbol("qwen4_ple_gate_normalize_kernel")]]
void qwen4_ple_gate_normalize_kernel(
    PleBytes span, PleBytes key, PleBytes value, PleBytes residual,
    loom::type::buffer<const float> key_gamma,
    loom::type::buffer<const float> query_gamma,
    loom::type::buffer<const float> conv_gamma, PleBytes gated,
    PleBytes normalized) {
  qwen4_ple_gate_normalize_body(span, key, value, residual, key_gamma,
                                query_gamma, conv_gamma, gated, normalized);
}

static loom::kernel::configuration configure_ple_convolve_proxy() {
  QwenDimensions dims = qwen_dimensions();
  Index hidden = dims.hidden;
  Index channels = hidden * Index{4};
  Index span_capacity = flash_next_span_capacity;
  Index tasks = span_capacity * channels;
  Index groups = loom::index::min(tasks, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_convolve_proxy),
  loom::symbol("qwen4_ple_convolve_kernel")]]
void qwen4_ple_convolve_kernel(
    Offset history_origin, PleBytes origins, PleBytes span, PleBytes gated,
    PleBytes normalized,
    loom::type::buffer<const std::bfloat16_t> weight, PleBytes history,
    PleBytes residual, PleBytes output) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  qwen4_ple_convolve_body(capacity, verification, history_origin, origins,
                          span, gated, normalized, weight, history, residual,
                          output);
}

static loom::kernel::configuration configure_ple_cache_publish_proxy() {
  Index packet = qwen38_packet_capacity;
  Index heads{16};
  Index requests = packet * heads;
  Index groups = loom::index::min(requests, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_cache_publish_proxy),
  loom::symbol("qwen4_ple_cache_publish_kernel")]]
void qwen4_ple_cache_publish_kernel(PleBytes header, PleBytes directory,
                                    PleBytes mapping) {
  qwen4_ple_cache_publish_body(header, directory, mapping);
}

static loom::kernel::configuration configure_ple_lookup_proxy() {
  Index tokens = flash_next_token_count;
  Index groups = loom::index::min(tokens, Index{1024});
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_lookup_proxy),
  loom::symbol("qwen4_ple_lookup_stream_kernel")]]
void qwen4_ple_lookup_stream_kernel(PleBytes span, PleBytes weight,
                                    PleBytes output) {
  qwen4_ple_lookup_stream_body(span, weight, output);
}

static loom::kernel::configuration configure_ple_publish_history_proxy() {
  Index span_capacity = flash_next_span_capacity;
  Index spans = ple_span_workers(span_capacity);
  return {{loom::index::cast<unsigned>(spans), 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(configure_ple_publish_history_proxy),
  loom::symbol("qwen4_ple_publish_history_kernel")]]
void qwen4_ple_publish_history_kernel(Offset history_origin, PleBytes span,
                                      PleBytes origins, PleBytes tokens,
                                      PleBytes arena) {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  Index mixed_inputs = runner_qwen38_mixed_inputs;
  qwen4_ple_publish_history_body(capacity, verification, mixed_inputs,
                                 history_origin, span, origins, tokens, arena);
}

// --- PLE consume command ---------------------------------------------------

[[loom::command_program, loom::symbol("qwen4_ple_consume")]]
void qwen4_ple_consume(Index layer, Offset history_origin,
                       [[loom::launch]] PleBytes parameters, PleBytes span,
                       PleBytes origins, PleBytes key, PleBytes value,
                       PleBytes residual, PleBytes history, PleBytes output,
                       PleBytes capture) {
  PleCaptureLayout layout = qwen_capture_layout();
  Offset row_bytes{16384};
  Index capacity = flash_next_token_count;
  Offset bytes = loom::index::scale(capacity, row_bytes);
  auto* gated_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(bytes);
  PleBytes gated = loom::buffer::root(gated_ptr);
  auto* normalized_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(bytes);
  PleBytes normalized = loom::buffer::root(normalized_ptr);

  auto key_gamma = loom::command::parameter<loom::type::shape<4, 2048>,
                                            const float>(
      parameters,
      "gamma/model.language_model.layers.{}.ple.norm_key.weight", layer);
  auto query_gamma = loom::command::parameter<loom::type::shape<4, 2048>,
                                              const float>(
      parameters,
      "gamma/model.language_model.layers.{}.ple.norm_query.weight", layer);
  auto conv_gamma = loom::command::parameter<loom::type::shape<4, 2048>,
                                             const float>(
      parameters,
      "gamma/model.language_model.layers.{}.ple.norm_conv.weight", layer);
  auto conv_weight = loom::command::parameter<
      loom::type::shape<8192, 4>, const std::bfloat16_t>(
      parameters, "model.language_model.layers.{}.ple.conv1d.weight", layer);
  auto conv_weight_base = loom::command::base(conv_weight);
  auto key_gamma_base = loom::command::base(key_gamma);
  auto query_gamma_base = loom::command::base(query_gamma);
  auto conv_gamma_base = loom::command::base(conv_gamma);

  loom::kernel::launch<qwen4_ple_gate_normalize_kernel>(
      span, key, value, residual, key_gamma_base, query_gamma_base,
      conv_gamma_base, gated, normalized);
  Index verification = flash_next_verification_width;
  bool capture_enabled = verification != Index{0};
  if (capture_enabled) {
    loom::command::launch<flash_next_capture_inputs>(
        true, layout.ple, row_bytes, span, normalized, capture);
  }
  loom::kernel::launch<qwen4_ple_convolve_kernel>(
      history_origin, origins, span, gated, normalized, conv_weight_base,
      history, residual, output);
}

// --- Decode PLE template provider -----------------------------------------

[[loom::command_program, loom::symbol("qwen4_decode_ple_command")]]
void qwen4_decode_ple_command(
    Index workload_count, Index layer, Offset token_history_origin,
    Offset convolution_history_origin,
    [[loom::launch]] PleBytes parameters, PleBytes span, PleBytes mapping,
    PleBytes origins, PleBytes tokens, PleBytes residual, PleBytes arena,
    PleBytes output, PleBytes capture, PleBytes cache) {
  bool compact_output = false;
  Index capacity = flash_next_token_count;
  Index hidden{2048};
  Index residual_width{8192};
  Offset hidden_row_bytes{4096};
  Offset residual_row_bytes{16384};
  Offset hidden_bytes = loom::index::scale(capacity, hidden_row_bytes);
  Offset residual_bytes = loom::index::scale(capacity, residual_row_bytes);

  auto key_weight_view = loom::command::parameter<
      loom::type::shape<512, 16, 8, 256>, const std::bfloat16_t>(
      parameters, "panels/model.language_model.layers.{}.ple.key_proj.weight",
      layer);
  auto value_weight_view = loom::command::parameter<
      loom::type::shape<128, 16, 8, 256>, const std::bfloat16_t>(
      parameters,
      "panels/model.language_model.layers.{}.ple.value_proj.weight", layer);
  ConstBytes key_weight = loom::buffer::cast<const unsigned char>(
      loom::command::base(key_weight_view));
  ConstBytes value_weight = loom::buffer::cast<const unsigned char>(
      loom::command::base(value_weight_view));

  auto* embedding_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(hidden_bytes);
  PleBytes embedding = loom::buffer::root(embedding_ptr);
  // The containing epoch waits for every accepted fill before entering here.
  loom::kernel::launch<qwen4_ple_cache_publish_kernel>(cache, cache, cache);
  loom::kernel::launch<qwen4_ple_lookup_stream_kernel>(span, cache, embedding);
  loom::kernel::launch<qwen4_ple_publish_history_kernel>(
      token_history_origin, span, origins, tokens, arena);

  auto* key_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(residual_bytes);
  PleBytes key = loom::buffer::root(key_ptr);
  loom::command::launch<qwen4_bf16_dense_command>(
      workload_count, hidden, residual_width, compact_output, span, embedding,
      key_weight, key);
  auto* value_ptr =
      loom::buffer::alloca<loom::memory_space::global, 256>(hidden_bytes);
  PleBytes value = loom::buffer::root(value_ptr);
  loom::command::launch<qwen4_bf16_dense_command>(
      workload_count, hidden, hidden, compact_output, span, embedding,
      value_weight, value);
  loom::command::launch<qwen4_ple_consume>(
      layer, convolution_history_origin, parameters, span, origins, key, value,
      residual, arena, output, capture);
}
