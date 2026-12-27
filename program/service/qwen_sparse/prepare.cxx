// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Cold preparation and text-v2 storage layout for Qwen4-35B-A3B.
// Storage geometry follows the Qwen4 preview program/text/qwen_sparse/prepare.loom
// (Copyright 2026 AMD ROCm Software, MIT) with direct C++ bindings.

#include "../service.h"

struct QwenSparsePlanes {
  Offset kv_plane;
  Offset index_plane;
  Offset index_base;
  Offset extent;
};

struct QwenSparseGdnLayout {
  Offset matrix_bytes;
  Offset stride_bytes;
};

struct QwenSparseEndpoint {
  Offset token_history;
  Offset conv_history;
  Offset tail_base;
  Offset tail_stride;
  Offset coordinates;
  Offset extent;
};

// Qwen4 layout providers in model/layout.cxx (owned by the model agent).
[[loom::symbol("qwen_sparse.planes")]] QwenSparsePlanes qwen_sparse_planes(
    Index pool);
[[loom::symbol("qwen_sparse.gdn_layout")]] QwenSparseGdnLayout
qwen_sparse_gdn_layout();
[[loom::symbol("qwen_sparse.endpoint")]] QwenSparseEndpoint
qwen_sparse_endpoint();
[[loom::symbol("qwen_sparse.feature_origin")]] Offset
qwen_sparse_feature_origin(Index capacity);

struct ControlContextValue {
  long long packet_capacity;
  Offset provider_origin;
};

struct ControlResizeValue {
  Bytes state;
  long long packet_capacity;
  long long feedback_capacity;
  long long context;
  long long pool;
  long long pins;
  bool packed;
  bool enabled;
  bool dflash;
};

struct StorageValues {
  Bytes allocations;
  Bytes views;
  Bytes target_origins;
  Bytes draft_origins;
  Bytes geometry;
};

struct ResizeStateValues {
  Bytes grown;
  Bytes allocations;
  Bytes views;
  Bytes target_origins;
  Bytes draft_origins;
  Bytes geometry;
};

struct PrepareValues {
  long long prefill;
  int shared_stages;
  Bytes state;
  ConstBytes terminal;
  Bytes allocations;
  Bytes views;
  Bytes target_origins;
  Bytes draft_origins;
  Bytes geometry;
};

[[loom::symbol("qwen38.padded_tokens")]] long long padded_tokens(
    long long tokens);
[[loom::symbol("qwen38.control_create")]] Bytes control_create(
    long long packet_capacity, long long feedback_capacity, long long context,
    long long pool, long long rows, long long pins, bool packed, bool enabled,
    bool dflash, Offset provider_bytes);
[[loom::symbol("qwen38.control_resize")]] ControlResizeValue control_resize(
    Bytes state, long long rows);
[[loom::symbol("qwen38.control_context")]] ControlContextValue control_context(
    Bytes state);
[[loom::readonly, loom::symbol("qwen38.control_has_draft")]] bool
control_has_draft(Bytes state);
[[loom::symbol("qwen38.allocation")]] void allocation(Bytes records,
                                                      Index slot,
                                                      long long bytes,
                                                      long long initial_zero_bytes);
[[loom::symbol("qwen38.row_view")]] void row_view(
    Bytes records, Index row_count, Index row, Index slot, long long offset,
    long long length);

[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("prepare")]] int stage(ConstBytes root, long long tag);
[[loom::import("prepare")]] int dispatch(ConstBytes root, long long tag);
[[loom::import("prepare")]] void config_i64(int stage, ConstBytes key,
                                            long long value);
[[loom::import("prepare")]] int source_scope(ConstBytes scope);
[[loom::import("prepare")]] int host_storage(long long bytes,
                                             long long alignment);
[[loom::import("prepare")]] void parameter(int stage, int binding, int input,
                                           int source, ConstBytes policy);
[[loom::import("prepare")]] void host_parameter(int stage, int binding,
                                                int input, int source,
                                                ConstBytes policy);

[[loom::symbol("qwen_sparse.ple.request_layout")]] PleRequestLayout
ple_request_layout(Index tokens);

LOOM_TEMPLATE_DECL("qwen_sparse.ple.source") int qwen_sparse_ple_source(
    int model);

// PLE preparation owns the PLE source scope and request/prefix stages.
[[loom::symbol("flash_next_ple_prepare")]] void flash_next_ple_prepare(
    long long tokens, long long spans, long long context, long long pool,
    int model_source, long long packet_capacity, bool images, bool enabled,
    Bytes state);

// Row layout of the model-owned control payload: 32 bytes of PLE handles,
// followed by six phase handles for ordinary and mixed input layouts.
static Offset phase_handles_origin(Offset provider, bool mixed) {
  Offset ordinary{32};
  Offset features{56};
  Offset row = mixed ? features : ordinary;
  return provider + row;
}

// Resolve the loaded prefix stage for ordinary or mixed token records.
[[loom::symbol("flash_next_direct_prefix")]]
int flash_next_direct_prefix(Bytes state, Offset provider_origin, bool mixed,
                             int suffix) {
  auto state_i32 = loom::buffer::cast<int>(state);
  auto provider = loom::buffer::view<8>(state_i32, provider_origin, {});
  int prefix;
  if (mixed) {
    prefix = loom::view::load(provider, Index{3});
  } else {
    Offset origin = phase_handles_origin(provider_origin, mixed);
    auto stages = loom::buffer::view<6>(state_i32, origin, {});
    int short_suffix = loom::view::load(stages, Index{5});
    bool short_stage = suffix == short_suffix;
    int dot = loom::view::load(provider, Index{7});
    int general = loom::view::load(provider, Index{1});
    prefix = short_stage ? dot : general;
  }
  return prefix;
}

// Build all storage records for the resident arena, paged KV/index planes,
// metadata, row tables, and expert cache. Allocation 0 holds the activation
// prefix + PLE row cache + expert cache; allocation 1 holds KV/index planes
// then per-row private state slots.
[[loom::symbol("qwen38.storage")]]
StorageValues text_storage(long long packet_capacity_arg,
                           long long feedback_capacity, long long context,
                           long long pool, long long rows_arg, long long pins,
                           bool packed, bool enabled, bool block_draft) {
  (void)packed;
  bool dflash = enabled && block_draft;
  bool mtp = enabled && !dflash;
  loom::assume(loom::predicate::range(rows_arg, 1, 2147483647LL));
  long long rows = rows_arg;
  loom::assume(
      loom::predicate::range(packet_capacity_arg, 2, 2147483646LL));
  long long packet_capacity = packet_capacity_arg;

  Index row_count = loom::index::cast(rows);
  Index packet_index = loom::index::cast(packet_capacity);
  Index pool_index = loom::index::cast(pool);

  long long c0_i64 = 0;
  long long c1_i64 = 1;
  long long block_tokens = 64;
  long long word_bytes = 4;
  long long origin_stride = 40;
  long long map_origin = rows * origin_stride;
  long long recurrent_origin = 256;
  QwenSparseEndpoint endpoint = qwen_sparse_endpoint();
  long long recurrent_bytes = loom::offset::cast<long long>(endpoint.extent);
  long long control_bytes = 12;
  long long input_bytes = 2048;
  long long progress_bytes = 32;
  long long progress_extent = 256;
  long long input_origin = recurrent_origin + recurrent_bytes;
  long long progress_origin = input_origin + input_bytes;
  long long slot_stride = progress_origin + progress_extent;
  bool has_pins = pins != c0_i64;
  long long owners = rows + pins;
  long long with_writers = owners + rows;
  long long slot_count = has_pins ? with_writers : rows;
  long long private_bytes = slot_stride * slot_count;

  QwenSparsePlanes vector_planes = qwen_sparse_planes(pool_index);
  long long kv_plane = loom::offset::cast<long long>(vector_planes.kv_plane);
  long long index_plane =
      loom::offset::cast<long long>(vector_planes.index_plane);
  long long index_base =
      loom::offset::cast<long long>(vector_planes.index_base);
  long long cache_bytes =
      loom::offset::cast<long long>(vector_planes.extent);
  long long arena_bytes = private_bytes + cache_bytes;
  long long blocks_per_row = context / block_tokens;
  long long map_entries = blocks_per_row * rows;
  long long map_bytes = map_entries * word_bytes;
  long long table_bytes = map_origin + map_bytes;

  // PLE cache layout includes the activation prefix; expert cache follows.
  Offset workspace = qwen_sparse_feature_origin(packet_index);
  long long hidden = Qwen4Hidden;
  long long queries = Qwen4QueryHeads;
  long long kv_heads = Qwen4KvHeads;
  (void)queries;
  Offset feature_bytes{Qwen4Hidden * 10};
  Offset draft_row_bytes =
      loom::index::scale(packet_index, feature_bytes);
  Offset with_features = workspace + draft_row_bytes;
  Offset extent = dflash ? with_features : workspace;
  long long residual_bytes = loom::offset::cast<long long>(extent);

  Offset packet_extent = qwen38_packet_bytes(packet_index);
  long long metadata_bytes = loom::offset::cast<long long>(packet_extent);
  long long cohort_input_bytes = packet_capacity * 8;
  long long output_bytes = packet_capacity * 4;

  Offset allocation_bytes{264};
  auto* allocations_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(allocation_bytes);
  Bytes allocations = loom::buffer::root(allocations_ptr);
  for (Index slot = Index{0}; slot < Index{11}; slot = slot + Index{1}) {
    allocation(allocations, slot, c0_i64, c0_i64);
  }
  allocation(allocations, Index{0}, residual_bytes, c0_i64);
  allocation(allocations, Index{1}, arena_bytes, c0_i64);
  allocation(allocations, Index{2}, metadata_bytes, c0_i64);
  allocation(allocations, Index{3}, table_bytes, c0_i64);
  allocation(allocations, Index{4}, cohort_input_bytes, c0_i64);
  allocation(allocations, Index{5}, output_bytes, c0_i64);

  long long mtp_carry = 44032;
  long long draft_carry = 256;
  long long carry_record = dflash ? draft_carry : mtp_carry;
  long long carry_stride = enabled ? carry_record : c0_i64;
  long long retained_carry_bytes = owners * carry_stride;
  long long mtp_tail = 1024;
  long long working_stride = mtp ? mtp_tail : c0_i64;
  long long working_bytes = rows * working_stride;
  long long carry_bytes = retained_carry_bytes + working_bytes;
  long long mtp_token_bytes = 2116;
  long long draft_planes = 10;
  long long head_bytes = 256;
  long long plane_row = kv_heads * head_bytes;
  long long df_token_bytes = plane_row * draft_planes;
  long long draft_token_bytes = dflash ? df_token_bytes : mtp_token_bytes;
  long long draft_cache_bytes = pool * draft_token_bytes;
  allocation(allocations, Index{6}, carry_bytes, c0_i64);
  if (enabled) {
    long long descriptor_stride = 24;
    long long descriptor_header = 12;
    long long descriptor_bytes = packet_capacity * descriptor_stride;
    long long committed_bytes = descriptor_bytes + descriptor_header;
    Index feedback_count = loom::index::cast(feedback_capacity);
    Offset feedback_extent = qwen38_feedback_bytes(feedback_count);
    long long result_bytes =
        loom::offset::cast<long long>(feedback_extent);
    allocation(allocations, Index{7}, committed_bytes, c0_i64);
    allocation(allocations, Index{8}, result_bytes, c0_i64);
    allocation(allocations, Index{9}, draft_cache_bytes, c0_i64);
    allocation(allocations, Index{10}, table_bytes, c0_i64);
  }

  Offset view_stride{64};
  Offset view_bytes = loom::index::scale(row_count, view_stride);
  auto* views_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(view_bytes);
  Bytes views = loom::buffer::root(views_ptr);
  Offset origin_bytes = loom::offset::cast(map_origin);
  auto* target_origins_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(origin_bytes);
  Bytes target_origins = loom::buffer::root(target_origins_ptr);
  auto* draft_origins_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(origin_bytes);
  Bytes draft_origins = loom::buffer::root(draft_origins_ptr);
  int c0_i32 = 0;
  loom::buffer::fill(c0_i32, target_origins, Offset{0}, origin_bytes);
  loom::buffer::fill(c0_i32, draft_origins, Offset{0}, origin_bytes);
  auto target_i64 = loom::buffer::cast<long long>(target_origins);
  auto draft_i64 = loom::buffer::cast<long long>(draft_origins);
  auto target = loom::buffer::view<loom::type::dynamic, 5>(
      target_i64, Offset{0}, loom::type::indices{row_count});
  auto draft = loom::buffer::view<loom::type::dynamic, 5>(
      draft_i64, Offset{0}, loom::type::indices{row_count});

  long long map_stride = blocks_per_row * word_bytes;
  for (Index i = Index{0}; i < row_count; i = i + Index{1}) {
    long long row = loom::index::cast<long long>(i);
    long long relative = row * slot_stride;
    long long base = cache_bytes + relative;
    long long recurrent_base = base + recurrent_origin;
    long long input_base = base + input_origin;
    long long progress_base = base + progress_origin;
    row_view(views, row_count, i, Index{0}, base, control_bytes);
    row_view(views, row_count, i, Index{1}, input_base, c0_i64);
    row_view(views, row_count, i, Index{2}, input_base, input_bytes);
    row_view(views, row_count, i, Index{3}, progress_base, progress_bytes);
    loom::view::store(recurrent_base, target, i, Index{0});
    loom::view::store(recurrent_base, target, i, Index{1});
    if (mtp) {
      long long tail_relative = row * working_stride;
      long long tail_base = retained_carry_bytes + tail_relative;
      loom::view::store(tail_base, draft, i, Index{0});
      loom::view::store(tail_base, draft, i, Index{1});
    }
    long long map_relative = row * map_stride;
    long long map_base = map_origin + map_relative;
    loom::view::store(map_base, target, i, Index{4});
    loom::view::store(map_base, draft, i, Index{4});
  }

  Offset target_geometry_bytes{144};
  Offset mtp_geometry_bytes{264};
  Offset df_geometry_bytes{184};
  Offset draft_geometry_bytes =
      dflash ? df_geometry_bytes : mtp_geometry_bytes;
  Offset geometry_bytes =
      enabled ? draft_geometry_bytes : target_geometry_bytes;
  auto* geometry_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(geometry_bytes);
  Bytes geometry = loom::buffer::root(geometry_ptr);
  auto geometry_i64 = loom::buffer::cast<long long>(geometry);
  auto geometry_view =
      loom::buffer::view<8>(geometry_i64, Offset{0}, {});
  Index bank_capacity = loom::index::cast(feedback_capacity);
  Offset bank_extent = qwen38_feedback_bank_bytes(bank_capacity);
  long long feedback_split = loom::offset::cast<long long>(bank_extent);
  long long absolute_recurrent_origin = cache_bytes + recurrent_origin;
  loom::view::store(block_tokens, geometry_view, Index{0});
  loom::view::store(map_origin, geometry_view, Index{1});
  loom::view::store(carry_stride, geometry_view, Index{2});
  loom::view::store(feedback_split, geometry_view, Index{3});
  loom::view::store(absolute_recurrent_origin, geometry_view, Index{4});
  loom::view::store(slot_stride, geometry_view, Index{5});
  loom::view::store(recurrent_bytes, geometry_view, Index{6});
  loom::view::store(slot_count, geometry_view, Index{7});

  Offset regions_origin{64};
  auto regions = loom::buffer::view<2, 5>(geometry_i64, regions_origin, {});
  QwenLayers layers = qwen_layers();
  long long main_planes = loom::index::cast<long long>(layers.groups);
  long long page_tokens = 64;
  QwenSparsePlanes page_planes =
      qwen_sparse_planes(loom::index::cast(page_tokens));
  long long main_plane_bytes = kv_plane;
  long long main_page_bytes =
      loom::offset::cast<long long>(page_planes.kv_plane);
  loom::view::store(c1_i64, regions, Index{0}, Index{0});
  loom::view::store(c0_i64, regions, Index{0}, Index{1});
  loom::view::store(main_planes, regions, Index{0}, Index{2});
  loom::view::store(main_plane_bytes, regions, Index{0}, Index{3});
  loom::view::store(main_page_bytes, regions, Index{0}, Index{4});
  long long main_bytes = index_base;
  long long index_plane_bytes = index_plane;
  long long index_page_bytes =
      loom::offset::cast<long long>(page_planes.index_plane);
  loom::view::store(c1_i64, regions, Index{1}, Index{0});
  loom::view::store(main_bytes, regions, Index{1}, Index{1});
  loom::view::store(main_planes, regions, Index{1}, Index{2});
  loom::view::store(index_plane_bytes, regions, Index{1}, Index{3});
  loom::view::store(index_page_bytes, regions, Index{1}, Index{4});

  if (dflash) {
    auto region = loom::buffer::view<5>(geometry_i64,
                                        target_geometry_bytes, {});
    long long draft_allocation = 9;
    long long df_plane = pool * plane_row;
    long long df_page = block_tokens * plane_row;
    loom::view::store(draft_allocation, region, Index{0});
    loom::view::store(c0_i64, region, Index{1});
    loom::view::store(draft_planes, region, Index{2});
    loom::view::store(df_plane, region, Index{3});
    loom::view::store(df_page, region, Index{4});
  }
  if (mtp) {
    auto draft_regions =
        loom::buffer::view<3, 5>(geometry_i64, target_geometry_bytes, {});
    long long draft_allocation = 9;
    loom::view::store(draft_allocation, draft_regions, Index{0}, Index{0});
    loom::view::store(c0_i64, draft_regions, Index{0}, Index{1});
    loom::view::store(c1_i64, draft_regions, Index{0}, Index{2});
    loom::view::store(main_plane_bytes, draft_regions, Index{0}, Index{3});
    loom::view::store(main_page_bytes, draft_regions, Index{0}, Index{4});
    loom::view::store(draft_allocation, draft_regions, Index{1}, Index{0});
    loom::view::store(main_plane_bytes, draft_regions, Index{1}, Index{1});
    loom::view::store(c1_i64, draft_regions, Index{1}, Index{2});
    loom::view::store(index_plane_bytes, draft_regions, Index{1}, Index{3});
    loom::view::store(index_page_bytes, draft_regions, Index{1}, Index{4});
    long long history_origin = main_plane_bytes + index_plane_bytes;
    long long history_plane_bytes = pool * word_bytes;
    long long history_page_bytes = 256;
    loom::view::store(draft_allocation, draft_regions, Index{2}, Index{0});
    loom::view::store(history_origin, draft_regions, Index{2}, Index{1});
    loom::view::store(c1_i64, draft_regions, Index{2}, Index{2});
    loom::view::store(history_plane_bytes, draft_regions, Index{2}, Index{3});
    loom::view::store(history_page_bytes, draft_regions, Index{2}, Index{4});
  }
  (void)hidden;
  return {allocations, views, target_origins, draft_origins, geometry};
}

// Stage declaration helpers mirror preview prepare.loom. Roots select
// contiguous views of the shared parameter bank; host-backed layers also bind
// the mapped `host_parameter` root.
static int declare_stage(ConstBytes root, long long tokens, long long spans,
                         long long context, long long pool, int model_source,
                         int draft_source, int sidecar_roots,
                         int target_roots, long long verification,
                         long long packet_capacity, long long mixed,
                         long long rows) {
  int stage_value = stage(root, tokens);
  auto mixed_key =
      loom::buffer::root(loom::buffer::constant("runner.qwen38.mixed_inputs"));
  auto packet_key =
      loom::buffer::root(loom::buffer::constant("qwen38.packet_capacity"));
  auto tokens_key =
      loom::buffer::root(loom::buffer::constant("flash_next.token_count"));
  auto spans_key =
      loom::buffer::root(loom::buffer::constant("flash_next.span_capacity"));
  auto context_key =
      loom::buffer::root(loom::buffer::constant("flash_next.context_capacity"));
  auto pool_key =
      loom::buffer::root(loom::buffer::constant("flash_next.pool_capacity"));
  auto verification_key = loom::buffer::root(
      loom::buffer::constant("flash_next.verification_width"));
  auto rows_key =
      loom::buffer::root(loom::buffer::constant("qwen4.rows"));
  auto host_layers_key = loom::buffer::root(
      loom::buffer::constant("qwen4.experts.host_layers"));
  auto retained_key = loom::buffer::root(
      loom::buffer::constant("qwen4.experts.retained"));
  config_i64(stage_value, mixed_key, mixed);
  config_i64(stage_value, packet_key, packet_capacity);
  config_i64(stage_value, tokens_key, tokens);
  config_i64(stage_value, spans_key, spans);
  config_i64(stage_value, context_key, context);
  config_i64(stage_value, pool_key, pool);
  config_i64(stage_value, verification_key, verification);
  config_i64(stage_value, rows_key, rows);
  config_i64(stage_value, host_layers_key,
             loom::index::cast<long long>(qwen4_host_layers));
  config_i64(stage_value, retained_key,
             loom::index::cast<long long>(qwen4_retained));

  auto policy = loom::buffer::root(loom::buffer::constant("weights.loom"));
  int source = 0;
  if (sidecar_roots > 0) {
    parameter(stage_value, 0, source, draft_source, policy);
  }
  if (sidecar_roots > 1) {
    parameter(stage_value, 1, source, draft_source, policy);
  }
  if (target_roots > 0) {
    parameter(stage_value, sidecar_roots, source, model_source, policy);
  }
  if (target_roots > 1) {
    parameter(stage_value, sidecar_roots + 1, source, model_source, policy);
  }
  return stage_value;
}

static int declare_target_stage(ConstBytes resident, ConstBytes placed, Index end,
                                long long tokens, long long spans,
                                long long context, long long pool,
                                int model_source, int roots,
                                long long verification,
                                long long packet_capacity, long long mixed,
                                long long rows) {
  Index packet = loom::index::cast(packet_capacity);
  QwenExpertStorage storage =
      loom::template_apply<qwen_expert_storage>(packet);
  Index host_first = storage.host_layers;
  bool offloaded = loom::index::ult(host_first, end);
  ConstBytes root = offloaded ? placed : resident;
  int stage_value =
      declare_stage(root, tokens, spans, context, pool, model_source, 0, 0,
                    roots, verification, packet_capacity, mixed, rows);
  if (offloaded) {
    auto policy = loom::buffer::root(loom::buffer::constant("weights.loom"));
    int source = 0;
    host_parameter(stage_value, roots, source, model_source, policy);
  }
  return stage_value;
}

static int declare_short_target(int general, ConstBytes resident, ConstBytes placed,
                                Index end, long long tokens, long long spans,
                                long long context, long long pool,
                                int model_source, int roots,
                                long long verification,
                                long long packet_capacity, long long mixed,
                                long long rows) {
  int short_stage = general;
  if (mixed == 0) {
    bool all_short = tokens < 16;
    int dot_stage = general;
    if (!all_short) {
      dot_stage = declare_target_stage(
          resident, placed, end, tokens, spans, context, pool, model_source,
          roots, verification, packet_capacity, mixed, rows);
    }
    auto dot_key =
        loom::buffer::root(loom::buffer::constant("flash_next.dot_packet"));
    config_i64(dot_stage, dot_key, 1);
    short_stage = dot_stage;
  }
  return short_stage;
}

struct PleStageHandles {
  int requests;
  int prefix;
  int short_prefix;
};

static PleStageHandles declare_ple_stages(long long tokens, long long spans,
                                          long long context, long long pool,
                                          int model_source,
                                          long long packet_capacity,
                                          long long mixed, bool enabled) {
  long long rows = loom::index::cast<long long>(qwen4_rows);
  auto requests_root =
      loom::buffer::root(loom::buffer::constant("flash_next_ple_requests"));
  int requests = declare_stage(requests_root, tokens, spans, context, pool,
                               model_source, 0, 0, 0, 0, packet_capacity,
                               mixed, rows);
  if (enabled) {
    return {requests, 0, 0};
  }
  auto prefix_root =
      loom::buffer::root(loom::buffer::constant("flash_next_ple_prefix"));
  auto placed_root = loom::buffer::root(
      loom::buffer::constant("flash_next_ple_prefix_placed"));
  Index end{1};
  int prefix = declare_target_stage(prefix_root, placed_root, end, tokens,
                                    spans, context, pool, model_source, 1, 0,
                                    packet_capacity, mixed, rows);
  int short_prefix = declare_short_target(
      prefix, prefix_root, placed_root, end, tokens, spans, context, pool,
      model_source, 1, 0, packet_capacity, mixed, rows);
  return {requests, prefix, short_prefix};
}

// PLE preparation binds the request/prefix/suffix command stages, allocates
// the cached-host request metadata root, and publishes the 8-word provider
// payload consumed by epoch dispatch and execute helpers.
[[loom::symbol("flash_next_ple_prepare")]] void flash_next_ple_prepare(
    long long tokens, long long spans, long long context, long long pool,
    int model_source, long long packet_capacity, bool images, bool enabled,
    Bytes state) {
  PleStageHandles ordinary = declare_ple_stages(
      tokens, spans, context, pool, model_source, packet_capacity, 0, enabled);
  int mixed_requests = 0;
  int mixed_prefix = 0;
  if (images) {
    PleStageHandles mixed = declare_ple_stages(
        tokens, spans, context, pool, model_source, packet_capacity, 1,
        enabled);
    mixed_requests = mixed.requests;
    mixed_prefix = mixed.prefix;
  }
  Index packet_index = loom::index::cast(packet_capacity);
  PleRequestLayout request_layout = ple_request_layout(packet_index);
  long long request_bytes =
      loom::offset::cast<long long>(request_layout.total);
  long long alignment = 64;
  int request_ordinal = host_storage(request_bytes, alignment);
  int ple_source =
      loom::template_apply<qwen_sparse_ple_source>(model_source);
  ControlContextValue context_value = control_context(state);
  Offset provider_origin = context_value.provider_origin;
  auto state_i32 = loom::buffer::cast<int>(state);
  auto provider = loom::buffer::view<8>(state_i32, provider_origin, {});
  loom::view::store(ordinary.requests, provider, Index{0});
  loom::view::store(ordinary.prefix, provider, Index{1});
  loom::view::store(mixed_requests, provider, Index{2});
  loom::view::store(mixed_prefix, provider, Index{3});
  loom::view::store(ple_source, provider, Index{4});
  loom::view::store(request_ordinal, provider, Index{5});
  loom::view::store(0, provider, Index{6});
  loom::view::store(ordinary.short_prefix, provider, Index{7});
}

static void configure_draft_stage(int stage, long long verification,
                                  long long span_capacity, long long context,
                                  long long pool) {
  auto verification_key =
      loom::buffer::root(loom::buffer::constant("runner.qwen38.verification_width"));
  auto spans_key =
      loom::buffer::root(loom::buffer::constant("runner.qwen38.span_capacity"));
  auto context_key =
      loom::buffer::root(loom::buffer::constant("qwen38.attention.cache_capacity"));
  auto pool_key =
      loom::buffer::root(loom::buffer::constant("qwen38.attention.pool_capacity"));
  config_i64(stage, verification_key, verification);
  config_i64(stage, spans_key, span_capacity);
  config_i64(stage, context_key, context);
  config_i64(stage, pool_key, pool);
}

static void declare_packed_stages(
    Bytes state, bool mixed_layout, long long tokens, long long spans,
    long long context, long long pool, int model_source, int draft_source,
    bool enabled, long long depth, long long proposal_capacity,
    long long packet_capacity, long long rows) {
  ControlContextValue context_value = control_context(state);
  Offset origin = phase_handles_origin(context_value.provider_origin,
                                       mixed_layout);
  auto state_i32 = loom::buffer::cast<int>(state);
  auto stages = loom::buffer::view<6>(state_i32, origin, {});
  long long mixed = mixed_layout ? 1 : 0;
  auto policy = loom::buffer::root(loom::buffer::constant("weights.loom"));
  Index end = qwen_layers().layers;
  if (!enabled) {
    auto root =
        loom::buffer::root(loom::buffer::constant("flash_next_ple_suffix"));
    auto placed = loom::buffer::root(
        loom::buffer::constant("flash_next_ple_suffix_placed"));
    int target = declare_target_stage(
        root, placed, end, tokens, spans, context, pool, model_source, 1, 0,
        packet_capacity, mixed, rows);
    loom::view::store(target, stages, Index{0});
    int short_stage = declare_short_target(
        target, root, placed, end, tokens, spans, context, pool, model_source,
        1, 0, packet_capacity, mixed, rows);
    loom::view::store(short_stage, stages, Index{5});
    return;
  }
  long long verification = depth + 1;
  auto verify_root =
      loom::buffer::root(loom::buffer::constant("flash_next_verify_stream"));
  auto placed = loom::buffer::root(
      loom::buffer::constant("flash_next_verify_stream_placed"));
  int verify = declare_target_stage(
      verify_root, placed, end, tokens, spans, context, pool, model_source, 2,
      verification, packet_capacity, mixed, rows);
  // This model's optional draft sidecar is DFlash2 (uses_dflash == true).
  auto propose_root =
      loom::buffer::root(loom::buffer::constant("qwen_sparse_dflash_propose"));
  long long proposal_rows = proposal_capacity * verification;
  int proposal = declare_stage(
      propose_root, proposal_rows, proposal_capacity, context, pool,
      model_source, draft_source, 2, 1, verification, packet_capacity, mixed,
      rows);
  Index packet_index = loom::index::cast(packet_capacity);
  QwenExpertStorage storage =
      loom::template_apply<qwen_expert_storage>(packet_index);
  Index host_first = storage.host_layers;
  bool placed_embedding = host_first == Index{0};
  if (placed_embedding) {
    host_parameter(proposal, 3, 0, model_source, policy);
  } else {
    parameter(proposal, 3, 0, model_source, policy);
  }
  configure_draft_stage(proposal, verification, proposal_capacity, context,
                        pool);
  auto warm_root =
      loom::buffer::root(loom::buffer::constant("qwen_sparse_dflash_warm"));
  int warm = declare_stage(
      warm_root, tokens, spans, context, pool, model_source, draft_source, 2, 0,
      verification, packet_capacity, mixed, rows);
  configure_draft_stage(warm, verification, spans, context, pool);
  int short_stage = declare_short_target(
      verify, verify_root, placed, end, tokens, spans, context, pool,
      model_source, 2, verification, packet_capacity, mixed, rows);
  auto continue_root =
      loom::buffer::root(loom::buffer::constant("flash_next_continue"));
  int continuation = dispatch(continue_root, 0);
  auto mixed_key =
      loom::buffer::root(loom::buffer::constant("runner.qwen38.mixed_inputs"));
  auto packet_key =
      loom::buffer::root(loom::buffer::constant("qwen38.packet_capacity"));
  auto feedback_key =
      loom::buffer::root(loom::buffer::constant("qwen38.feedback_capacity"));
  auto context_key =
      loom::buffer::root(loom::buffer::constant("flash_next.context_capacity"));
  auto epoch_key =
      loom::buffer::root(loom::buffer::constant("flash_next.epoch_capacity"));
  config_i64(continuation, mixed_key, mixed);
  config_i64(continuation, packet_key, packet_capacity);
  config_i64(continuation, feedback_key, spans);
  config_i64(continuation, context_key, context);
  config_i64(continuation, epoch_key, packet_capacity);
  loom::view::store(proposal, stages, Index{1});
  loom::view::store(warm, stages, Index{2});
  loom::view::store(verify, stages, Index{3});
  loom::view::store(continuation, stages, Index{4});
  loom::view::store(short_stage, stages, Index{5});
}

LOOM_TEMPLATE_DEF(epoch_stages)
EpochStages qwen_epoch_stages(Bytes state, bool mixed, int token_count,
                              int span_count) {
  (void)span_count;
  ControlContextValue context_value = control_context(state);
  Offset origin =
      phase_handles_origin(context_value.provider_origin, mixed);
  auto state_i32 = loom::buffer::cast<int>(state);
  auto stages = loom::buffer::view<6>(state_i32, origin, {});
  int general = loom::view::load(stages, Index{0});
  int short_stage = loom::view::load(stages, Index{5});
  unsigned int token_count_u = static_cast<unsigned int>(token_count);
  unsigned int tile = 16u;
  bool below_tile = token_count_u < tile;
  int target = below_tile ? short_stage : general;
  int proposal = loom::view::load(stages, Index{1});
  int warm = loom::view::load(stages, Index{2});
  int wide = loom::view::load(stages, Index{3});
  int verifier = below_tile ? short_stage : wide;
  int continuation = loom::view::load(stages, Index{4});
  return {target, proposal, warm, verifier, continuation};
}

LOOM_TEMPLATE_DEF(epoch_feedback_bank)
bool qwen_feedback_bank(Bytes state, int requested) {
  (void)requested;
  return control_has_draft(state);
}

[[loom::symbol("text_resize_state_v2")]]
ResizeStateValues text_resize_state_v2(Bytes state, long long rows) {
  ControlResizeValue grown_value = control_resize(state, rows);
  Bytes grown = grown_value.state;
  long long packet_capacity = grown_value.packet_capacity;
  long long feedback_capacity = grown_value.feedback_capacity;
  long long context = grown_value.context;
  long long pool = grown_value.pool;
  long long pins = grown_value.pins;
  bool packed = grown_value.packed;
  bool enabled = grown_value.enabled;
  bool dflash = grown_value.dflash;
  StorageValues storage = text_storage(
      packet_capacity, feedback_capacity, context, pool, rows, pins, packed,
      enabled, dflash);
  return {grown, storage.allocations, storage.views, storage.target_origins,
          storage.draft_origins, storage.geometry};
}

[[loom::symbol("text_prepare_v2")]]
PrepareValues text_prepare_v2(long long prefill, long long context,
                              long long pool, long long rows, long long pins,
                              int draft_depth, long long span_budget,
                              Bytes weights, Bytes options) {
  (void)weights;
  (void)options;
  long long packet_capacity = padded_tokens(prefill);
  int c0_i32 = 0;
  unsigned long long u_prefill = static_cast<unsigned long long>(prefill);
  unsigned long long u_context = static_cast<unsigned long long>(context);
  unsigned long long u_pool = static_cast<unsigned long long>(pool);
  unsigned long long u_span =
      static_cast<unsigned long long>(span_budget);
  unsigned long long u_packet =
      static_cast<unsigned long long>(packet_capacity);
  unsigned long long c0 = 0ULL;
  unsigned long long c1 = 1ULL;
  unsigned long long c64 = 64ULL;
  unsigned long long c32768 = 32768ULL;
  unsigned long long host_layers_u =
      static_cast<unsigned long long>(loom::index::cast<long long>(
          qwen4_host_layers));
  unsigned long long retained_u =
      static_cast<unsigned long long>(loom::index::cast<long long>(
          qwen4_retained));
  (void)host_layers_u;
  (void)retained_u;
  unsigned int draft_u = static_cast<unsigned int>(draft_depth);
  bool draft_ok = draft_depth >= c0_i32 && draft_u <= 7u;
  bool has_spans = u_span > c0;
  bool has_pool = u_pool > c0;
  bool context_whole = (u_context % c64) == c0;
  bool small_enough = u_packet <= c32768;
  bool positive = u_prefill > c0 && u_prefill <= c32768;
  bool packed = has_spans && has_pool;
  bool valid = packed && draft_ok && context_whole && small_enough && positive;
  int condition = static_cast<int>(valid);
  auto diagnostic_ptr = loom::buffer::constant(
      "Qwen4-35B-A3B sparse text execution requires pooled packed epochs, "
      "DFlash2 draft depth 0..7, context capacity divisible by 64, and "
      "1..32768 prefill tokens.");
  ConstBytes diagnostic = loom::buffer::root(diagnostic_ptr);
  require(condition, diagnostic);

  auto model_scope_ptr = loom::buffer::constant("model");
  ConstBytes model_scope = loom::buffer::root(model_scope_ptr);
  int model_source = source_scope(model_scope);
  bool enabled = draft_u != 0u;
  bool dflash = enabled;
  int draft_source = c0_i32;
  if (enabled) {
    auto draft_scope_ptr = loom::buffer::constant("draft");
    ConstBytes draft_scope = loom::buffer::root(draft_scope_ptr);
    draft_source = source_scope(draft_scope);
  }

  unsigned long long depth = static_cast<unsigned long long>(draft_u);
  unsigned long long verification = depth + c1;
  unsigned long long fitting = u_prefill / verification;
  unsigned long long bounded = fitting < u_span ? fitting : u_span;
  unsigned long long proposal_capacity_u = bounded > c1 ? bounded : c1;
  long long proposal_capacity =
      static_cast<long long>(proposal_capacity_u);
  Offset provider_bytes{80};
  Bytes state = control_create(packet_capacity, span_budget, context, pool,
                               rows, pins, packed, enabled, dflash,
                               provider_bytes);
  declare_packed_stages(state, false, prefill, span_budget, context, pool,
                        model_source, draft_source, enabled,
                        static_cast<long long>(depth), proposal_capacity,
                        packet_capacity, rows);
  flash_next_ple_prepare(prefill, span_budget, context, pool, model_source,
                         packet_capacity, false, enabled, state);
  auto terminal = loom::buffer::root(loom::buffer::constant("<|im_end|>"));
  StorageValues storage = text_storage(
      packet_capacity, span_budget, context, pool, rows, pins, packed, enabled,
      dflash);
  int shared_stages = 0;
  return {prefill, shared_stages, state, terminal, storage.allocations,
          storage.views, storage.target_origins, storage.draft_origins,
          storage.geometry};
}
