# Qwen4-35B-A3B (native FP8 + expert caching) porting notes

Status: **core port, optimization pass, and DFlash2 speculative decoding
implemented and validated (2026-12-27, `sw-3g9.1`–`.7`, `.6`)**. This file is
the canonical numerical contract, kernel design, validation record, and
remaining limits for the C++/loomcxx port. Evidence below cites:

- the archived checkpoints under `/archive/checkpoints/huggingface/...` (SHA-256
  verified against the preview `model.json.lock`);
- the pinned HF `config.json` / `generation_config.json` / tokenizer-compat
  files from `Qwen/Qwen4-35B-A3B@c93e56b8...` (fetched to git-ignored
  `scratch/qwen4-ref/` for analysis only);
- upstream `transformers` `modeling_qwen4_moe.py` /
  `configuration_qwen4_moe.py` / `masking_utils.py` (main, fetched for
  analysis only);
- the archived Qwen4 Loom preview package
  `/archive/artifacts/qwen4-35b-a3b-loom-preview/3ba5ed1d.../` as semantic and
  layout reference (not our implementation).

## Checkpoint identity and archive

- Publisher checkpoint: **Qwen/Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration`,
  `model_type: qwen4_moe`), Apache-2.0. 35B total / ~3B active, plus 20B n-gram
  embedding table and 2B MTP.

| origin | HF repo | revision | role | files | bytes |
| --- | --- | --- | --- | ---: | ---: |
| `@checkpoint` | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | BF16 package subset: 11 shards (`model-00001`–`model-00011`) + `tokenizer-compat/tokenizer.json` | 12 | 42,072,048,010 |
| `@fp8` | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | native E4M3FN block-scaled FP8 routed experts + BF16 dense/shared/embed/head | 23 shards (`model-00011`–`model-00033`) | 40,965,330,208 |
| `@draft` | `RadixArk/Qwen4-35B-A3B-Dflash2` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | optional DFlash2 draft (`model.safetensors`, 81 BF16 tensors) | 1 | 790,326,352 |

- Archive paths:
  - `/archive/checkpoints/huggingface/Qwen/Qwen4-35B-A3B/c93e56b88723044caa5fb44d752795e41f7a0cc8/`
  - `/archive/checkpoints/huggingface/Qwen/Qwen4-35B-A3B-FP8/96ea0a8503cae69ab63ba4710bce595e50d2998e/`
  - `/archive/checkpoints/huggingface/RadixArk/Qwen4-35B-A3B-Dflash2/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/`
- Local fetched working copy (all weights + package documents): read-only
  reference `/home/stella/workspace/models/qwen4-35b-a3b/fp8-paged-dflash2/`.
  Note the local copy stores the BF16 PLE shard 11 as
  `ple/model-00011-of-00033.safetensors` to avoid basename collision with the
  FP8 shard 11; the archive keeps it at the top level.
- Preview package (reference only, 114 files, 1,493,483 bytes):
  `/archive/artifacts/qwen4-35b-a3b-loom-preview/3ba5ed1db46998eb75c963b125515dfdd6132a08/`.
- SHA-256 checksums and manifest records are under `/archive/manifests/`
  (`Qwen__Qwen4-35B-A3B__c93e56b8.sha256`,
  `Qwen__Qwen4-35B-A3B-FP8__96ea0a85.sha256`,
  `RadixArk__Qwen4-35B-A3B-Dflash2__162f0a55.sha256`).

### Tensor inventory (verified from safetensors headers)

Precision finding (do not guess / do not requantize):

- **Only routed experts are FP8** in the `-FP8` checkpoint. Its
  `quantization_config` (`fp8_config.json`) has `quant_method: fp8`,
  `activation_scheme: dynamic`, `weight_block_size: [128, 128]`,
  `weight_per_tensor: false`, `act_per_tensor: false`,
  `modules_to_convert: ["ple.ple_embedding.ngram_embedding"]`, and
  `modules_to_not_convert` lists every dense/shared/embed/head/GDN/attention/PLE
  projection (no routed expert entries). Tensor dtypes confirm this:
  - 30,720 routed-expert FP8 tensors (`model.language_model.layers.{0..39}.mlp.experts.{0..255}.{gate_proj,up_proj,down_proj}.weight`) at 30,720 F32
    `weight_scale_inv` grids: codes `1,048,576` B + scales `64×4 = 256` B per
    expert/projection → `1,048,832` B stride; `256` experts × 3 projections =
    `805,502,976` B per layer; 40 layers = `32,220,119,040` B (30.007 GiB).
  - `gate_proj`/`up_proj` shape `[512, 2048]`, scale `[4, 16]`;
    `down_proj` shape `[2048, 512]`, scale `[16, 4]`. Codes are row-major as
    stored in the safetensors file; scales are row-major block grid
    `[out/128, in/128]` and are **multipliers** (`code * scale_inv`).
  - Dense, shared expert, router, attention, GDN, hyper-connection, PLE dense
    projections, `embed_tokens` `[248320, 2048]`, and `lm_head`
    `[248320, 2048]` are **BF16**. There are no native dense FP8 matrices;
    the preview program pins this explicitly
    (`projection.loom`: "The released FP8 checkpoint keeps dense and shared
    projections in BF16. Only the routed experts use FP8 and carry per-block
    F32 scales"; `qwen4_projection_bytes` returns 2 bytes/element for native).
  - `mtp.*` (1565 tensors, 0.849 GiB, layer 0 with 256 FP8 experts + full
    attention/QSA indexer + hyper-connections) and `model.visual.*` (333
    tensors, 0.832 GiB) are excluded from the core v0 text variant; they remain
    in the archived shards and are not bound by the card.
- **PLE table is the BF16 checkpoint subset** (`ple` parameter = BF16 shards
  `model-00001`–`model-00010` + the 8 PLE tensors inside `model-00011`, 128
  shards total). Each shard is
  `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`
  `[1,250,028, 128]` BF16 = 320,007,168 B; 128 shards =
  `40,960,917,504` B (38.148 GiB), 160,003,584 padded rows total. The `-FP8`
  checkpoint shard 11 also contains FP8 copies of shards 120–127
  (1.192 GiB) which the preview card does not bind; the PLE path stays BF16.
- BF16 checkpoint extras that are not bound: `model.visual.*` (7 tensors) and
  `model.language_model.layers.0.mlp.experts.gate_up_proj` (1 GiB fused record
  superseded by the per-expert FP8 tensors).
- Dense bank byte totals in the `-FP8` shards (excluding visual, MTP, routed
  experts, and unused FP8 PLE shards):
  - global BF16 (`embed_tokens`, `lm_head`, `hyper_connection_mixer.*`):
    `2,042,642,432` B (1.902 GiB);
  - per-layer dense BF16 (attention/QSA+indexer, GDN, routers, shared expert,
    hyper-connections): `3,566,004,480` B (3.321 GiB);
  - PLE dense (`key_proj`, `value_proj`, `conv1d`, `norm_*`, extractor
    metadata): `42,058,008` B (0.039 GiB).
- The preview card's variant `fp8-paged-dflash2` binds parameters
  `model` (all 23 FP8 shards), `ple` (11 BF16 shards), `draft` (1 shard) and
  tokenizer `text` = `tokenizer.json` (`@checkpoint/tokenizer-compat/tokenizer.json`,
  `format: huggingface-json`).

## Production context update (2026-12-27, model owner direction)

The preview-card 8,192-token context and 2,048-token default output limits
were bring-up artifacts. As owner, the production card now pins **262,144
tokens (256K)** on `paged-chat`, `paged-chat-longctx` (long-prefill/long-output
variant), and `fp8-paged-dflash2`, with default output limits raised to
`32,768` (`262,144` on longctx). QSA/paging predicates and config ranges
admit positions 0..262,143 and context capacity 262,144. Device pool admission
remains elastic: each request's prompt/output/context backs fewer pages on
demand within the 44 GiB GPU 1 pool; the persistent service stack needs
revalidation after card reload (see README/status). This model is owned for
Gabby integration; further production tuning (prefill capacity, cache/context
budgets) is tracked in workspace Gabby design.

## Architecture

From `bf16_config.json` `text_config` and `modeling_qwen4_moe.py`:

- 40 decoder layers, hidden size 2048, vocab 248,320, RMSNorm eps `1e-6`.
- Layer schedule: 10 groups of `3 × linear_attention (Gated DeltaNet) + 1 ×
  full_attention (Qwen Sparse Attention, QSA)`. `full_attention_interval: 4`;
  `layer_types[3,7,11,...,39] = full_attention`; preview uses
  `kind = layer % 4; indexed = kind == 3`.
- **4-stream hyper-connections** (`hc_count=4`, lowrank 256) around both the
  attention/GDN sublayer and the MoE sublayer, plus one final
  `hyper_connection_mixer` (no block injection). Hidden state carried between
  layers is `[4 streams][2048] = 8192`-wide.
- **Gated DeltaNet** (30 layers): 16 key/query heads × 128, 32 value heads ×
  128; `linear_conv_kernel_dim=4`; F32 recurrence state per value head
  `[128 k][128 v]`.
- **QSA** (10 layers): 16 query heads / 2 KV heads × 256; partial RoPE on 64 of
  256 dims (`partial_rotary_factor=0.25`, Neox pairing, `rope_theta=10,000,000`);
  fused per-head output gate (`q_proj` emits query+gate); QK-RMSNorm; QSA token
  indexer: MQA 4 query heads / 1 shared key head × 128,
  `indexer_compress_ratio=4`, `indexer_budget=2048` tokens (512 complete
  4-token blocks), plus up to 3 tail tokens.
- **MoE**: 256 routed experts top-8 + 1 shared expert; expert intermediate 512;
  `mlp.gate.weight` `[256,2048]` BF16; `shared_expert_gate` `[1,2048]` BF16.
- **PLE** (`ple_layer_ids: [2]`, one-indexed → 0-based **layer 1**; tensors live
  at `model.language_model.layers.1.ple.*`): n-gram hashing with `ngram_size=3`,
  `heads_per_ngram=8` (16 heads: 8 bigram + 8 trigram), `ple_embed_dim=2048`
  (128 per head), `ngram_vocab_size_base=10,000,000`,
  `make_ngram_vocab_size_divisible_by=512`, `split_ngram_parts=128`,
  `ple_conv_kernel_size=4`, dilation `ngram_size=3`.
- **MTP/draft**: the checkpoint has 1 MTP layer (`mtp.*`, `mtp.hybrid: true`,
  full-attention layer); DFlash2 uses the separate 5-layer BF16 draft sidecar
  (`@draft`, 790 MB, hidden 2048, 16 query / 2 KV heads, mask id 248077,
  feature taps from the target every 4th hidden stream). DFlash2 speculative
  decoding is implemented (`sw-3g9.6`); the vision encoder
  (`model.visual.*`, 27 blocks, hidden 1152) is deferred.
- **Context**: native `max_position_embeddings=1,048,576`; production presets
  pin `262,144` (256K) for all presets (the preview 8,192/200,000 values were
  bring-up artifacts). Source config bounds (`flash_next.context_capacity`,
  `qwen38.attention.cache_capacity`, QSA selection/paging predicates) already
  admit 262,144 positions with inclusive ranges.

## Numerical contract

All activations are BF16 unless noted; all reductions/accumulations are F32
unless noted. The HF modeling code and the preview Loom kernels agree on the
rounding boundaries described below; where preview pins an explicit BF16
rounding point it is called out.

### Embedding and initial hyper-connection state

- `h = embed_tokens[token]` (`[248320,2048]` BF16).
- Initial hidden state is `repeat(h, 4)` over the feature dimension:
  `[h, h, h, h]` (streams 0..3), 8192-wide. (`modeling_qwen4_moe.py`
  `hidden_states = hidden_states.repeat(1, 1, self.config.hc_count)`).
- The final hidden state passes through `hyper_connection_mixer` (a
  `GatedResidual` with `use_combine=False`) before `lm_head`.

### RMSNorm

- `Qwen4MoeTextRMSNorm` (`modeling_qwen4_moe.py`): **centered** weights
  `y = x_f32 * rsqrt(mean(x_f32^2) + eps) * (1 + weight_f32)`, then cast back to
  input dtype (BF16). `eps=1e-6`. Load-initialized weights are zero (so `1+w`).
- PLE norms and hyper-connection `hc_norm` use `group_size=2048` (four
  independent 2048-wide RMS groups over an 8192-wide vector), still multiplied
  by `(1 + weight)` per channel (`weight` is 8192-long).
- `linear_attn.norm.weight` is `Qwen4MoeTextRMSNormGated`: **not centered**
  (initialized to ones), see GDN below. Preview pins its parameter transform as
  `widen/` (plain BF16→F32 extension) whereas centered norms use `gamma/`
  (`x + 1`).
- Final `hyper_connection_mixer.hc_norm` is centered over 4 groups of 2048.

### Hyper-connections (`GatedResidual`)

For an 8192-wide `hyper_input` (four streams `s0..s3` of 2048):

1. `n = norm(hc_norm, hyper_input)` (grouped centered RMSNorm, BF16).
2. `m = silu(n @ input_mix_weight_down.T / 4)` (down `[256,8192]` BF16 linear,
   output BF16; divide by `hc_count=4`, SiLU).
3. `m = sigmoid(m @ input_mix_weight_up.T)` (up `[8192,256]`, output BF16).
4. `mixed = mean_over_streams( m.unflatten(4,2048) * n.unflatten(4,2048) )`
   → 2048-wide BF16.
5. `injection_weights = 2 * sigmoid(n @ block_inject_weight.T / 4)` → four
   BF16 weights (`block_inject_weight` `[4,8192]`). Absent for the final mixer.
- Sublayer application: `injection[r] = injection_weights[r] * sublayer_out`
  (2048-wide BF16); new hidden state `hyper_input + injection.flatten(4 streams)`
  = 8192-wide, stream-major (`[stream0(2048), stream1, stream2, stream3]`).
- Layer 0 receives the repeated embedding as `hyper_input`; every sublayer
  output (attention/GDN or MoE) is injected additively per stream.

### Gated DeltaNet (`linear_attention` layers)

Weights per layer: `linear_attn.in_proj_qkv.weight` `[8192,2048]`,
`in_proj_z.weight` `[4096,2048]`, `in_proj_b.weight` `[32,2048]`,
`in_proj_a.weight` `[32,2048]`, `conv1d.weight` `[8192,1,4]`,
`A_log` `[32]`, `dt_bias` `[32]`, `norm.weight` `[128]`,
`out_proj.weight` `[2048,4096]` (all BF16 in the native checkpoint).

- `qkv = x @ in_proj_qkv.T` → 8192; split `Q[2048] | K[2048] | V[4096]`
  (`16×128`, `16×128`, `32×128`).
- `z = (x @ in_proj_z.T).reshape(seq,32,128)`;
  `b = x @ in_proj_b.T`; `a = x @ in_proj_a.T` (32 each).
- Causal depthwise convolution over the 8192 concatenated channels, kernel 4,
  no bias, left padding 3, SiLU. Three previous input rows per channel are
  retained in row state (`conv_state`), initialized to zero.
- `beta = sigmoid(b)`; `g = -exp(A_log_f32) * softplus(a_f32 + dt_bias_f32)`
  (F32 gates; preview precomputes `decay/` = `-exp(A_log)` and `widen/` of
  conv/dt_bias/norm).
- Q/K L2-normalized per 128-element head with `eps=1e-6` in F32:
  `x / sqrt(sum(x^2) + eps)`; query additionally scaled by `1/sqrt(128)`.
- Gated delta rule, F32 per value head (`v_head` maps to key head
  `v_head // 2` via `repeat_interleave`), state `S[128 keys][128 values]`:
  ```
  S = S * exp(g_t)
  kv_mem = sum_k S[k, :] * k_t[k]
  delta = (v_t - kv_mem) * beta_t
  S += outer(k_t, delta)
  out_t = sum_k S[k, :] * q_t[k]
  ```
- Output gating `Qwen4MoeTextRMSNormGated`: per 128-wide value head,
  `normed = x_f32 * rsqrt(mean(x_f32^2)+eps)`; cast to BF16, multiply by
  `norm.weight` (BF16, not centered); multiply by `sigmoid(z_f32)` (F32, per
  `output_gate_type: "sigmoid"` in `bf16_config.json`, HF
  `Qwen4MoeTextRMSNormGated(activation=config.output_gate_type or hidden_act)`,
  and preview `gdn_gate`), cast to BF16. (Correction 2026-12-27: an earlier
  draft of this note said `SiLU`; the checkpoint/HF/preview oracle pins
  `sigmoid`.) Preview uses the same gate (`widen/...norm.weight` no `+1`).
- `out_proj` `[2048,4096]` BF16 linear back to 2048, then injected into the
  four streams by the attention hyper-connection.
- Row state per GDN layer: F32 recurrent state `32×128×128` (2 MiB/layer) +
  conv history `8192×3` BF16 rows; preview layout in
  `program/text/qwen_sparse/layout.loom` + `motif/tensor/gated_delta.loom`.

### QSA full attention (`full_attention` / `indexed_attention` layers 3,7,...,39)

Weights: `self_attn.q_proj` `[8192,2048]`, `k_proj` `[512,2048]`,
`v_proj` `[512,2048]`, `o_proj` `[2048,4096]`, `q_norm`/`k_norm` `[256]`,
`indexer.index_qk_proj` `[640,2048]`, `indexer.q_layernorm` `[128]`,
`indexer.k_layernorm` `[128]` (all BF16).

- `q_proj` output viewed `(16, 512)` splits into query `[16,256]` and gate
  `[16,256]` (chunk along last dim). `gate` is flattened `[4096]`.
- Centered RMSNorm on Q and K per 256-wide head (`q_norm`, `k_norm`); V is raw.
- RoPE: partial 64 of 256 dims. `inv_freq[i] = 1 / theta^(2i/64)`,
  `theta=10,000,000`, `i=0..31`. Text-only uses one scalar position `t` for
  all three M-RoPE axes (identical frequencies; `recomposition_frequencies`
  leaves them unchanged). `cos/sin` are 64-wide (`cat(freq32, freq32)`) and
  applied Neox-style: for `i<32`,
  `rot[i] = x[i]*cos[i] - x[i+32]*sin[i]`,
  `rot[i+32] = x[i+32]*cos[i+32] + x[i]*sin[i+32]`; dims 64..255 pass through.
  Preview computes sine/cosine as BF16 at token positions
  (`qsa_rotary_coefficients`), and `qsa_normalize_rotate` rounds the normalized
  value to BF16, casts to F32 for rotation, then rounds to BF16.
- KV heads: GQA 8 query heads per KV head (`16/2`), head_dim 256, scaling
  `1/sqrt(256) = 1/16`. Attention scores/softmax in F32; causal over the
  selected token set (see indexer). Output is multiplied by `sigmoid(gate)`
  (per channel) before `o_proj` `[2048,4096]`.
- **Indexer**: `qk = hidden @ index_qk_proj.T` → first 512 = 4 query heads ×
  128, last 128 = 1 shared key head × 128.
  - Indexer query: centered `q_layernorm` per 128-wide head, then partial RoPE
    on first 64 dims with the same position frequencies.
  - Indexer key states: raw key `[128]` concatenated with that token's
    `cos[64]` and `sin[64]` → 256-wide state. Compression groups of 4
    consecutive tokens (with retained tail across epochs): for each complete
    group, mean the 4 raw key vectors in F32, cast to BF16, apply centered
    `k_layernorm`, then partial RoPE using the group's first-token
    `cos/sin`. Incomplete tail (<4 tokens) is retained, not scored.
  - Selection (single sequence, no padding): for query at 0-based position `q`,
    `complete = (q+1)//4` complete groups. Group score =
    `sum_{h=0..3} relu(dot(q_h, k_group)) / sqrt(128)` in F32. If
    `complete <= 512`, all complete groups are selected. Otherwise the top
    `indexer_budget/4 = 512` complete groups by descending score are selected
    (ties resolved by the priority order; logical index mapping; preview
    `qsa_selection.loom` is the exact tie policy). Selected groups expand to
    their 4 token positions; up to 3 tail tokens of the incomplete group
    (`complete*4 .. q`) are always included. Every selected token is causal
    (`<= q`), and attention softmax runs over exactly the selected set (HF
    `build_selection_mask`/`build_attention_mask_from_topk`; preview
    `qsa_attention.loom`/`qsa_score_tiled.loom`).
  - For contexts `<= 2048` tokens (all pinned short fixtures) selection covers
    every causal position, so QSA equals dense causal GQA.
- KV cache: BF16 K/V per token: 2 heads × 256 × 2 (K,V) × 2 B = 2048 B/token/
  layer; compressed indexer keys `[1,128]` BF16 per 4 tokens (64 B/token) plus
  a 3-token tail; preview stores K/V in 4-token panels across 64-token pages
  (`qsa_attention.loom`, `qsa_cohorts.loom`).

### MoE / shared expert

- Router: `logits = hidden_bf16 @ mlp.gate.weight.T` (BF16 output from BF16
  linear, 256 logits), `probs = softmax(logits.float(), dim=-1)` (F32),
  top-8 by probability, renormalize selected probs to sum 1
  (`norm_topk_prob: true`), cast selected weights back to BF16
  (`router_top_value.to(router_logits.dtype)`). Ties: stable order by
  index/implementation; fixtures check real activations.
- Shared expert: BF16 MLP `gate_proj/up_proj` `[512,2048]`, `down_proj`
  `[2048,512]`, `silu(gate) * up`, multiplied by
  `sigmoid(shared_expert_gate(x))` (`[1,2048]`).
- Routed experts: FP8 block-scaled linear (`E4M3FN` codes + F32 scales,
  128×128 blocks). HF `F.linear` on the dequantized weights uses BF16
  arithmetic; the preview native kernel accumulates per output in F32 using
  the E4M3 codes and block scales **without requantizing the BF16 input**:
  `y[o] = sum_i x_bf16[i] * code[o,i] * scale[o//128, i//128]` with F32
  accumulation and BF16 output rounding (preview `linear_floating_products4`,
  `projection.loom`). Gate/up run together, `silu(gate)*up`, then `down`.
  No per-token FP8 decode/repack; expert records are copied verbatim.
- Combine: `output = sum_{r=0..7} weight_r * expert_r(x) + shared` (BF16 result,
  HF adds routed sum then shared in BF16; preview `experts_combine` matches with
  explicitBF16 rounding — pin differential in unit tests).

### PLE (Per-Layer Embedding, layer 1)

Weights at `model.language_model.layers.1.ple.*`: `key_proj.weight` `[8192,2048]`,
`value_proj.weight` `[2048,2048]`, `norm_key/norm_query/norm_conv.weight` `[8192]`
(all centered grouped RMSNorm, group 2048), `conv1d.weight` `[8192,1,4]`
(dilation 3, no bias), `ple_embedding.layer_multipliers` I64 `[3]`,
`ple_embedding.ngram_heads_offsets` I64 `[16]`,
`ple_embedding.ngram_heads_vocab_sizes` I64 `[16]`, and the 128 BF16 table
shards `[1,250,028,128]`.

Exact pinned constants (recomputed from HF `modeling_qwen4_moe.py` and matching
the preview `config.loom` values):

- `layer_multipliers = [23703573157769, 20109073645365, 8052911324071]`
  (SplitMix64 with `epoch=1234`, `ple_layer_index=0`, `GOLDEN_GAMMA`, modulus
  `2^63-1 // 248320 // 2`, odd).
- 16 prime head vocab sizes (first primes above 10,000,000, in order):
  `10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169,
  10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271,
  10000303, 10000339`; cumulative offsets start `0, 10000019, 20000098,
  30000201, ...`; total `160,003,086` rows, padded to multiple of 512 =
  `160,003,584` rows = `128 shards × 1,250,028 rows`.
- Per token `t` with history `[prev2, prev1]` (initialized to EOS `248044`,
  per-row retained across epochs):
  - `current = token[t]`, `previous = token[t-1] or retained`, `older =
    token[t-2] or retained`; if `previous == EOS(248044)` then `older` is
    forced to `248044` (EOS reset rule; preview `ple_hash.loom`,
    `_shift_right_ignore_eos` in HF).
  - `bigram = (current * mult[0]) XOR (previous * mult[1])`,
    `trigram = bigram XOR (older * mult[2])` (int64 wrapping arithmetic).
  - rows 0..7: `unsigned(bigram) % prime[i] + offset[i]` for `i=0..7`;
    rows 8..15: same with `trigram`. Row ids are global table rows, mapped to
    shard = row // 1,250,028, local = row % 1,250,028 (preview `ple_table.loom`
    reads the 128 shards as file windows of 256 B rows =
    `128×BF16`; row payload is 256 bytes).
  - 16 rows × 128 BF16 = 2048-wide `embeddings` (head-major concatenation:
    head 0 128 values, head 1 ...).
- PLE injection into the 8192-wide hidden state before layer 1's
  attention hyper-connection:
  1. `key = norm_key(key_proj(embeddings))` → `(4 streams, 2048)` (8192,
     grouped centered RMSNorm).
  2. `value = value_proj(embeddings)` → 2048.
  3. `query = norm_query(hidden_states)` → 8192 grouped centered RMSNorm.
  4. per stream `s`: `gate_s = dot(key_s, query_s) / sqrt(2048)`;
     `gate_s = sign(gate_s) * sqrt(max(|gate_s|, 1e-6))`.
  5. `gated_value_s = sigmoid(gate_s) * value` (all four streams share
     `value`), flatten to 8192.
  6. `normed = norm_conv(gated_value)` (grouped centered RMSNorm).
  7. Depthwise causal conv over 8192 channels, kernel 4, **dilation 3**, no
     bias, left padding 9, SiLU, using a retained 9-row history state per row
     (taps at `t-9, t-6, t-3, t`; preview `ple_consumer.loom` uses the
     retained history and the same weights; HF `ngram_size` dilation).
  8. `ple_out = gated_value + conv_out` (8192-wide, BF16), then
     `hidden_states += ple_out` before the layer's `attn_hyper_connection`.
- PLE table access is file-window paged: 128 files (BF16 shards), 256 B rows,
  LRU cache of `qwen_sparse.ple.cache_rows` (default 131,072 rows × 256 B =
  32 MiB payload + 8 B tag/entry metadata; preview `ple_cache_layout.loom`,
  `ple_cache.loom`, `ple_cache_lookup.loom`), with `source_scope("ple")`,
  `parameters.file`, `experimental.hal.file.read_indirect` shard reads,
  coalesced per-token uniqueness and publish-after-fence (`file_row_reserve`/
  `file_row_publish`). No per-token network or host-side table materialization;
  table rows are never committed to the repo.

### Output head and sampling

- Final hidden state = `hyper_connection_mixer(hidden)` (mixed input only,
  2048-wide). Logits = `hidden @ lm_head.T` where `lm_head` is BF16
  `[248320, 2048]` (dense BF16 in the native checkpoint; Q6_K only exists in
  the GGUF recipes, out of scope).
- EOS ids (`generation_config.json`): `[248046, 248044]` (`<|im_end|>`,
  `<|endoftext|>`); `bos_token_id=248044`; `pad_token_id=248044`.
- Greedy = argmax over finite logits with the preview tie key
  (`sampling_key`: larger logit, then smaller ID; signed zero equal).
- Sampling (text service ABI 2 `sampling` option, preview
  `motif/tensor/sampling.loom` + `random.loom`):
  - temperature scaling, top-k cap, top-p nucleus over all permitted scores
    (strict order key; highest-ranked always survives);
  - categorical draw via exponential races with stateless Philox4x32-10
    (10 rounds, counters `(id, position_lo, position_hi, domain)`, key
    `(seed_lo, seed_hi)`) and half-bin F32 uniforms;
  - `sampling.categorical_excluding` skips a forbidden token id; the request
    seed + absolute position determines the draw deterministically by token id,
    independent of dispatch/wave order.
  - Pin fixed-seed fixtures against this algorithm (HF's PyTorch RNG differs;
    the Loom text ABI is the implementation contract for seeded draws).

### Tokenizer and chat template

- Tokenizer asset: `tokenizer-compat/tokenizer.json` (BPE byte-level, vocab
  248,044 base tokens + 33 added tokens up to 248,076; `vocab_size=248,320`,
  276 reserved slots). Control tokens (verified in `tokenizer.json`): EOS
  `<|endoftext|>` 248044, `<|im_start|>` 248045, `<|im_end|>` 248046,
  `<tool_call>` 248058, `</tool_call>` 248059, `<tool_response>` 248066,
  `</tool_response>` 248067, `<think>` 248068, `</think>` 248069,
  `<|image_pad|>` 248056, `<|video_pad|>` 248057, `<|audio_pad|>` 248076.
- The reference tokenizer (`tokenization_qwen4.py`, `encoding_qwen4.py`) is a
  segment-based encoder: protocol scaffold segments tokenize with
  `allow_special=True` (control tokens recognized); message content, reasoning
  text, tool schemas and tool-call markup tokenize with `allow_special=False`
  (special-looking substrings remain ordinary text — anti-injection). Byte-level
  BPE uses the pretokenizer regex
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  and the tokenizer.json merges (no BOS token).
- Chat template semantics (pinned against `encoding_qwen4.py` and
  `tokenizer-compat/chat_template.jinja`):
  - Prompt always starts with a system turn
    `<|im_start|>system\nReasoning effort is set to {effort}.` where `effort`
    ∈ `off|low|high|xhigh` (default `high`; `enable_thinking=false` ↔
    `reasoning_effort=off`; conflicting values are rejected).
  - Tools (optional) append after the first system content:
    `\n\n# Tools\n\nYou may call one or more functions to assist with the user
    query.\n\nYou are provided with function signatures within <tools></tools>
    XML tags:\n<tools>\n` + one JSON schema per line (data segment) +
    `</tools>\n\nIf you choose to call a function, use exactly this format:\n`
    + `<tool_call>\n` (control) +
    `<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n`
    (data) + `</tool_call>` (control); then `<|im_end|>\n`.
  - Roles: `developer` is rendered as `system`; `user`/`tool`/`assistant`
    framing `<|im_start|>{role}\n...<|im_end|>\n`; tool messages render
    `<|im_start|>tool\n{content}\n<|im_end|>\n`; tool-result runs are reordered
    by matching `tool_call_id` to the preceding assistant's `tool_calls`.
  - Assistant history: `<|im_start|>assistant\n` + `<think>` (control) +
    trimmed reasoning (data, empty allowed) + `</think>` (control) + trimmed
    content (data) + rendered tool calls
    (`<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>`
    with arguments as JSON dict/string/list normalized in order) +
    `<|im_end|>`.
  - Generation prompt: `<|im_start|>assistant\n` + `<think>`; with
    `reasoning_effort=off` additionally `</think>` immediately (no newline).
  - `preserve_thinking` (default true): when false, reasoning is dropped from
    assistant turns before the last user turn; an assistant turn at/after the
    last user keeps trimmed reasoning. For `effort=off` and empty reasoning the
    history think block is `<think></think>`.
  - Templates/segments tokenized as described; fixtures in
    `test/fixtures/chat_cases.json` pin exact token IDs for representative
    conversations (plain,<think> off/low/high/xhigh, preserve_thinking,
    tools, tool-call history, tool result ordering).
- Preview Loom card identity: `model.id = "Qwen/Qwen4-35B-A3B"`,
  service `chat` (`kind: text`, `version: 2`, options `["sampling"]`).

## Package architecture

Planned direct C++/loomcxx Loom package (mirroring `sources/qwen3-coder-next`,
no `.loom` programs as source of record; `weights.loom` remains Loom IR for the
weight-policy loader as in qwen3-coder-next). See `sw-3g9.2`–`.5`.

- `model.json`: card with origins `@checkpoint` (BF16 PLE subset + tokenizer),
  `@fp8` (model shards), optional `@draft` (DFlash2 sidecar; implemented in
  `sw-3g9.6`), services `chat` (`text` v2 + `sampling`), variants `fp8-paged`
  (and long-context preset) and `fp8-paged-dflash2`, presets `paged-chat`
  (rows 8, ctx 262144, prefill 384, max_tokens 32768, max_sessions 8),
  `paged-chat-longctx` (rows 2, ctx 262144, prefill 8192, max_tokens 262144,
  max_sessions 2), and `fp8-paged-dflash2` (rows 8, ctx 262144, prefill 384,
  `draft_depth=7`, max_tokens 32768, max_sessions 8). Default variant config:
  `qwen4.experts.host_layers = 40`, `qwen4.experts.retained = 200` (same as
  preview; validate pool fit on 48 GiB GPU 1 + 128 GiB host, adjust with
  measurements if needed).
- Parameters: `model` = 23 FP8 shards; `ple` = 11 BF16 shards (`@checkpoint`
  shards 1–10 + `ple/model-00011` path alias); tokenizer =
  `tokenizer-compat/tokenizer.json` (`huggingface-json`). Weights are never
  committed; serving uses git-ignored `parameter/` links/copies + `tokenizer.json`.
  Offline fetch plan: `loom-fetch model.json --origin=checkpoint=... --origin=fp8=...
  --preset=paged-chat --offline --output <ignored dir>` or pre-populated
  `parameter/` links from `/archive` (verify no writes to `/archive`).
- Model program modules (C++ files planned under `program/model`, `motif`,
  `program/service`, mirroring qwen3-coder-next):
  - `model.h` / `model_math.h`: config defs/providers split across TUs, shared
    geometry (`40` layers, `2048/8192`, `248320` vocab, `30 GDN/10 QSA`, `4`
    streams, `256/8/512` MoE, `16` PLE heads), template families.
  - `config.cxx`, `layout.cxx`, `expert_storage.cxx`: card-overridable config
    (`qwen4.experts.host_layers`, `qwen4.experts.retained`,
    `qwen_sparse.ple.cache_rows`, `flash_next.*`, `qwen38.packet_capacity`).
  - `linear.cxx`: BF16 dense projections (embedding, attention/GDN/PLE/shared
    dense, router, head), centered/plain RMSNorm, SwiGLU, GDN conv/norm facets.
  - `experts.cxx`: native E4M3FN 128×128 block-scaled routed expert
    gate/up/down + combine (F32 accumulation, BF16 rounding), shared expert,
    top-8 router; host bank + per-layer MRU cache + spill + commit-on-fill
    (adapted from qwen3-coder-next `motif/tensor/{expert_cache,expert_routes}.cxx`,
    `program/model/{experts,expert_storage}.cxx`, `program/service/qwen_sparse/
    expert_cache.cxx`).
  - `attention.cxx` / `qsa.cxx`: BF16 paged KV QSA attention with split-K
    decode/merge, QK-norm, partial Neox RoPE, output gate, indexer compression
    and block selection (`indexer_budget=2048`, ratio 4, tail).
  - `hyperconnection.cxx`: grouped RMSNorm, low-rank down/up, SiLU/sigmoid
    mixer, block injection and stream combine.
  - `ple.cxx`: n-gram hash, file-window table access (`source_scope("ple")`,
    `read_indirect`, 128 shards × 256 B rows), MRU row cache + commit, PLE
    projection/gating/grouped norms/dilated conv and 9-row history state.
  - `head.cxx`: final mixer, lm_head BF16 vocabulary projection, output row
    selection, greedy/seeded sampling (`motif/tensor/{sampling,random}.cxx`).
  - `prepare.cxx`: cold stages/parameter policy (`prepare.parameter` for dense
    `model`, `prepare.host_parameter` for routed experts; PLE scope files for
    the table), widen/gamma/decay transforms (`widen/` = BF16→F32, `gamma/` =
    `x+1`, `decay/` = `-exp(A_log)`), panels for BF16 dense matrices.
  - `program/service/qwen4/*`: text ABI 2 (`text_prepare_v2`,
    `text_resize_v2`, `text_encode_epoch_v2`, etc. matching the fork's
    qwen3-coder-next plumbing) with Qwen4 chat/reasoning/tools control
    (`chat_qwen4.cxx` direct C++ with byte-for-byte oracle tests), sessions,
    epoch/publication, cancellation, sampling, PLE/hyperconnection/QSA state
    layout (row tables, page maps, QSA KV pool, GDN state, PLE history/cache).
  - `program/model/weights.loom`: parameter policy loader (kept as Loom IR per
    guide; native recipe only — DFlash2 draft parameters are handled in
    `program/model/draft.cxx` and `program/service/qwen_sparse/dflash.cxx`).
- `test/`: `loom/*.loom` check.case kernel tests, `run_loom_unit.py`,
  `smoke_chat.py`, `prefill_boundary.py`, fixtures under `test/fixtures/`,
  oracle harness under `tools/`.

### Memory / capacity plan (to be validated on hardware in `.5`)

- Host expert bank (`%cold` via `prepare.host_parameter`): 40 layers × 3
  projections × 256 experts × 1,048,832 B = `32,220,119,040` B (`30.007 GiB`)
  in device-visible host RAM (GTT 90 GiB limit already configured; both
  `amdgpu.gttsize=92160` and `ttm.pages_limit=23592960` required as in qwen).
- Device dense bank (`%parameters`): BF16 dense ~`5.65 GB` (~5.26 GiB) plus
  prepared F32 widen/gamma copies and BF16 panels (exact reserved bytes recorded
  at `sw-3g9.2`); embedding `[248320,2048]` BF16 = 0.947 GiB, `lm_head` =
  0.947 GiB.
- Per-layer MRU GPU expert cache (`retained=200`): 40 × 200 × 3 × 1,048,832 =
  `25,171,968,000` B (23.44 GiB) in the device residual arena; spill slots for
  routes beyond retained are transient (allocated only when needed).
- PLE table: read-only 38.15 GiB over 128 file windows (not resident); row
  cache default 131,072 × 256 B = 32 MiB + 8 B/row tags (preview sets
  `qwen_sparse.ple.cache_rows = 131072`, configurable power of two in
  `[8, 2^30)`).
- Context/state pool: QSA KV 2048 B/token/layer × 10 layers + indexer
  compressed keys (64 B/token/layer × 10 + tails) → ~21 KiB/token across QSA
  layers; GDN recurrence 2 MiB/layer × 30 = 60 MiB/row + conv history; PLE
  history 9 rows × 8192 × 2 B = 144 KiB/row; row tables/mappings. Estimated
  ~9 GB for 2×200k rows and ~0.7 GB for 8×8k rows; validate with exact layouts.
- GPU 1 limit: 48,301,604,864 B total VRAM (44.98 GiB visible), serving pool
  planned `--pool_backing=elastic --memory_bytes=44gib`; 204 W cap maintained.

## Open questions / deferred items

- Retain `retained=200` at `44 GiB` pool with the exact prepared dense bytes:
  need the real pool committed/peak from the test server (`sw-3g9.5`); lower
  `retained` or split host layers if the 44 GiB pool cannot hold cache + KV +
  workspace. (Preview served the same variant at 48 GiB in its environment;
  verify on this host.)
- Exact tie policy of QSA `topk` vs preview `qsa.select` histogram for
  identical block scores at long context (`>2048` tokens): pin a long-context
  selection fixture and compare preview program output/`qsa.select`.
- `select_compression_indices` with `include_tail`: tail tokens are appended
  after the top-block expansion; confirm preview/host order equivalence for
  logits (attention is order-invariant over the selected set; only the mask
  matters).
- Seeded sampling fixture: HF `generate` RNG is not the Loom contract; the
  fixture pins the preview/Loom Philox exponential-race algorithm, and the
  contract documents that seeded draws are device-stable by `(seed, position,
  token id)`.
- Optimization (`sw-3g9.7`) and DFlash2 speculative decode (`sw-3g9.6`) are
  implemented and recorded in the validation record below. Media-hub
  integration (`sw-3g9.8`) and the vision projector remain out of core scope
  and are not bonded by the v0 card.
- Loom fork API gaps: none identified for the core port yet; preview uses
  `prepare.host_parameter`, `source_scope`, `experimental.hal.file.read_indirect`
  which exist in the fork baseline. Record exact errors and ask the lead rather
  than changing `hrx-system` if any gap appears.

## Validation record

(to be filled by the porting agent at `sw-3g9.5` with commands, commits,
device/pool, compile/unit/sanitizer/smoke/boundary/bench numbers and caveats;
GPU 1 `amdgpu://1` single-card under `tools/gpu-lock`, 204 W cap; CPU
`--device=task --pool_backing=fixed`.)

### 2026-12-27 — `sw-3g9.2` progress (partial; bead remains open)

Implemented and checked on CPU (`--device=task`):

- `program/model/expert_storage.cxx`: completed native expert geometry and
  providers (`qwen4_expert_extent` = 1,048,832 B; `qwen4_expert_layout` native
  format 0; `qwen4_cache_extent`; `qwen4_overflow_bytes`; template families
  `qwen_sparse.expert.{bounds,records,strides,placement,storage}` with
  `host_layers=40`, `retained=200`, record rows 64). Verified:
  `test/loom/model_storage_test.loom` — extent 1,048,832; cache extent for
  host=40/retained=200: layers 40, directory stride 2,304, directories 92,160,
  bank 8,390,656,000, total 25,172,060,160; overflow bytes at 384 tokens =
  58,734,592; layers/groups 40/10.
- `program/model/ple.cxx`: portable PLE n-gram hash kernel
  (`qwen4_ple_hash`, history update, EOS reset, token fields) and the
  file-window layout helpers (`qwen_sparse.ple.cache_layout`,
  `qwen_sparse.ple.request_layout`). Verified against
  `tools/qwen4_oracle.py` fixtures:
  `python3 test/run_loom_unit.py --device=task` -> 4/4 cases pass
  (`ple_hash_sequence_and_history`, `ple_hash_eos_reset`,
  `ple_hash_tail_guard`, `ple_layouts`); same on
  `--device=task --target=x86:scalar`. Cache layout for 8 tokens =
  34,767,616 B (header 131,072, directory 131,328, payload 1,179,904,
  mapping 34,767,104); request layout = 8,256 B / records offset 64.
- `--sanitizer=access` on the `task` device fails in the HAL runtime before the
  tests run (`UNIMPLEMENTED; HAL backend does not support requested runtime
  feature flags 0x3; creating device 'task'`); access-sanitized runs of the GPU
  kernel suites are deferred to `sw-3g9.5` under `tools/gpu-lock`.

Completed after that partial `.2` report (recorded in the integrated
validation section below): `prepare.host_parameter` bank binding and
`weights.loom` gather policy, per-layer MRU GPU expert cache route/fill/commit
kernels + spill bank, native E4M3FN block-scaled expert gate/up/down math
(F32 scales, BF16 input, no activation quantization), PLE
`source_scope`/`parameters.file`/`read_indirect` shard reads + row
reserve/publish/lookup kernels and their GPU guard/tail tests. No `.loom`
implementation programs were added; `weights.loom` is retained only for the
parameter-policy loader per the guide.

### 2026-12-27 — foundation (`sw-3g9.1`)

- Contract pinned from `bf16_config.json`, FP8/BF16 safetensors headers,
  `modeling_qwen4_moe.py`/`masking_utils.py`, `encoding_qwen4.py`, and the
  archived preview package (files cited above).
- Tokenizer/chat-template fixtures generated and checked into
  `test/fixtures/chat_cases.json` by `tools/build_fixtures.py` (reference
  encoder semantics; no weights or tokenizer committed).
- Component reference fixtures in `test/fixtures/component_cases.json`
  generated by `tools/qwen4_oracle.py` (numpy reference math over pinned
  constants and checkpoint slices; see `tools/README.md`).
- Card scaffold `model.json` and package layout added; offline fetch plan
  recorded above.

### 2026-12-27 — integrated model card compile, load, unit, and sanitizer evidence

All GPU 1 runs used `tools/gpu-lock run --owner qwen4-port --bead <id> --mode
functional ...` on `amdgpu://1` only; no lock wait was observed and the 204 W
cap was left unchanged. CPU runs used `--device=task`.

- **Full card compile/registration** (`loom-serve --device=amdgpu://1
  --pool_backing=elastic --memory_bytes=44gib --model=model.json
  --preset=paged-chat`, bead `sw-3g9.3`): `registration=ready`, `error=None`;
  compilation report `commands=7, kernels=63, reused_kernels=69, entries=132,
  warnings=0, errors=0`. Target profile `amdgpu:gfx11-generic` (rdna3 core).
- **Parameter preparation** (`sw-3g9.4`): `parameters.primary.phase=ready` in
  7 s wall from process start (host page cache warm); `backing=elastic`,
  `host_bytes=33,237,237,760`, `reserved_bytes=4,679,073,792`,
  `committed_bytes=0`, `pending_bytes=0`. This exercises the card's parameter
  recipes, BF16 panel transforms, native FP8 expert records, PLE file windows,
  and tokenizer loading against `/archive` symlinks.
- **Offline fetch plan** (`loom-fetch model.json --dry-run --no-lock
  --offline --preset=paged-chat --origin=checkpoint=<bf16 arch> --origin=fp8=<fp8
  arch>`): exit 0, all 23 FP8 shards + 11 BF16 PLE shards + tokenizer resolved.
- **CPU unit checks** (`python3 test/run_loom_unit.py --device=task`,
  `x86:avx2`, 12 files): 44 cases passed; `ple_paging_test` runs 3/4 cases
  (the GPU atomic directory case is skipped), and `expert_cache_test` reports
  0 cases because it is gated to `amdgpu:gfx11-generic` (the x86 target does
  not provide kernel barrier/atomic/work-item-id contracts). Files: dense 6,
  epoch continuation 2, experts FP8 3, expert-cache 0 (GPU-only), GDN 3,
  hyperconnection 7, model storage 1, PLE hash/layout 4, PLE kernels 9, PLE
  paging 3/4, QSA attention 2, QSA selection 4.
- **GPU unit checks** (`--device=amdgpu://1 --out scratch/loom-test-gpu-final`,
  bead `sw-3g9.5`): all 12 files, 47 cases passed (including PLE paging 4/4
  and the two new expert-cache cases). Fixes required during this pass:
  RMSNorm kernels avoid runtime `index.div` (`configure_rms_rows`, grouped
  loops over `group`), continuation compaction uses 32-bit-provable private
  bounds and a byte-offset buffer copy, and the PLE paging fixture expected
  values now match the preview strict-oldest victim tie-break (slot 2 before
  slot 3).
- **GPU access sanitizer** (same runner with `--sanitizer=access`, `--out
  scratch/loom-test-gpu-asan-final`, bead `sw-3g9.5`): all 12 files, 47 cases
  passed. This caught an out-of-bounds private epoch allocation in
  `ple_kernels_test.loom` (epoch tensors were `4xi32` while the span
  header+record view is `9xi32`); the test now allocates `9xi32`.
- **Accepted `x86:scalar` gap:** `--device=task --target=x86:scalar` passes
  storage/layout/continuation/paging/PLE-hash tests but float kernels fail
  in the installed Loom frontend with `LOWERING/034: legalize-math requires a
  target math policy for x86.scalar.core` (e.g. `ple_consumer.cxx`,
  `qsa_attention.cxx`, `linear.cxx`). `x86:avx2` is the supported CPU unit
  target; `x86:scalar` remains a documented toolchain gap, not a model bug.

### 2026-12-27 — chat template, forward oracle, expert-cache, and real-model validation

All GPU 1 runs used `tools/gpu-lock run --owner qwen4-port --bead sw-3g9.N
--mode functional|benchmark -- ...` on `amdgpu://1` only; the 204 W cap was
left unchanged. CPU work used `--device=task` (`x86:avx2`).

- **Qwen4 chat template and tokenizer contract** (`program/service/qwen4/
  chat_qwen4.cxx`, `chat_v2.cxx`; `sw-3g9.4`/`.5`): corrected the oracle and
  fixtures to use the literal Qwen4 control tokens (`[248068]` / `[248069]`),
  fixed assistant reasoning/content ordering, and regenerated the 14-case
  `test/fixtures/chat_cases.json` and 2-case `test/fixtures/forward_cases.json`.
  The renderer covers system effort, tools, developer-to-system mapping, XML
  tool calls, tool-result reordering by `tool_call_id`, `preserve_thinking`,
  and segment-aware anti-injection tokenization. The ignored fixture server
  (`scratch/chatfix/model.json`, not real weights) was queried through the
  standard `/v1/chat/completions` endpoint and reported
  `prompt token counts passed 14 / 14`; its streaming SSE path was separately
  checked with a 2-token request (`finish_reason=length`, chunk deltas and
  `stream_options.include_usage` usage emitted).
- **Forward reference parity**: after fixture regeneration,
  `PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs
  /home/stella/media-hub-ws/.venv/bin/python tools/check_forward_oracle.py
  --all` passed both cases: `what_is_2_plus_2` (`prompt=30 tokens`, generated
  `[17, 478, 220, 17]`, argmax logit `24.0`, runtime `33.15s`) and `hi`
  (`prompt=24 tokens`, generated `[18103, 0, 3437, 579]`, argmax logit
  `24.25`, runtime `24.73s`). Both fixtures are regenerated from the same
  oracle (`tools/README.md`).
- **Expert-cache coverage** (`sw-3g9.2`): added
  `test/loom/expert_cache_test.loom` (gated to `amdgpu:gfx11-generic`) with
  `expert_cache_miss_hit_commit` and `expert_cache_spill_and_commit`.
  It exercises MRU directory slot encoding, task publication, retained-slot
  hit behavior (a complete hit refills nothing even after source banks are
  poisoned), `retained=200` vs `keys=256` spill copies into transient banks,
  and commit publication. Fixes required to make the production cache fill
  legal on the installed frontend: scalar bounded word copies in
  `qwen4_cache_fill_local` (instead of unproven dynamic vector footprints) and
  a nested row/tile loop avoiding AMDGPU dynamic-divisor `index.div`; exposed
  the `qwen4_cache_commit` kernel symbol and added
  `motif/tensor/expert_routes.cxx` to the unit library. GPU result: 12 files,
  47 cases passed (and access-sanitized 47/47); CPU result: 12 files, 44 cases
  passed (`expert_cache_test` contributes 0 CPU cases by design).
- **Full model card compile/registration** after the latest edits
  (`loom-serve --device=amdgpu://1 --pool_backing=elastic
  --memory_bytes=44gib --model=model.json --preset=paged-chat`):
  `registration=ready`; compilation report `commands=7, kernels=63,
  reused_kernels=69, entries=132, warnings=0, errors=0`; parameters
  `phase=ready`, `backing=elastic`, `host_bytes=33,237,237,760`,
  `reserved_bytes=4,679,073,792`, `committed_bytes=0`, `pending_bytes=0` at
  ready. `loom-fetch model.json --dry-run --no-lock --offline
  --preset=paged-chat --origin=checkpoint=<bf16 arch> --origin=fp8=<fp8 arch>`
  exited 0 with all 23 FP8 shards, 11 BF16 PLE shards, and tokenizer resolved.
- **Real GPU 1 server probes/benchmark** (`--mode=benchmark`, one server,
  single card; logs in ignored `scratch/bench_final.out` and
  `scratch/bench_*.json`):
  - Request 1 (`What is 2+2?`, `enable_thinking=false`, `max_tokens=1`,
    `temperature=0`): content `"4"`, prompt 30 tokens, completion 1,
    `prompt_ms=90065.4881` (`0.333090961 tok/s`), `predicted_ms=0` (`0`),
    `queue_ms=3600.93097`; wall `warmup_elapsed=94 s`.
  - Request 2 (same prompt, `max_tokens=4`): content `"4."`,
    `finish_reason=stop`, prompt 30 tokens, completion 3,
    `prompt_ms=90013.6324` (`0.33328285 tok/s`), `predicted_ms=6665.35796`
    (`0.300058903 tok/s`), `queue_ms=1.868496`; wall `decode_elapsed=97 s`.
  - Request 3 (`Hi`, `reasoning_effort=low`, `max_tokens=1`): content `""`,
    `reasoning_content="The"`, prompt 23 tokens, completion 1,
    `prompt_ms=68663.8113` (`0.334965385 tok/s`), `predicted_ms=0`,
    `queue_ms=1.927025`; wall `reasoning_elapsed=69 s`.
  - `/v1/status` before requests reported `registration=ready`,
    `reasoning=true`, levels `["none","low","high","xhigh"]`, default `high`,
    `context_length=8192`; after requests `committed_bytes=4,679,073,792`
    (reserved), `pending_bytes=0`, compilation unchanged. This is a
    correctness-first baseline; optimization is `sw-3g9.7`.
- **Not run end-to-end on the full GPU model:** `test/smoke_chat.py` (its tool
  prompt and 16/8/48-token completions take many minutes each at the measured
  `~0.33 tok/s` prompt and `~0.30 tok/s` decode) and `test/prefill_boundary.py`
  (seven 384-token-class prompt crossings would each take many minutes). The
  chat protocol, tools, multi-turn, and streaming paths are covered by the
  fixture-server checks above; the full model path was probed with the three
  requests above. Do not treat the fixture-server numbers as real-weight
  model performance.

### 2026-12-27 — optimization pass (`sw-3g9.7.1`–`.7.4`)

All GPU 1 runs used `tools/gpu-lock run --owner qwen4-port --bead ... --mode
functional|benchmark -- ...` on `amdgpu://1` only; the 204 W cap was left
unchanged. CPU work used `--device=task` (`x86:avx2`).

- **Correctness fixes found during profiling/parity work:**
  - `program/model/experts.cxx` `qwen4_cache_fill_local`/`qwen4_copy_span`:
    the baseline copy loop only copied one quarter of each 16 KiB expert tile
    (scalar workitem stride 1024 instead of 256/vector4) and launched 64
    workgroups, skipping the 65th tail tile containing the final 256 B of
    F32 block scales. Fixed to a vectorized `Int4` 1024-word copy over the
    complete record with a nested row/tile schedule (65 workgroups ×256
    threads, avoiding AMDGPU dynamic-divisor `index.div`) and scalar tail.
  - `motif/attention/qsa/matrix.cxx` + `program/service/qwen_sparse/
    qsa_matrix.cxx` + `qsa_epoch.cxx`: baseline scalar `qsa_matrix_apply_head`
    consumed only one member token per descriptor block instead of the full
    4-block × 4-member (16-token) panel tile with per-query visibility
    counts. Replaced with vectorized lane-per-channel-tile cohort attention
    over all descriptor members, preserving F32 online softmax chunk order,
    BF16 high/low probability split, `1/16` score scale, rounded attended
    value, and sigmoid output gating. One workgroup per query head, y-workers
    stride cohort groups.
- **Dense/head vectorization (`sw-3g9.7.1`):** `program/model/{linear,
  head}.cxx` now use 8-wide BF16 `dot2f` cohorts (`Qwen4Batch8/4`),
  target-selected lane width/reduction providers (`qwen4.lane_size`,
  `qwen4.reduce_sum`, `qwen4.reduce_sum4`, `qwen4.reduce_max`,
  `qwen4.reduce_min_ui` in `config.cxx`), single-token fast paths for
  decode, vectorized vocabulary/logit publication, and a vectorized
  QSA index projection (`qwen4_index_matrix`).
- **Expert FP8 vectorization (`sw-3g9.7.2`):** `program/model/experts.cxx`
  computes four routes per workgroup with `F8x32` code loads + `BFloat32`/
  `Float16` `dot2f` accumulators, lane-parallel F32 block scales, and
  single-token fast paths while keeping native E4M3FN codes/F32 scales and
  BF16 input/output boundaries unchanged. Router project/select are
  lane-vectorized and use subgroup max/min reductions with stable lower-ID
  tie order.
- **Attention/recurrent/hyper-connection/PLE vectorization (`sw-3g9.7.3`):**
  - `qsa_indexer.cxx`: vector lane rotation/normalization for all query/
    index heads (`qsa_normalize_rotate_axes_vector`), parallel over heads;
    publish-tail copies lane-parallel.
  - `qsa_attention.cxx`: lane-parallel KV append/normalize/rotate with
    parallel value copies.
  - `gdn.cxx`: GDN recurrence now uses 32-key `Float32` lane state vectors
    with 4-lane cluster reductions (`qwen4.reduce_sum4`) for GPU and the
    original scalar column path for CPU; convolution uses lane-owned
    4-channel `Float4` vectors; gated RMSNorm uses subgroup reductions.
  - `hyperconnection.cxx`: vectorized fused `hc_normalize`, `hc_down`,
    `hc_down_inject(_packed)`, `hc_inject_only(_packed)`, `hc_up_mix`,
    `hc_matrix_up`, `hc_combine`, and `hc_combine_normalize` with 8-channel
    lane tiles, cohort-4 token reuse, single-token fast paths, and preserved
    BF16 rounding boundaries.
  - `head.cxx` final hyper-connection mixer (`qwen4_final_hc_*`) vectorized
    and fixed launch grids (previously only 4–32 single-thread workgroups).
  - `ple_consumer.cxx` + `ple.cxx`: PLE gate/normalize now uses 8-channel
    vector norms, BF16 `dot2f` gating, and vectorized gated/conv norms across
    lane workgroups.
  - `embedding` kernels were already vectorized; `qwen4_index_matrix` and
    final HC mixer paths were included in the same pass.
- **Remaining fidelity note:** the vectorized cohort/route4/lane schedules
  reproduce the preview algorithms and numerical contracts at GPU bandwidth,
  but the preview's explicit WMMA fragment specializations (`linear_bf16_tile128`,
  `linear_expert_matrix64_split`, and QSA `vector.mma` tile paths) were not
  translated instruction-for-instruction; the equivalent BF16-cohort/FP8-route4
  and lane-vector paths are used instead. DFlash2 speculative decode was
  implemented subsequently in `sw-3g9.6` (see the dated record below).
- **Parity validation after fixes:**
  - `PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs
    /home/stella/media-hub-ws/.venv/bin/python tools/check_forward_oracle.py
    --all`: passed `what_is_2_plus_2` (`[17, 478, 220, 17]`, argmax `24.0`)
    and `hi` (`[18103, 0, 3437, 579]`, argmax `24.25`).
  - Real GPU 1 server (`/v1/chat/completions`, greedy temperature 0):
    `What is 2+2?`, `enable_thinking=false`, `max_tokens=4` -> content
    `"2 + 2"` (matches oracle fixture tokens); `Hi`, `enable_thinking=false`,
    `max_tokens=4` -> content `"Hey! What's"` (matches oracle fixture tokens);
    `Hi`, `reasoning_effort=low`, `max_tokens=1` -> reasoning_content `"The"`
    (matches the baseline reasoning probe). The baseline's prior `"4"`/
    `"4."` output was not oracle-aligned and was caused by the QSA panel and
    cache-fill copy bugs above.
  - Final unit runs: CPU `x86:avx2` 12 files / 44 cases passed; GPU 1
    `amdgpu://1` 12 files / 47 cases passed; GPU access sanitizer 47/47
    passed. Full model compile/registration: `registration=ready`, error
    `None`, compilation `commands=7 kernels=69 reused_kernels=63 entries=132
    warnings=0 errors=0`, parameters `phase=ready backing=elastic
    host_bytes=33,237,237,760 reserved_bytes=4,679,073,792 final
    committed_bytes=4,679,073,792 pending_bytes=0`.
- **Final GPU 1 benchmark (`--mode=benchmark`, 204 W cap, single card,
  `scratch/bench_opt_final.out`, one server):**
  - Request 1 (`What is 2+2?`, `enable_thinking=false`, `max_tokens=1`):
    content `"2"`, 30 prompt tokens, `prompt_ms=344.7159` = `87.03 tok/s`;
    cold expert-cache first prompt; `qwen4_cache_fill_local` accounted for
    ~279.1 ms of device time (host-bank fills ~68 GB/s).
  - Request 2 (same prompt, `max_tokens=4`, warm expert cache): content
    `"2 + 2"`, `prompt_ms=68.165435` = `440.11 tok/s` warm prefill;
    `predicted_n=4`, `predicted_ms=53.377133` (`predicted_per_second=
    56.20 tok/s`, i.e. 17.8 ms per generated token after the prompt token).
  - Request 3 (`Hi`, `reasoning_effort=low`, `max_tokens=1`): content `""`,
    `reasoning_content="The"`, 23 prompt tokens, `prompt_ms=74.468962` =
    `308.85 tok/s`.
  - Versus baseline (`0.333 tok/s` prompt / `0.300 tok/s` decode): warm
    prefill is ~1321× faster and plain decode ~187× faster; cold first-prompt
    is ~261× faster. The plain decode is bounded by dense/lm_head/expert
    weight reads (~5.6 GB/token at measured ~600 GB/s) plus per-token expert
    cache misses (~400 MB at ~68 GB/s host-bank fill, ~5.7 ms). The preview
    model card's default `fp8-paged-dflash2` preset specifies `draft_depth=7`;
    that speculative path was implemented in `sw-3g9.6` and is measured in the
    next section.

### 2026-12-27 — DFlash2 speculative decoding (`sw-3g9.6`)

All GPU 1 runs used `tools/gpu-lock run --owner qwen4-port --bead sw-3g9.6
--mode functional|benchmark -- ...` on `amdgpu://1` only with the 204 W cap
unchanged; CPU runs used `--device=task` (`x86:avx2`).

- **Implementation (direct C++/loomcxx source of record):**
  - `program/model/{draft.cxx,config.cxx,head.cxx,model.h}`: DFlash2 draft
    geometry/config providers, feature/domain/token-id helpers, candidate
    selector codebooks, draft embedding/vocabulary integration, and
    `@draft` parameter binding (`draft.safetensors` → `@draft/model.safetensors`,
    81 BF16 tensors, 790,326,352 B; 5 layers × hidden 2048, 16 query / 2 KV
    heads, mask id 248077, candidate-selector codebooks 248,320×256, fc
    `[2048,10240]` over 5 hidden taps).
  - `program/service/qwen_sparse/dflash.cxx` + `dflash_features.loom`: draft
    feature tap, embedding, RMSNorm, linear projections (BF16 checkpoint panel
    permutation preserved; optional runtime-Q8 panel path enabled by the card),
    SwiGLU, two-pass causal attention with private block K/V cache,
    convolution, confidence-gated candidate selection, proposal top-k/merge,
    and draft vocabulary rows.
  - `program/service/qwen_sparse/verify.cxx`, `accept.cxx`, `prepare.cxx`,
    `capture.cxx`, `ple_hash.cxx`, `qsa_indexer.cxx`, `motif/attention/qsa/
    qsa.h`: target-authoritative verification over target capture/replay,
    greedy speculative acceptance and continuation, compact/non-compact replay
    publication, and retained-state commit for GDN, QSA (coordinates/tail) and
    PLE history. Target weights remain native E4M3FN 128×128 + F32 scales;
    no requantization/repack. Draft weights remain the BF16 sidecar (Q8 is a
    runtime draft panel representation only).
  - `model.json`: added `@draft` origin, variant/preset
    `fp8-paged-dflash2` (rows 8, ctx 8192, prefill 384, `draft_depth=7`,
    `dflash.linear.q8=true`, `dflash.confidence_percent=16`,
    `qwen4.draft.leading_tokens=65536`), preserving `paged-chat` with
    `draft_depth=0`.
- **Correctness fixes during integration:**
  - `dflash_attention` reads/writes the private `block_cache` K/V region rather
    than target `context` storage.
  - `dflash_linear` vectorized kernel reduces across subgroup lanes
    (`qwen4_reduce_sum`) so BF16/Q8 outputs are complete rather than 1/lane
    partials.
  - `verify.cxx` QSA commit proxy calls pass the correct coordinate buffer
    arguments (`inputs, replay`) and launch 32-lane workgroups so all 128
    channels are committed; unrolled verify loops use literal step `1`.
  - Added/fixed QSA and PLE commit-at helpers
    (`qsa_publish_tail_commit_at`, `qsa_publish_coordinates_commit_at`,
    `qwen4_ple_publish_history_commit_at`,
    `flash_next_commit_ple_history_apply`) and lane-local publish-tail copy in
    `qsa_indexer.cxx`.
  - PLE cache-plan reservation race fixed: the non-atomic directory reserve in
    `qwen4_ple_cache_plan_body` was being launched across up to 1024
    workgroups, allowing concurrent claims of the same directory sets and
    stale/wrong PLE rows that made repeated identical requests and DFlash2
    seeded sampling nondeterministic. `configure_ple_cache_plan_proxy` in
    `program/service/qwen_sparse/ple_epoch.cxx` now launches one worker that
    owns reservation order; publication remains parallel because each owner
    clears only its distinct pending tag after the read fence.
- **Draft-kernel optimization:** vectorized lane/subgroup implementations for
  `dflash_linear` (~177.6 ms → 4.10 ms over 114 calls), `dflash_norm`
  (~7.5 ms → 0.11 ms), `dflash_swiglu` (~2.0 ms → 0.10 ms),
  `qwen38_dflash_convolve` (~5.6 ms → 0.08 ms),
  `qwen38_dflash_attention` (~15.1 ms → 0.30 ms), and
  `qwen38_dflash_select` (~5.5 ms → 0.07 ms; scalar CPU fallback retained).
  Total draft path is ~10 ms per request in the dispatch profile
  (`scratch/dflash3_profile.txt`); remaining profile time is dominated by
  target expert-cache fill (`qwen4_cache_fill_local` 367.3 ms / 57.5%) and
  coefficient widening (`qwen4_widen_coefficients` 125.8 ms / 19.7%).
- **New unit coverage:** `test/loom/dflash_kernels_test.loom` (4 cases:
  draft linear BF16/Q8, norm, SwiGLU), `test/loom/dflash_q8_test.loom` (1
  case), `test/loom/accept_spans_test.loom` (4 cases: speculative prefix,
  EOS truncation, compact replay begin, known-span accounting), and
  `test/run_loom_unit.py` per-test config support.
  - CPU `--device=task` (`x86:avx2`): 15 files / 53 cases passed.
  - GPU 1 `--device=amdgpu://1`: 15 files / 56 cases passed.
  - GPU 1 access sanitizer (`--sanitizer=access`): 15 files / 56/56 passed.
  - DFlash2 card compile/registration (`registration=ready`, error `None`):
    compilation `commands=8 kernels=96 reused_kernels=44 entries=140
    warnings=0 errors=0`; parameters `phase=ready backing=elastic
    host_bytes=33,237,237,760 reserved_bytes=5,218,230,272` (non-draft
    `paged-chat`: reserved `4,679,073,792`).
  - Offline fetch plan (`loom-fetch model.json --dry-run --no-lock --offline
    --preset=fp8-paged-dflash2 --origin=checkpoint=<bf16 arch>
    --origin=fp8=<fp8 arch> --origin=draft=<draft arch>`): exit 0, all 23 FP8
    shards + 11 BF16 PLE shards + `draft.safetensors` + tokenizer resolved.
- **Greedy and seeded parity after the PLE plan race fix** (`.tmp/parity_final_out.log`, `.tmp/parity_dflash_final.jsonl`, `.tmp/parity_base_final.jsonl`, `.tmp/full_model_validation_final.log`):
  - Six prompts (`math`, `count64`, `haiku`, `primes`, `reason_low`,
    `multiturn`) on one server run per preset, greedy `temperature=0`. Our
    `fp8-paged-dflash2` output, reasoning content, finish reason, and usage
    match our own non-draft `paged-chat` baseline exactly on all six; repeated
    identical requests are deterministic.
  - Seeded winter prompt (`temperature=0.7, top_p=0.9, seed=12345`, repeated):
    our dflash output is deterministic (`seed1 == seed2`) and matches our
    `paged-chat` baseline exactly (`"The first hard frost silvered the garden
    gate overnight, and by morning the whole yard looked like something drawn
    in pencil and then blown half away."`).
  - Against the archived preview `fp8-paged-dflash2` reference: five of six
    prompts match exactly in content, reasoning content, finish reason, and
    usage (`math`, `count64`, `primes`, `reason_low`, `multiturn`);
    `draft_n`/accepted match on `math` (`5/0`), `count64` (`49/43`), `primes`
    (`7/6`), and `multiturn` (`14/8`), and differ only on `reason_low`
    proposals (`43/16` vs `42/16`, accepted equal). `haiku` differs at the
    final line: ours/baseline `"frozen, then let go."` vs preview
    `"frozen, waiting, still."`, with draft stats `34/9` vs `45/8`; our
    baseline shows the identical difference, so this is existing target
    numerical sensitivity near a near-tie rather than a DFlash2 state/commit
    divergence. Seeded winter outputs also differ from preview for the same
    target numerical reason while matching our baseline exactly.
  - Preview reference runs used a copied checkout (`scratch/preview_copy`) with
    symlinked weights and only the copy's `.loom` `nothrow` syntax patched;
    original `~/workspace` files were untouched.
- **Full-model validation** (`--device=amdgpu://1`, both presets, final code:
  `.tmp/full_model_validation_final.log`):
  - `test/smoke_chat.py`: `smoke_chat: ok` for both presets.
  - `test/prefill_boundary.py`: `prefill_boundary: ok` for both presets at
    383/384/383/382/385/400/500 prompt tokens.
  - Streaming SSE (`stream: true`, `stream_options.include_usage: true`) on
    `Write a short haiku about winter.` emitted content deltas,
    `finish_reason=stop`, and positive completion usage on both presets.
  - Status after requests: `registration=ready`, `error=None`, `phase=ready`,
    `committed=reserved`, `pending=0`; dflash `reserved=committed=
    5,218,230,272` bytes, base `4,679,073,792` bytes.
  - Final unit checks after the fix: CPU `x86:avx2` 15 files / 53 cases passed
    (`.tmp/unit_final2_cpu.log`); GPU 1 `amdgpu://1` 15 files / 56 cases passed
    and GPU 1 access sanitizer 56/56 passed (`.tmp/unit_final2_gpu.log`).
  - Card compile/registration remains `registration=ready`, `error=None`;
    dflash `commands=8 kernels=96 reused_kernels=44 entries=140 warnings=0
    errors=0` (`reserved=5,218,230,272`); base `commands=7 kernels=69
    reused_kernels=63 entries=132 warnings=0 errors=0`
    (`reserved=4,679,073,792`); `host_bytes=33,237,237,760` both.
- **Final GPU 1 benchmark matrix after the fix** (`--mode=benchmark`, 204 W cap,
  single card, one server per preset, greedy unless noted,
  `.tmp/full_bench_final.log` / `.tmp/full_bench_{dflash,base}.jsonl`):
  - `fp8-paged-dflash2` cold `What is 2+2?`: 35 prompt tokens,
    `prompt_ms=398.87` (`87.75 tok/s`), 2 tokens in `68.78 ms` (`14.54 tok/s`),
    `draft_n=5`, accepted `0`, content `"4"`.
  - `paged-chat` cold/warm math: cold prompt `385.68 ms` (`90.75 tok/s`), warm
    prompt `67.84 ms` (`515.93 tok/s`), warm 2 tokens `14.72 ms` (`67.92 tok/s`).
  - `fp8-paged-dflash2` warm math: prompt `79.73 ms` (`439.00 tok/s`), 2 tokens
    in `49.51 ms` (`20.20 tok/s`), `draft_n=5`, accepted `0`.
  - Count-32: dflash first request `146.68 ms` prompt (`245.43 tok/s`), 32
    tokens in `254.52 ms` (`121.80 tok/s`), `draft_n=28`, accepted `27`;
    warm count requests `82.03/82.01 ms` prompt (`438.87/438.96 tok/s`), 32
    tokens in `207.76/206.60 ms` (`149.21/150.05 tok/s`), `28/27`. Baseline
    first request `140.12 ms` prompt (`256.92 tok/s`), 32 tokens in `483.70 ms`
    (`64.09 tok/s`); warm `70.91/71.20 ms` prompt (`507.67/505.60 tok/s`),
    32 tokens in `434.52/433.97 ms` (`71.34/71.43 tok/s`). Warm count-32
    speedup is ~2.10× (`71.43` -> `150.05 tok/s`).
  - Count-64: dflash `131.06/137.30 tok/s` (51 tokens) vs baseline
    `69.67/70.95 tok/s`; count-128: dflash `137.29 tok/s` vs baseline
    `64.06 tok/s`; `draft_n=112`, accepted `111` on count-128.
  - Long prefill (384/384/500 prompt tokens): dflash prompt
    `514.70/543.76/512.72 tok/s` vs baseline `522.15/549.51/525.23 tok/s`;
    4-token decode dflash `49.20/48.29/47.32 tok/s` (`draft_n=7`, accepted `2`)
    vs baseline `61.22/61.65/58.35 tok/s`.
  - Seeded winter repeats (`temperature=0.7, top_p=0.9, seed=12345`): dflash
    `30.60/31.52 tok/s` (31 tokens, `draft_n=62`, accepted `10`, identical
    output) vs baseline `60.10/62.76 tok/s` (identical output).
- **Limits:** validation covers greedy six-prompt parity plus seeded repeat
  determinism, full-model smoke/prefill-boundary/streaming SSE, card
  compile/registration, unit suites on CPU and GPU 1, and GPU 1 access
  sanitizer. The remaining `haiku` and preview seeded differences are target
  numerical near-tie differences present in the non-draft baseline port (the
  preview reference uses explicit WMMA fragment schedules not reproduced
  instruction-for-instruction). The archived preview reference was exercised
  through a copied checkout to avoid editing `~/workspace`.
