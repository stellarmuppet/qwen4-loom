# Qwen4-35B-A3B (native FP8 + expert caching) porting notes

Status: **scaffold / port tee-up (2026-12-27)**. Implementation, numerical
contract detail, and validation record are filled in by the porting agent as
work lands (beads `sw-qwen4.*`, goal prompt
`sources/media-hub/docs/goals/qwen4-port.md`).

## Checkpoint identity and archive

- Publisher checkpoint: **Qwen4-35B-A3B** (35B total / ~3B active sparse MoE),
  Apache-2.0. Pinned revisions:
  - `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8`
    — package-required BF16 subset (11 shards `model-00001`–`model-00011` +
    `tokenizer-compat/tokenizer.json`; 12 files, 42,072,048,010 bytes).
    Archived read-only at
    `/archive/checkpoints/huggingface/Qwen/Qwen4-35B-A3B/c93e56b88723044caa5fb44d752795e41f7a0cc8/`.
  - `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a8503cae69ab63ba4710bce595e50d2998e`
    — native **E4M3FN block-scaled FP8** (128×128 blocks, F32 scales):
    23 shards `model-00011`–`model-00033`; 40,965,330,208 bytes. Archived
    read-only at
    `/archive/checkpoints/huggingface/Qwen/Qwen4-35B-A3B-FP8/96ea0a8503cae69ab63ba4710bce595e50d2998e/`.
  - `RadixArk/Qwen4-35B-A3B-Dflash2` @ `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
    — `model.safetensors` (DFlash2 draft, 790,326,352 bytes), archived
    read-only at
    `/archive/checkpoints/huggingface/RadixArk/Qwen4-35B-A3B-Dflash2/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/`.
- All three archives were sha256-verified against the Qwen4
  `fp8-paged-dflash2` `model.json.lock` (36 files, 83,827,704,570 bytes) before
  and after staging; checksum files are under `/archive/manifests/checksums/`
  (`Qwen__Qwen4-35B-A3B__c93e56b8.sha256`,
  `Qwen__Qwen4-35B-A3B-FP8__96ea0a85.sha256`,
  `RadixArk__Qwen4-35B-A3B-Dflash2__162f0a55.sha256`) with manifest records in
  `/archive/manifests/assets.jsonl`. Note: the BF16 archive is the
  package-required subset (other BF16 shards are superseded by FP8 shards in
  this preset).
- **Reference Loom preview package** (source of semantic/architecture
  reference, not our implementation): materialized package documents/programs
  archived read-only at
  `/archive/artifacts/qwen4-35b-a3b-loom-preview/3ba5ed1db46998eb75c963b125515dfdd6132a08/`
  (114 files, 1,493,483 bytes; includes `model.json`,
  `model-longcontext.json`, `model.json.lock`, `program/`, `motif/`,
  `kernel/`, `model/`, `PROVENANCE.txt`). Originates from
  `ROCm/hrx-loom-library` branch `users/benvanik/qwen-sparse-preview` @
  `3ba5ed1db46998eb75c963b125515dfdd6132a08` (original fetch environment
  `hrx-system` @ `f04968a93c`, `hrx-library` @ `bb410fcb`); local fetched copy
  remains at `/home/stella/workspace/models/qwen4-35b-a3b/fp8-paged-dflash2/`.
- The materialized preview package includes `program/text/qwen_sparse/*`
  (prepare/decode/expert_cache/pages/ple_*/dflash*/qsa_*/gdn/hyperconnection),
  `program/model/Qwen/Qwen4-35B-A3B/program/*`, `motif/`, and a `ple/`
  hardlink to the BF16 PLE shard (`@checkpoint/model-00011-of-00033.safetensors`,
  3,657,863,056 bytes).

## Architecture (to confirm and pin in the full numerical contract)

From the preview package and `~/workspace/docs/porting/qwen3-coder-next-bringup.md`
(port agent MUST verify each item against the checkpoint config/index and
preview program, and write the pinned numerical contract here):

- Sparse MoE transformer: 40 layers + 1 MTP/draft layer, hidden 2048,
  vocab 248,320, context up to 262,144 in program (preview presets: 8,192 and
  200,000 long-context).
- 30 Gated DeltaNet layers (recurrent conv/state) + 10 full-attention **QSA**
  layers (16 query heads, 2 KV heads, head_dim 256, QK-norm, NeoX RoPE,
  fused output gate) — verify exact layer schedule/geometry.
- MoE: 256 routed experts, top-8, normalized, + 1 shared expert; expert
  intermediate 512; routed expert gate/up/down in native block-scaled FP8;
  shared expert + dense FP8 projections.
- 4-stream hyper-connections (HC) around sublayers (pre/post mixing).
- n-gram **PLE** table at layer 1: `per_layer_token_embd` hashed table
  (~26+ GiB; 160,003,086 × 128 Q5_0 in the GGUF preview; verify FP8 preview
  layout) accessed via file-window paging (`source_scope`/`read_indirect`
  pattern), with cache/commit state per row; check exact hashing/n-gram
  rules.
- Native FP8: E4M3FN coefficients in 128×128 checkpoint block order, F32
  per-block scales; coefficients must not be requantized/repacked per token.
- Chat/tokenizer: Qwen4 template (no BOS, `<|im_start|>`/`<|im_end|>` roles,
  reasoning effort lead/instructions low/high/xhigh, `<think>`/`</think>`
  toggle, history think policy, tools/function-call format); verify against
  preview card/tokenizer and upstream HF Qwen4 files.
- DFlash2/MTP draft: separate follow-up (bead `sw-qwen4.6`); preview uses
  `RadixArk/Qwen4-35B-A3B-Dflash2` and MTP layer/prediction head.
- Vision projector: deferred/out of v0 scope.

## Numerical contract

(to be written by port: tokenizer/chat-template exactness; embedding/RMSNorm/
RoPE/QK-norm/gating; GDN recurrences; QSA attention; hyper-connection mixing;
MoE routing/top-8/shared; FP8 scale application order; PLE hash/paging;
sampling/greedy/seed; argmax near-tie policy.)

## Package architecture

Planned layout: direct C++/loomcxx Loom package (model.json + program/model +
program/service text ABI, motifs, tests, validation harness). Reuse the
sibling C++ reference port `sources/qwen3-coder-next` for native FP8 +
host-bank + MRU GPU expert cache and text service structure; add Qwen4
geometry, QSA/GDN, 4-stream hyper-connections, PLE file-window paging, and
Qwen4 chat/tool/reasoning semantics. No Loom fork changes expected; document
any needed upstream API gap rather than forking.

## Validation record

(to be filled by the porting agent with commands, commits, device/pool,
compile/unit/sanitizer/smoke/boundary/bench numbers and caveats; GPU 1
`amdgpu://1` single-card under `tools/gpu-lock`, 204 W cap; CPU `--device=task
--pool_backing=fixed`.)
