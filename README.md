# Qwen4-35B-A3B (native FP8) in Loom

Source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom) text
model package for **Qwen4-35B-A3B** using the publisher's native **E4M3FN
128×128 block-scaled FP8** routed-expert checkpoint, a host-resident expert
bank with per-layer MRU GPU caching, PLE n-gram table file-window paging, and
the Qwen4 chat/reasoning/tools text service. It is the primary LLM for
media-hub's companion/agent brain.

Epic: `sw-3g9`; goal prompt: `sources/media-hub/docs/goals/qwen4-port.md`.

## Status

Core port (`sw-3g9.1`–`.5`) and the optimization pass (`sw-3g9.7`) are
implemented in direct C++/loomcxx. The authoritative numerical contract,
checkpoint identity, validation record, measured limits, and open questions
are in [`docs/porting-notes.md`](docs/porting-notes.md); authoring rules and
the toolchain baseline are in
[`docs/cxx-authoring-notes.md`](docs/cxx-authoring-notes.md).

Implemented:

- **Model geometry/config/layout**: 40 layers (30 Gated DeltaNet + 10 QSA
  full-attention with sparse indexer), hidden 2048, vocab 248,320, 30,720
  native FP8 routed-expert tensors (`1,048,832` B each: 1 MiB E4M3FN codes +
  256 B F32 scales), 4-stream hyper-connections, shared expert, n-gram PLE.
- **Native FP8 expert math** (`program/model/experts.cxx`): E4M3FN products
  with F32 block scales, BF16 input/accumulation-to-BF16 boundary, no
  per-token FP8 decode/repack or requantization.
- **Host expert bank + MRU GPU expert cache**: `prepare.host_parameter` bank
  binding in `program/service/qwen_sparse/prepare.cxx` and `weights.loom`,
  per-layer route planning/fill/commit and transient spill slots
  (`program/model/experts.cxx`, `motif/tensor/expert_*`).
- **PLE file-window paging**: BF16 table rows (256 B) over 128 shard windows,
  preview-compatible hash constants/EOS reset, file-row reserve/publish/cohort
  cache, lookup/cache kernels and guard/tail checks
  (`program/model/ple*.cxx`, `motif/cache/*`, `program/service/qwen_sparse/ple_*`).
- **Forward core**: embedding, hyper-connections, 30 GDN + 10 QSA layers,
  MoE router/top-8/shared expert/FP8 experts, PLE at layer 1, final mixer,
  BF16 `lm_head` (Q6_K is not part of the native checkpoint package),
  greedy/seeded sampling (`program/model/{linear,attention,experts,head,mix,
  recurrent,ple*}.cxx`, `program/service/qwen_sparse/*`).
- **Text service ABI 2 / Qwen4 chat** (`program/service/qwen4/`):
  Qwen4 segment/template encoding (no BOS, ` thinking`/`</think>`, reasoning
  effort `low`/`high`/`xhigh`, thinking toggle, `preserve_thinking`,
  developer→system role, tool schemas, XML function-call formatting/parsing,
  tool-result reordering by `tool_call_id`, anti-injection segment
  tokenization), streaming output controls, canonical transcript/checkpoint
  completion, sampling request policy, `/v1/chat/completions` and
  `/v1/completions` served through the portable `model.json` card.
- **Card/presets**: `Qwen/Qwen4-35B-A3B`, variant `fp8-paged`, presets
  `paged-chat` (rows 8, ctx 8192, prefill 384, max_tokens 2048) and
  `paged-chat-longctx` (rows 2, ctx 200000, prefill 8192).

Not in the core port: DFlash2/MTP speculative decoding (`sw-3g9.6`),
media-hub UI integration (`sw-3g9.8`), and the vision projector (`mmproj-*` is
not part of the package lock).

## Checkpoints (Apache-2.0; see `NOTICE`)

Weights/tokenizers are **never** committed to this repository. Verified
read-only archives live under `/archive/checkpoints/huggingface/` (SHA-256
checked against the Qwen4 preview `model.json.lock`, 36 files,
83,827,704,570 bytes):

| origin | HF repo | revision | role |
| --- | --- | --- | --- |
| `@checkpoint` | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | BF16 non-FP8 subset: 11 shards (`model-00001`..`model-00011`, PLE table) + `tokenizer-compat/tokenizer.json` |
| `@fp8` | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | native E4M3FN block-scaled FP8 routed experts + dense BF16 |
| `@draft` (deferred) | `RadixArk/Qwen4-35B-A3B-Dflash2` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | optional DFlash2 draft |

Local checkout links (git-ignored) for serving:

- `model-00011-of-00033.safetensors` .. `model-00033-of-00033.safetensors`
  → `@fp8` shards
- `model-00001-of-00033.safetensors` .. `model-00010-of-00033.safetensors`
  and `ple/model-00011-of-00033.safetensors` → `@checkpoint` BF16 PLE shards
- `tokenizer.json` → `@checkpoint/tokenizer-compat/tokenizer.json`

`loom-fetch model.json --offline` (or `--dry-run --no-lock --offline` with
`--origin` overrides) resolves the same card layout; see
`docs/porting-notes.md`.

## Architecture summary

- 40 decoder layers in 10 groups of `3 × Gated DeltaNet + 1 × QSA`
  (`indexed_attention` on layers 3, 7, …, 39).
- Hidden 2048; 4-stream hyper-connections (`hc_count=4`, lowrank 256) around
  the attention/GDN and MoE sublayers plus final mixer.
- Gated DeltaNet: 16 Q/K heads × 128, 32 V heads × 128, kernel-4 causal conv,
  F32 gated-delta recurrence per value head, sigmoid-gated RMSNorm output.
- QSA: 16 Q / 2 KV heads × 256, QK centered RMSNorm, partial Neox RoPE
  (64/256 dims, theta 10,000,000), fused sigmoid output gate, MQA indexer
  (4 Q heads / 1 KV head × 128, compression 4, budget 2048 tokens + tail).
- MoE: 256 routed experts, top-8 renormalized, shared expert width 512,
  native FP8 routed projections, BF16 shared/dense.
- PLE at 0-based layer 1: 16 n-gram hash heads (8 bigram + 8 trigram),
  BF16 n-gram table of 160,003,584 padded rows × 256 B over 128 shards,
  grouped centered norms, dilated (3) causal conv.
- Output: BF16 `lm_head` `[248320, 2048]`, greedy argmax with preview tie
  rule, and Loom text service sampling (top-k/top-p/Philox4x32-10).
- Devices: **GPU 1** (`amdgpu://1` / `rdna://1`, single card only) for the
  primary LLM; CPU reference/test device `task` (`x86:avx2`). Never run Qwen4
  on GPU 0 (media/display card). Every GPU 1 lifecycle is wrapped in
  `tools/gpu-lock`; keep the 204 W cap.

## Build and test

Toolchain: staged `hrx-serve` tools in
`/home/stella/workspace/venvs/hrx-serve/bin` (`loom-import-cxx`, `loom-link`,
`loom-test`, `loom-serve`, `loom-fetch`) from `stellarmuppet/hrx-system`
`main` at `ad1e21cf40`.

```sh
cd /home/stella/media-hub-ws/sources/qwen4-loom

# CPU kernel/storage unit suite (x86:avx2, --device=task; no GPU lock)
python3 test/run_loom_unit.py --device=task

# GPU 1 unit suite and access sanitizer (single card, wrapped)
cd /home/stella/media-hub-ws
tools/gpu-lock run --owner qwen4-port --bead sw-3g9.5 --mode functional -- \
  bash -eu -c 'cd /home/stella/media-hub-ws/sources/qwen4-loom && \
    python3 test/run_loom_unit.py --device=amdgpu://1 --out scratch/loom-test-gpu && \
    python3 test/run_loom_unit.py --device=amdgpu://1 --out scratch/loom-test-gpu-asan --sanitizer=access'
```

Unit coverage: CPU (`x86:avx2`, `--device=task`) runs 12 test files and 44
cases passed; `ple_paging_test` skips its GPU-only atomic directory case and
`expert_cache_test` is gated to `amdgpu:gfx11-generic` (0 CPU cases; 2 GPU
cases). GPU 1 (`amdgpu://1`) and its access sanitizer each run all 12 files
and 47 cases passed. See `docs/porting-notes.md` for the dated validation
record and exact per-file results.

Accepted `x86:scalar` gap: `--device=task --target=x86:scalar` fails float
kernels in the installed frontend with `LOWERING/034: legalize-math requires a
target math policy for x86.scalar.core`; `x86:avx2` is the supported CPU unit
target (see `docs/porting-notes.md`).

### Dev-time reference tools (not loaded by Loom)

- `tools/qwen4_oracle.py` — tokenizer/chat-segment oracle, PLE hashing/lookup,
  and component math references.
- `tools/build_fixtures.py` — regenerates `test/fixtures/chat_cases.json`
  (14 cases with rendered segments and exact token IDs) and
  `test/fixtures/component_cases.json` (small arrays/IDs/checksums).
- `tools/qwen4_forward_oracle.py` + `tools/check_forward_oracle.py` —
  full 40-layer numpy forward reference and `test/fixtures/forward_cases.json`
  (2 prompts with prompt IDs, top-20 logits/checksums, greedy IDs).

Regenerate/check with `PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs`
and the workspace `.venv` Python; see `tools/README.md`. No weights or
tokenizers are copied into the repository.

## Serving

```sh
cd /home/stella/media-hub-ws/sources/qwen4-loom
# GPU 1, single-card, 44 GiB elastic budget (run under gpu-lock in shared use)
/home/stella/workspace/venvs/hrx-serve/bin/loom-serve \
  --device=amdgpu://1 --pool_backing=elastic --memory_bytes=44gib \
  --model=model.json --preset=paged-chat --listen=127.0.0.1:18080

# CPU smoke/control (no GPU lock)
/home/stella/workspace/venvs/hrx-serve/bin/loom-serve \
  --device=task --pool_backing=fixed --model=model.json --preset=paged-chat \
  --listen=127.0.0.1:18080
```

Then, for the GPU server wrapped in `tools/gpu-lock` if run from a shell:

```sh
python3 test/smoke_chat.py --url http://127.0.0.1:18080
python3 test/prefill_boundary.py --url http://127.0.0.1:18080
```

The card exposes `/v1/chat/completions` (streaming SSE and non-streaming,
`/v1/completions`, `/v1/tokenize`, `/v1/models`, `/v1/status`). Qwen4 chat
controls (`enable_thinking`, `reasoning_effort`, `preserve_thinking`,
`chat_template_kwargs`, `tools`) follow the publisher's `encoding_qwen4.py`
reference; see `test/fixtures/chat_cases.json`.

## Validation and measured limits

The dated validation record in `docs/porting-notes.md` contains exact
commands, compile reports, unit/sanitizer results, device/pool/parameter
numbers, reference-oracle parity checks, fixture-server chat/tool/streaming
coverage, real GPU 1 chat/reasoning probes, and measured single-card
benchmarks for this commit. After the `sw-3g9.7` vectorization/fix pass, the
real GPU 1 server matches both oracle greedy forward cases (`2 + 2` and
`Hey! What's`), runs the warm 30-token prompt at `440.1 tok/s` (`68.17 ms`;
cold first prompt `344.7 ms`, `87.0 tok/s`, dominated by expert cache fill),
and runs plain non-speculative decode at `56.2 tok/s` (`17.8 ms/token`,
excluding the first prompt token). The preview model-card preset enables
DFlash2 draft speculation (`draft_depth=7`), which is still deferred to
`sw-3g9.6`; the measured plain-decode number is not directly comparable to a
speculative draft benchmark. Full-model `test/smoke_chat.py` and
`test/prefill_boundary.py` were not run end-to-end on the real model; the chat
protocol/tools/streaming paths are covered by fixture-server checks. The core
package does not require or modify `hrx-system`, `qwen3-coder-next`, `/archive`,
or `~/workspace`.

## Attribution

Checkpoint weights and the Qwen4 chat encoding reference are Apache-2.0
(`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`). Several Loom helpers/motifs
are adapted from the archived Qwen4 preview package (MIT, AMD ROCm Software)
and the sibling `sources/qwen3-coder-next` port (Apache-2.0); see `NOTICE` and
file headers. This repository is independent software and is not an official
Qwen or AMD release.
