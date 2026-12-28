# Qwen4-35B-A3B (native FP8) in Loom

Source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom) text
model package for **Qwen4-35B-A3B** using the publisher's native **E4M3FN
128×128 block-scaled FP8** routed-expert checkpoint, a host-resident expert
bank with per-layer MRU GPU caching, PLE n-gram table file-window paging, and
the Qwen4 chat/reasoning/tools text service. It is the primary LLM for
media-hub's companion/agent brain.

Epic: `sw-3g9`; goal prompt: `sources/media-hub/docs/goals/qwen4-port.md`.

## Status

Core port (`sw-3g9.1`–`.5`), the optimization pass (`sw-3g9.7`), and DFlash2
speculative decoding (`sw-3g9.6`) are implemented in direct C++/loomcxx. The
authoritative numerical contract,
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
- **DFlash2 speculative decoding** (`program/model/draft.cxx`,
  `program/service/qwen_sparse/{dflash,verify,accept}.cxx`,
  `dflash_features.loom`): 5-layer BF16 draft sidecar (`@draft`, 790 MB:
  hidden 2048, 16 query / 2 KV heads, candidate-selector codebooks, feature
  taps), vectorized draft kernels (BF16/optional runtime-Q8 draft linear panels,
  norm, SwiGLU, attention, convolution, confidence-gated proposal top-k), and
  target-authoritative verification/acceptance/continuation with retained-state
  commit for GDN, QSA, and PLE history. Card preset `fp8-paged-dflash2`
  (`draft_depth=7`, confidence 16%, leading tokens 65,536).
- **Text service ABI 2 / Qwen4 chat** (`program/service/qwen4/`):
  Qwen4 segment/template encoding (no BOS, ` thinking`/`</think>`, reasoning
  effort `low`/`high`/`xhigh`, thinking toggle, `preserve_thinking`,
  developer→system role, tool schemas, XML function-call formatting/parsing,
  tool-result reordering by `tool_call_id`, anti-injection segment
  tokenization), streaming output controls, canonical transcript/checkpoint
  completion, sampling request policy, `/v1/chat/completions` and
  `/v1/completions` served through the portable `model.json` card.
- **Card/presets (production 256K context)**: `Qwen/Qwen4-35B-A3B`, variant
  `fp8-paged` with presets `paged-chat` (rows 8, ctx 262144, prefill 384,
  max_tokens 32768) and `paged-chat-longctx` (rows 2, ctx 262144, prefill 8192,
  max_tokens 262144); variant `fp8-paged-dflash2` with preset
  `fp8-paged-dflash2` (rows 8, ctx 262144, prefill 384, `draft_depth=7`,
  confidence 16%, leading tokens 65,536, max_tokens 32768). The 8K/200K
  presets and small output defaults were bring-up artifacts; 256K is the
  production context window for this model.

Not in the core port: media-hub UI integration (`sw-3g9.8`) and the vision
projector (`mmproj-*` is not part of the package lock).

## Checkpoints (Apache-2.0; see `NOTICE`)

Weights/tokenizers are **never** committed to this repository. Verified
read-only archives live under `/archive/checkpoints/huggingface/` (SHA-256
checked against the Qwen4 preview `model.json.lock`, 36 files,
83,827,704,570 bytes):

| origin | HF repo | revision | role |
| --- | --- | --- | --- |
| `@checkpoint` | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | BF16 non-FP8 subset: 11 shards (`model-00001`..`model-00011`, PLE table) + `tokenizer-compat/tokenizer.json` |
| `@fp8` | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | native E4M3FN block-scaled FP8 routed experts + dense BF16 |
| `@draft` | `RadixArk/Qwen4-35B-A3B-Dflash2` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | optional DFlash2 draft |

Local checkout links (git-ignored) for serving:

- `model-00011-of-00033.safetensors` .. `model-00033-of-00033.safetensors`
  → `@fp8` shards
- `model-00001-of-00033.safetensors` .. `model-00010-of-00033.safetensors`
  and `ple/model-00011-of-00033.safetensors` → `@checkpoint` BF16 PLE shards
- `draft.safetensors` → `@draft/model.safetensors`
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

Unit coverage: CPU (`x86:avx2`, `--device=task`) runs 15 test files and 53
cases passed; `ple_paging_test` skips its GPU-only atomic directory case and
`expert_cache_test` is gated to `amdgpu:gfx11-generic` (0 CPU cases; 2 GPU
cases). GPU 1 (`amdgpu://1`) and its access sanitizer each run all 15 files
and 56 cases passed. This includes new `dflash_kernels_test`,
`dflash_q8_test`, and `accept_spans_test` (speculative prefix, EOS
truncation, compact replay header, known-span accounting). See
`docs/porting-notes.md` for the dated validation record and exact per-file
results.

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

# Same server with DFlash2 speculative decoding (requires local draft.safetensors link)
/home/stella/workspace/venvs/hrx-serve/bin/loom-serve \
  --device=amdgpu://1 --pool_backing=elastic --memory_bytes=44gib \
  --model=model.json --preset=fp8-paged-dflash2 --listen=127.0.0.1:18080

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

## Benchmarks

These are informal client-side sanity numbers from the development workstation
**as-is** — the headless compute AMD Radeon Pro W7900 (`amdgpu://1`, single
card) running under a self-imposed **204 W board power cap** (intentional, for
stability under sustained load) with every GPU 1 lifecycle wrapped in
`tools/gpu-lock`. They are not a claim about what an uncapped card or a
different host can do. Measurements are the server's `/v1/chat/completions`
`timings` fields from one server instance (`paged-chat` preset, greedy
`temperature=0`, elastic 44 GiB pool), after the `sw-3g9.7` optimization pass
(`f082e04`).

### Test workstation

- **CPU:** AMD Ryzen Threadripper 3970X (32 cores / 64 threads, single socket)
- **Motherboard:** Gigabyte TRX40 AORUS MASTER (BIOS F7, 2022-09-07)
- **RAM:** 128 GiB DDR4 (8 × 16 GiB dual-rank DIMMs across channels A–D),
  configured at 2133 MT/s
- **GPUs:** 2 × AMD Radeon Pro W7900, 48 GB GDDR6 each; `0000:4c:00.0`
  (`amdgpu://1`) is the headless compute card, `0000:23:00.0` is the display
  card
- **OS:** Fedora Linux 45 (KDE Plasma), kernel `7.3.9-300.fc45.x86_64`
- **GPU runtime config:** 204 W board-power cap per card, runtime PM disabled;
  weights served from the verified local checkpoint copy
- **Toolchain:** `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`, staged
  tools in `/home/stella/workspace/venvs/hrx-serve/bin`; package commit
  `f082e04`; native FP8 E4M3FN routed experts with BF16 dense/shared/head
  weights

### Serving benchmark

Single server, sequential requests (`scratch/bench_opt_final.out`). "Cold"
is the first request after server start, which fills the per-layer expert
cache from the host-paged expert bank; "warm" is the next request on the same
server.

| Request | Prompt tokens | Prompt time | Prompt throughput | Decode | Generated |
| --- | ---: | ---: | ---: | --- | --- |
| `What is 2+2?`, `enable_thinking=false`, `max_tokens=1` (cold first request) | 30 | 344.72 ms | 87.03 tok/s | `predicted_ms=0` (`max_tokens=1`) | `"2"` |
| `What is 2+2?`, `enable_thinking=false`, `max_tokens=4` (warm expert cache) | 30 | 68.17 ms | 440.11 tok/s | 4 tokens in 53.38 ms = 56.20 tok/s (~17.8 ms/token) | `"2 + 2"` |
| `Hi`, `reasoning_effort=low`, `max_tokens=1` | 23 | 74.47 ms | 308.85 tok/s | `predicted_ms=0` (`max_tokens=1`) | `reasoning_content="The"` |

For comparison, the pre-optimization baseline (`ed3d427`) measured ~0.333 tok/s
prompt and ~0.300 tok/s decode. The cold 30-token prompt is dominated by the
first expert-cache fill (~279 ms of device time); a warm 30-token prompt is
memory-bandwidth bound. Plain non-speculative decode is bounded by dense/head
and active-expert weight reads (~5.6 GB/token) plus per-token expert-cache
miss fills (~5.7 ms/token at the measured host-bank copy rate). The
`paged-chat` preset remains plain (non-speculative) decode; the card's
`fp8-paged-dflash2` preset (`draft_depth=7`) enables the DFlash2 path measured
below.

Device-profile evidence from the same pass (`scratch/profile_r6.out`, dispatch
events at 100 MHz):

- **Cold prompt forward (~330 ms device time):** `qwen4_cache_fill_local`
  279.1 ms (dominant), `qwen4_project_tile` 12.7 ms, `qwen4_gate_up_at_kernel`
  9.3 ms, `qwen4_down_at_kernel` 6.5 ms, `hc_matrix_up` 4.5 ms, QSA
  pool/prepare/merge ~5 ms, `qwen4_router_project` 1.5 ms,
  `flash_next_vocabulary` 1.5 ms, `shared_gate_up` 1.1 ms.
- **Decode forward (~18.5 ms):** `qwen4_cache_fill_local` ~5.7 ms,
  `qwen4_project` ~4.3 ms, `qwen4_gate_up_at_kernel` ~1.5 ms,
  `flash_next_vocabulary` ~1.5 ms, `hc_down_inject_packed` ~1.0 ms,
  `qwen4_down_at_kernel` ~0.7 ms, `hc_up_mix` ~0.7 ms,
  `hc_combine_normalize` ~0.5 ms.

Registration/compile and memory evidence for the same run: `commands=7`,
`kernels=69`, `reused_kernels=63`, `entries=132`, `warnings=0`, `errors=0`;
`host_bytes=33,237,237,760`, `reserved_bytes=4,679,073,792`; elastic
commitment rises from `0` at ready to `4,679,073,792` bytes after the first
request.

### DFlash2 speculative decoding benchmark (`sw-3g9.6`)

Same workstation/card/power cap, two separate GPU 1 server instances
(`fp8-paged-dflash2` vs `paged-chat`), greedy `temperature=0`, sequential
requests (`scratch/bench_dflash_final.out`, `.tmp/bench_final.log`):

| Request | Preset | Prompt ms (tok/s) | Decode | Draft stats | Output |
| --- | --- | ---: | --- | --- | --- |
| `What is 2+2? Answer with one digit.`, `max_tokens=4` (cold first prompt) | `fp8-paged-dflash2` | 401.32 ms (87.21 tok/s) | 2 tok in 67.14 ms (14.89 tok/s) | `draft_n=5`, accepted `0` | `"4"` |
| `Count from 1 to 20, separated by spaces.`, `max_tokens=32` (first count request) | `fp8-paged-dflash2` | 142.47 ms (252.69 tok/s) | 32 tok in 244.81 ms (126.63 tok/s) | `draft_n=28`, accepted `27` | `"1 2 ... 14"` |
| Same count request, repeated (warm expert cache) | `fp8-paged-dflash2` | 81.05 ms (444.18 tok/s) | 32 tok in 206.69 ms (149.98 tok/s) | `draft_n=28`, accepted `27` | `"1 2 ... 14"` |
| `Hi`, `max_tokens=1` | `fp8-paged-dflash2` | 70.58 ms (340.03 tok/s) | 0 ms | — | `"Hey"` |
| Same warm count request | `paged-chat` | 66.50 ms (541.35 tok/s) | 32 tok in 428.69 ms (72.31 tok/s) | — | `"1 2 ... 14"` |
| Same first count request | `paged-chat` | 136.35 ms (264.02 tok/s) | 32 tok in 470.21 ms (65.93 tok/s) | — | `"1 2 ... 14"` |

Final full-matrix GPU 1 benchmark after the PLE cache-plan race fix
(`--mode=benchmark`, 204 W cap, single card, greedy `temperature=0`,
`.tmp/full_bench_final.log`, `.tmp/full_bench_dflash.jsonl`,
`.tmp/full_bench_base.jsonl`):

- Warm count-32 decode: DFlash2 `149.21–150.05 tok/s` versus `paged-chat`
  baseline `71.34–71.43 tok/s` (~2.10×); prompt processing `438.87–438.96`
  versus `505.60–507.67 tok/s`.
- First count-32 request: DFlash2 `121.80 tok/s` versus baseline `64.09 tok/s`;
  prompt `245.43` versus `256.92 tok/s`; `draft_n=28`, accepted `27`.
- Count-64 decode: `131.06–137.30` versus `69.67–70.95 tok/s`; count-128 decode:
  `137.29` versus `64.06 tok/s`.
- Long prefill `384/384/500` prompt tokens: `514.70/543.76/512.72` versus
  baseline `522.15/549.51/525.23 tok/s`; 4-token decode has draft overhead
  (`47.32–49.20` versus `58.35–61.65 tok/s`).
- Seeded winter prompt (`temperature=0.7, top_p=0.9, seed=12345`, two repeats):
  DFlash2 output is identical across repeats and matches the non-draft baseline
  exactly (`30.60–31.52` versus `60.10–62.76 tok/s` for 31 tokens).
- Cold first math request: DFlash2 `398.87 ms` prompt (`87.75 tok/s`),
  `draft_n=5`; warm math prompt `79.73 ms` (`439.00 tok/s`).

At 204 W on `amdgpu://1`, DFlash2 raises warm count-32 decode from `71.34` to
`149.21–150.05 tok/s` (~2.10×) while preserving the baseline's greedy and
seeded outputs on the validated requests. Prompt processing is slightly lower
on the draft preset because of the extra draft/capture work. Draft-model
kernels were vectorized from ~220 ms to ~10 ms total per request in the
dispatch profile (`scratch/dflash3_profile.txt`: `dflash_linear` 114 calls /
4.10 ms, `flash_next_draft_vocabulary` 2.92 ms, `dflash_topk` 1.22 ms,
`qwen38_dflash_attention` 0.30 ms, `dflash_norm` 0.11 ms,
`dflash_swiglu` 0.10 ms, `qwen38_dflash_convolve` 0.08 ms,
`qwen38_dflash_select` 0.07 ms); remaining time is dominated by the target
model's expert cache fill (`57.5%`) and coefficient widening (`19.7%`).

### Parity evidence

- Forward oracle (`tools/check_forward_oracle.py --all`): `what_is_2_plus_2`
  PASS with generated `[17, 478, 220, 17]` (`2 + 2`, argmax logit `24.0`);
  `hi` PASS with generated `[18103, 0, 3437, 579]` (`Hey! What's`, argmax
  logit `24.25`).
- Real GPU 1 server greedy requests match both oracle cases: `"2 + 2"` and
  `"Hey! What's"` (see also the dated `docs/porting-notes.md` record for the
  QSA panel-coverage and expert-cache copy fixes that restored parity).
- DFlash2 matches the non-draft `paged-chat` baseline exactly on all six
  validation prompts (`math`, `count64`, `haiku`, `primes`, `reason_low`,
  `multiturn`) and on greedy plus seeded (`temperature=0.7, top_p=0.9,
  seed=12345`) repeats, including deterministic seed1 == seed2 output
  (`.tmp/parity_dflash_final.jsonl`, `.tmp/parity_base_final.jsonl`,
  `.tmp/parity_final_out.log`). A PLE cache-plan reservation race was fixed by
  serializing the non-atomic directory reservation worker in
  `program/service/qwen_sparse/ple_epoch.cxx`; publication remains parallel.
- Against the archived preview `fp8-paged-dflash2` reference, our greedy output,
  reasoning content, finish reason, and usage match exactly on five of six
  prompts (`math`, `count64`, `primes`, `reason_low`, `multiturn`; preview
  `math`/`count64`/`primes`/`reason_low`/`multiturn` draft stats also match
  except `reason_low` proposals `43` vs `42`). `haiku` differs at the last
  line: ours/baseline `"frozen, then let go."` versus preview
  `"frozen, waiting, still."` (draft stats `34/9` versus `45/8`); the
  non-draft baseline shows the same difference, so this is existing target
  numerical sensitivity near a near-tie, not a DFlash2 state/commit divergence.
  Seeded winter outputs likewise match our baseline exactly and differ from
  preview due to the same target numerical differences. The preview reference
  was run from a copied checkout (`scratch/preview_copy`) with symlinked
  weights; original `~/workspace` files were untouched.
- Kernel unit checks: CPU `x86:avx2` 15 test files / 53 cases passed; GPU 1
  `amdgpu://1` 15 files / 56 cases passed; GPU 1 access sanitizer 56/56 passed.
- Full-model validation on both presets (`fp8-paged-dflash2` and `paged-chat`,
  `.tmp/full_model_validation_final.log`): `test/smoke_chat.py` ok;
  `test/prefill_boundary.py` ok at 383/384/383/382/385/400/500 prompt tokens;
  streaming SSE with `stream_options.include_usage` emits deltas, `finish_reason=stop`,
  and positive usage; after requests `registration=ready`, `error=None`,
  `phase=ready`, `committed=reserved`, `pending=0` (dflash
  `5,218,230,272` bytes; base `4,679,073,792` bytes).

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
excluding the first prompt token). The card's `fp8-paged-dflash2` preset
enables DFlash2 draft speculation (`draft_depth=7`): on the same warm
count-32 request it reaches `149.21–150.05 tok/s` decode versus
`71.34–71.43 tok/s` for `paged-chat` (`~2.10×`), matching the non-draft
baseline exactly on all six validation prompts and seeded repeats; five of six
prompts also match the archived preview exactly, with `haiku` differing on a
near-tie last line as documented in the parity evidence. Full-model
`test/smoke_chat.py`, `test/prefill_boundary.py`, and streaming SSE validation
were run end-to-end on the real model for both presets and passed (see the
dated validation record in `docs/porting-notes.md`). The core package does not
require or modify `hrx-system`, `qwen3-coder-next`, `/archive`, or
`~/workspace`.

## Generated with

The port, optimization pass, validation runs, benchmarks, and documentation
for this session were generated with **DeepSeek V4.1 Flash 1214**
(`deepseek/deepseek-v4.1-flash-1214`) through
[OpenRouter](https://openrouter.ai/). For the record, the token cost of this
session was approximately **$8**.

## Attribution

Checkpoint weights and the Qwen4 chat encoding reference are Apache-2.0
(`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`). Several Loom helpers/motifs
are adapted from the archived Qwen4 preview package (MIT, AMD ROCm Software)
and the sibling `sources/qwen3-coder-next` port (Apache-2.0); see `NOTICE` and
file headers. This repository is independent software and is not an official
Qwen or AMD release.
