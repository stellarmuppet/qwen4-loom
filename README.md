# Qwen4-35B-A3B (native FP8) in Loom

Scaffold for a source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
text model package for **Qwen4-35B-A3B** using the publisher's native E4M3FN
block-scaled **FP8** checkpoint and host-paged **expert caching**, the primary
LLM for media-hub's companion/agent brain.

Implementation is in progress by the porting agent (epic `sw-3g9`); the first
foundation bead (`sw-3g9.1`) pinned the numerical contract, reference oracle,
fixtures, and package skeleton. Goal prompt:
`sources/media-hub/docs/goals/qwen4-port.md`.

Current status:

- `docs/porting-notes.md` — verified checkpoint identity, full numerical
  contract, package/memory plan, open questions.
- `tools/qwen4_oracle.py` + `tools/build_fixtures.py` — dev-time reference
  oracle and fixture generator (not loaded by Loom).
- `test/fixtures/{chat_cases,component_cases}.json` — pinned fragment/ID and
  component numeric fixtures (no weights/tokenizers committed).
- `model.json` — card scaffold (origins, `chat` text ABI 2 + sampling, variant
  `fp8-paged`, presets `paged-chat` / `paged-chat-longctx`); program lists grow
  as `sw-3g9.2`–`.5` land.
- `program/model/{model.h,config.cxx,layout.cxx,expert_storage.cxx,ple.cxx,identity.cxx}`
  — geometry/config/providers plus native FP8 expert storage extent, Qwen4 PLE
  n-gram hash kernel, and PLE file-window cache/request layout helpers.
  `python3 test/run_loom_unit.py --device=task` passes 5 cases on `x86:avx2`
  and `x86:scalar` (2026-12-27); full expert cache/kernels and PLE paging are
  in progress under `sw-3g9.2`.

## Model

- **Checkpoints (Apache-2.0; see `NOTICE` and `docs/porting-notes.md`):**

  | HF repo | revision | role |
  | --- | --- | --- |
  | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | BF16 non-FP8 pieces (package-required subset: 11 shards + tokenizer-compat) |
  | `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` | native E4M3FN block-scaled FP8 weights |
  | `RadixArk/Qwen4-35B-A3B-Dflash2` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | optional DFlash2 draft checkpoint |

- **Architecture (pin in the numerical contract):** Qwen4-35B-A3B sparse MoE,
  40 layers + MTP/draft layer, hidden 2048, 30 Gated DeltaNet layers + 10
  full-attention QSA layers, 256 routed experts (top-8) + shared expert,
  4-stream hyper-connections, n-gram PLE table, vocab 248,320; Qwen4 chat
  template with reasoning effort (`low`/`high`/`xhigh`), thinking toggle, and
  tools.
- **Pin native FP8 + expert caching:** E4M3FN 128×128 block layout with F32
  scales; host-resident immutable expert bank (`prepare.host_parameter`) plus
  per-layer MRU GPU expert cache with transient spill bank; PLE file-window
  paging (26+ GiB n-gram table). Reuse/adapt the proven machinery from the
  sibling C++ `sources/qwen3-coder-next` port.
- **Output/service target:** Loom **text** service ABI 2 (`/v1/chat/completions`
  SSE, `/v1/completions`, tools/reasoning/toggle), presets for short/default
  and long context (reference preview: 8,192 ctx; long-context 200,000 ctx).
- **Devices:** primary LLM on **GPU 1** (`amdgpu://1`, `amdgpu:gfx11-generic`,
  W7900), constrained to that single card and wrapped in `tools/gpu-lock` for
  development/benchmarks; x86-64 CPU target `--device=task` (`x86:avx2`).
  Media models are on GPU 0; never span both cards.
- **Scope v0:** text/chat with native FP8 + expert caching. DFlash2/MTP
  speculative decode and vision projector are separate follow-up/deferred
  beads.

## Layout (planned)

```text
model.json                     portable text model card (to be added by port)
program/model/                 Qwen4 model/forward/prepare/expert storage C++ programs
program/service/               Loom text service ABI 2 programs (qwen4 chat policy)
motif/                         shared target-neutral helpers
docs/porting-notes.md          checkpoint identity, numerical contract, validation record
docs/cxx-authoring-notes.md    toolchain baseline and C++ authoring rules
test/                          kernel unit checks, oracle/fixtures, smoke/boundary/bench
test/fixtures/                 pinned reference fixtures (small arrays/IDs only)
tools/                         dev-only oracle harness + fixture generator
```

## Weights and build

Weights/tokenizers are never committed here. Verified read-only archives live
under `/archive/checkpoints/huggingface/{Qwen/Qwen4-35B-A3B,Qwen/Qwen4-35B-A3B-FP8,RadixArk/Qwen4-35B-A3B-Dflash2}/`;
the materialized Loom preview package documents/programs are archived at
`/archive/artifacts/qwen4-35b-a3b-loom-preview/3ba5ed1d...`. Local serving
uses git-ignored `parameter/` links/copies and a `tokenizer.json` link (see
`docs/porting-notes.md`).
