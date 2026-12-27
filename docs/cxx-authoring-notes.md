# C++ authoring notes (Qwen4-35B-A3B in Loom)

Toolchain baseline (same as `sources/qwen3-coder-next`):

- `stellarmuppet/hrx-system` `main` at `ad1e21cf40` (upstream `ca2bea57ff`
  plus C++ frontend facades: typed programs imported through `loom-import-cxx`,
  `[[loom::pure]]`/`[[loom::readonly]]`, `loom::target::execution::unit_count()`,
  vector math facades, `prepare.host_parameter`).
- Staged tools in `/home/stella/workspace/venvs/hrx-serve/bin` (`loom-import-cxx`,
  `loom-link`, `loom-test`, `loom-compile`, `loom-benchmark`, `loom-serve`,
  `loom-fetch`).

Rules distilled from `sources/media-hub/docs/guides/model-implementation-guide.md`
and `sources/qwen3-coder-next/docs/cxx-authoring-notes.md` (MUST follow):

- C++ source of record (`*.cxx` + headers). Keep `program/model/weights.loom`
  and the large command program (`program/service/qwen4/decode.loom`) as Loom IR
  only where the runtime/parameter-policy loader requires it, as in
  qwen3-coder-next.
- Keep config definitions and config-reading providers in separate translation
  units (constant-folding trap: default `retained` ignored the card override in
  the qwen port). Test every card-overridable config value at runtime.
- Explicit `[[loom::pure]]` / `[[loom::readonly]]` on declarations and template
  families; `[[loom::symbol("...")]]` for deliberate Loom-name bindings;
  `loom::target::execution::unit_count()` for grid sizing.
- Runtime-count dispatch goes inside kernels, not around `kernel.launch` in the
  command graph. `index.assume`/`loom::assume` ranges must hold on inactive
  branches too (select a safe index first). Explicit scheduling
  (`unroll`/`recurrence`) only on nonwrapping counted loops.
- Typed C++ loads/stores carry `type_disjoint` automatically; use `may_alias`
  only for real aliasing.
- Preserve the numerical contract in `docs/porting-notes.md`: BF16 activations
  with F32 accumulation, native E4M3FN 128×128 block-scaled expert weights with
  F32 scales (no per-token decode/repack, no requantization of dense/shared
  BF16 weights), explicit BF16 rounding boundaries matching HF/preview kernels.
- Portable kernels first; keep the x86 CPU path (`--device=task`,
  `x86:avx2`, scalar baseline) as the living reference oracle. No inline target
  assembly in shared paths; isolate any gfx11 tuning behind named
  templates/profiles with a portable fallback.
- Tests are `check.case` Loom files run via `test/run_loom_unit.py` on both
  `amdgpu://1` (under `tools/gpu-lock`) and `--device=task`; include exact
  expected values, guard rows, tail guards, and access sanitizer runs.
- Weights/tokenizers are never committed or placed in Bazel inputs; use
  git-ignored links into the read-only archive/local copy for serving.

Port-specific notes will be appended as kernels land (A/B, compile reports,
differential findings).
