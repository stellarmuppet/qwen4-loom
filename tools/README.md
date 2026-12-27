# Development tools (reference oracle only)

These scripts are **not** part of the shipped Loom package. They pin the
numerical contract in `docs/porting-notes.md` and regenerate the small fixtures
in `test/fixtures/`.

- `qwen4_oracle.py` — numpy/Python reference:
  - safetensors mmap reader (BF16 and native E4M3FN/F32 views),
  - tokenizer-compat segment tokenizer (control tokens vs ordinary data),
  - Qwen4 chat encoder segments (adapted from the publisher's Apache-2.0
    `encoding_qwen4.py`; attribution in `NOTICE`),
  - PLE n-gram hashing/table lookup over the BF16 shards,
  - component math: centered/grouped RMSNorm, gated RMSNorm, GDN delta-rule
    step, hyper-connection mixing, native FP8 block-scaled expert linear,
    partial Neox RoPE, QSA block selection, Philox4x32-10 + sampling race.
- `build_fixtures.py` — builds `test/fixtures/chat_cases.json` (rendered
  segments + exact token IDs, including reasoning/preserve-thinking/tools/
  tool-history cases) and `test/fixtures/component_cases.json` (small expected
  arrays/IDs/row ids/checksums; no weights or tokenizer copied).

Requirements (dev host only; the package's tests do not need these):

- `numpy` (available in the workspace `.venv`),
- `tokenizers` (installed for reference work under the git-ignored
  `scratch/qwen4-ref/pylibs` in this workspace),
- read access to the archived checkpoints under `/archive/checkpoints/huggingface`
  or a local copy with the same layout.

Regenerate/check:

```sh
PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs \
  /home/stella/media-hub-ws/.venv/bin/python tools/build_fixtures.py
```

Fixtures are deterministic; review the diff before committing. Nothing under
`tools/` or `test/fixtures/` is loaded by `loom-serve`.

## Full-forward oracle and golden fixtures

- `qwen4_forward_oracle.py` — dev-time numpy full 40-layer forward oracle
  (native FP8 routed experts, BF16 dense/shared/embed/head, PLE at 0-based
  layer 1, 4-stream hyper-connections, Gated DeltaNet, dense causal QSA for
  <=2048 tokens, incremental decode state for GDN/PLE/QSA).  Model weights are
  read lazily from the local NVMe copy
  `/home/stella/workspace/models/qwen4-35b-a3b/fp8-paged-dflash2` (or the
  archived FP8 + BF16 checkpoints); dense BF16 weights are cached as F32 in
  RAM (~9 GiB) and nothing is written to the checkpoints.
- `check_forward_oracle.py` — self-check that re-encodes a fixture chat case,
  reruns the prompt + greedy decode, and verifies logits shape/finite,
  per-step checksums, top-20, and greedy token ids.

Generate `test/fixtures/forward_cases.json` (14.5 KB; 2 cases:
`what_is_2_plus_2` 30-token prompt and `hi` 24-token prompt (checked-in fixture now uses the corrected ` thinking` token 248068); each pinning
prompt ids, prefill + 4 greedy step top-20 logits/checksum, generated ids):

```sh
cd /home/stella/media-hub-ws/sources/qwen4-loom
PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs \
  /home/stella/media-hub-ws/.venv/bin/python tools/qwen4_forward_oracle.py \
    --write-fixtures test/fixtures/forward_cases.json
```

Measured runtime on 2026-12-26 (CPU, 16 BLAS threads set by default):
64.7 s total for both fixtures (`what_is_2_plus_2` 36.3 s, `hi` 21.0 s after
dense-weight cache warm-up).  Determinism was verified across processes:

```sh
PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs \
  /home/stella/media-hub-ws/.venv/bin/python tools/check_forward_oracle.py --case hi
# PASS hi: prompt=24 tokens, generated=[18103, 0, 3437, 579], runtime=27.42s
```

Contract notes resolved while building the oracle:

- `bf16_config.json` has `output_gate_type: "sigmoid"`; HF modeling
  (`Qwen4MoeTextRMSNormGated`), the preview `gdn_gate` kernel, and the
  checkpoint therefore apply `sigmoid(z)` in the GDN output gate, whereas
  `docs/porting-notes.md` line 216 says `SiLU(z)`.  The oracle defaults to
  `sigmoid` (checkpoint/HF) and exposes
  `--gdn-gated-norm-activation silu` for the literal note value; fixtures pin
  `"gdn_gated_norm_activation": "sigmoid"` in their metadata.
- GDN `in_proj_a`/`in_proj_b` are expanded to F32 (preview
  `wide_output`/`projection.loom`: decay/update gates consume F32) and `g`
  uses `-exp(A_log_f32) * softplus(a + dt_bias)`; `beta = sigmoid(b)` in F32.
- Hyper-connection low-rank SiLU output is BF16-rounded before the up
  projection (HF/preview `hc_down` publication); the final mixer has no block
  injection.  Router follows HF/porting-notes (BF16 linear logits, F32
  softmax/top-8, BF16 normalized weights); shared expert is BF16 MLP gated by
  BF16 `sigmoid(shared_expert_gate(x))`; routed FP8 experts use the existing
  block-scaled reference with BF16 output and F32 accumulation, and combine
  adds BF16 routed sum + shared with explicit BF16 rounding.
- QSA attention uses F32 scores/softmax and BF16-rounded attention output
  before the BF16-visible `sigmoid(gate)` multiply (`output_gate_type` for
  QSA is also sigmoid); RoPE uses the existing `rope_partial_reference`
  BF16 cos/sin path.  Logits are BF16-rounded `lm_head` outputs widened to
  F32 for sampling/fixture values.
