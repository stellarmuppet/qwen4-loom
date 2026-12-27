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
