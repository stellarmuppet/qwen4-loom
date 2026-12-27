#!/usr/bin/env python3
"""Self-check the Qwen4 full-forward oracle against pinned fixtures.

Usage:
  PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs \
    /home/stella/media-hub-ws/.venv/bin/python tools/check_forward_oracle.py \
      [--case hi] [--all]

Default runs the shortest fixture case (`hi`).  It re-encodes the chat prompt,
runs the full 40-layer numpy forward, validates logits shape/finite, all
per-step checksums/argmax ids, and the greedy token ids.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import qwen4_forward_oracle as fo  # sets bounded BLAS env before numpy import

ROOT = _TOOLS_DIR.parent
FIXTURE = ROOT / "test/fixtures/forward_cases.json"


def check_case(model, case: dict) -> None:
    name = case["name"]
    tok = fo.q.Qwen4Tokenizer(model.tokenizer_json)
    chat = fo.q.Qwen4ChatOracle()
    opts = case.get("options", {})
    segs, ids = chat.render_tokens(
        tok,
        case["messages"],
        add_generation_prompt=opts.get("add_generation_prompt", True),
        enable_thinking=opts.get("enable_thinking", False),
    )
    assert ids == case["prompt_token_ids"], (
        f"{name}: prompt ids mismatch: {ids} != {case['prompt_token_ids']}"
    )
    state = model.new_state()
    t0 = time.time()
    logits, state = model.forward(case["prompt_token_ids"], state)
    assert logits.shape == (fo.q.VOCAB,), f"{name}: bad logits shape {logits.shape}"
    assert logits.dtype == fo.np.float32
    assert fo.np.isfinite(logits).all(), f"{name}: non-finite logits"
    max_new = int(case["max_new_tokens"])
    generated = []
    for step in range(max_new):
        ref = case["step_logits"][step]
        got = fo.logits_summary(logits)
        assert got["argmax_token_id"] == ref["argmax_token_id"], (
            f"{name} step {step}: argmax {got['argmax_token_id']} != "
            f"{ref['argmax_token_id']}"
        )
        assert got["logits_checksum_sha256"] == ref["logits_checksum_sha256"], (
            f"{name} step {step}: checksum mismatch"
        )
        assert got["top20"] == ref["top20"], (
            f"{name} step {step}: top20 mismatch"
        )
        nxt = got["argmax_token_id"]
        generated.append(nxt)
        if step + 1 < max_new:
            logits, state = model.forward([nxt], state)
    assert generated == case["generated_token_ids"], (
        f"{name}: greedy ids {generated} != {case['generated_token_ids']}"
    )
    print(f"PASS {name}: prompt={len(ids)} tokens, generated={generated}, "
          f"argmax_logit={case['last_step']['argmax_logit']}, "
          f"runtime={time.time() - t0:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=str(FIXTURE))
    ap.add_argument("--case", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    doc = json.loads(Path(args.fixture).read_text())
    cases = doc["cases"]
    if args.all:
        selected = cases
    elif args.case:
        selected = [c for c in cases if c["name"] == args.case]
        if not selected:
            raise SystemExit(f"no such case {args.case}")
    else:
        selected = [min(cases, key=lambda c: len(c["prompt_token_ids"]))]
    model = fo.Qwen4ForwardOracle()
    for case in selected:
        check_case(model, case)


if __name__ == "__main__":
    main()
