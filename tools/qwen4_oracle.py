#!/usr/bin/env python3
"""Development-time reference oracle for Qwen4-35B-A3B (native FP8).

This module is a *reference*, not the shipped implementation. It pins the
numerical contract in docs/porting-notes.md in executable form:

- checkpoint/safetensors mmap access (no weight data is committed);
- tokenizer-compat segment tokenization (control tokens vs ordinary data);
- Qwen4 chat encoding segments (adapted from the publisher's Apache-2.0
  encoding_qwen4.py; see NOTICE);
- PLE n-gram hashing constants/rows and table lookup over BF16 shards;
- component reference math: centered/grouped RMSNorm, gated RMSNorm, GDN
  delta-rule step, hyper-connection mixing, FP8 routed-expert block linear,
  partial Neox RoPE, QSA block selection, Philox4x32-10 / sampling race.

Requires numpy and (for tokenization) the `tokenizers` package. Neither is
needed by the Loom package itself; fixtures are checked in under
test/fixtures/ so ordinary tests do not need this harness.
"""

from __future__ import annotations

import json
import math
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# --- Pinned geometry -----------------------------------------------------

HIDDEN = 2048
VOCAB = 248320
LAYERS = 40
FULL_ATTENTION_LAYERS = tuple(i for i in range(LAYERS) if (i + 1) % 4 == 0)
HC_COUNT = 4
HC_LOWRANK = 256
GDN_KEY_HEADS = 16
GDN_VALUE_HEADS = 32
GDN_HEAD_DIM = 128
GDN_CONV = 4
QSA_HEADS = 16
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_ROTARY_DIM = 64
QSA_THETA = 10_000_000.0
INDEXER_Q_HEADS = 4
INDEXER_KV_HEADS = 1
INDEXER_HEAD_DIM = 128
INDEXER_RATIO = 4
INDEXER_BUDGET = 2048
EXPERTS = 256
TOP_K = 8
EXPERT_INTERMEDIATE = 512
RMS_EPS = 1e-6

PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_HEADS = 16
PLE_HEAD_DIM = 128
PLE_VOCAB_BASE = 10_000_000
PLE_DIVISOR = 512
PLE_SHARDS = 128
PLE_SHARD_ROWS = 1_250_028
PLE_ROW_BYTES = 256
PLE_EOS = 248044
PLE_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
PLE_PRIMES = (
    10000019, 10000079, 10000103, 10000121,
    10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
)
PLE_OFFSETS = tuple(
    int(v) for v in np.cumsum((0,) + PLE_PRIMES[:-1], dtype=np.int64)
)
PLE_PADDED_ROWS = 160_003_584

EOS_IDS = (248046, 248044)
IM_START_ID = 248045
IM_END_ID = 248046
TOOL_CALL_OPEN_ID = 248058
TOOL_CALL_CLOSE_ID = 248059
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069

# --- BF16 helpers --------------------------------------------------------

def f32_to_bf16_bits(x: Any) -> np.ndarray:
    """Round float32 to BF16 (round-to-nearest-even) and return uint16 bits."""
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint32)
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def bf16_bits_to_f32(b: Any) -> np.ndarray:
    b = np.asarray(b, dtype=np.uint16)
    return (b.astype(np.uint32) << 16).view(np.float32)


def round_bf16(x: Any) -> np.ndarray:
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


def bf16_list(x: Any) -> list[int]:
    return [int(v) for v in f32_to_bf16_bits(x).reshape(-1)]


# --- Safetensors reader --------------------------------------------------

class SafetensorsIndex:
    """Map tensor name -> (path, dtype, shape, data_offset, nbytes)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.files: dict[Path, tuple[mmap.mmap, dict[str, Any]]] = {}
        self.index: dict[str, tuple[Path, str, tuple[int, ...], int, int]] = {}
        for path in sorted(self.root.glob("*.safetensors")):
            self._open(path)

    def _open(self, path: Path) -> None:
        fp = open(path, "rb")
        length = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(length))
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.files[path] = (mm, header)
        base = 8 + length
        for name, info in header.items():
            if name == "__metadata__":
                continue
            begin, end = info["data_offsets"]
            self.index[name] = (
                path, info["dtype"], tuple(info["shape"]),
                base + begin, end - begin,
            )

    def has(self, name: str) -> bool:
        return name in self.index

    def raw(self, name: str) -> memoryview:
        path, dtype, shape, off, nbytes = self.index[name]
        mm, _ = self.files[path]
        return memoryview(mm)[off:off + nbytes]

    def bf16_u16(self, name: str) -> np.ndarray:
        path, dtype, shape, off, nbytes = self.index[name]
        if dtype != "BF16":
            raise ValueError(f"{name}: expected BF16, got {dtype}")
        mm, _ = self.files[path]
        return np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape)

    def bf16(self, name: str) -> np.ndarray:
        return bf16_bits_to_f32(self.bf16_u16(name))

    def f8(self, name: str) -> np.ndarray:
        path, dtype, shape, off, nbytes = self.index[name]
        if dtype not in ("F8_E4M3", "F8_E4M3FN"):
            raise ValueError(f"{name}: expected F8_E4M3, got {dtype}")
        mm, _ = self.files[path]
        raw = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=off).reshape(shape)
        return e4m3fn_to_f32(raw)

    def f32(self, name: str) -> np.ndarray:
        path, dtype, shape, off, nbytes = self.index[name]
        if dtype != "F32":
            raise ValueError(f"{name}: expected F32, got {dtype}")
        mm, _ = self.files[path]
        return np.frombuffer(mm, dtype="<f4", count=nbytes // 4, offset=off).reshape(shape).copy()

    def bf16_rows(self, name: str, rows: np.ndarray):
        """Read selected rows of a [rows, cols] BF16 tensor as float32."""
        path, dtype, shape, off, nbytes = self.index[name]
        if dtype != "BF16":
            raise ValueError(f"{name}: expected BF16, got {dtype}")
        mm, _ = self.files[path]
        cols = shape[1]
        row_bytes = cols * 2
        out = np.empty((len(rows), cols), dtype=np.float32)
        for i, r in enumerate(rows):
            start = off + int(r) * row_bytes
            raw = np.frombuffer(mm, dtype=np.uint16, count=cols, offset=start)
            out[i] = bf16_bits_to_f32(raw)
        return out


_E4M3_LUT: np.ndarray | None = None


def e4m3fn_to_f32(codes: np.ndarray) -> np.ndarray:
    """Decode E4M3FN (bias 7, no inf, 0x7F/0xFF = NaN) to float32."""
    global _E4M3_LUT
    if _E4M3_LUT is None:
        lut = np.empty(256, dtype=np.float32)
        for b in range(256):
            sign = -1.0 if (b & 0x80) else 1.0
            exp = (b >> 3) & 0xF
            mant = b & 0x7
            if exp == 0xF and mant == 0x7:
                lut[b] = np.nan
            elif exp == 0:
                lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
            else:
                lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        _E4M3_LUT = lut
    return _E4M3_LUT[codes]


# --- Tokenizer and chat encoder -----------------------------------------

class Qwen4Tokenizer:
    """Segment tokenizer over tokenizer-compat/tokenizer.json.

    `allow_special=True` uses the tokenizer with added control tokens;
    `allow_special=False` uses the same BPE with added tokens stripped so
    special-looking data remains ordinary text (anti-injection contract).
    """

    def __init__(self, tokenizer_json: str | Path):
        from tokenizers import Tokenizer

        text = Path(tokenizer_json).read_text()
        self._full = Tokenizer.from_str(text).compile()
        stripped = json.loads(text)
        stripped["added_tokens"] = []
        self._data = Tokenizer.from_str(json.dumps(stripped)).compile()

    def tokenize_segment(self, text: str, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        enc = self._full if allow_special else self._data
        return [int(i) for i in enc.encode(text).ids]

    def decode(self, ids: Iterable[int]) -> str:
        return self._full.decode([int(i) for i in ids])


@dataclass
class Segment:
    text: str
    allow_special: bool
    tag: str = ""

    def as_json(self) -> dict[str, Any]:
        return {"text": self.text, "allow_special": self.allow_special, "tag": self.tag}


_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"
_TOOL_CALL_O, _TOOL_CALL_C = "<tool_call>", "</tool_call>"
_THINK_O, _THINK_C = "<think>", "</think>"
_VISION_START, _VISION_END = "<|vision_start|>", "<|vision_end|>"
_IMAGE_PAD, _VIDEO_PAD = "<|image_pad|>", "<|video_pad|>"
_AUDIO_START, _AUDIO_END, _AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"

_THINKING_MAPPING = {
    (None, None): "high", (None, "off"): "off", (None, "low"): "low",
    (None, "high"): "high", (None, "xhigh"): "xhigh",
    (False, None): "off", (False, "off"): "off", (False, "low"): None,
    (False, "high"): None, (False, "xhigh"): None,
    (True, None): "high", (True, "off"): None, (True, "low"): "low",
    (True, "high"): "high", (True, "xhigh"): "xhigh",
}


class Qwen4ChatOracle:
    """Reference Qwen4 chat encoder (segments), matching encoding_qwen4.py."""

    EFFORTS = ("xhigh", "high", "low", "off")

    @classmethod
    def normalize_thinking(cls, enable_thinking=None, reasoning_effort=None):
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError("enable_thinking must be bool or None")
        if reasoning_effort is not None and reasoning_effort not in cls.EFFORTS:
            raise ValueError(f"unsupported reasoning_effort {reasoning_effort!r}")
        effort = _THINKING_MAPPING.get((enable_thinking, reasoning_effort), None)
        if effort is None:
            raise ValueError(
                f"conflicting thinking controls: {enable_thinking=} {reasoning_effort=}"
            )
        return effort

    @staticmethod
    def _as_text(v):
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @staticmethod
    def _reasoning_to_text(reasoning):
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(Qwen4ChatOracle._as_text(part))
            return "".join(out)
        return Qwen4ChatOracle._as_text(reasoning)

    @staticmethod
    def _normalize_tools(tools):
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    @staticmethod
    def _tool_call_id_index(tool_calls):
        index = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tc in enumerate(tool_calls, start=1):
            if not isinstance(tc, dict):
                continue
            cid = tc.get("id")
            if cid is None or str(cid) in index:
                continue
            fn = tc.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
            index[str(cid)] = (position, name)
        return index

    @classmethod
    def _reorder_tool_results(cls, messages):
        out = []
        id_index = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = cls._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    run.append((matched[0], off, tm, matched[1]))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                out.extend(t[2] for t in run)
        return out

    @classmethod
    def normalize_messages(cls, messages, preserve_thinking=True):
        if preserve_thinking is None:
            preserve_thinking = True
        import copy
        msgs = copy.deepcopy(messages)
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m["role"] not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"unsupported role {m.get('role')!r}")
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]
        if not preserve_thinking:
            last_user = next(
                (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []
        return cls._reorder_tool_results(msgs)

    def encode(self, messages, tools=None, *, add_generation_prompt=False,
               enable_thinking=None, reasoning_effort=None,
               preserve_thinking=True) -> list[Segment]:
        effort = self.normalize_thinking(enable_thinking, reasoning_effort)
        msgs = self.normalize_messages(messages, preserve_thinking)
        tools_norm = self._normalize_tools(tools)
        segs: list[Segment] = []

        def sp(text, tag=""):
            if text:
                segs.append(Segment(text, True, tag))

        def dt(text, tag=""):
            if text:
                segs.append(Segment(text, False, tag))

        effort_text = f"Reasoning effort is set to {effort}."
        msgs.insert(0, {"role": "system", "content": effort_text})

        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": ""})
                tools_target = 0

        def render_content(content, tag_fn, target=None):
            if target is None:
                target = segs

            def add_sp(text):
                if text:
                    target.append(Segment(text, True, tag_fn))

            def add_dt(text):
                if text:
                    target.append(Segment(text, False, tag_fn))

            if content is None:
                return
            if isinstance(content, str):
                add_dt(content)
                return
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        add_dt(part)
                        continue
                    ptype = part.get("type")
                    if ptype == "text":
                        add_dt(part.get("text", ""))
                    elif ptype in ("image", "image_url"):
                        add_sp(f"{_VISION_START}{_IMAGE_PAD}{_VISION_END}")
                    elif ptype in ("video", "video_url"):
                        add_sp(f"{_VISION_START}{_VIDEO_PAD}{_VISION_END}")
                    elif ptype in ("audio", "audio_url"):
                        add_sp(f"{_AUDIO_START}{_AUDIO_PAD}{_AUDIO_END}")
                    else:
                        raise ValueError(f"unsupported content part {ptype!r}")
                return
            add_dt(self._as_text(content))

        def render_tools():
            sp(
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n",
                "tools/prose",
            )
            for t in tools_norm:
                dt(json.dumps(t, ensure_ascii=False), "tools/schema")
                sp("\n", "tools/sep")
            sp(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                "tools/prose2",
            )
            sp(f"{_TOOL_CALL_O}\n", "tools/ex")
            dt(
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n",
                "tools/ex",
            )
            sp(_TOOL_CALL_C, "tools/ex")

        def render_assistant(m, thinking_off):
            body: list[Segment] = []
            render_content(m.get("content"), "asst/content", body)
            # canonicalize outer data whitespace
            for s in body:
                if not s.text:
                    continue
                if s.allow_special:
                    break
                s.text = s.text.lstrip()
                if s.text:
                    break
            for s in reversed(body):
                if not s.text:
                    continue
                if s.allow_special:
                    break
                s.text = s.text.rstrip()
                if s.text:
                    break
            reasoning_text = self._reasoning_to_text(m.get("reasoning_content")).strip()
            sp(_THINK_O, "asst/think")
            dt(reasoning_text, "asst/think")
            sp(_THINK_C, "asst/think")
            segs.extend(body)
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = fn.get("name", "")
                args = fn.get("arguments")
                pairs = self._normalize_arguments(args)
                sp(f"{_TOOL_CALL_O}\n", "tc/open")
                parts = ["<function=", name, ">\n"]
                for k, v in pairs:
                    parts.extend(("<parameter=", self._as_text(k), ">\n",
                                  self._as_text(v), "\n</parameter>\n"))
                parts.append("</function>\n")
                dt("".join(parts), "tc/body")
                sp(_TOOL_CALL_C, "tc/close")
            sp(_IM_END, "asst/role")
            sp("\n", "asst/role")

        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                sp(f"{_IM_START}system\n", "sys/role")
                content_segs_before = len(segs)
                render_content(m.get("content"), "sys/content")
                if tools_norm and i == tools_target:
                    if len(segs) > content_segs_before:
                        sp("\n\n", "sys/sep")
                    render_tools()
                sp(f"{_IM_END}\n", "sys/role")
            elif role == "user":
                sp(f"{_IM_START}user\n", "user/role")
                render_content(m.get("content"), "user/content")
                sp(f"{_IM_END}\n", "user/role")
            elif role == "tool":
                sp(f"{_IM_START}tool\n", "tool/role")
                render_content(m.get("content"), "tool/content")
                sp(f"\n{_IM_END}\n", "tool/role")
            elif role == "assistant":
                sp(f"{_IM_START}assistant\n", "asst/role")
                render_assistant(m, effort == "off")
        if add_generation_prompt:
            sp(f"{_IM_START}assistant\n", "gen")
            sp(_THINK_O, "gen")
            if effort == "off":
                sp(_THINK_C, "gen")
        return segs

    @staticmethod
    def _normalize_arguments(arguments):
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if not s:
                return []
            arguments = json.loads(s)
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs = []
            for item in arguments:
                if not isinstance(item, dict):
                    raise ValueError("list argument element must be dict")
                pairs.extend(item.items())
            return pairs
        raise ValueError("unsupported arguments type")

    def render_tokens(self, tokenizer: Qwen4Tokenizer, messages, tools=None, **kw):
        segs = self.encode(messages, tools, **kw)
        ids: list[int] = []
        for s in segs:
            ids.extend(tokenizer.tokenize_segment(s.text, allow_special=s.allow_special))
        return segs, ids


# --- PLE hashing ---------------------------------------------------------

def ple_hash_rows(tokens: Iterable[int], retained: tuple[int, int] | None = None):
    """Compute per-token PLE 16 row ids for a sequence.

    `retained` is the row's previous two token ids (older, newer), defaulting to
    EOS/EOS. Returns (rows, new_retained).
    """
    toks = [int(t) for t in tokens]
    if retained is None:
        retained = (PLE_EOS, PLE_EOS)
    older_ret, prev_ret = retained
    rows = []
    for i, cur in enumerate(toks):
        prev = toks[i - 1] if i >= 1 else prev_ret
        older = toks[i - 2] if i >= 2 else (older_ret if i == 0 else prev_ret)
        if prev == PLE_EOS:
            older = PLE_EOS
        bigram = ((cur * PLE_MULTIPLIERS[0]) ^ (prev * PLE_MULTIPLIERS[1])) & ((1 << 64) - 1)
        trigram = (bigram ^ (older * PLE_MULTIPLIERS[2])) & ((1 << 64) - 1)
        row = []
        for h in range(8):
            row.append(int(bigram % PLE_PRIMES[h]) + PLE_OFFSETS[h])
        for h in range(8, 16):
            row.append(int(trigram % PLE_PRIMES[h]) + PLE_OFFSETS[h])
        rows.append(row)
    if toks:
        new_retained = (toks[-2] if len(toks) >= 2 else (older_ret if len(toks) == 1 else older_ret),
                        toks[-1])
        if len(toks) == 1:
            new_retained = (prev_ret, toks[-1])
    else:
        new_retained = retained
    return rows, new_retained


def ple_table_lookup(index: SafetensorsIndex, rows: list[int]) -> np.ndarray:
    """Look up 16 PLE rows (each 128 BF16) from the BF16 shard files."""
    out = np.empty((len(rows), PLE_HEAD_DIM), dtype=np.float32)
    cache: dict[tuple[int, int], np.ndarray] = {}
    for out_i, r in enumerate(rows):
        shard = r // PLE_SHARD_ROWS
        local = r % PLE_SHARD_ROWS
        key = (shard, local)
        if key not in cache:
            name = (
                f"model.language_model.layers.1.ple.ple_embedding."
                f"ngram_embedding.shard_{shard}.weight"
            )
            cache[key] = index.bf16_rows(name, np.array([local], dtype=np.int64))[0]
        out[out_i] = cache[key]
    return out


# --- Component reference math -------------------------------------------

def rmsnorm_centered(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS,
                     group_size: int | None = None) -> np.ndarray:
    """x, weight in float32 (already BF16-rounded inputs); returns BF16-rounded."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    if group_size is None:
        group_size = x.shape[-1]
    groups = x.reshape(*x.shape[:-1], -1, group_size)
    var = np.mean(groups * groups, axis=-1, keepdims=True)
    normed = (groups * (1.0 / np.sqrt(var + eps))).reshape(x.shape)
    return round_bf16(normed * (1.0 + w))


def rmsnorm_plain_bf16(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    """Qwen4MoeTextRMSNormGated norm step: F32 norm, round BF16, * weight (BF16)."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    normed = round_bf16(x * (1.0 / np.sqrt(var + eps)))
    return round_bf16(normed * w)


def gdn_l2norm(x: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def gdn_step(state: np.ndarray, q: np.ndarray, k: np.ndarray, v: np.ndarray,
             g: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """One F32 gated-delta-rule step. state [K,V], q/k [K], v [V]."""
    s = np.asarray(state, dtype=np.float32) * np.exp(np.float32(g))
    kv_mem = np.sum(s * np.asarray(k, dtype=np.float32)[:, None], axis=0)
    delta = (np.asarray(v, dtype=np.float32) - kv_mem) * np.float32(beta)
    s = s + np.asarray(k, dtype=np.float32)[:, None] * delta[None, :]
    out = np.sum(s * np.asarray(q, dtype=np.float32)[:, None], axis=0)
    return s, out.astype(np.float32)


def hyperconnection_reference(hyper_input: np.ndarray, hc_norm: np.ndarray,
                              down: np.ndarray, up: np.ndarray,
                              inject: np.ndarray | None,
                              streams: int = HC_COUNT) -> dict[str, np.ndarray]:
    """Reference GatedResidual over (..., streams*H); weights BF16/F32."""
    x = np.asarray(hyper_input, dtype=np.float32)
    hidden = x.shape[-1] // streams
    n = rmsnorm_centered(x, hc_norm, group_size=hidden)
    flat = n.reshape(-1, x.shape[-1])
    down_out = round_bf16(flat @ np.asarray(down, dtype=np.float32).T
                          / np.float32(streams))
    silu = (down_out / (1.0 + np.exp(-down_out))).astype(np.float32)
    up_out = round_bf16(silu @ np.asarray(up, dtype=np.float32).T)
    sig = (1.0 / (1.0 + np.exp(-up_out))).astype(np.float32)
    mixed = round_bf16(np.mean(
        sig.reshape(flat.shape[0], streams, hidden)
        * n.reshape(flat.shape[0], streams, hidden), axis=1))
    result = {
        "normalized": n,
        "mixed": mixed.reshape(x.shape[:-1] + (hidden,)),
    }
    if inject is not None:
        inj = round_bf16(flat @ np.asarray(inject, dtype=np.float32).T
                         / np.float32(streams))
        weights = round_bf16(2.0 / (1.0 + np.exp(-inj)))
        result["injection_weights"] = weights.reshape(
            x.shape[:-1] + (streams,))
    return result


def fp8_expert_linear_reference(x_bf16: np.ndarray, codes: np.ndarray,
                                scales: np.ndarray) -> np.ndarray:
    """Native block-scaled linear: y[o] = sum_i x[i]*code[o,i]*scale[o//128,i//128].

    x_bf16 is float32 holding BF16 values; codes are E4M3 raw bytes [O,I];
    scales are F32 [O/128, I/128]. F32 block accumulation (ib ascending),
    BF16 output. Returns float32 holding BF16-rounded values.
    """
    x = np.asarray(x_bf16, dtype=np.float32)
    w = e4m3fn_to_f32(np.asarray(codes, dtype=np.uint8))
    s = np.asarray(scales, dtype=np.float32)
    o, i = w.shape
    xb = x.reshape(i // 128, 128).astype(np.float32)
    out = np.zeros(o, dtype=np.float32)
    for ob in range(o // 128):
        wb = w[ob * 128:(ob + 1) * 128].reshape(128, i // 128, 128)
        acc = np.zeros(128, dtype=np.float32)
        for ib in range(i // 128):
            dot = wb[:, ib, :] @ xb[ib]
            acc += dot * np.float32(s[ob, ib])
        out[ob * 128:(ob + 1) * 128] = acc
    return round_bf16(out)


def rope_partial_reference(x_bf16: np.ndarray, position: int,
                           rotary_dim: int = QSA_ROTARY_DIM,
                           theta: float = QSA_THETA) -> tuple[np.ndarray, list[int], list[int]]:
    """Partial Neox RoPE on the first rotary_dim channels (BF16 cos/sin)."""
    x = np.asarray(x_bf16, dtype=np.float32).copy()
    half = rotary_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    ang = float(position) * inv
    cos_bf = round_bf16(np.cos(ang)).astype(np.float32)
    sin_bf = round_bf16(np.sin(ang)).astype(np.float32)
    out = x.copy()
    low = round_bf16(x[..., :half] * cos_bf - x[..., half:rotary_dim] * sin_bf)
    high = round_bf16(x[..., half:rotary_dim] * cos_bf + x[..., :half] * sin_bf)
    out[..., :half] = low
    out[..., half:rotary_dim] = high
    return out, bf16_list(cos_bf), bf16_list(sin_bf)


def qsa_select_blocks(scores: np.ndarray, complete_groups: int,
                      budget: int = INDEXER_BUDGET,
                      group_size: int = INDEXER_RATIO,
                      query_count: int | None = None) -> dict[str, Any]:
    """Preview/HF QSA block selection for one query.

    Deterministic tie policy (preview qsa.select): descending score, then
    ascending logical block index. `selected` expands the chosen complete
    groups in logical order (the set matters for the attention mask).
    `tail_tokens` are the incomplete-group token positions below query_count.
    """
    k = min(budget // group_size, complete_groups)
    order = sorted(range(complete_groups), key=lambda g: (-float(scores[g]), g))
    chosen = order[:k]
    selected = sorted(g * group_size + j for g in chosen for j in range(group_size))
    if query_count is None:
        query_count = complete_groups * group_size
    tail = [complete_groups * group_size + j for j in range(group_size - 1)
            if complete_groups * group_size + j < query_count]
    return {"blocks": selected, "tail_tokens": tail}


# --- Philox4x32-10 and sampling race ------------------------------------

MASK32 = 0xFFFFFFFF


def _mulhi_lo(a: int, b: int) -> tuple[int, int]:
    p = (a & MASK32) * (b & MASK32)
    return (p >> 32) & MASK32, p & MASK32


def philox4x32_10(c0: int, c1: int, c2: int, c3: int,
                  k0: int, k1: int) -> tuple[int, int, int, int]:
    """Stateless Philox4x32-10 matching preview motif/tensor/random.loom."""
    m0 = 3528531795
    m1 = 3449720151
    key_step0 = 0x9E3779B9  # -1640531527 mod 2^32
    key_step1 = 0xBB67AE85  # -1150833019 mod 2^32
    a, b, c, d = c0 & MASK32, c1 & MASK32, c2 & MASK32, c3 & MASK32
    kx0, kx1 = k0 & MASK32, k1 & MASK32
    for _ in range(10):
        lh, ll = _mulhi_lo(a, m0)
        rh, rl = _mulhi_lo(c, m1)
        a, b, c, d = (b ^ rh ^ kx0) & MASK32, rl, (d ^ lh ^ kx1) & MASK32, ll
        kx0 = (kx0 + key_step0) & MASK32
        kx1 = (kx1 + key_step1) & MASK32
    return a, b, c, d


def sampling_race(logit: float, maximum: float, temperature: float,
                  seed: int, position: int, token_id: int) -> float:
    """Exponential-race score for one token (preview sampling.loom)."""
    seed_u = seed & ((1 << 64) - 1)
    pos_u = position & ((1 << 64) - 1)
    k0 = seed_u & MASK32
    k1 = (seed_u >> 32) & MASK32
    c1 = pos_u & MASK32
    c2 = (pos_u >> 32) & MASK32
    word, _, _, _ = philox4x32_10(token_id, c1, c2, 0, k0, k1)
    mantissa = word >> 8
    number = float(mantissa)
    unit = min((number + 0.5) * 5.9604644775390625e-08, 0.99999994039535522)
    exponential = -math.log(unit)
    noise = math.log(exponential)
    scaled = (np.float32(logit) - np.float32(maximum)) / np.float32(temperature)
    return float(np.float32(scaled) - np.float32(noise))


def sampling_greedy_token(logits: np.ndarray) -> int:
    """Largest finite logit, ties by smallest token id (sampling_key order)."""
    best_id = -1
    best = -np.inf
    for i, v in enumerate(np.asarray(logits, dtype=np.float32)):
        if not np.isfinite(v):
            continue
        if v > best or (v == best and i < best_id):
            best = float(v)
            best_id = i
    return best_id


def sampling_race_token(logits: np.ndarray, temperature: float, seed: int,
                        position: int, excluded: int = -1) -> int:
    logits = np.asarray(logits, dtype=np.float32)
    finite = np.where(np.isfinite(logits))[0]
    maximum = float(np.max(logits[finite]))
    best_score = None
    best_id = -1
    for i in range(len(logits)):
        if i == excluded or not np.isfinite(logits[i]):
            continue
        score = sampling_race(float(logits[i]), maximum, temperature, seed, position, i)
        if best_score is None or score > best_score or (score == best_score and i < best_id):
            best_score = score
            best_id = i
    return best_id
