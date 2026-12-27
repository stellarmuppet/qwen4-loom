#!/usr/bin/env python3
"""Dev-time numpy full-forward reference oracle for Qwen4-35B-A3B (native FP8).

This is a reference implementation only (not shipped).  It extends
`qwen4_oracle.py` with the full 40-layer text decoder and implements the
numerical contract in `docs/porting-notes.md`, using HF modeling arithmetic
where the contract calls out BF16 activation/rounding boundaries.

Development use (numpy + scratch tokenizers):

    PYTHONPATH=/home/stella/media-hub-ws/scratch/qwen4-ref/pylibs \
      /home/stella/media-hub-ws/.venv/bin/python tools/qwen4_forward_oracle.py \
        --prompt "What is 2+2?" --enable-thinking false --max-new 4

The oracle caches dense BF16 weights as F32 in RAM (about 9 GiB) and reads
routed FP8 experts/mmapped tables lazily.  It never writes checkpoint files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

# Small expert GEMMs and medium dense GEMMs are faster with a bounded BLAS
# pool than OpenBLAS's 64-core default on this host.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import qwen4_oracle as q  # noqa: E402

ROOT = _TOOLS_DIR.parent

LOCAL_MODEL_ROOT = Path(
    "/home/stella/workspace/models/qwen4-35b-a3b/fp8-paged-dflash2"
)
ARCHIVE_FP8 = Path(
    "/archive/checkpoints/huggingface/Qwen/Qwen4-35B-A3B-FP8/"
    "96ea0a8503cae69ab63ba4710bce595e50d2998e"
)
ARCHIVE_BF16 = Path(
    "/archive/checkpoints/huggingface/Qwen/Qwen4-35B-A3B/"
    "c93e56b88723044caa5fb44d752795e41f7a0cc8"
)

# Checkpoint/HF config selects ACT2FN[output_gate_type] with
# output_gate_type="sigmoid" for the GDN gated RMSNorm.  docs/porting-notes.md
# line 216 says SiLU; the default follows config/modeling/preview and the
# flag allows reproducing the literal note for contract comparison.
GDN_GATE_ACTIVATION = "sigmoid"


def default_paths() -> tuple[Path, Path, Path]:
    if (LOCAL_MODEL_ROOT / "tokenizer.json").exists():
        return (
            LOCAL_MODEL_ROOT,
            LOCAL_MODEL_ROOT / "ple",
            LOCAL_MODEL_ROOT / "tokenizer.json",
        )
    return (
        ARCHIVE_FP8,
        ARCHIVE_BF16,
        ARCHIVE_BF16 / "tokenizer-compat" / "tokenizer.json",
    )


class MergedSafetensorsIndex:
    """Resolve model + PLE BF16 shards, preferring BF16 over FP8 copies."""

    def __init__(self, model_root: str | Path, ple_root: str | Path | None = None):
        self.model = q.SafetensorsIndex(model_root)
        self.ple = None
        if ple_root is not None and Path(ple_root).exists():
            self.ple = q.SafetensorsIndex(ple_root)

    def _pick(self, name: str):
        m = self.model.index.get(name)
        p = self.ple.index.get(name) if self.ple is not None else None
        if p is not None:
            if m is None:
                return self.ple, p
            if p[1] == "BF16" and m[1] != "BF16":
                return self.ple, p
            if "ngram_embedding.shard_" in name and p[1] == "BF16":
                return self.ple, p
        if m is None:
            raise KeyError(name)
        return self.model, m

    def has(self, name: str) -> bool:
        try:
            self._pick(name)
            return True
        except KeyError:
            return False

    def raw(self, name: str) -> memoryview:
        src, _ = self._pick(name)
        return src.raw(name)

    def bf16(self, name: str) -> np.ndarray:
        src, _ = self._pick(name)
        return src.bf16(name)

    def f32(self, name: str) -> np.ndarray:
        src, _ = self._pick(name)
        return src.f32(name)

    def bf16_rows(self, name: str, rows: np.ndarray) -> np.ndarray:
        src, _ = self._pick(name)
        return src.bf16_rows(name, rows)


# --- BF16 boundary helpers ----------------------------------------------

def sigmoid_f32(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def silu_f32(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x * sigmoid_f32(x)


def softplus_f32(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.maximum(x, np.float32(0.0)) + np.log1p(
        np.exp(-np.abs(x))
    ).astype(np.float32)


def softmax_f32(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=-1, keepdims=True, dtype=np.float32)).astype(
        np.float32
    )


def linear_bf16(x: Any, weight_f32: np.ndarray) -> np.ndarray:
    """BF16 linear: F32 accumulation, BF16-rounded output.

    x and weight_f32 contain exact BF16 values stored in float32.
    """
    x = np.asarray(x, dtype=np.float32)
    y = x @ weight_f32.T
    return q.round_bf16(y)


def hyperconnection_forward(hyper_input: np.ndarray, hc_norm: np.ndarray,
                            down: np.ndarray, up: np.ndarray,
                            inject: np.ndarray | None):
    """GatedResidual matching HF/preview BF16 publication boundaries."""
    x = np.asarray(hyper_input, dtype=np.float32)
    T = x.shape[0]
    n = q.rmsnorm_centered(x, hc_norm, group_size=q.HIDDEN)
    flat = n.reshape(T, q.HC_COUNT * q.HIDDEN)
    down_lin = linear_bf16(flat, down)
    scaled = q.round_bf16(down_lin / np.float32(q.HC_COUNT))
    silu_bf = q.round_bf16(silu_f32(scaled))
    up_lin = linear_bf16(silu_bf, up)
    sig = sigmoid_f32(up_lin)
    mixed = q.round_bf16(
        np.mean(
            sig.reshape(T, q.HC_COUNT, q.HIDDEN)
            * n.reshape(T, q.HC_COUNT, q.HIDDEN),
            axis=1,
        )
    )
    result: dict[str, np.ndarray] = {"normalized": n, "mixed": mixed}
    if inject is not None:
        inj_lin = linear_bf16(flat, inject)
        inj_scaled = q.round_bf16(inj_lin / np.float32(q.HC_COUNT))
        weights = q.round_bf16(np.float32(2.0) * sigmoid_f32(inj_scaled))
        result["injection_weights"] = weights
    return result


# --- Forward oracle ------------------------------------------------------

class Qwen4ForwardOracle:
    def __init__(self, model_root: str | Path | None = None,
                 ple_root: str | Path | None = None,
                 tokenizer_json: str | Path | None = None,
                 gdn_gate_activation: str = GDN_GATE_ACTIVATION):
        d_model, d_ple, d_tok = default_paths()
        self.model_root = Path(model_root or d_model)
        self.ple_root = Path(ple_root) if ple_root is not None else d_ple
        self.tokenizer_json = Path(tokenizer_json or d_tok)
        if gdn_gate_activation not in ("sigmoid", "silu"):
            raise ValueError("gdn_gate_activation must be sigmoid or silu")
        self.gdn_gate_activation = gdn_gate_activation
        self.index = MergedSafetensorsIndex(self.model_root, self.ple_root)
        self._layer_cache: dict[int, dict[str, np.ndarray]] = {}
        self._global_cache: dict[str, np.ndarray] | None = None
        self._ple_row_cache: dict[tuple[int, int], np.ndarray] = {}
        # Build the E4M3 LUT once via the existing oracle helper.
        q.e4m3fn_to_f32(np.zeros(1, dtype=np.uint8))
        self._lut = q._E4M3_LUT

    # -- weights ---------------------------------------------------------

    def _load_layer_weights(self, layer: int) -> dict[str, np.ndarray]:
        if layer in self._layer_cache:
            return self._layer_cache[layer]
        base = f"model.language_model.layers.{layer}."
        idx = self.index
        w: dict[str, np.ndarray] = {}

        for kind in ("attn", "mlp"):
            prefix = f"{base}{kind}_hyper_connection."
            w[f"{kind}_hc_norm"] = idx.bf16(prefix + "hc_norm.weight")
            w[f"{kind}_hc_down"] = idx.bf16(prefix + "input_mix_weight_down.weight")
            w[f"{kind}_hc_up"] = idx.bf16(prefix + "input_mix_weight_up.weight")
            w[f"{kind}_hc_inject"] = idx.bf16(prefix + "block_inject_weight.weight")

        if layer in q.FULL_ATTENTION_LAYERS:
            p = f"{base}self_attn."
            w["q_proj"] = idx.bf16(p + "q_proj.weight")
            w["k_proj"] = idx.bf16(p + "k_proj.weight")
            w["v_proj"] = idx.bf16(p + "v_proj.weight")
            w["o_proj"] = idx.bf16(p + "o_proj.weight")
            w["q_norm"] = idx.bf16(p + "q_norm.weight")
            w["k_norm"] = idx.bf16(p + "k_norm.weight")
        else:
            p = f"{base}linear_attn."
            w["in_proj_qkv"] = idx.bf16(p + "in_proj_qkv.weight")
            w["in_proj_z"] = idx.bf16(p + "in_proj_z.weight")
            w["in_proj_b"] = idx.bf16(p + "in_proj_b.weight")
            w["in_proj_a"] = idx.bf16(p + "in_proj_a.weight")
            w["gdn_conv"] = idx.bf16(p + "conv1d.weight").reshape(8192, 4)
            a_log = idx.bf16(p + "A_log")
            w["gdn_decay"] = (-np.exp(a_log.astype(np.float32))).astype(np.float32)
            w["dt_bias"] = idx.bf16(p + "dt_bias")
            w["gdn_norm"] = idx.bf16(p + "norm.weight")
            w["out_proj"] = idx.bf16(p + "out_proj.weight")

        p = f"{base}mlp."
        w["router"] = idx.bf16(p + "gate.weight")
        w["shared_gate_proj"] = idx.bf16(p + "shared_expert.gate_proj.weight")
        w["shared_up_proj"] = idx.bf16(p + "shared_expert.up_proj.weight")
        w["shared_down_proj"] = idx.bf16(p + "shared_expert.down_proj.weight")
        w["shared_gate"] = idx.bf16(p + "shared_expert_gate.weight")

        if layer == 1:  # ple_layer_ids=[2] (one-indexed)
            p = f"{base}ple."
            w["ple_key_proj"] = idx.bf16(p + "key_proj.weight")
            w["ple_value_proj"] = idx.bf16(p + "value_proj.weight")
            w["ple_norm_key"] = idx.bf16(p + "norm_key.weight")
            w["ple_norm_query"] = idx.bf16(p + "norm_query.weight")
            w["ple_norm_conv"] = idx.bf16(p + "norm_conv.weight")
            w["ple_conv"] = idx.bf16(p + "conv1d.weight").reshape(8192, 4)

        self._layer_cache[layer] = w
        return w

    def _load_global_weights(self) -> dict[str, np.ndarray]:
        if self._global_cache is not None:
            return self._global_cache
        idx = self.index
        p = "model.language_model.hyper_connection_mixer."
        g = {
            "hc_norm": idx.bf16(p + "hc_norm.weight"),
            "hc_down": idx.bf16(p + "input_mix_weight_down.weight"),
            "hc_up": idx.bf16(p + "input_mix_weight_up.weight"),
            "lm_head": idx.bf16("lm_head.weight"),
        }
        self._global_cache = g
        return g

    # -- state -----------------------------------------------------------

    def new_state(self) -> dict[str, Any]:
        return {
            "past_len": 0,
            "gdn": {},   # layer -> (state [32,128,128] f32, conv [3,8192] f32)
            "qsa": {},   # layer -> (K [T,2,256] bf16-values, V [T,2,256])
            "ple_retained": (q.PLE_EOS, q.PLE_EOS),
            "ple_conv": None,  # [9,8192] f32 BF16-valued history
        }

    # -- PLE table lookup ------------------------------------------------

    def _ple_lookup_token(self, rows: list[int]) -> np.ndarray:
        out = np.empty((q.PLE_HEADS, q.PLE_HEAD_DIM), dtype=np.float32)
        for h, r in enumerate(rows):
            shard = r // q.PLE_SHARD_ROWS
            local = r % q.PLE_SHARD_ROWS
            key = (shard, local)
            val = self._ple_row_cache.get(key)
            if val is None:
                name = (
                    f"model.language_model.layers.1.ple.ple_embedding."
                    f"ngram_embedding.shard_{shard}.weight"
                )
                val = self.index.bf16_rows(
                    name, np.array([local], dtype=np.int64)
                )[0].copy()
                if len(self._ple_row_cache) < 65536:
                    self._ple_row_cache[key] = val
            out[h] = val
        return out.reshape(q.PLE_HEADS * q.PLE_HEAD_DIM)

    # -- PLE -------------------------------------------------------------

    def _apply_ple(self, hidden: np.ndarray, tokens: list[int],
                   w: dict[str, np.ndarray],
                   state: dict[str, Any]) -> np.ndarray:
        T = hidden.shape[0]
        rows_per_token, new_retained = q.ple_hash_rows(
            tokens, retained=state["ple_retained"]
        )
        embeddings = np.empty((T, q.PLE_HEADS * q.PLE_HEAD_DIM),
                              dtype=np.float32)
        for t in range(T):
            embeddings[t] = self._ple_lookup_token(rows_per_token[t])

        key_proj = linear_bf16(embeddings, w["ple_key_proj"])
        key_normed = q.rmsnorm_centered(
            key_proj, w["ple_norm_key"], group_size=q.HIDDEN
        )
        value = linear_bf16(embeddings, w["ple_value_proj"])
        query_normed = q.rmsnorm_centered(
            hidden, w["ple_norm_query"], group_size=q.HIDDEN
        )
        key_g = key_normed.reshape(T, q.HC_COUNT, q.HIDDEN)
        qry_g = query_normed.reshape(T, q.HC_COUNT, q.HIDDEN)
        dot = np.sum(
            key_g.astype(np.float32) * qry_g.astype(np.float32), axis=-1
        )
        scaled = dot / np.float32(math.sqrt(q.HIDDEN))
        # sign(0)=0 (preview flash_next_ple_gate), matching np.sign.
        gate = np.sign(scaled) * np.sqrt(
            np.maximum(np.abs(scaled), np.float32(1e-6))
        )
        gate = gate.astype(np.float32)
        gated = q.round_bf16(
            sigmoid_f32(gate[:, :, None]) * value[:, None, :]
        )
        gated_flat = gated.reshape(T, q.HC_COUNT * q.HIDDEN)
        normed_conv = q.rmsnorm_centered(
            gated_flat, w["ple_norm_conv"], group_size=q.HIDDEN
        )

        hist = state["ple_conv"]
        if hist is None:
            hist = np.zeros((9, q.HC_COUNT * q.HIDDEN), dtype=np.float32)
        window = np.concatenate([hist, normed_conv], axis=0)
        acc = np.zeros((T, q.HC_COUNT * q.HIDDEN), dtype=np.float32)
        wt = w["ple_conv"]  # [8192,4]
        for k in range(4):
            acc += window[k * 3:k * 3 + T, :] * wt[:, k][None, :]
        conv_out = q.round_bf16(silu_f32(acc))
        state["ple_conv"] = window[-9:].copy()
        state["ple_retained"] = new_retained
        ple_out = q.round_bf16(gated_flat + conv_out)
        return q.round_bf16(hidden + ple_out)

    # -- Gated DeltaNet --------------------------------------------------

    def _rmsnorm_gated(self, raw: np.ndarray, z: np.ndarray,
                       weight: np.ndarray) -> np.ndarray:
        normed = q.rmsnorm_plain_bf16(raw, weight)
        zf = np.asarray(z, dtype=np.float32)
        if self.gdn_gate_activation == "sigmoid":
            gate = sigmoid_f32(zf)
        else:
            gate = silu_f32(zf)
        return q.round_bf16(normed * gate)

    def _gdn(self, x: np.ndarray, w: dict[str, np.ndarray], layer: int,
             state: dict[str, Any]) -> np.ndarray:
        T = x.shape[0]
        qkv = linear_bf16(x, w["in_proj_qkv"])       # BF16 [T,8192]
        z = linear_bf16(x, w["in_proj_z"])           # BF16 [T,4096]
        # Preview expands the decay/update gate projections to F32; the
        # contract calls the GDN gates F32.
        b = (x @ w["in_proj_b"].T).astype(np.float32)  # [T,32] F32
        a = (x @ w["in_proj_a"].T).astype(np.float32)  # [T,32] F32

        entry = state["gdn"].get(layer)
        if entry is None:
            S = np.zeros((q.GDN_VALUE_HEADS, q.GDN_HEAD_DIM,
                          q.GDN_HEAD_DIM), dtype=np.float32)
            hist = np.zeros((3, 8192), dtype=np.float32)
        else:
            S, hist = entry

        window = np.concatenate([hist, qkv], axis=0)  # [3+T,8192]
        acc = np.zeros((T, 8192), dtype=np.float32)
        wt = w["gdn_conv"]  # [8192,4]
        for k in range(4):
            acc += window[k:k + T, :] * wt[:, k][None, :]
        conv_out = q.round_bf16(silu_f32(acc))
        new_hist = window[-3:].copy()

        q_bf = conv_out[:, :2048].reshape(T, q.GDN_KEY_HEADS, q.GDN_HEAD_DIM)
        k_bf = conv_out[:, 2048:4096].reshape(T, q.GDN_KEY_HEADS, q.GDN_HEAD_DIM)
        v_bf = conv_out[:, 4096:].reshape(T, q.GDN_VALUE_HEADS, q.GDN_HEAD_DIM)
        q_f = q.gdn_l2norm(q_bf.astype(np.float32))
        q_f = q_f * np.float32(q.GDN_HEAD_DIM ** -0.5)
        k_f = q.gdn_l2norm(k_bf.astype(np.float32))
        v_f = v_bf.astype(np.float32)
        # V head v maps to K head v // 2 (repeat_interleave).
        q_rep = np.repeat(q_f, q.GDN_VALUE_HEADS // q.GDN_KEY_HEADS, axis=1)
        k_rep = np.repeat(k_f, q.GDN_VALUE_HEADS // q.GDN_KEY_HEADS, axis=1)

        g = (w["gdn_decay"][None, :]
             * softplus_f32(a + w["dt_bias"][None, :])).astype(np.float32)
        beta = sigmoid_f32(b)

        out = np.empty((T, q.GDN_VALUE_HEADS, q.GDN_HEAD_DIM), dtype=np.float32)
        for t in range(T):
            decay_t = np.exp(g[t]).astype(np.float32)
            S = S * decay_t[:, None, None]
            kv_mem = np.sum(S * k_rep[t][:, :, None], axis=1)
            delta = (v_f[t] - kv_mem) * beta[t][:, None]
            S = S + k_rep[t][:, :, None] * delta[:, None, :]
            out[t] = np.sum(S * q_rep[t][:, :, None], axis=1)
        state["gdn"][layer] = (S, new_hist)

        out_bf = q.round_bf16(out)  # [T,32,128] BF16 before gated norm
        flat = out_bf.reshape(T * q.GDN_VALUE_HEADS, q.GDN_HEAD_DIM)
        z_flat = z.reshape(T * q.GDN_VALUE_HEADS, q.GDN_HEAD_DIM)
        normed = self._rmsnorm_gated(flat, z_flat, w["gdn_norm"])
        normed = normed.reshape(T, q.GDN_VALUE_HEADS * q.GDN_HEAD_DIM)
        return linear_bf16(normed, w["out_proj"])

    # -- QSA full attention (dense causal GQA for <=2048 tokens) ---------

    def _qsa(self, x: np.ndarray, w: dict[str, np.ndarray], layer: int,
             state: dict[str, Any], start_pos: int) -> np.ndarray:
        T = x.shape[0]
        qg = linear_bf16(x, w["q_proj"])  # BF16 [T,8192]
        qg = qg.reshape(T, q.QSA_HEADS, q.QSA_HEAD_DIM * 2)
        query = qg[:, :, :q.QSA_HEAD_DIM]
        gate = qg[:, :, q.QSA_HEAD_DIM:].reshape(T, q.QSA_HEADS * q.QSA_HEAD_DIM)
        q_normed = q.rmsnorm_centered(query, w["q_norm"])
        k_raw = linear_bf16(x, w["k_proj"]).reshape(
            T, q.QSA_KV_HEADS, q.QSA_HEAD_DIM
        )
        k_normed = q.rmsnorm_centered(k_raw, w["k_norm"])
        v = linear_bf16(x, w["v_proj"]).reshape(
            T, q.QSA_KV_HEADS, q.QSA_HEAD_DIM
        )

        q_rot = np.empty_like(q_normed)
        k_rot = np.empty_like(k_normed)
        for i in range(T):
            pos = start_pos + i
            q_rot[i], _, _ = q.rope_partial_reference(q_normed[i], pos)
            k_rot[i], _, _ = q.rope_partial_reference(k_normed[i], pos)

        prev = state["qsa"].get(layer)
        if prev is None:
            K, V = k_rot, v
        else:
            K = np.concatenate([prev[0], k_rot], axis=0)
            V = np.concatenate([prev[1], v], axis=0)
        state["qsa"][layer] = (K, V)

        K_rep = np.repeat(K, q.QSA_HEADS // q.QSA_KV_HEADS, axis=1)
        V_rep = np.repeat(V, q.QSA_HEADS // q.QSA_KV_HEADS, axis=1)
        q_f = q_rot.astype(np.float32)
        K_rep_f = K_rep.astype(np.float32)
        V_rep_f = V_rep.astype(np.float32)
        scale = np.float32(1.0 / math.sqrt(q.QSA_HEAD_DIM))
        attn = np.empty((T, q.QSA_HEADS, q.QSA_HEAD_DIM), dtype=np.float32)
        for i in range(T):
            p = start_pos + i
            keys = K_rep_f[:p + 1]
            scores = (np.einsum("hd,khd->hk", q_f[i], keys)
                      * scale).astype(np.float32)
            m = np.max(scores, axis=1, keepdims=True)
            e = np.exp(scores - m)
            wts = (e / np.sum(e, axis=1, keepdims=True,
                              dtype=np.float32)).astype(np.float32)
            attn[i] = np.einsum("hk,khd->hd", wts, V_rep_f[:p + 1])
        attn_bf = q.round_bf16(attn.reshape(T, q.QSA_HEADS * q.QSA_HEAD_DIM))
        gate_f = gate.astype(np.float32)
        gated = q.round_bf16(
            attn_bf.astype(np.float32) * sigmoid_f32(gate_f)
        )
        return linear_bf16(gated, w["o_proj"])

    # -- MoE -------------------------------------------------------------

    def _fp8_expert_linear(self, x: np.ndarray, layer: int, expert: int,
                           proj: str) -> np.ndarray:
        name = (
            f"model.language_model.layers.{layer}.mlp.experts."
            f"{expert}.{proj}.weight"
        )
        raw = self.index.raw(name)
        codes = np.frombuffer(raw, dtype=np.uint8)
        # Shapes are fixed by the checkpoint (512x2048 or 2048x512).
        if proj == "down_proj":
            O, I = 2048, 512
        else:
            O, I = 512, 2048
        codes = codes.reshape(O, I)
        scales = self.index.f32(name + "_scale_inv")
        w = np.take(self._lut, codes).reshape(O, I // 128, 128)
        N = x.shape[0]
        xb = np.asarray(x, dtype=np.float32).reshape(N, I // 128, 128)
        srow = np.repeat(scales, 128, axis=0)  # [O, IB]
        acc = np.zeros((N, O), dtype=np.float32)
        for ib in range(I // 128):
            dot = xb[:, ib, :] @ w[:, ib, :].T
            acc += dot * srow[:, ib][None, :]
        return q.round_bf16(acc)

    def _moe(self, x: np.ndarray, w: dict[str, np.ndarray], layer: int):
        T = x.shape[0]
        router_logits = linear_bf16(x, w["router"])  # BF16 [T,256]
        probs = softmax_f32(router_logits)
        # Stable top-8: descending probability, ties by lower expert id.
        order = np.argsort(-probs, axis=1, kind="stable")[:, :q.TOP_K]
        sel = np.take_along_axis(probs, order, axis=1)
        sel = sel / np.sum(sel, axis=1, keepdims=True, dtype=np.float32)
        weights_bf = q.round_bf16(sel)

        # Shared expert (HF BF16 MLP + BF16 sigmoid gate).
        gate_lin = linear_bf16(x, w["shared_gate_proj"])
        up_lin = linear_bf16(x, w["shared_up_proj"])
        act = q.round_bf16(silu_f32(gate_lin))
        prod = q.round_bf16(act * up_lin)
        shared_out = linear_bf16(prod, w["shared_down_proj"])
        shared_gate = q.round_bf16(sigmoid_f32(linear_bf16(x, w["shared_gate"])))
        shared_gated = q.round_bf16(shared_out * shared_gate)

        expert_map: dict[int, list[tuple[int, int]]] = {}
        for ti in range(T):
            for slot in range(q.TOP_K):
                e = int(order[ti, slot])
                expert_map.setdefault(e, []).append((ti, slot))

        routed_acc = np.zeros((T, q.HIDDEN), dtype=np.float32)
        for e in sorted(expert_map):
            entries = expert_map[e]
            ti_list = [ti for ti, _ in entries]
            xe = x[ti_list]
            gate = self._fp8_expert_linear(xe, layer, e, "gate_proj")
            up = self._fp8_expert_linear(xe, layer, e, "up_proj")
            act = q.round_bf16(silu_f32(gate))
            prod = q.round_bf16(act * up)
            down = self._fp8_expert_linear(prod, layer, e, "down_proj")
            for j, (ti, slot) in enumerate(entries):
                term = q.round_bf16(weights_bf[ti, slot] * down[j])
                routed_acc[ti] += term
        routed = q.round_bf16(routed_acc)
        return q.round_bf16(routed + shared_gated)

    # -- full forward ----------------------------------------------------

    def forward(self, tokens: Iterable[int], state: dict[str, Any] | None = None):
        toks = [int(t) for t in tokens]
        if not toks:
            raise ValueError("forward requires at least one token")
        if state is None:
            state = self.new_state()
        T = len(toks)
        start_pos = int(state["past_len"])
        embed = self.index.bf16_rows(
            "model.language_model.embed_tokens.weight",
            np.asarray(toks, dtype=np.int64),
        )
        hidden = np.concatenate([embed] * q.HC_COUNT, axis=1)
        hidden = hidden.astype(np.float32)

        for layer in range(q.LAYERS):
            w = self._load_layer_weights(layer)
            if layer == 1:
                hidden = self._apply_ple(hidden, toks, w, state)

            attn = hyperconnection_forward(
                hidden, w["attn_hc_norm"], w["attn_hc_down"],
                w["attn_hc_up"], w["attn_hc_inject"],
            )
            if layer in q.FULL_ATTENTION_LAYERS:
                sub = self._qsa(attn["mixed"], w, layer, state, start_pos)
            else:
                sub = self._gdn(attn["mixed"], w, layer, state)
            inj = q.round_bf16(
                sub[:, None, :] * attn["injection_weights"][:, :, None]
            )
            hidden = q.round_bf16(hidden + inj.reshape(T, q.HC_COUNT * q.HIDDEN))

            mlp = hyperconnection_forward(
                hidden, w["mlp_hc_norm"], w["mlp_hc_down"],
                w["mlp_hc_up"], w["mlp_hc_inject"],
            )
            sub = self._moe(mlp["mixed"], w, layer)
            inj = q.round_bf16(
                sub[:, None, :] * mlp["injection_weights"][:, :, None]
            )
            hidden = q.round_bf16(hidden + inj.reshape(T, q.HC_COUNT * q.HIDDEN))

        g = self._load_global_weights()
        mixed = hyperconnection_forward(
            hidden, g["hc_norm"], g["hc_down"], g["hc_up"], None
        )["mixed"]
        logits = linear_bf16(mixed[-1:], g["lm_head"])[0]
        state["past_len"] = start_pos + T
        return logits, state


def logits_checksum(logits: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(logits, dtype="<f4").tobytes()
    ).hexdigest()


def logits_summary(logits: np.ndarray, top_n: int = 20) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float32)
    argmax = q.sampling_greedy_token(logits)
    finite_ids = np.where(np.isfinite(logits))[0]
    order = sorted(
        (int(i) for i in finite_ids),
        key=lambda i: (-float(logits[i]), i),
    )[:top_n]
    return {
        "argmax_token_id": int(argmax),
        "argmax_logit": float(logits[argmax]),
        "top20": [[int(i), float(logits[i])] for i in order],
        "logits_checksum_sha256": logits_checksum(logits),
        "logits_count": int(logits.shape[0]),
    }


def encode_chat_prompt(tokenizer_json: str | Path, prompt: str,
                       enable_thinking: bool | None,
                       reasoning_effort: str | None = None) -> tuple[list[int], list[str]]:
    tok = q.Qwen4Tokenizer(tokenizer_json)
    chat = q.Qwen4ChatOracle()
    segs, ids = chat.render_tokens(
        tok,
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    return ids, [s.text for s in segs]


def generate_case(model: Qwen4ForwardOracle, messages: list[dict[str, Any]],
                  prompt_ids: list[int], max_new: int,
                  enable_thinking: bool | None = False,
                  add_generation_prompt: bool = True) -> dict[str, Any]:
    state = model.new_state()
    t0 = time.time()
    logits, state = model.forward(prompt_ids, state)
    prefill_time = time.time() - t0
    steps = []
    generated: list[int] = []
    cur_logits = logits
    for step in range(max_new):
        summary = logits_summary(cur_logits)
        steps.append(summary)
        next_id = summary["argmax_token_id"]
        generated.append(next_id)
        if step + 1 < max_new:
            t1 = time.time()
            cur_logits, state = model.forward([next_id], state)
            prefill_time += time.time() - t1
    return {
        "messages": messages,
        "options": {
            "enable_thinking": enable_thinking,
            "add_generation_prompt": add_generation_prompt,
        },
        "prompt_token_ids": list(prompt_ids),
        "max_new_tokens": max_new,
        "prefill": steps[0],
        "step_logits": steps,
        "generated_token_ids": generated,
        "last_step": steps[-1],
        "runtime_seconds": round(prefill_time, 3),
    }


def write_fixtures(model: Qwen4ForwardOracle, out_path: Path,
                   max_new: int = 4, tokenizer_json: str | Path | None = None):
    tok_path = tokenizer_json or model.tokenizer_json
    specs = [
        ("what_is_2_plus_2", "What is 2+2?"),
        ("hi", "Hi"),
    ]
    cases = []
    t0 = time.time()
    for name, prompt in specs:
        ids, _ = encode_chat_prompt(tok_path, prompt, False)
        messages = [{"role": "user", "content": prompt}]
        case = generate_case(model, messages, ids, max_new, False, True)
        case["name"] = name
        cases.append(case)
        print(f"[fixture] {name}: prompt={len(ids)} ids, "
              f"generated={case['generated_token_ids']} "
              f"({case['runtime_seconds']}s)")
    doc = {
        "schema": 1,
        "model": "Qwen/Qwen4-35B-A3B native FP8",
        "oracle": "tools/qwen4_forward_oracle.py",
        "contract": {
            "gdn_gated_norm_activation": model.gdn_gate_activation,
            "gdn_gate_projections": "F32 expanded (preview)",
            "router": "BF16 logits; F32 softmax/top8; BF16 normalized weights",
            "routed_experts": "E4M3FN + F32 128x128 scales; BF16 out; F32 accum",
            "qsa_contexts": "dense causal GQA for <=2048 tokens",
            "logits": "BF16-rounded lm_head values held in F32",
        },
        "cases": cases,
        "total_runtime_seconds": round(time.time() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, "
          f"{doc['total_runtime_seconds']}s)")


def main():
    d_model, d_ple, d_tok = default_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--tokens", default=None,
                    help="JSON file with prompt token ids (list or object).")
    ap.add_argument("--enable-thinking", default=None,
                    choices=["true", "false", "True", "False"])
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--max-new", type=int, default=4)
    ap.add_argument("--model-root", default=str(d_model))
    ap.add_argument("--ple-root", default=str(d_ple))
    ap.add_argument("--tokenizer-json", default=str(d_tok))
    ap.add_argument("--gdn-gated-norm-activation", default=GDN_GATE_ACTIVATION,
                    choices=["sigmoid", "silu"])
    ap.add_argument("--write-fixtures", default=None,
                    help="Generate test/fixtures/forward_cases.json cases.")
    args = ap.parse_args()

    model = Qwen4ForwardOracle(
        args.model_root, args.ple_root, args.tokenizer_json,
        args.gdn_gated_norm_activation,
    )

    if args.write_fixtures:
        write_fixtures(model, Path(args.write_fixtures), args.max_new,
                       args.tokenizer_json)
        return

    if args.tokens:
        data = json.loads(Path(args.tokens).read_text())
        if isinstance(data, list):
            ids = [int(x) for x in data]
        elif isinstance(data, dict):
            if "prompt_token_ids" in data:
                ids = [int(x) for x in data["prompt_token_ids"]]
            elif "token_ids" in data:
                ids = [int(x) for x in data["token_ids"]]
            elif "ids" in data:
                ids = [int(x) for x in data["ids"]]
            else:
                raise ValueError("tokens json must contain prompt_token_ids/token_ids/ids")
        else:
            raise ValueError("unsupported tokens json")
    elif args.prompt is not None:
        et = None
        if args.enable_thinking is not None:
            et = args.enable_thinking.lower() == "true"
        ids, _ = encode_chat_prompt(
            args.tokenizer_json, args.prompt, et, args.reasoning_effort
        )
    else:
        ap.error("provide --prompt or --tokens (or --write-fixtures)")

    t0 = time.time()
    state = model.new_state()
    logits, state = model.forward(ids, state)
    generated = []
    steps = []
    for step in range(args.max_new):
        summary = logits_summary(logits)
        steps.append(summary)
        nxt = summary["argmax_token_id"]
        generated.append(nxt)
        print(f"step {step}: argmax={nxt} logit={summary['argmax_logit']:.8g} "
              f"checksum={summary['logits_checksum_sha256'][:16]}...")
        if step + 1 < args.max_new:
            logits, state = model.forward([nxt], state)
    elapsed = time.time() - t0
    last = steps[-1]
    print(json.dumps({
        "prompt_token_ids": ids,
        "generated_token_ids": generated,
        "last_step": last,
        "runtime_seconds": round(elapsed, 3),
    }, indent=1))


if __name__ == "__main__":
    main()
