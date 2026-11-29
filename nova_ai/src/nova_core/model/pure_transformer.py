"""Pure-Python Autoregressive Decoder-Only Transformer with exact analytical backprop & AdamW.

Implements the exact NOVA architecture (Token Embeddings, Pre-RMSNorm, RoPE,
Causal Grouped-Query Self-Attention, SwiGLU FFN, Residual Connections, Weight Tying,
Cross-Entropy Loss, AdamW, and Temperature/Top-K Autoregressive Generation) using
only Python's standard library so training, checkpointing, and inference run
authentically even on CPU hosts without PyTorch installed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Iterator

from nova_core.config.schema import ModelConfig


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply (M, K) by (K, N) -> (M, N)."""
    m = len(a)
    k_len = len(a[0])
    n = len(b[0])
    bt = [[b[k][j] for k in range(k_len)] for j in range(n)]
    out: list[list[float]] = []
    for i in range(m):
        row_a = a[i]
        out.append([sum(row_a[k] * bt[j][k] for k in range(k_len)) for j in range(n)])
    return out


def _matmul_at_b(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Compute A^T @ B where A is (M, K) and B is (M, N) -> (K, N)."""
    m = len(a)
    k_len = len(a[0])
    n = len(b[0])
    at = [[a[i][k] for i in range(m)] for k in range(k_len)]
    bt = [[b[i][j] for i in range(m)] for j in range(n)]
    return [[sum(at[k][i] * bt[j][i] for i in range(m)) for j in range(n)] for k in range(k_len)]


def _matmul_a_bt(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Compute A @ B^T where A is (M, K) and B is (N, K) -> (M, N)."""
    m = len(a)
    k_len = len(a[0])
    n = len(b)
    return [[sum(a[i][k] * b[j][k] for k in range(k_len)) for j in range(n)] for i in range(m)]


def _zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _silu(x: float) -> float:
    if x < -40.0:
        return 0.0
    sig = 1.0 / (1.0 + math.exp(-x))
    return x * sig


def _silu_grad(x: float) -> float:
    if x < -40.0:
        return 0.0
    sig = 1.0 / (1.0 + math.exp(-x))
    return sig * (1.0 + x * (1.0 - sig))


def _rmsnorm_forward(
    x: list[list[float]],
    gamma: list[float],
    eps: float,
) -> tuple[list[list[float]], list[float], list[list[float]]]:
    d = len(gamma)
    out: list[list[float]] = []
    inv_rms_list: list[float] = []
    normed_list: list[list[float]] = []
    for row in x:
        ms = sum(v * v for v in row) / d
        inv_rms = 1.0 / math.sqrt(ms + eps)
        normed = [v * inv_rms for v in row]
        out.append([normed[j] * gamma[j] for j in range(d)])
        inv_rms_list.append(inv_rms)
        normed_list.append(normed)
    return out, inv_rms_list, normed_list


def _rmsnorm_backward(
    d_out: list[list[float]],
    gamma: list[float],
    inv_rms_list: list[float],
    normed_list: list[list[float]],
) -> tuple[list[list[float]], list[float]]:
    d = len(gamma)
    d_gamma = [0.0] * d
    d_x: list[list[float]] = []
    for t_idx, dout_row in enumerate(d_out):
        normed = normed_list[t_idx]
        inv_rms = inv_rms_list[t_idx]
        d_norm = [dout_row[j] * gamma[j] for j in range(d)]
        for j in range(d):
            d_gamma[j] += dout_row[j] * normed[j]
        dot_val = sum(d_norm[j] * normed[j] for j in range(d)) / d
        d_x.append([(d_norm[j] - normed[j] * dot_val) * inv_rms for j in range(d)])
    return d_x, d_gamma


class PureNovaTransformer:
    """Pure-Python trainable decoder-only Transformer with RoPE, GQA, RMSNorm, SwiGLU, and AdamW."""

    def __init__(self, config: ModelConfig, seed: int = 42) -> None:
        self.config = config
        self.rng = random.Random(seed)
        d = config.d_model
        kv_dim = config.n_kv_heads * config.head_dim

        def init_mat(rows: int, cols: int, scale: float = config.init_std) -> list[list[float]]:
            return [[self.rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        self.params: dict[str, Any] = {
            "tok_emb": init_mat(config.vocab_size, d),
            "final_norm": [1.0] * d,
            "layers": [],
        }
        if not config.tie_word_embeddings:
            self.params["lm_head"] = init_mat(d, config.vocab_size)

        for _ in range(config.n_layers):
            self.params["layers"].append(
                {
                    "attn_norm": [1.0] * d,
                    "wq": init_mat(d, d),
                    "wk": init_mat(d, kv_dim),
                    "wv": init_mat(d, kv_dim),
                    "wo": init_mat(d, d),
                    "ffn_norm": [1.0] * d,
                    "w_gate": init_mat(d, config.d_ff),
                    "w_up": init_mat(d, config.d_ff),
                    "w_down": init_mat(config.d_ff, d),
                }
            )

        # Precompute RoPE tables
        half = config.head_dim // 2
        inv_freq = [1.0 / (config.rope_theta ** ((2.0 * i) / config.head_dim)) for i in range(half)]
        self.rope_cos = [[math.cos(pos * f) for f in inv_freq] for pos in range(config.max_seq_len)]
        self.rope_sin = [[math.sin(pos * f) for f in inv_freq] for pos in range(config.max_seq_len)]

        # AdamW state
        self.adam_step = 0
        self.m_state: dict[str, Any] = {}
        self.v_state: dict[str, Any] = {}
        self._init_adam_state()

    def _init_adam_state(self) -> None:
        def zero_like(val: Any) -> Any:
            if isinstance(val, list):
                if val and isinstance(val[0], list):
                    return [[0.0] * len(r) for r in val]
                return [0.0] * len(val)
            if isinstance(val, dict):
                return {k: zero_like(v) for k, v in val.items()}
            return val

        self.m_state = {
            "tok_emb": zero_like(self.params["tok_emb"]),
            "final_norm": zero_like(self.params["final_norm"]),
            "layers": [zero_like(layer) for layer in self.params["layers"]],
        }
        self.v_state = {
            "tok_emb": zero_like(self.params["tok_emb"]),
            "final_norm": zero_like(self.params["final_norm"]),
            "layers": [zero_like(layer) for layer in self.params["layers"]],
        }
        if "lm_head" in self.params:
            self.m_state["lm_head"] = zero_like(self.params["lm_head"])
            self.v_state["lm_head"] = zero_like(self.params["lm_head"])

    def _apply_rope_vec(self, vec: list[float], pos: int, n_heads: int) -> list[float]:
        hd = self.config.head_dim
        half = hd // 2
        cos_p = self.rope_cos[pos]
        sin_p = self.rope_sin[pos]
        out = list(vec)
        for h in range(n_heads):
            base = h * hd
            for i in range(half):
                x0 = vec[base + 2 * i]
                x1 = vec[base + 2 * i + 1]
                c = cos_p[i]
                s = sin_p[i]
                out[base + 2 * i] = x0 * c - x1 * s
                out[base + 2 * i + 1] = x0 * s + x1 * c
        return out

    def _apply_rope_grad(self, grad: list[float], pos: int, n_heads: int) -> list[float]:
        hd = self.config.head_dim
        half = hd // 2
        cos_p = self.rope_cos[pos]
        sin_p = self.rope_sin[pos]
        out = list(grad)
        for h in range(n_heads):
            base = h * hd
            for i in range(half):
                g0 = grad[base + 2 * i]
                g1 = grad[base + 2 * i + 1]
                c = cos_p[i]
                s = sin_p[i]
                # Transpose of rotation matrix
                out[base + 2 * i] = g0 * c + g1 * s
                out[base + 2 * i + 1] = -g0 * s + g1 * c
        return out

    def forward_sequence(
        self,
        token_ids: list[int],
        cache_for_backward: bool = False,
    ) -> tuple[list[list[float]], dict[str, Any] | None]:
        """Run forward pass on a single sequence of length T -> logits (T, V)."""
        t_len = len(token_ids)
        if t_len > self.config.max_seq_len:
            raise ValueError(f"Sequence length {t_len} exceeds max_seq_len {self.config.max_seq_len}.")

        d = self.config.d_model
        h_q = self.config.n_heads
        h_kv = self.config.n_kv_heads
        hd = self.config.head_dim
        group = self.config.kv_group_size
        scale = 1.0 / math.sqrt(hd)

        x = [list(self.params["tok_emb"][tid]) for tid in token_ids]
        layer_caches: list[dict[str, Any]] = []

        for layer in self.params["layers"]:
            x_norm, inv_rms_a, normed_a = _rmsnorm_forward(x, layer["attn_norm"], self.config.norm_eps)
            q_raw = _matmul(x_norm, layer["wq"])
            k_raw = _matmul(x_norm, layer["wk"])
            v_mat = _matmul(x_norm, layer["wv"])

            q_rot = [self._apply_rope_vec(q_raw[pos], pos, h_q) for pos in range(t_len)]
            k_rot = [self._apply_rope_vec(k_raw[pos], pos, h_kv) for pos in range(t_len)]

            attn_concat = _zeros(t_len, d)
            probs_by_head: list[list[list[float]]] = []
            for h in range(h_q):
                kvh = h // group
                q_h = [q_rot[t][h * hd : (h + 1) * hd] for t in range(t_len)]
                k_h = [k_rot[t][kvh * hd : (kvh + 1) * hd] for t in range(t_len)]
                v_h = [v_mat[t][kvh * hd : (kvh + 1) * hd] for t in range(t_len)]

                head_probs: list[list[float]] = []
                for t in range(t_len):
                    raw_scores = [
                        sum(q_h[t][c] * k_h[s][c] for c in range(hd)) * scale
                        for s in range(t + 1)
                    ]
                    m_val = max(raw_scores)
                    exps = [math.exp(sc - m_val) for sc in raw_scores]
                    denom = sum(exps)
                    p_row = [e / denom for e in exps]
                    head_probs.append(p_row)
                    for c in range(hd):
                        attn_concat[t][h * hd + c] = sum(p_row[s] * v_h[s][c] for s in range(t + 1))
                probs_by_head.append(head_probs)

            attn_out = _matmul(attn_concat, layer["wo"])
            h_res = [[x[t][j] + attn_out[t][j] for j in range(d)] for t in range(t_len)]

            h_norm, inv_rms_f, normed_f = _rmsnorm_forward(h_res, layer["ffn_norm"], self.config.norm_eps)
            gate_pre = _matmul(h_norm, layer["w_gate"])
            up_val = _matmul(h_norm, layer["w_up"])
            ffn_act = [
                [_silu(gate_pre[t][j]) * up_val[t][j] for j in range(self.config.d_ff)]
                for t in range(t_len)
            ]
            ffn_out = _matmul(ffn_act, layer["w_down"])
            x_next = [[h_res[t][j] + ffn_out[t][j] for j in range(d)] for t in range(t_len)]

            if cache_for_backward:
                layer_caches.append(
                    {
                        "x_norm": x_norm,
                        "inv_rms_a": inv_rms_a,
                        "normed_a": normed_a,
                        "q_rot": q_rot,
                        "k_rot": k_rot,
                        "v_mat": v_mat,
                        "probs_by_head": probs_by_head,
                        "attn_concat": attn_concat,
                        "h_norm": h_norm,
                        "inv_rms_f": inv_rms_f,
                        "normed_f": normed_f,
                        "gate_pre": gate_pre,
                        "up_val": up_val,
                        "ffn_act": ffn_act,
                    }
                )
            x = x_next

        x_final, inv_rms_final, normed_final = _rmsnorm_forward(
            x, self.params["final_norm"], self.config.norm_eps
        )
        if self.config.tie_word_embeddings:
            logits = _matmul_a_bt(x_final, self.params["tok_emb"])
        else:
            logits = _matmul(x_final, self.params["lm_head"])

        if not cache_for_backward:
            return logits, None

        return logits, {
            "token_ids": token_ids,
            "x_final": x_final,
            "inv_rms_final": inv_rms_final,
            "normed_final": normed_final,
            "layers": layer_caches,
        }

    def zero_grads(self) -> dict[str, Any]:
        grads: dict[str, Any] = {
            "tok_emb": _zeros(self.config.vocab_size, self.config.d_model),
            "final_norm": [0.0] * self.config.d_model,
            "layers": [],
        }
        if "lm_head" in self.params:
            grads["lm_head"] = _zeros(self.config.d_model, self.config.vocab_size)
        for layer in self.params["layers"]:
            grads["layers"].append(
                {
                    "attn_norm": [0.0] * self.config.d_model,
                    "wq": _zeros(len(layer["wq"]), len(layer["wq"][0])),
                    "wk": _zeros(len(layer["wk"]), len(layer["wk"][0])),
                    "wv": _zeros(len(layer["wv"]), len(layer["wv"][0])),
                    "wo": _zeros(len(layer["wo"]), len(layer["wo"][0])),
                    "ffn_norm": [0.0] * self.config.d_model,
                    "w_gate": _zeros(len(layer["w_gate"]), len(layer["w_gate"][0])),
                    "w_up": _zeros(len(layer["w_up"]), len(layer["w_up"][0])),
                    "w_down": _zeros(len(layer["w_down"]), len(layer["w_down"][0])),
                }
            )
        return grads

    @staticmethod
    def _add_into(dst: list[list[float]], src: list[list[float]]) -> None:
        for i in range(len(dst)):
            d_row = dst[i]
            s_row = src[i]
            for j in range(len(d_row)):
                d_row[j] += s_row[j]

    def loss_and_backward(
        self,
        input_ids: list[int],
        target_ids: list[int],
        grads: dict[str, Any],
        loss_scale: float = 1.0,
    ) -> float:
        """Compute cross-entropy loss on one sequence and accumulate gradients."""
        logits, cache = self.forward_sequence(input_ids, cache_for_backward=True)
        assert cache is not None

        t_len = len(input_ids)
        v_size = self.config.vocab_size
        d = self.config.d_model
        h_q = self.config.n_heads
        h_kv = self.config.n_kv_heads
        hd = self.config.head_dim
        group = self.config.kv_group_size
        scale = 1.0 / math.sqrt(hd)

        total_loss = 0.0
        d_logits = _zeros(t_len, v_size)
        inv_t = loss_scale / t_len

        for t in range(t_len):
            row = logits[t]
            m_val = max(row)
            exps = [math.exp(val - m_val) for val in row]
            denom = sum(exps)
            probs = [e / denom for e in exps]
            tgt = target_ids[t]
            total_loss += -math.log(max(probs[tgt], 1e-12))
            for j in range(v_size):
                d_logits[t][j] = (probs[j] - (1.0 if j == tgt else 0.0)) * inv_t

        # LM head backward
        if self.config.tie_word_embeddings:
            d_x_final = _matmul(d_logits, self.params["tok_emb"])
            self._add_into(grads["tok_emb"], _matmul_at_b(d_logits, cache["x_final"]))
        else:
            d_x_final = _matmul_a_bt(d_logits, self.params["lm_head"])
            self._add_into(grads["lm_head"], _matmul_at_b(cache["x_final"], d_logits))

        d_x, d_final_norm = _rmsnorm_backward(
            d_x_final,
            self.params["final_norm"],
            cache["inv_rms_final"],
            cache["normed_final"],
        )
        for j in range(d):
            grads["final_norm"][j] += d_final_norm[j]

        # Backprop through layers in reverse
        for l_idx in range(self.config.n_layers - 1, -1, -1):
            layer = self.params["layers"][l_idx]
            lc = cache["layers"][l_idx]
            lg = grads["layers"][l_idx]

            # FFN residual + down proj
            d_ffn_act = _matmul_a_bt(d_x, layer["w_down"])
            self._add_into(lg["w_down"], _matmul_at_b(lc["ffn_act"], d_x))

            d_gate_pre = _zeros(t_len, self.config.d_ff)
            d_up_val = _zeros(t_len, self.config.d_ff)
            for t in range(t_len):
                for j in range(self.config.d_ff):
                    g_val = lc["gate_pre"][t][j]
                    u_val = lc["up_val"][t][j]
                    da = d_ffn_act[t][j]
                    d_up_val[t][j] = da * _silu(g_val)
                    d_gate_pre[t][j] = da * u_val * _silu_grad(g_val)

            self._add_into(lg["w_gate"], _matmul_at_b(lc["h_norm"], d_gate_pre))
            self._add_into(lg["w_up"], _matmul_at_b(lc["h_norm"], d_up_val))

            d_h_norm = _matmul_a_bt(d_gate_pre, layer["w_gate"])
            self._add_into(d_h_norm, _matmul_a_bt(d_up_val, layer["w_up"]))

            d_h_res_ffn, d_ffn_norm = _rmsnorm_backward(
                d_h_norm, layer["ffn_norm"], lc["inv_rms_f"], lc["normed_f"]
            )
            for j in range(d):
                lg["ffn_norm"][j] += d_ffn_norm[j]

            d_h_res = [[d_x[t][j] + d_h_res_ffn[t][j] for j in range(d)] for t in range(t_len)]

            # Attention residual + output projection
            d_attn_concat = _matmul_a_bt(d_h_res, layer["wo"])
            self._add_into(lg["wo"], _matmul_at_b(lc["attn_concat"], d_h_res))

            d_q_rot = _zeros(t_len, d)
            kv_dim = h_kv * hd
            d_k_rot = _zeros(t_len, kv_dim)
            d_v_mat = _zeros(t_len, kv_dim)

            for h in range(h_q):
                kvh = h // group
                probs_h = lc["probs_by_head"][h]
                for t in range(t_len):
                    d_out_t = d_attn_concat[t][h * hd : (h + 1) * hd]
                    p_row = probs_h[t]
                    d_p_row = [0.0] * (t + 1)
                    for s in range(t + 1):
                        v_s = lc["v_mat"][s][kvh * hd : (kvh + 1) * hd]
                        d_p_row[s] = sum(d_out_t[c] * v_s[c] for c in range(hd))
                        for c in range(hd):
                            d_v_mat[s][kvh * hd + c] += p_row[s] * d_out_t[c]

                    dot_dp_p = sum(d_p_row[s] * p_row[s] for s in range(t + 1))
                    for s in range(t + 1):
                        d_score = p_row[s] * (d_p_row[s] - dot_dp_p) * scale
                        for c in range(hd):
                            d_q_rot[t][h * hd + c] += d_score * lc["k_rot"][s][kvh * hd + c]
                            d_k_rot[s][kvh * hd + c] += d_score * lc["q_rot"][t][h * hd + c]

            d_q_raw = [self._apply_rope_grad(d_q_rot[t], t, h_q) for t in range(t_len)]
            d_k_raw = [self._apply_rope_grad(d_k_rot[t], t, h_kv) for t in range(t_len)]

            self._add_into(lg["wq"], _matmul_at_b(lc["x_norm"], d_q_raw))
            self._add_into(lg["wk"], _matmul_at_b(lc["x_norm"], d_k_raw))
            self._add_into(lg["wv"], _matmul_at_b(lc["x_norm"], d_v_mat))

            d_x_norm = _matmul_a_bt(d_q_raw, layer["wq"])
            self._add_into(d_x_norm, _matmul_a_bt(d_k_raw, layer["wk"]))
            self._add_into(d_x_norm, _matmul_a_bt(d_v_mat, layer["wv"]))

            d_x_attn, d_attn_norm = _rmsnorm_backward(
                d_x_norm, layer["attn_norm"], lc["inv_rms_a"], lc["normed_a"]
            )
            for j in range(d):
                lg["attn_norm"][j] += d_attn_norm[j]

            d_x = [[d_h_res[t][j] + d_x_attn[t][j] for j in range(d)] for t in range(t_len)]

        # Embedding accumulation
        for t, tid in enumerate(cache["token_ids"]):
            row_grad = grads["tok_emb"][tid]
            for j in range(d):
                row_grad[j] += d_x[t][j]

        return total_loss / t_len

    def step_adamw(
        self,
        grads: dict[str, Any],
        lr: float,
        weight_decay: float = 0.1,
        beta1: float = 0.9,
        beta2: float = 0.95,
        grad_clip: float = 1.0,
    ) -> float:
        """Clip global gradient norm and apply decoupled AdamW parameter update."""
        # 1. Compute global gradient L2 norm
        sq_sum = 0.0

        def accum_norm(g: Any) -> None:
            nonlocal sq_sum
            if isinstance(g, list):
                for item in g:
                    if isinstance(item, (list, dict)):
                        accum_norm(item)
                    else:
                        sq_sum += item * item
            elif isinstance(g, dict):
                for sub in g.values():
                    accum_norm(sub)

        accum_norm(grads)
        grad_norm = math.sqrt(sq_sum)
        clip_coef = min(1.0, grad_clip / (grad_norm + 1e-8)) if grad_clip > 0 else 1.0

        self.adam_step += 1
        bc1 = 1.0 - (beta1 ** self.adam_step)
        bc2 = 1.0 - (beta2 ** self.adam_step)
        eps = 1e-8

        def update_vec(p: list[float], g: list[float], m: list[float], v: list[float], wd: float) -> None:
            for j in range(len(p)):
                gj = g[j] * clip_coef
                m[j] = beta1 * m[j] + (1.0 - beta1) * gj
                v[j] = beta2 * v[j] + (1.0 - beta2) * (gj * gj)
                m_hat = m[j] / bc1
                v_hat = v[j] / bc2
                if wd > 0.0:
                    p[j] -= lr * wd * p[j]
                p[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        def update_mat(
            p: list[list[float]],
            g: list[list[float]],
            m: list[list[float]],
            v: list[list[float]],
            wd: float,
        ) -> None:
            for i in range(len(p)):
                update_vec(p[i], g[i], m[i], v[i], wd)

        update_mat(
            self.params["tok_emb"],
            grads["tok_emb"],
            self.m_state["tok_emb"],
            self.v_state["tok_emb"],
            weight_decay,
        )
        update_vec(
            self.params["final_norm"],
            grads["final_norm"],
            self.m_state["final_norm"],
            self.v_state["final_norm"],
            0.0,
        )
        if "lm_head" in self.params:
            update_mat(
                self.params["lm_head"],
                grads["lm_head"],
                self.m_state["lm_head"],
                self.v_state["lm_head"],
                weight_decay,
            )

        for idx, layer in enumerate(self.params["layers"]):
            lg = grads["layers"][idx]
            lm = self.m_state["layers"][idx]
            lv = self.v_state["layers"][idx]
            for name in ("attn_norm", "ffn_norm"):
                update_vec(layer[name], lg[name], lm[name], lv[name], 0.0)
            for name in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
                update_mat(layer[name], lg[name], lm[name], lv[name], weight_decay)

        return grad_norm

    def evaluate_loss(self, sequences: list[tuple[list[int], list[int]]]) -> float:
        total = 0.0
        for x_seq, y_seq in sequences:
            logits, _ = self.forward_sequence(x_seq, cache_for_backward=False)
            seq_loss = 0.0
            for t, row in enumerate(logits):
                m_val = max(row)
                exps = [math.exp(v - m_val) for v in row]
                denom = sum(exps)
                prob = max(exps[y_seq[t]] / denom, 1e-12)
                seq_loss += -math.log(prob)
            total += seq_loss / len(x_seq)
        return total / max(len(sequences), 1)

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int | None = None,
        seed: int | None = None,
        min_new_tokens: int = 6,
    ) -> Iterator[int]:
        """Autoregressively yield generated token IDs one by one."""
        gen_rng = random.Random(seed) if seed is not None else self.rng
        context = list(prompt_ids[-self.config.max_seq_len :])
        if not context:
            return

        effective_min = min(max(0, min_new_tokens), max(0, max_new_tokens - 1))

        for step_idx in range(max_new_tokens):
            window = context[-self.config.max_seq_len :]
            logits, _ = self.forward_sequence(window, cache_for_backward=False)
            last_logits = list(logits[-1])
            if eos_id is not None and step_idx < effective_min and 0 <= eos_id < len(last_logits):
                last_logits[eos_id] = -1e9

            if temperature <= 0.0:
                next_id = max(range(len(last_logits)), key=lambda i: last_logits[i])
            else:
                scaled = [v / temperature for v in last_logits]
                if top_k > 0 and top_k < len(scaled):
                    top_indices = sorted(
                        range(len(scaled)), key=lambda i: scaled[i], reverse=True
                    )[:top_k]
                else:
                    top_indices = list(range(len(scaled)))
                m_val = max(scaled[i] for i in top_indices)
                weights = [math.exp(scaled[i] - m_val) for i in top_indices]
                next_id = gen_rng.choices(top_indices, weights=weights, k=1)[0]

            context.append(next_id)
            yield next_id
            if eos_id is not None and next_id == eos_id:
                break

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "nova-pure-ckpt-v1",
            "config": self.config.to_dict(),
            "adam_step": self.adam_step,
            "params": self.params,
            "m_state": self.m_state,
            "v_state": self.v_state,
            "metadata": metadata or {},
        }
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(out)
        return out

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> tuple["PureNovaTransformer", dict[str, Any]]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = ModelConfig(**data["config"])
        model = cls(cfg)
        model.adam_step = int(data.get("adam_step", 0))
        model.params = data["params"]
        if "m_state" in data and "v_state" in data:
            model.m_state = data["m_state"]
            model.v_state = data["v_state"]
        return model, data.get("metadata", {})
