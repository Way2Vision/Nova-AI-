"""Genuine PyTorch implementation of the NOVA Decoder-Only Transformer from scratch."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nova_core.config.schema import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine rotation tables for RoPE."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: int = 0,
) -> torch.Tensor:
    """Apply Rotary Positional Embedding to tensor of shape (B, H, T, head_dim)."""
    t = x.size(2)
    c = cos[offset : offset + t].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim/2)
    s = sin[offset : offset + t].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2].float()
    x_odd = x[..., 1::2].float()
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    rotated = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return rotated.to(x.dtype)


class LoRAAdapter(nn.Module):
    """Low-rank residual adapter for a frozen linear projection."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be at least 1.")
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B) * self.scaling


class CausalSelfAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with optional KV cache."""

    def __init__(
        self,
        config: ModelConfig,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.kv_group_size = config.kv_group_size

        self.wq = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=config.bias)
        self.wk = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=config.bias)
        self.wv = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=config.bias)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=config.bias)
        alpha = float(lora_alpha if lora_alpha is not None else max(1, lora_rank))
        self.lora_q = LoRAAdapter(config.d_model, config.n_heads * self.head_dim, lora_rank, alpha) if lora_rank else None
        self.lora_v = LoRAAdapter(config.d_model, config.n_kv_heads * self.head_dim, lora_rank, alpha) if lora_rank else None
        self.lora_o = LoRAAdapter(config.n_heads * self.head_dim, config.d_model, lora_rank, alpha) if lora_rank else None
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape

        q_proj = self.wq(x)
        v_proj = self.wv(x)
        if self.lora_q is not None and self.lora_v is not None:
            q_proj = q_proj + self.lora_q(x)
            v_proj = v_proj + self.lora_v(x)
        q = q_proj.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v_proj.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin, offset=offset)
        k = apply_rope(k, cos, sin, offset=offset)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        if self.kv_group_size > 1:
            k_rep = k.repeat_interleave(self.kv_group_size, dim=1)
            v_rep = v.repeat_interleave(self.kv_group_size, dim=1)
        else:
            k_rep, v_rep = k, v

        total_len = k_rep.size(2)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask supporting both full prefill (t > 1) and cached decoding (offset > 0)
        q_pos = torch.arange(offset, offset + t, device=x.device).unsqueeze(1)
        k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        probs = self.attn_dropout(probs)
        out = torch.matmul(probs, v_rep)
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        projected = self.wo(out)
        if self.lora_o is not None:
            projected = projected + self.lora_o(out)
        return self.resid_dropout(projected), new_cache


class SwiGLU(nn.Module):
    """SwiGLU Gated Feed-Forward Network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm Decoder Transformer Block."""

    def __init__(
        self,
        config: ModelConfig,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config, lora_rank=lora_rank, lora_alpha=lora_alpha)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(
            self.attn_norm(x), cos, sin, kv_cache=kv_cache, offset=offset
        )
        h = x + attn_out
        out = h + self.ffn(self.ffn_norm(h))
        return out, new_cache


class NovaTransformer(nn.Module):
    """Full Autoregressive Decoder-Only Language Model in PyTorch."""

    def __init__(
        self,
        config: ModelConfig,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        if lora_rank < 0:
            raise ValueError("LoRA rank cannot be negative.")
        self.config = config
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha if lora_alpha is not None else max(1, lora_rank))
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, lora_rank=self.lora_rank, lora_alpha=self.lora_alpha) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(
            config.head_dim, config.max_seq_len, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        _, t = input_ids.shape
        if offset + t > self.config.max_seq_len:
            raise ValueError(
                f"Sequence position {offset + t} exceeds max_seq_len {self.config.max_seq_len}."
            )

        x = self.drop(self.tok_emb(input_ids))
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.layers):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, updated = block(x, self.rope_cos, self.rope_sin, kv_cache=layer_cache, offset=offset)
            new_caches.append(updated)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, self.config.vocab_size),
                targets.view(-1),
            )
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive KV-cached token generation."""
        self.eval()
        idx = prompt_ids
        if idx.size(1) > self.config.max_seq_len:
            idx = idx[:, -self.config.max_seq_len :]

        logits, _, caches = self.forward(idx, offset=0)
        offset = idx.size(1)

        for _ in range(max_new_tokens):
            if offset >= self.config.max_seq_len:
                break
            next_logits = logits[:, -1, :].float()
            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)
            if eos_id is not None and int(next_token.item()) == eos_id:
                break
            logits, _, caches = self.forward(next_token, kv_caches=caches, offset=offset)
            offset += 1
        return idx
