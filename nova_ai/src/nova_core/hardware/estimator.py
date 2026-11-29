"""Exact analytical parameter, VRAM, KV-cache, and FLOPs estimator for NOVA AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from nova_core.config.schema import ModelConfig, TrainConfig

BYTES_PER_GIB = 1024 ** 3


def _precision_bytes(precision: str) -> int:
    if precision in {"fp16", "bf16"}:
        return 2
    if precision == "fp32":
        return 4
    raise ValueError(f"Unknown precision: {precision}")


@dataclass(frozen=True, slots=True)
class ParameterBreakdown:
    """Exact trainable parameter counts broken down by Transformer subsystem."""

    token_embeddings: int
    positional_embeddings: int
    attention_per_layer: int
    ffn_per_layer: int
    norms_per_layer: int
    all_layers: int
    final_norm: int
    lm_head: int
    total_params: int
    non_embedding_params: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HardwareEstimate:
    """Analytical memory and compute budget for a model + training configuration."""

    model_name: str
    total_params: int
    non_embedding_params: int
    weights_gib: float
    gradients_gib: float
    optimizer_states_gib: float
    activations_gib: float
    cuda_overhead_gib: float
    total_training_vram_gib: float
    kv_cache_per_seq_mib: float
    inference_weights_gib: float
    flops_per_step: float
    tokens_per_step: int
    chinchilla_optimal_tokens: int
    recommended_gpu_tier: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_parameters(model: ModelConfig) -> ParameterBreakdown:
    """Compute exact parameter count for a NOVA decoder-only Transformer."""
    d = model.d_model
    kv_dim = model.n_kv_heads * model.head_dim

    token_embeddings = model.vocab_size * d
    positional_embeddings = (
        model.max_seq_len * d if model.pos_encoding == "learned" else 0
    )

    # Attention projections: Q (d->d), K (d->kv_dim), V (d->kv_dim), O (d->d)
    bias_attn = (d + kv_dim + kv_dim + d) if model.bias else 0
    attention_per_layer = (d * d) + (d * kv_dim) + (d * kv_dim) + (d * d) + bias_attn

    # Feed-forward block: SwiGLU has 3 matrices (gate, up, down); GELU has 2 matrices
    ffn_matrices = 3 if model.activation == "swiglu" else 2
    bias_ffn = (model.d_ff * (ffn_matrices - 1) + d) if model.bias else 0
    ffn_per_layer = ffn_matrices * d * model.d_ff + bias_ffn

    # Two pre-norms per block; RMSNorm has weight only, LayerNorm has weight + bias
    norm_params_each = d if model.norm_type == "rmsnorm" else 2 * d
    norms_per_layer = 2 * norm_params_each

    all_layers = model.n_layers * (attention_per_layer + ffn_per_layer + norms_per_layer)
    final_norm = norm_params_each
    lm_head = 0 if model.tie_word_embeddings else (model.vocab_size * d)

    total_params = (
        token_embeddings
        + positional_embeddings
        + all_layers
        + final_norm
        + lm_head
    )
    non_embedding_params = total_params - token_embeddings - positional_embeddings

    return ParameterBreakdown(
        token_embeddings=token_embeddings,
        positional_embeddings=positional_embeddings,
        attention_per_layer=attention_per_layer,
        ffn_per_layer=ffn_per_layer,
        norms_per_layer=norms_per_layer,
        all_layers=all_layers,
        final_norm=final_norm,
        lm_head=lm_head,
        total_params=total_params,
        non_embedding_params=non_embedding_params,
    )


def estimate_training_resources(
    model: ModelConfig,
    train: TrainConfig,
) -> HardwareEstimate:
    """Estimate training VRAM, inference KV-cache, and compute FLOPs."""
    train.validate_against_model(model)
    params = count_parameters(model)
    p_bytes = _precision_bytes(train.mixed_precision)

    # Model weights and gradients in active training precision
    weights_bytes = params.total_params * p_bytes
    gradients_bytes = params.total_params * p_bytes

    # AdamW optimizer states:
    # - In fp16/bf16 mixed precision: fp32 master weights (4B) + m (4B) + v (4B) = 12 B/param
    # - In pure fp32: m (4B) + v (4B) = 8 B/param
    opt_bytes_per_param = 12 if p_bytes == 2 else 8
    optimizer_bytes = params.total_params * opt_bytes_per_param

    # Analytical activation memory per micro-batch (bytes):
    # Standard Transformer activations stored for backward pass per layer:
    # Attention projections + softmax scores (when not FlashAttention) + MLP intermediates
    b = train.micro_batch_size
    s = train.seq_len
    d = model.d_model
    ffn_mult = 3 if model.activation == "swiglu" else 2
    elems_per_layer = b * s * (10 * d + ffn_mult * model.d_ff) + 2 * b * model.n_heads * s * s

    if train.activation_checkpointing:
        # Checkpointing retains only layer inputs across n_layers + 1 active block's graph
        activation_elems = (model.n_layers * b * s * d) + elems_per_layer
    else:
        activation_elems = model.n_layers * elems_per_layer

    # Include logits tensor (b * s * vocab_size) in fp32 for numerically stable cross-entropy
    logits_bytes = b * s * model.vocab_size * 4
    activations_bytes = (activation_elems * p_bytes) + logits_bytes

    # PyTorch CUDA allocator / cuBLAS workspace baseline overhead (~0.6 GiB when GPU used)
    cuda_overhead_bytes = int(0.6 * BYTES_PER_GIB) if train.device != "cpu" else 0

    total_vram_bytes = (
        weights_bytes
        + gradients_bytes
        + optimizer_bytes
        + activations_bytes
        + cuda_overhead_bytes
    )
    total_vram_gib = total_vram_bytes / BYTES_PER_GIB

    # Inference KV cache for 1 sequence at max_seq_len (K + V across all layers)
    kv_bytes = (
        2
        * model.n_layers
        * model.n_kv_heads
        * model.head_dim
        * model.max_seq_len
        * _precision_bytes(model.precision)
    )
    kv_cache_mib = kv_bytes / (1024 ** 2)

    # PaLM / Chinchilla FLOPs approximation:
    # C ~= 6 * N_non_emb * T + 12 * L * H * d_head * S^2 * (T / S)
    tokens_per_step = train.tokens_per_step
    attn_flops = (
        12
        * model.n_layers
        * model.n_heads
        * model.head_dim
        * (s ** 2)
        * (tokens_per_step / s)
    )
    flops_per_step = (6 * params.non_embedding_params * tokens_per_step) + attn_flops
    chinchilla_tokens = 20 * params.total_params

    if total_vram_gib <= 4.0 and params.total_params <= 30_000_000:
        gpu_tier = "CPU (16 GB RAM) or Entry GPU (4-8 GB VRAM)"
    elif total_vram_gib <= 11.0:
        gpu_tier = "Consumer 12 GB GPU (e.g., RTX 3060 / 4070)"
    elif total_vram_gib <= 22.0:
        gpu_tier = "Workstation 24 GB GPU (e.g., RTX 3090 / 4090 / L4)"
    elif total_vram_gib <= 76.0:
        gpu_tier = "Data Center 80 GB GPU (e.g., A100 80GB / H100 80GB)"
    else:
        gpu_tier = "Multi-GPU Distributed Cluster (FSDP / Tensor Parallel)"

    return HardwareEstimate(
        model_name=model.model_name,
        total_params=params.total_params,
        non_embedding_params=params.non_embedding_params,
        weights_gib=round(weights_bytes / BYTES_PER_GIB, 4),
        gradients_gib=round(gradients_bytes / BYTES_PER_GIB, 4),
        optimizer_states_gib=round(optimizer_bytes / BYTES_PER_GIB, 4),
        activations_gib=round(activations_bytes / BYTES_PER_GIB, 4),
        cuda_overhead_gib=round(cuda_overhead_bytes / BYTES_PER_GIB, 4),
        total_training_vram_gib=round(total_vram_gib, 4),
        kv_cache_per_seq_mib=round(kv_cache_mib, 4),
        inference_weights_gib=round(
            (params.total_params * _precision_bytes(model.precision)) / BYTES_PER_GIB, 4
        ),
        flops_per_step=flops_per_step,
        tokens_per_step=tokens_per_step,
        chinchilla_optimal_tokens=chinchilla_tokens,
        recommended_gpu_tier=gpu_tier,
    )
