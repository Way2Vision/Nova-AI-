"""Typed configuration schemas and strict invariant validation for NOVA AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

ALLOWED_PRECISIONS = frozenset({"fp32", "fp16", "bf16"})
ALLOWED_NORMS = frozenset({"rmsnorm", "layernorm"})
ALLOWED_POS_ENCODINGS = frozenset({"rope", "learned"})
ALLOWED_ACTIVATIONS = frozenset({"swiglu", "gelu"})
ALLOWED_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})


class ConfigValidationError(ValueError):
    """Raised when a model or training configuration violates architectural invariants."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture specification for an autoregressive decoder-only Transformer."""

    model_name: str
    vocab_size: int
    max_seq_len: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    norm_type: str = "rmsnorm"
    norm_eps: float = 1e-6
    pos_encoding: str = "rope"
    rope_theta: float = 10000.0
    activation: str = "swiglu"
    bias: bool = False
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    init_std: float = 0.02
    precision: str = "bf16"

    def __post_init__(self) -> None:
        if not self.model_name or not self.model_name.strip():
            raise ConfigValidationError("model_name must be a non-empty string.")
        if self.vocab_size < 256:
            raise ConfigValidationError(f"vocab_size must be >= 256, got {self.vocab_size}.")
        if self.max_seq_len < 16:
            raise ConfigValidationError(f"max_seq_len must be >= 16, got {self.max_seq_len}.")
        if self.n_layers < 1:
            raise ConfigValidationError(f"n_layers must be >= 1, got {self.n_layers}.")
        if self.d_model < 32:
            raise ConfigValidationError(f"d_model must be >= 32, got {self.d_model}.")
        if self.n_heads < 1:
            raise ConfigValidationError(f"n_heads must be >= 1, got {self.n_heads}.")
        if self.d_model % self.n_heads != 0:
            raise ConfigValidationError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        head_dim = self.d_model // self.n_heads
        if self.pos_encoding == "rope" and head_dim % 2 != 0:
            raise ConfigValidationError(
                f"RoPE requires an even head_dim, got {head_dim} (d_model={self.d_model}, n_heads={self.n_heads})."
            )
        if self.n_kv_heads < 1 or self.n_kv_heads > self.n_heads:
            raise ConfigValidationError(
                f"n_kv_heads ({self.n_kv_heads}) must satisfy 1 <= n_kv_heads <= n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ConfigValidationError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads}) for GQA."
            )
        if self.d_ff < self.d_model:
            raise ConfigValidationError(
                f"d_ff ({self.d_ff}) must be >= d_model ({self.d_model})."
            )
        if self.norm_type not in ALLOWED_NORMS:
            raise ConfigValidationError(f"norm_type must be one of {sorted(ALLOWED_NORMS)}.")
        if self.norm_eps <= 0:
            raise ConfigValidationError(f"norm_eps must be > 0, got {self.norm_eps}.")
        if self.pos_encoding not in ALLOWED_POS_ENCODINGS:
            raise ConfigValidationError(
                f"pos_encoding must be one of {sorted(ALLOWED_POS_ENCODINGS)}."
            )
        if self.rope_theta <= 1.0:
            raise ConfigValidationError(f"rope_theta must be > 1.0, got {self.rope_theta}.")
        if self.activation not in ALLOWED_ACTIVATIONS:
            raise ConfigValidationError(
                f"activation must be one of {sorted(ALLOWED_ACTIVATIONS)}."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ConfigValidationError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if self.init_std <= 0.0:
            raise ConfigValidationError(f"init_std must be > 0.0, got {self.init_std}.")
        if self.precision not in ALLOWED_PRECISIONS:
            raise ConfigValidationError(f"precision must be one of {sorted(ALLOWED_PRECISIONS)}.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_group_size(self) -> int:
        return self.n_heads // self.n_kv_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters and resource schedule for a training run."""

    run_name: str
    seed: int = 42
    device: str = "auto"
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    seq_len: int = 512
    max_steps: int = 1000
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    activation_checkpointing: bool = False
    mixed_precision: str = "bf16"
    checkpoint_interval: int = 250
    eval_interval: int = 100

    def __post_init__(self) -> None:
        if not self.run_name or not self.run_name.strip():
            raise ConfigValidationError("run_name must be non-empty.")
        if self.device not in ALLOWED_DEVICES:
            raise ConfigValidationError(f"device must be one of {sorted(ALLOWED_DEVICES)}.")
        if self.micro_batch_size < 1:
            raise ConfigValidationError("micro_batch_size must be >= 1.")
        if self.grad_accum_steps < 1:
            raise ConfigValidationError("grad_accum_steps must be >= 1.")
        if self.seq_len < 16:
            raise ConfigValidationError("seq_len must be >= 16.")
        if self.max_steps < 1:
            raise ConfigValidationError("max_steps must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ConfigValidationError("learning_rate must be > 0.")
        if self.min_learning_rate < 0.0 or self.min_learning_rate > self.learning_rate:
            raise ConfigValidationError(
                "min_learning_rate must satisfy 0 <= min_learning_rate <= learning_rate."
            )
        if self.weight_decay < 0.0:
            raise ConfigValidationError("weight_decay must be >= 0.")
        if not (0.0 < self.beta1 < 1.0) or not (0.0 < self.beta2 < 1.0):
            raise ConfigValidationError("AdamW betas must be strictly inside (0, 1).")
        if self.grad_clip < 0.0:
            raise ConfigValidationError("grad_clip must be >= 0.")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ConfigValidationError("warmup_steps must satisfy 0 <= warmup_steps <= max_steps.")
        if self.mixed_precision not in ALLOWED_PRECISIONS:
            raise ConfigValidationError(
                f"mixed_precision must be one of {sorted(ALLOWED_PRECISIONS)}."
            )
        if self.checkpoint_interval < 1 or self.eval_interval < 1:
            raise ConfigValidationError("checkpoint_interval and eval_interval must be >= 1.")

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    def validate_against_model(self, model: ModelConfig) -> None:
        if self.seq_len > model.max_seq_len:
            raise ConfigValidationError(
                f"TrainConfig.seq_len ({self.seq_len}) exceeds ModelConfig.max_seq_len ({model.max_seq_len})."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_structured_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "YAML config requires PyYAML. Install dependencies (`pip install -r requirements.txt`) "
                "or use JSON configs."
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        raise ConfigValidationError(f"Unsupported config format '{suffix}'. Use .json or .yaml.")

    if not isinstance(data, dict):
        raise ConfigValidationError(f"Config root in {path} must be a mapping/object.")
    return data


def load_model_config(path: str | Path) -> ModelConfig:
    """Load and validate a ModelConfig from disk."""
    data = _read_structured_file(Path(path))
    return ModelConfig(**data)


def load_train_config(path: str | Path) -> TrainConfig:
    """Load and validate a TrainConfig from disk."""
    data = _read_structured_file(Path(path))
    return TrainConfig(**data)
