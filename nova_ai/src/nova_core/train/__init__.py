"""Training engine, cosine LR scheduler, and checkpoint management for NOVA AI."""

from nova_core.train.engine import TrainingEngine, cosine_lr_schedule

__all__ = ["TrainingEngine", "cosine_lr_schedule"]
