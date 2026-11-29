"""Complete NOVA AI Training Engine supporting PyTorch and Pure-Python backends."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable

from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.data.pipeline import DatasetSplit, TextDatasetPipeline
from nova_core.data.starter_corpus import get_dataset_texts
from nova_core.model.pure_transformer import PureNovaTransformer
from nova_core.runtime.logging import StructuredLogger
from nova_core.runtime.seeding import seed_everything
from nova_core.tokenizer.bpe import ByteLevelBPETokenizer


def cosine_lr_schedule(
    step: int,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps and warmup_steps > 0:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class TrainingEngine:
    """Executes real Transformer pretraining / instruction-tuning with checkpoint recovery."""

    def __init__(
        self,
        model_config: ModelConfig,
        train_config: TrainConfig,
        output_dir: str | Path,
        backend: str = "auto",
    ) -> None:
        train_config.validate_against_model(model_config)
        self.model_config = model_config
        self.train_config = train_config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.logger = StructuredLogger(
            self.output_dir / "train_events.jsonl",
            run_name=train_config.run_name,
        )

        if backend == "auto":
            self.backend = "torch" if _torch_available() else "pure"
        elif backend in {"torch", "pure"}:
            if backend == "torch" and not _torch_available():
                raise RuntimeError("PyTorch backend requested, but torch is not installed.")
            self.backend = backend
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def prepare_tokenizer_and_data(
        self,
        dataset_id: str,
        custom_texts: list[str] | None = None,
        tokenizer_path: str | Path | None = None,
    ) -> tuple[ByteLevelBPETokenizer, DatasetSplit]:
        raw_texts = custom_texts if custom_texts else get_dataset_texts(dataset_id)
        tok_path = self.output_dir / "tokenizer.json"
        if tokenizer_path is not None and Path(tokenizer_path).exists():
            tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
            if Path(tokenizer_path).resolve() != tok_path.resolve():
                tokenizer.save(tok_path)
        else:
            tokenizer = ByteLevelBPETokenizer.train_from_texts(
                raw_texts,
                vocab_size=self.model_config.vocab_size,
                min_frequency=2,
            )
            tokenizer.save(tok_path)

        pipeline = TextDatasetPipeline(min_chars=8, val_ratio=0.15, seed=self.train_config.seed)
        split = pipeline.prepare(raw_texts, tokenizer)
        return tokenizer, split

    def run(
        self,
        dataset_id: str = "nova_core_foundations",
        custom_texts: list[str] | None = None,
        resume_checkpoint: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        should_stop: Callable[[], str | None] | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run training loop, returning summary with checkpoint path and real loss history."""
        seed_everything(self.train_config.seed)
        tokenizer, split = self.prepare_tokenizer_and_data(
            dataset_id,
            custom_texts=custom_texts,
            tokenizer_path=tokenizer_path,
        )

        # Align vocab_size with actual tokenizer vocab if fewer merges occurred on small corpus
        effective_cfg = ModelConfig(
            **{**self.model_config.to_dict(), "vocab_size": tokenizer.vocab_size}
        )

        if self.backend == "torch":
            return self._run_torch(
                effective_cfg,
                tokenizer,
                split,
                dataset_id=dataset_id,
                resume_checkpoint=resume_checkpoint,
                should_stop=should_stop,
                on_step=on_step,
            )
        return self._run_pure(
            effective_cfg,
            tokenizer,
            split,
            dataset_id=dataset_id,
            resume_checkpoint=resume_checkpoint,
            should_stop=should_stop,
            on_step=on_step,
        )

    def _run_pure(
        self,
        cfg: ModelConfig,
        tokenizer: ByteLevelBPETokenizer,
        split: DatasetSplit,
        dataset_id: str,
        resume_checkpoint: str | Path | None,
        should_stop: Callable[[], str | None] | None,
        on_step: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        start_step = 0
        history: list[dict[str, Any]] = []

        if resume_checkpoint is not None and Path(resume_checkpoint).exists():
            model, meta = PureNovaTransformer.load_checkpoint(resume_checkpoint)
            start_step = int(meta.get("step", 0))
            history = list(meta.get("history", []))
        else:
            model = PureNovaTransformer(cfg, seed=self.train_config.seed)

        rng = random.Random(self.train_config.seed + start_step)
        seq_len = min(self.train_config.seq_len, cfg.max_seq_len, max(4, len(split.train_tokens) - 2))
        val_seq_len = min(seq_len, max(4, len(split.val_tokens) - 2))

        val_batches = [
            TextDatasetPipeline.sample_batch(split.val_tokens, 1, val_seq_len, random.Random(99 + i))
            for i in range(2)
        ]
        val_sequences = [(xb[0], yb[0]) for xb, yb in val_batches]

        status = "completed"
        last_ckpt_path = self.ckpt_dir / "latest.nvckpt.json"

        for step in range(start_step + 1, self.train_config.max_steps + 1):
            if should_stop is not None:
                signal = should_stop()
                if signal in {"pause", "paused", "stop", "stopped"}:
                    status = "paused" if signal in {"pause", "paused"} else "stopped"
                    break

            t0 = time.perf_counter()
            lr = cosine_lr_schedule(
                step - 1,
                self.train_config.max_steps,
                self.train_config.warmup_steps,
                self.train_config.learning_rate,
                self.train_config.min_learning_rate,
            )

            grads = model.zero_grads()
            accum_steps = self.train_config.grad_accum_steps
            mb_size = self.train_config.micro_batch_size
            total_micro = accum_steps * mb_size
            step_loss = 0.0

            for _ in range(accum_steps):
                xb, yb = TextDatasetPipeline.sample_batch(split.train_tokens, mb_size, seq_len, rng)
                for b_idx in range(mb_size):
                    step_loss += model.loss_and_backward(
                        xb[b_idx],
                        yb[b_idx],
                        grads,
                        loss_scale=1.0 / total_micro,
                    )

            avg_loss = step_loss / total_micro
            grad_norm = model.step_adamw(
                grads,
                lr=lr,
                weight_decay=self.train_config.weight_decay,
                beta1=self.train_config.beta1,
                beta2=self.train_config.beta2,
                grad_clip=self.train_config.grad_clip,
            )

            val_loss: float | None = None
            if (
                step == 1
                or step % self.train_config.eval_interval == 0
                or step == self.train_config.max_steps
            ):
                val_loss = model.evaluate_loss(val_sequences)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            tokens_processed = total_micro * seq_len
            metric_row = {
                "step": step,
                "train_loss": round(avg_loss, 5),
                "val_loss": round(val_loss, 5) if val_loss is not None else None,
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tokens_per_sec": round(tokens_processed / max(dt_ms / 1000.0, 1e-6), 1),
                "step_ms": round(dt_ms, 1),
            }
            history.append(metric_row)
            self.logger.log_event("train_step", step=step, metrics=metric_row)
            if on_step is not None:
                on_step(metric_row)

            if step % self.train_config.checkpoint_interval == 0 or step == self.train_config.max_steps:
                step_ckpt = self.ckpt_dir / f"step_{step:06d}.nvckpt.json"
                meta = {
                    "step": step,
                    "dataset_id": dataset_id,
                    "tokenizer_path": str(self.output_dir / "tokenizer.json"),
                    "train_config": asdict(self.train_config),
                    "history": history,
                    "backend": "pure",
                }
                model.save_checkpoint(step_ckpt, metadata=meta)
                model.save_checkpoint(last_ckpt_path, metadata=meta)

        if status != "completed" and not last_ckpt_path.exists():
            meta = {
                "step": history[-1]["step"] if history else start_step,
                "dataset_id": dataset_id,
                "tokenizer_path": str(self.output_dir / "tokenizer.json"),
                "train_config": asdict(self.train_config),
                "history": history,
                "backend": "pure",
            }
            model.save_checkpoint(last_ckpt_path, metadata=meta)

        return {
            "status": status,
            "backend": "pure",
            "model_name": cfg.model_name,
            "vocab_size": tokenizer.vocab_size,
            "steps_completed": history[-1]["step"] if history else start_step,
            "latest_checkpoint": str(last_ckpt_path),
            "tokenizer_path": str(self.output_dir / "tokenizer.json"),
            "history": history,
        }

    def _run_torch(
        self,
        cfg: ModelConfig,
        tokenizer: ByteLevelBPETokenizer,
        split: DatasetSplit,
        dataset_id: str,
        resume_checkpoint: str | Path | None,
        should_stop: Callable[[], str | None] | None,
        on_step: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        import torch
        from nova_core.model.transformer_torch import NovaTransformer

        device_pref = self.train_config.device
        if device_pref == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(device_pref)

        model = NovaTransformer(cfg).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.train_config.learning_rate,
            betas=(self.train_config.beta1, self.train_config.beta2),
            weight_decay=self.train_config.weight_decay,
        )

        start_step = 0
        history: list[dict[str, Any]] = []
        if resume_checkpoint is not None and Path(resume_checkpoint).exists():
            ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt.get("step", 0))
            history = list(ckpt.get("history", []))

        rng = random.Random(self.train_config.seed + start_step)
        seq_len = min(self.train_config.seq_len, cfg.max_seq_len, max(4, len(split.train_tokens) - 2))
        val_seq_len = min(seq_len, max(4, len(split.val_tokens) - 2))

        use_amp = device.type == "cuda" and self.train_config.mixed_precision in {"bf16", "fp16"}
        amp_dtype = torch.bfloat16 if self.train_config.mixed_precision == "bf16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and self.train_config.mixed_precision == "fp16"))

        status = "completed"
        last_ckpt_path = self.ckpt_dir / "latest.pt"

        for step in range(start_step + 1, self.train_config.max_steps + 1):
            if should_stop is not None:
                signal = should_stop()
                if signal in {"pause", "paused", "stop", "stopped"}:
                    status = "paused" if signal in {"pause", "paused"} else "stopped"
                    break

            t0 = time.perf_counter()
            lr = cosine_lr_schedule(
                step - 1,
                self.train_config.max_steps,
                self.train_config.warmup_steps,
                self.train_config.learning_rate,
                self.train_config.min_learning_rate,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_steps = self.train_config.grad_accum_steps
            mb_size = self.train_config.micro_batch_size
            step_loss = 0.0

            for _ in range(accum_steps):
                xb, yb = TextDatasetPipeline.sample_batch(split.train_tokens, mb_size, seq_len, rng)
                x_t = torch.tensor(xb, dtype=torch.long, device=device)
                y_t = torch.tensor(yb, dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss, _ = model(x_t, targets=y_t)
                    assert loss is not None
                    scaled_loss = loss / accum_steps
                scaler.scale(scaled_loss).backward()
                step_loss += float(loss.item()) / accum_steps

            scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.train_config.grad_clip).item()
            )
            scaler.step(optimizer)
            scaler.update()

            val_loss: float | None = None
            if (
                step == 1
                or step % self.train_config.eval_interval == 0
                or step == self.train_config.max_steps
            ):
                model.eval()
                with torch.no_grad():
                    vxb, vyb = TextDatasetPipeline.sample_batch(
                        split.val_tokens, 2, val_seq_len, random.Random(99)
                    )
                    vx_t = torch.tensor(vxb, dtype=torch.long, device=device)
                    vy_t = torch.tensor(vyb, dtype=torch.long, device=device)
                    _, vloss, _ = model(vx_t, targets=vy_t)
                    assert vloss is not None
                    val_loss = float(vloss.item())

            dt_ms = (time.perf_counter() - t0) * 1000.0
            tokens_processed = accum_steps * mb_size * seq_len
            metric_row = {
                "step": step,
                "train_loss": round(step_loss, 5),
                "val_loss": round(val_loss, 5) if val_loss is not None else None,
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tokens_per_sec": round(tokens_processed / max(dt_ms / 1000.0, 1e-6), 1),
                "step_ms": round(dt_ms, 1),
            }
            history.append(metric_row)
            self.logger.log_event("train_step", step=step, metrics=metric_row)
            if on_step is not None:
                on_step(metric_row)

            if step % self.train_config.checkpoint_interval == 0 or step == self.train_config.max_steps:
                payload = {
                    "format": "nova-torch-ckpt-v1",
                    "step": step,
                    "config": cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "tokenizer_path": str(self.output_dir / "tokenizer.json"),
                    "dataset_id": dataset_id,
                    "history": history,
                    "backend": "torch",
                }
                step_ckpt = self.ckpt_dir / f"step_{step:06d}.pt"
                torch.save(payload, step_ckpt)
                torch.save(payload, last_ckpt_path)

        return {
            "status": status,
            "backend": "torch",
            "model_name": cfg.model_name,
            "vocab_size": tokenizer.vocab_size,
            "steps_completed": history[-1]["step"] if history else start_step,
            "latest_checkpoint": str(last_ckpt_path),
            "tokenizer_path": str(self.output_dir / "tokenizer.json"),
            "history": history,
        }
