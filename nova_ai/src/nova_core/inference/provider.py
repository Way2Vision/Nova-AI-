"""Unified Inference Engine supporting local checkpoints and private cloud GPU serving."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator
from urllib import request as urllib_request

from nova_core.config.schema import ModelConfig
from nova_core.model.pure_transformer import PureNovaTransformer
from nova_core.tokenizer.bpe import ByteLevelBPETokenizer


@dataclass(frozen=True, slots=True)
class GenerationParams:
    max_new_tokens: int = 80
    temperature: float = 0.7
    top_k: int = 40
    seed: int | None = None


class ModelProvider(ABC):
    """Common provider interface allowing seamless switch between local and private cloud inference."""

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Return model metadata, backend type, and context window."""

    @abstractmethod
    def stream_completion(
        self,
        prompt: str,
        params: GenerationParams | None = None,
    ) -> Iterator[str]:
        """Yield incremental decoded text chunks from autoregressive inference."""

    def generate_text(
        self,
        prompt: str,
        params: GenerationParams | None = None,
    ) -> str:
        return "".join(self.stream_completion(prompt, params=params))


class LocalPureProvider(ModelProvider):
    """Offline autoregressive inference powered by PureNovaTransformer."""

    def __init__(
        self,
        model: PureNovaTransformer,
        tokenizer: ByteLevelBPETokenizer,
        checkpoint_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.metadata = metadata or {}

    def info(self) -> dict[str, Any]:
        return {
            "provider": "local_pure",
            "model_name": self.model.config.model_name,
            "vocab_size": self.tokenizer.vocab_size,
            "max_seq_len": self.model.config.max_seq_len,
            "n_layers": self.model.config.n_layers,
            "d_model": self.model.config.d_model,
            "trained_steps": int(self.metadata.get("step", self.model.adam_step)),
            "checkpoint_path": self.checkpoint_path,
        }

    def stream_completion(
        self,
        prompt: str,
        params: GenerationParams | None = None,
    ) -> Iterator[str]:
        cfg = params or GenerationParams()
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        # Enforce context limit cleanly by keeping most recent tokens
        budget = max(1, self.model.config.max_seq_len - 1)
        if len(prompt_ids) > budget:
            prompt_ids = prompt_ids[-budget:]

        generated_ids: list[int] = []
        emitted_len = 0
        for tid in self.model.generate_stream(
            prompt_ids,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            eos_id=self.tokenizer.eos_id,
            seed=cfg.seed,
            min_new_tokens=min(6, max(1, cfg.max_new_tokens // 4)),
        ):
            if tid == self.tokenizer.eos_id:
                break
            generated_ids.append(tid)
            decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            if len(decoded) > emitted_len:
                delta = decoded[emitted_len:]
                emitted_len = len(decoded)
                yield delta


class LocalPyTorchProvider(ModelProvider):
    """Offline or GPU-accelerated inference powered by PyTorch NovaTransformer."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer: ByteLevelBPETokenizer,
        device: str = "auto",
    ) -> None:
        import torch
        from nova_core.model.transformer_torch import NovaTransformer

        self.torch = torch
        self.checkpoint_path = str(checkpoint_path)
        self.tokenizer = tokenizer
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_cfg = ModelConfig(**ckpt["config"])
        lora_rank = int(ckpt.get("lora_rank", 0))
        lora_alpha = float(ckpt.get("lora_alpha", max(1, lora_rank)))
        self.model = NovaTransformer(
            model_cfg, lora_rank=lora_rank, lora_alpha=lora_alpha
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.step = int(ckpt.get("step", 0))

    def info(self) -> dict[str, Any]:
        return {
            "provider": f"local_torch ({self.device.type})",
            "model_name": self.model.config.model_name,
            "vocab_size": self.tokenizer.vocab_size,
            "max_seq_len": self.model.config.max_seq_len,
            "n_layers": self.model.config.n_layers,
            "d_model": self.model.config.d_model,
            "trained_steps": self.step,
            "checkpoint_path": self.checkpoint_path,
        }

    def stream_completion(
        self,
        prompt: str,
        params: GenerationParams | None = None,
    ) -> Iterator[str]:
        cfg = params or GenerationParams()
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        budget = max(1, self.model.config.max_seq_len - 1)
        if len(prompt_ids) > budget:
            prompt_ids = prompt_ids[-budget:]

        input_t = self.torch.tensor([prompt_ids], dtype=self.torch.long, device=self.device)
        output_t = self.model.generate(
            input_t,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            eos_id=self.tokenizer.eos_id,
        )
        new_ids = output_t[0].tolist()[len(prompt_ids) :]
        generated_ids: list[int] = []
        emitted_len = 0
        for tid in new_ids:
            if tid == self.tokenizer.eos_id:
                break
            generated_ids.append(tid)
            decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            if len(decoded) > emitted_len:
                delta = decoded[emitted_len:]
                emitted_len = len(decoded)
                yield delta


class RemoteCloudProvider(ModelProvider):
    """HTTP client provider connecting to a private-cloud NOVA GPU inference worker."""

    def __init__(self, endpoint_url: str, api_token: str = "", model_name: str = "nova-cloud") -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.api_token = api_token
        self.model_name = model_name

    def info(self) -> dict[str, Any]:
        return {
            "provider": "private_cloud_http",
            "endpoint": self.endpoint_url,
            "model_name": self.model_name,
        }

    def stream_completion(
        self,
        prompt: str,
        params: GenerationParams | None = None,
    ) -> Iterator[str]:
        cfg = params or GenerationParams()
        payload = json.dumps(
            {
                "prompt": prompt,
                "max_new_tokens": cfg.max_new_tokens,
                "temperature": cfg.temperature,
                "top_k": cfg.top_k,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        req = urllib_request.Request(
            f"{self.endpoint_url}/v1/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            yield str(body.get("text", ""))


def load_provider_from_checkpoint(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path | None = None,
) -> ModelProvider:
    """Load either a Pure-Python (.nvckpt.json) or PyTorch (.pt) checkpoint automatically."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    if ckpt_file.name == "adapter_config.json":
        if tokenizer_path is None:
            raise ValueError("A local Hugging Face tokenizer directory is required for PEFT inference.")
        from nova_core.inference.hf_peft import load_published_peft_provider

        return load_published_peft_provider(ckpt_file, tokenizer_path)

    if ckpt_file.name.endswith(".json"):
        model, meta = PureNovaTransformer.load_checkpoint(ckpt_file)
        tok_file = Path(tokenizer_path or meta.get("tokenizer_path", ""))
        if not tok_file.exists():
            raise FileNotFoundError(f"Tokenizer file not found for checkpoint: {tok_file}")
        tokenizer = ByteLevelBPETokenizer.load(tok_file)
        return LocalPureProvider(model, tokenizer, checkpoint_path=ckpt_file, metadata=meta)

    if ckpt_file.suffix == ".pt":
        if tokenizer_path is None:
            raise ValueError("tokenizer_path is required when loading a .pt checkpoint.")
        tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
        return LocalPyTorchProvider(ckpt_file, tokenizer)

    raise ValueError(f"Unsupported checkpoint format: {ckpt_file.name}")
