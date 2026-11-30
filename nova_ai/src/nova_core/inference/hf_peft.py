"""Hugging Face Transformers + PEFT inference provider for immutable NOVA releases."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import re
import threading
from typing import Any, Iterator

from nova_core.inference.provider import GenerationParams, ModelProvider


def nova_prompt_to_messages(prompt: str) -> list[dict[str, str]]:
    """Convert NOVA's internal role markers into standard chat-template messages."""
    pattern = re.compile(r"<\|(system|user|assistant)\|>(.*?)<\|eos\|>", re.DOTALL)
    messages = [
        {"role": match.group(1), "content": match.group(2).strip()}
        for match in pattern.finditer(prompt)
    ]
    if messages:
        return messages
    return [{"role": "user", "content": prompt}]


class HuggingFacePeftProvider(ModelProvider):
    """Load a local PEFT adapter on its declared base model and stream generated text."""

    def __init__(
        self,
        adapter_dir: str | Path,
        tokenizer_dir: str | Path,
        base_model: str,
        device_map: str = "auto",
    ) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face PEFT inference dependencies are missing. "
                "Install NOVA with the 'hf-inference' optional dependencies."
            ) from exc

        self.torch = torch
        self.TextIteratorStreamer = TextIteratorStreamer
        self.adapter_dir = Path(adapter_dir).resolve()
        self.tokenizer_dir = Path(tokenizer_dir).resolve()
        self.base_model = base_model

        config_file = self.adapter_dir / "adapter_config.json"
        weights_file = self.adapter_dir / "adapter_model.safetensors"
        if not config_file.is_file() or not weights_file.is_file():
            raise FileNotFoundError(
                "PEFT adapter requires adapter_config.json and adapter_model.safetensors."
            )
        if not self.tokenizer_dir.is_dir():
            raise FileNotFoundError(f"Hugging Face tokenizer directory is missing: {self.tokenizer_dir}")
        if not base_model or len(base_model) > 256:
            raise ValueError("Published PEFT release has an invalid base_model identifier.")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.tokenizer_dir),
            trust_remote_code=False,
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map=device_map,
            torch_dtype=dtype,
            trust_remote_code=False,
        )
        self.model = PeftModel.from_pretrained(
            base,
            str(self.adapter_dir),
            is_trainable=False,
            local_files_only=True,
        )
        self.model.eval()

    def info(self) -> dict[str, Any]:
        return {
            "provider": "huggingface_peft",
            "model_name": self.base_model,
            "adapter_path": str(self.adapter_dir),
            "tokenizer_path": str(self.tokenizer_dir),
            "device": str(self.model.get_input_embeddings().weight.device),
        }

    def stream_completion(
        self,
        prompt: str,
        params: GenerationParams | None = None,
    ) -> Iterator[str]:
        cfg = params or GenerationParams()
        messages = nova_prompt_to_messages(prompt)
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        device = self.model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}

        streamer = self.TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=120.0,
        )
        generation_kwargs: dict[str, Any] = {
            **encoded,
            "streamer": streamer,
            "max_new_tokens": min(max(int(cfg.max_new_tokens), 1), 1024),
            "do_sample": cfg.temperature > 0,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if cfg.temperature > 0:
            generation_kwargs["temperature"] = max(float(cfg.temperature), 1e-5)
            generation_kwargs["top_k"] = max(int(cfg.top_k), 0)

        errors: list[BaseException] = []

        def generate() -> None:
            try:
                with self.torch.inference_mode():
                    self.model.generate(**generation_kwargs)
            except BaseException as exc:
                errors.append(exc)
                streamer.end()

        worker = threading.Thread(target=generate, daemon=True)
        worker.start()
        try:
            for chunk in streamer:
                if chunk:
                    yield chunk
        finally:
            worker.join(timeout=130.0)
        if errors:
            raise RuntimeError(f"Hugging Face generation failed: {errors[0]}") from errors[0]


def verify_peft_artifact_hashes(release_dir: str | Path, expected_hashes: dict[str, str]) -> None:
    """Verify every adapter/tokenizer file listed in the immutable release manifest."""
    root = Path(release_dir).resolve()
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        raise ValueError("Published PEFT release has no artifact integrity hashes.")
    for relative_name, expected in expected_hashes.items():
        raw_path = root / str(relative_name)
        if raw_path.is_symlink():
            raise ValueError(f"Published PEFT artifact is unsafe: {relative_name}")
        path = raw_path.resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError("Published PEFT artifact hash path escapes its release directory.") from exc
        if not path.is_file():
            raise ValueError(f"Published PEFT artifact is missing: {relative_name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not hmac.compare_digest(digest, str(expected)):
            raise ValueError(f"Published PEFT artifact checksum mismatch: {relative_name}")


def load_published_peft_provider(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
) -> HuggingFacePeftProvider:
    """Load a PEFT adapter only when its containing release is marked immutable."""
    checkpoint = Path(checkpoint_path).resolve()
    adapter_dir = checkpoint.parent
    release_dir = adapter_dir.parent
    manifest_path = release_dir / "run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Published PEFT release manifest is missing or invalid.") from exc

    if manifest.get("immutable_release") is not True:
        raise ValueError("Refusing to load a PEFT adapter that is not an immutable published release.")
    if manifest.get("model_format") != "huggingface_peft":
        raise ValueError("Published release manifest does not declare the Hugging Face PEFT format.")
    verify_peft_artifact_hashes(release_dir, manifest.get("artifact_sha256") or {})
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    manifest_base = str(manifest.get("base_model") or "")
    adapter_base = str(adapter_config.get("base_model_name_or_path") or "")
    if not manifest_base or (adapter_base and adapter_base != manifest_base):
        raise ValueError("PEFT adapter base-model metadata does not match the immutable release manifest.")
    if str(Path(manifest.get("adapter_path", adapter_dir)).resolve()) != str(adapter_dir):
        raise ValueError("Published PEFT adapter path does not match its release manifest.")
    if str(Path(manifest.get("tokenizer_path", tokenizer_path)).resolve()) != str(Path(tokenizer_path).resolve()):
        raise ValueError("Published PEFT tokenizer path does not match its release manifest.")

    return HuggingFacePeftProvider(
        adapter_dir=adapter_dir,
        tokenizer_dir=tokenizer_path,
        base_model=str(manifest.get("base_model", "")),
    )
