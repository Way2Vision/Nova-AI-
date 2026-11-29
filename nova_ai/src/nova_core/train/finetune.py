"""Supervised Instruction Fine-Tuning (SFT), LoRA adaptation, and Preference Optimization (DPO) for NOVA AI."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable

from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.data.pipeline import TextDatasetPipeline
from nova_core.data.registry import scrub_sensitive_info
from nova_core.data.starter_corpus import get_dataset_texts
from nova_core.db.store import NovaStore
from nova_core.model.pure_transformer import PureNovaTransformer
from nova_core.runtime.seeding import seed_everything
from nova_core.tokenizer.bpe import ByteLevelBPETokenizer
from nova_core.train.engine import cosine_lr_schedule


def format_sft_example(prompt: str, response: str, system: str = "") -> str:
    sys_part = f"<|system|>{system.strip()}<|eos|>" if system.strip() else ""
    return f"{sys_part}<|user|>{prompt.strip()}<|eos|><|assistant|>{response.strip()}<|eos|>"


def run_sft_finetune(
    *,
    base_checkpoint: str | Path,
    tokenizer_path: str | Path,
    dataset_id: str | None = None,
    custom_texts: list[str] | None = None,
    output_dir: str | Path,
    steps: int = 8,
    learning_rate: float = 0.003,
    seq_len: int = 40,
    use_lora: bool = True,
    lora_rank: int = 4,
    seed: int = 42,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Fine-tune an existing NOVA checkpoint on formatted instruction-following examples."""
    seed_everything(seed)
    out = Path(output_dir)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = ByteLevelBPETokenizer.load(tokenizer_path)
    out_tok = out / "tokenizer.json"
    tok.save(out_tok)

    texts = custom_texts if custom_texts else get_dataset_texts(dataset_id or "nova_chatgpt_omni_curriculum")
    pipeline = TextDatasetPipeline(min_chars=8, val_ratio=0.15, seed=seed)
    split = pipeline.prepare(texts, tok)

    ckpt_path = Path(base_checkpoint)
    if use_lora and not str(ckpt_path).endswith(".pt"):
        raise RuntimeError(
            "True low-rank LoRA adapters require the PyTorch backend. "
            "Use a .pt checkpoint, or set use_lora=False for full SFT on the pure-Python CPU backend."
        )
    if use_lora and lora_rank < 1:
        raise ValueError("lora_rank must be at least 1 when use_lora=True.")
    if str(ckpt_path).endswith(".pt"):
        return _run_sft_torch(
            base_checkpoint=ckpt_path,
            tokenizer=tok,
            split=split,
            output_dir=out,
            dataset_id=dataset_id or "sft_custom",
            steps=steps,
            learning_rate=learning_rate,
            seq_len=seq_len,
            use_lora=use_lora,
            lora_rank=lora_rank,
            seed=seed,
            on_step=on_step,
        )

    model, meta = PureNovaTransformer.load_checkpoint(ckpt_path)
    base_step = int(meta.get("step", 0))
    rng = random.Random(seed + base_step)
    eff_seq = min(seq_len, model.config.max_seq_len, max(4, len(split.train_tokens) - 2))
    val_seq = min(eff_seq, max(4, len(split.val_tokens) - 2))
    val_batches = [
        TextDatasetPipeline.sample_batch(split.val_tokens, 1, val_seq, random.Random(101 + i))
        for i in range(2)
    ]
    val_seqs = [(xb[0], yb[0]) for xb, yb in val_batches]

    history: list[dict[str, Any]] = []
    for s in range(1, steps + 1):
        t0 = time.perf_counter()
        lr = cosine_lr_schedule(s - 1, steps, max(1, steps // 5), learning_rate, learning_rate * 0.1)
        grads = model.zero_grads()
        xb, yb = TextDatasetPipeline.sample_batch(split.train_tokens, 2, eff_seq, rng)
        loss_acc = 0.0
        for b_idx in range(2):
            loss_acc += model.loss_and_backward(xb[b_idx], yb[b_idx], grads, loss_scale=0.5)
        avg_loss = loss_acc / 2.0

        gnorm = model.step_adamw(grads, lr=lr, weight_decay=0.01, grad_clip=1.0)

        v_loss: float | None = None
        if s == 1 or s == steps or s % max(2, steps // 3) == 0:
            v_loss = model.evaluate_loss(val_seqs)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        row = {
            "step": s,
            "train_loss": round(avg_loss, 5),
            "val_loss": round(v_loss, 5) if v_loss is not None else None,
            "lr": lr,
            "grad_norm": round(gnorm, 4),
            "tokens_per_sec": round((2 * eff_seq) / max(dt_ms / 1000.0, 1e-6), 1),
        }
        history.append(row)
        if on_step is not None:
            on_step(row)

    latest_ckpt = ckpt_dir / "latest.nvckpt.json"
    save_meta = {
        "step": base_step + steps,
        "dataset_id": dataset_id or "sft_custom",
        "tokenizer_path": str(out_tok),
        "train_type": "lora_sft" if use_lora else "full_sft",
        "lora_rank": lora_rank if use_lora else 0,
        "base_checkpoint": str(ckpt_path),
        "history": history,
        "backend": "pure",
    }
    model.save_checkpoint(latest_ckpt, metadata=save_meta)
    return {
        "status": "completed",
        "train_type": save_meta["train_type"],
        "model_name": model.config.model_name,
        "steps_completed": steps,
        "cumulative_step": base_step + steps,
        "latest_checkpoint": str(latest_ckpt),
        "tokenizer_path": str(out_tok),
        "latest_loss": history[-1]["train_loss"],
        "latest_val_loss": next((h["val_loss"] for h in reversed(history) if h["val_loss"] is not None), None),
        "history": history,
    }


def _run_sft_torch(
    *,
    base_checkpoint: Path,
    tokenizer: ByteLevelBPETokenizer,
    split: Any,
    output_dir: Path,
    dataset_id: str,
    steps: int,
    learning_rate: float,
    seq_len: int,
    use_lora: bool,
    lora_rank: int,
    seed: int,
    on_step: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    import torch
    from nova_core.model.transformer_torch import NovaTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(base_checkpoint, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = NovaTransformer(
        cfg,
        lora_rank=lora_rank if use_lora else 0,
        lora_alpha=float(2 * lora_rank) if use_lora else None,
    ).to(device)
    incompatible = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing_non_adapter = [key for key in incompatible.missing_keys if ".lora_" not in key]
    if unexpected or missing_non_adapter:
        raise ValueError(
            "Base checkpoint is incompatible with this model. "
            f"Unexpected keys: {unexpected}; missing non-adapter keys: {missing_non_adapter}"
        )

    if use_lora:
        for name, param in model.named_parameters():
            param.requires_grad = ".lora_" in name
        trainable = [name for name, param in model.named_parameters() if param.requires_grad]
        if not trainable:
            raise RuntimeError("No LoRA adapter parameters were created; refusing to run a no-op fine-tune.")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    rng = random.Random(seed)
    eff_seq = min(seq_len, cfg.max_seq_len, max(4, len(split.train_tokens) - 2))
    val_seq = min(eff_seq, max(4, len(split.val_tokens) - 2))
    history: list[dict[str, Any]] = []

    for s in range(1, steps + 1):
        t0 = time.perf_counter()
        lr = cosine_lr_schedule(s - 1, steps, max(1, steps // 5), learning_rate, learning_rate * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        xb, yb = TextDatasetPipeline.sample_batch(split.train_tokens, 2, eff_seq, rng)
        x_t = torch.tensor(xb, dtype=torch.long, device=device)
        y_t = torch.tensor(yb, dtype=torch.long, device=device)
        _, loss, _ = model(x_t, targets=y_t)
        assert loss is not None
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        v_loss: float | None = None
        if s == 1 or s == steps:
            model.eval()
            with torch.no_grad():
                vxb, vyb = TextDatasetPipeline.sample_batch(split.val_tokens, 2, val_seq, random.Random(99))
                _, vl, _ = model(torch.tensor(vxb, dtype=torch.long, device=device), targets=torch.tensor(vyb, dtype=torch.long, device=device))
                assert vl is not None
                v_loss = float(vl.item())

        dt_ms = (time.perf_counter() - t0) * 1000.0
        row = {
            "step": s,
            "train_loss": round(float(loss.item()), 5),
            "val_loss": round(v_loss, 5) if v_loss is not None else None,
            "lr": lr,
            "grad_norm": round(gnorm, 4),
            "tokens_per_sec": round((2 * eff_seq) / max(dt_ms / 1000.0, 1e-6), 1),
        }
        history.append(row)
        if on_step is not None:
            on_step(row)

    latest_ckpt = output_dir / "checkpoints" / "latest.pt"
    out_tok = output_dir / "tokenizer.json"
    payload = {
        "format": "nova-torch-ckpt-v1",
        "step": int(ckpt.get("step", 0)) + steps,
        "config": cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "tokenizer_path": str(out_tok),
        "dataset_id": dataset_id,
        "train_type": "lora_sft" if use_lora else "full_sft",
        "lora_rank": lora_rank if use_lora else 0,
        "lora_alpha": float(2 * lora_rank) if use_lora else 0.0,
        "history": history,
        "backend": "torch",
    }
    torch.save(payload, latest_ckpt)
    return {
        "status": "completed",
        "train_type": payload["train_type"],
        "model_name": cfg.model_name,
        "steps_completed": steps,
        "cumulative_step": payload["step"],
        "latest_checkpoint": str(latest_ckpt),
        "tokenizer_path": str(out_tok),
        "latest_loss": history[-1]["train_loss"],
        "latest_val_loss": history[-1]["val_loss"],
        "history": history,
    }


def prepare_preference_dataset(store: NovaStore) -> dict[str, Any]:
    """Validate consented user feedback, deduplicate, scrub PII, and return SFT/DPO pairs."""
    entries = store.list_feedback(consented_only=True)
    seen_prompts: set[str] = set()
    sft_docs: list[str] = []
    dpo_pairs: list[dict[str, str]] = []
    applied_ids: list[str] = []

    for item in entries:
        if item["status"] == "rejected":
            continue
        raw_p, _ = scrub_sensitive_info(item["prompt_text"].strip())
        chosen_raw = item["corrected_answer"].strip() or item["response_text"].strip()
        chosen, _ = scrub_sensitive_info(chosen_raw)
        rejected, _ = scrub_sensitive_info(item["response_text"].strip())

        if len(raw_p) < 3 or len(chosen) < 3:
            continue
        if item["rating"] == "not_helpful" and not item["corrected_answer"].strip():
            continue

        key = f"{raw_p.lower()}::{chosen.lower()}"
        if key in seen_prompts:
            continue
        seen_prompts.add(key)

        sft_docs.append(format_sft_example(raw_p, chosen))
        if item["rating"] == "correction" and rejected and chosen != rejected:
            dpo_pairs.append({"prompt": raw_p, "chosen": chosen, "rejected": rejected})
        applied_ids.append(item["id"])

    return {
        "total_consented": len(entries),
        "sft_docs": sft_docs,
        "dpo_pairs": dpo_pairs,
        "feedback_ids": applied_ids,
    }


def _dpo_pair_loss(
    policy_chosen: Any,
    policy_rejected: Any,
    reference_chosen: Any,
    reference_rejected: Any,
    beta: float = 0.1,
) -> Any:
    """Numerically stable DPO objective from chosen/rejected sequence log probabilities."""
    import torch.nn.functional as F

    if beta <= 0:
        raise ValueError("DPO beta must be greater than zero.")
    policy_margin = policy_chosen - policy_rejected
    reference_margin = reference_chosen - reference_rejected
    return -F.logsigmoid(beta * (policy_margin - reference_margin)).mean()


def _sequence_completion_log_probability(
    model: Any,
    prompt_ids: list[int],
    completion_ids: list[int],
    max_seq_len: int,
    device: Any,
) -> Any:
    """Sum next-token log probabilities over completion tokens only (never prompt tokens)."""
    import torch
    import torch.nn.functional as F

    if not completion_ids:
        raise ValueError("DPO completion must contain at least one token.")
    completion = completion_ids[: max_seq_len - 1]
    prompt_budget = max(1, max_seq_len - len(completion))
    prompt = prompt_ids[-prompt_budget:]
    full = prompt + completion
    if len(full) < 2:
        raise ValueError("DPO sequence is too short to score.")
    input_ids = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor(full[1:], dtype=torch.long, device=device)
    logits, _, _ = model(input_ids)
    token_logps = F.log_softmax(logits[0].float(), dim=-1).gather(
        dim=-1, index=targets.unsqueeze(-1)
    ).squeeze(-1)
    positions = torch.arange(targets.numel(), device=device) + 1
    completion_mask = positions >= len(prompt)
    if not bool(completion_mask.any()):
        raise ValueError("DPO sequence has no scored completion tokens after truncation.")
    return token_logps[completion_mask].sum()


def run_dpo_finetune(
    *,
    base_checkpoint: str | Path,
    tokenizer: ByteLevelBPETokenizer,
    preference_pairs: list[dict[str, str]],
    output_dir: str | Path,
    steps: int = 5,
    learning_rate: float = 1e-4,
    lora_rank: int = 4,
    beta: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Train NOVA LoRA adapters with Direct Preference Optimization on explicit pairs."""
    import torch
    from nova_core.model.transformer_torch import NovaTransformer

    if not preference_pairs:
        raise ValueError("DPO requires at least one validated chosen/rejected preference pair.")
    if steps < 1 or lora_rank < 1 or learning_rate <= 0 or beta <= 0:
        raise ValueError("DPO steps, LoRA rank, learning rate, and beta must be positive.")

    seed_everything(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(base_checkpoint, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    rank = int(ckpt.get("lora_rank", 0)) or lora_rank
    alpha = float(ckpt.get("lora_alpha", 0.0)) or float(2 * rank)

    policy = NovaTransformer(cfg, lora_rank=rank, lora_alpha=alpha).to(device)
    incompatible = policy.load_state_dict(ckpt["model_state_dict"], strict=False)
    missing_base = [key for key in incompatible.missing_keys if ".lora_" not in key]
    unexpected = list(incompatible.unexpected_keys)
    if missing_base or unexpected:
        raise ValueError(
            "DPO checkpoint is incompatible with NOVA Transformer. "
            f"Missing base keys: {missing_base}; unexpected keys: {unexpected}"
        )

    for name, parameter in policy.named_parameters():
        parameter.requires_grad = ".lora_" in name
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("DPO has no trainable LoRA parameters; refusing a no-op optimization.")

    # The reference is an immutable copy of the SFT policy before preference updates.
    reference = NovaTransformer(cfg, lora_rank=rank, lora_alpha=alpha).to(device)
    reference.load_state_dict(policy.state_dict())
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad = False

    encoded: list[tuple[list[int], list[int], list[int]]] = []
    for pair in preference_pairs:
        prompt_ids = tokenizer.encode(pair["prompt"], add_bos=True)
        chosen_ids = tokenizer.encode(pair["chosen"], add_eos=True)
        rejected_ids = tokenizer.encode(pair["rejected"], add_eos=True)
        if not prompt_ids or not chosen_ids or not rejected_ids:
            continue
        if chosen_ids == rejected_ids:
            continue
        encoded.append((prompt_ids, chosen_ids, rejected_ids))
    if not encoded:
        raise ValueError("No usable tokenized DPO preference pairs remain after validation.")

    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    history: list[dict[str, float]] = []
    rng = random.Random(seed)
    policy.train()
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        batch = [encoded[rng.randrange(len(encoded))] for _ in range(min(4, len(encoded)))]
        policy_chosen, policy_rejected = [], []
        reference_chosen, reference_rejected = [], []
        for prompt_ids, chosen_ids, rejected_ids in batch:
            policy_chosen.append(_sequence_completion_log_probability(
                policy, prompt_ids, chosen_ids, cfg.max_seq_len, device
            ))
            policy_rejected.append(_sequence_completion_log_probability(
                policy, prompt_ids, rejected_ids, cfg.max_seq_len, device
            ))
            with torch.no_grad():
                reference_chosen.append(_sequence_completion_log_probability(
                    reference, prompt_ids, chosen_ids, cfg.max_seq_len, device
                ))
                reference_rejected.append(_sequence_completion_log_probability(
                    reference, prompt_ids, rejected_ids, cfg.max_seq_len, device
                ))

        loss = _dpo_pair_loss(
            torch.stack(policy_chosen),
            torch.stack(policy_rejected),
            torch.stack(reference_chosen),
            torch.stack(reference_rejected),
            beta=beta,
        )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        optimizer.step()
        row = {
            "step": float(step),
            "loss": round(float(loss.detach().item()), 6),
            "grad_norm": round(grad_norm, 5),
            "pairs": float(len(batch)),
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        history.append(row)

    out = Path(output_dir)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    latest = ckpt_dir / "latest.pt"
    payload = {
        **ckpt,
        "format": "nova-torch-ckpt-v1",
        "step": int(ckpt.get("step", 0)) + steps,
        "config": cfg.to_dict(),
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "tokenizer_path": str(tokenizer_path),
        "train_type": "dpo_lora",
        "lora_rank": rank,
        "lora_alpha": alpha,
        "dpo_beta": beta,
        "dpo_pairs_used": len(encoded),
        "dpo_history": history,
        "reference_checkpoint": str(base_checkpoint),
        "backend": "torch",
    }
    torch.save(payload, latest)
    return {
        "status": "completed",
        "train_type": "dpo_lora",
        "latest_checkpoint": str(latest),
        "tokenizer_path": str(tokenizer_path),
        "steps_completed": steps,
        "cumulative_step": payload["step"],
        "latest_loss": history[-1]["loss"],
        "dpo_pairs_used": len(encoded),
        "dpo_beta": beta,
        "history": history,
    }


def run_preference_tuning(
    *,
    store: NovaStore,
    base_checkpoint: str | Path,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    steps: int = 5,
    learning_rate: float = 0.002,
) -> dict[str, Any]:
    """Run consented feedback SFT, then genuine DPO when a PyTorch preference dataset exists."""
    prep = prepare_preference_dataset(store)
    if not prep["sft_docs"]:
        raise ValueError(
            "No consented helpful/corrected feedback examples available yet. Submit consented feedback in Chat first."
        )

    is_torch_checkpoint = str(base_checkpoint).endswith(".pt")
    summary = run_sft_finetune(
        base_checkpoint=base_checkpoint,
        tokenizer_path=tokenizer_path,
        dataset_id="feedback_preference_sft",
        custom_texts=prep["sft_docs"],
        output_dir=output_dir,
        steps=steps,
        learning_rate=learning_rate,
        use_lora=is_torch_checkpoint,
        lora_rank=4,
    )

    dpo_summary: dict[str, Any] | None = None
    if is_torch_checkpoint and prep["dpo_pairs"]:
        tokenizer = ByteLevelBPETokenizer.load(summary["tokenizer_path"])
        dpo_dir = Path(output_dir) / "dpo"
        dpo_summary = run_dpo_finetune(
            base_checkpoint=summary["latest_checkpoint"],
            tokenizer=tokenizer,
            preference_pairs=prep["dpo_pairs"],
            output_dir=dpo_dir,
            steps=max(1, steps),
            learning_rate=min(learning_rate, 1e-4),
            lora_rank=4,
        )
        summary = {
            **summary,
            **dpo_summary,
            "sft_checkpoint": summary["latest_checkpoint"],
            "sft_steps_completed": summary["steps_completed"],
            "dpo_checkpoint": dpo_summary["latest_checkpoint"],
        }

    for fid in prep["feedback_ids"]:
        store.update_feedback_status(fid, "applied_in_training")

    actual_dpo = bool(dpo_summary)
    return {
        **summary,
        "train_type": "consented_feedback_sft_then_dpo_lora" if actual_dpo else (
            "consented_feedback_sft_lora" if is_torch_checkpoint else "consented_feedback_sft_full"
        ),
        "consented_examples_used": len(prep["sft_docs"]),
        "preference_pairs_used": dpo_summary["dpo_pairs_used"] if dpo_summary else 0,
        "preference_pairs_detected_not_optimized": 0 if actual_dpo else len(prep["dpo_pairs"]),
        "preference_optimization": "dpo_lora" if actual_dpo else "not_run",
    }
