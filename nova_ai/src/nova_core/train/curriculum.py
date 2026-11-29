"""Progressive 7-stage omni curriculum trainer (Conversations -> General Knowledge -> Basic Math -> Advanced Math -> English -> English-Telugu -> Unified Omni)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from nova_core.config.schema import TrainConfig, load_model_config
from nova_core.data.starter_corpus import (
    export_datasets_to_disk,
    get_dataset_texts,
)
from nova_core.db.store import NovaStore
from nova_core.inference.provider import GenerationParams, load_provider_from_checkpoint
from nova_core.tokenizer.bpe import ByteLevelBPETokenizer
from nova_core.train.engine import TrainingEngine

CURRICULUM_STAGES: list[dict[str, Any]] = [
    {"stage": 1, "slug": "stage1_conversations", "dataset_id": "nova_basic_conversations", "steps": 6},
    {"stage": 2, "slug": "stage2_general_knowledge", "dataset_id": "nova_general_knowledge", "steps": 6},
    {"stage": 3, "slug": "stage3_maths", "dataset_id": "nova_math_reasoning", "steps": 6},
    {"stage": 4, "slug": "stage4_advanced_math", "dataset_id": "nova_advanced_math", "steps": 6},
    {"stage": 5, "slug": "stage5_english", "dataset_id": "nova_english_language", "steps": 6},
    {"stage": 6, "slug": "stage6_english_telugu", "dataset_id": "nova_english_telugu", "steps": 6},
    {"stage": 7, "slug": "stage7_omni", "dataset_id": "nova_chatgpt_omni_curriculum", "steps": 8},
]


def run_curriculum_training(
    repo_root: str | Path | None = None,
    model_files: list[str] | None = None,
    steps_per_stage: int | None = None,
) -> dict[str, Any]:
    """Export JSONL datasets and progressively train NOVA models across all 7 omni curriculum stages."""
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    artifacts = root / "artifacts"
    runs_dir = artifacts / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    store = NovaStore(artifacts / "nova.db")

    exported = export_datasets_to_disk(root)
    shared_texts = get_dataset_texts("nova_chatgpt_omni_curriculum")

    target_models = model_files or [
        "configs/model/nova_omni_curriculum.json",
    ]

    all_reports: list[dict[str, Any]] = []
    final_active_ckpt = ""
    final_active_tok = ""

    for m_rel in target_models:
        m_cfg = load_model_config(root / m_rel)
        model_slug = m_cfg.model_name.replace("-", "_")

        # Train shared Byte-Level BPE tokenizer across English, Telugu UTF-8, Math & General Knowledge
        shared_tok = ByteLevelBPETokenizer.train_from_texts(
            shared_texts,
            vocab_size=m_cfg.vocab_size,
            min_frequency=2,
        )
        shared_tok_path = runs_dir / f"{model_slug}_shared_tokenizer.json"
        shared_tok.save(shared_tok_path)

        prev_ckpt: str | None = None
        cumulative_steps = 0
        stage_results: list[dict[str, Any]] = []

        for st in CURRICULUM_STAGES:
            stage_steps = steps_per_stage if steps_per_stage is not None else int(st["steps"])
            cumulative_steps += stage_steps
            run_id = f"curriculum_{model_slug}_{st['slug']}"
            out_dir = runs_dir / run_id

            t_cfg = TrainConfig(
                run_name=f"{m_cfg.model_name}-{st['slug']}",
                seed=42,
                device="cpu",
                micro_batch_size=2,
                grad_accum_steps=1,
                seq_len=36,
                max_steps=cumulative_steps,
                learning_rate=0.008 if st["stage"] == 1 else 0.005,
                min_learning_rate=0.0008,
                weight_decay=0.02,
                grad_clip=1.0,
                warmup_steps=2,
                mixed_precision="fp32",
                checkpoint_interval=max(2, stage_steps // 2),
                eval_interval=max(2, stage_steps // 2),
            )

            engine = TrainingEngine(m_cfg, t_cfg, output_dir=out_dir, backend="auto")
            summary = engine.run(
                dataset_id=st["dataset_id"],
                resume_checkpoint=prev_ckpt,
                tokenizer_path=shared_tok_path,
            )

            prev_ckpt = summary["latest_checkpoint"]
            hist = summary["history"]
            first_loss = hist[0]["train_loss"] if hist else None
            last_loss = hist[-1]["train_loss"] if hist else None
            val_points = [h["val_loss"] for h in hist if h.get("val_loss") is not None]
            latest_val = val_points[-1] if val_points else None

            manifest = {
                "run_id": run_id,
                "model_name": m_cfg.model_name,
                "stage": st["stage"],
                "dataset_id": st["dataset_id"],
                "steps_completed": summary["steps_completed"],
                "initial_loss": first_loss,
                "latest_loss": last_loss,
                "latest_val_loss": latest_val,
                "vocab_size": summary["vocab_size"],
                "checkpoint_path": summary["latest_checkpoint"],
                "tokenizer_path": summary["tokenizer_path"],
                "backend": summary["backend"],
            }
            (out_dir / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )
            stage_results.append(manifest)
            # Activate latest saved checkpoint immediately after each stage completes
            store.update_system_settings(
                {
                    "active_checkpoint": str(prev_ckpt),
                    "active_tokenizer": str(shared_tok_path),
                }
            )
            print(
                f"[{m_cfg.model_name}] Stage {st['stage']} ({st['dataset_id']}) "
                f"steps={summary['steps_completed']} loss={last_loss:.4f} val={latest_val}",
                flush=True,
            )

        provider = load_provider_from_checkpoint(prev_ckpt, shared_tok_path)  # type: ignore[arg-type]
        sample_prompts = [
            "<|user|>What is photosynthesis?<|eos|><|assistant|>",
            "<|user|>Solve x^2 - 5x + 6 = 0.<|eos|><|assistant|>",
            "<|user|>Translate to Telugu: 'Hello, how are you?'<|eos|><|assistant|>",
        ]
        samples = {
            p: provider.generate_text(p, GenerationParams(max_new_tokens=20, temperature=0.4, seed=42))
            for p in sample_prompts
        }

        all_reports.append(
            {
                "model_name": m_cfg.model_name,
                "vocab_size": shared_tok.vocab_size,
                "stages": stage_results,
                "final_checkpoint": prev_ckpt,
                "final_tokenizer": str(shared_tok_path),
                "sample_outputs": samples,
            }
        )
        final_active_ckpt = str(prev_ckpt)
        final_active_tok = str(shared_tok_path)

    report = {
        "datasets_exported": exported,
        "models_trained": all_reports,
        "active_checkpoint": final_active_ckpt,
        "active_tokenizer": final_active_tok,
    }
    (artifacts / "curriculum_training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova-curriculum")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--steps-per-stage", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args(argv)
    report = run_curriculum_training(
        repo_root=args.repo_root,
        model_files=args.models,
        steps_per_stage=args.steps_per_stage,
    )
    print(json.dumps({"models_trained": len(report["models_trained"]), "active_checkpoint": report["active_checkpoint"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
