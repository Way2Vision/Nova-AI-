"""Compare NOVA's lexical retriever with opt-in RAG 2.0 on a JSONL benchmark.

Each JSONL record must contain:
  {"query": "...", "relevant_document_names": ["policy.pdf"]}
The benchmark should be held out from training and contain no private data unless
run in an appropriately protected environment.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from nova_core.db.store import NovaStore
from nova_core.memory.manager import MemoryManager


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        query = str(item.get("query", "")).strip()
        relevant = item.get("relevant_document_names", [])
        if isinstance(relevant, str):
            relevant = [relevant]
        relevant = [str(value) for value in relevant if str(value).strip()]
        if not query or not relevant:
            raise ValueError(
                f"Benchmark line {line_number} needs a query and relevant_document_names."
            )
        cases.append({"query": query, "relevant_document_names": relevant})
    if not cases:
        raise ValueError("Benchmark contains no evaluation cases.")
    return cases


def evaluate(manager: MemoryManager, user_id: str, cases: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    hits = 0
    reciprocal_ranks = []
    recall_values = []
    for case in cases:
        results = manager.retrieve_relevant(user_id, case["query"], top_k=top_k)
        retrieved = [item["document_name"] for item in results["knowledge"]]
        relevant = set(case["relevant_document_names"])
        matched = relevant.intersection(retrieved)
        hits += bool(matched)
        recall_values.append(len(matched) / len(relevant))
        first_rank = next(
            (rank for rank, name in enumerate(retrieved, 1) if name in relevant),
            None,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
    count = len(cases)
    return {
        "queries": count,
        f"hit_rate_at_{top_k}": round(hits / count, 4),
        f"recall_at_{top_k}": round(sum(recall_values) / count, 4),
        "mrr": round(sum(reciprocal_ranks) / count, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="Path to NOVA SQLite database.")
    parser.add_argument("--benchmark", required=True, type=Path, help="Held-out JSONL benchmark.")
    parser.add_argument("--user-id", required=True, help="Existing NOVA user ID owning the indexed documents.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    cases = load_cases(args.benchmark)
    store = NovaStore(args.database)

    os.environ["NOVA_RAG2_ENABLED"] = "false"
    lexical_manager = MemoryManager(store)
    lexical = evaluate(lexical_manager, args.user_id, cases, args.top_k)

    os.environ["NOVA_RAG2_ENABLED"] = "true"
    rag2_manager = MemoryManager(store)
    rag2 = evaluate(rag2_manager, args.user_id, cases, args.top_k)
    if rag2_manager.rag2 is None:
        raise RuntimeError("RAG 2.0 was not initialized; check optional dependencies.")

    print(json.dumps({"lexical": lexical, "rag2": rag2}, indent=2))


if __name__ == "__main__":
    main()
