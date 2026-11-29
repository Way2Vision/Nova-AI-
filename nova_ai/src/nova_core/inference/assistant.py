"""NOVA AI internal ChatGPT-style conversational router combining math solver, translator, corpus/KB retrieval, tools, and neural checkpoints."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any

from nova_core.data.starter_corpus import DATASET_CORPORA
from nova_core.inference.math_solver import solve_math_query
from nova_core.inference.translator import translate_query
from nova_core.memory.manager import cosine_similarity, text_to_tf_vector
from nova_core.tools.registry import ToolRegistry

_QA_PAIR_RE = re.compile(
    r"<\|user\|>(.*?)<\|eos\|>\s*<\|assistant\|>(.*?)<\|eos\|>",
    re.DOTALL,
)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "and", "or",
    "what", "why", "how", "who", "when", "where", "which", "can", "you",
    "tell", "me", "about", "explain", "describe", "define", "please", "give",
    "do", "does", "did", "it", "this", "that", "in", "your", "my", "our",
}


def _content_tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
        if w not in _STOPWORDS
    }


def _load_corpus_pairs() -> tuple[list[dict[str, Any]], dict[str, float]]:
    seen: set[str] = set()
    pairs: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    for ds_id in (
        "nova_basic_conversations",
        "nova_general_knowledge",
        "nova_math_reasoning",
        "nova_advanced_math",
        "nova_english_language",
        "nova_english_telugu",
        "nova_translation_multilingual",
        "nova_core_foundations",
        "nova_python_coding",
    ):
        for doc in DATASET_CORPORA.get(ds_id, []):
            for match in _QA_PAIR_RE.finditer(doc):
                q = match.group(1).strip()
                a = match.group(2).strip()
                if q and a and q not in seen:
                    seen.add(q)
                    q_vec = text_to_tf_vector(q)
                    c_toks = _content_tokens(q)
                    for tok in c_toks:
                        df[tok] += 1
                    pairs.append(
                        {
                            "dataset": ds_id,
                            "question": q,
                            "answer": a,
                            "vec": q_vec,
                            "qa_vec": text_to_tf_vector(f"{q} {a[:160]}"),
                            "content_tokens": c_toks,
                        }
                    )
    n_docs = max(1, len(pairs))
    idf = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
    return pairs, idf


_CORPUS_PAIRS, _IDF = _load_corpus_pairs()

_GREETINGS = {
    "hi": "Hello! How can I help you today?",
    "hello": "Hello! I am NOVA AI. How can I assist you with general questions, math, English, Telugu translation, or coding today?",
    "hey": "Hey there! What would you like to explore or solve today?",
    "good morning": "Good morning! How can I help you today?",
    "good afternoon": "Good afternoon! What can I help you with?",
    "good evening": "Good evening! How can I assist you tonight?",
    "thanks": "You're welcome! Let me know if you need anything else.",
    "thank you": "You're very welcome! Ask anytime.",
    "bye": "Goodbye! Reach out whenever you need help.",
    "goodbye": "Goodbye! Have a great day.",
}


def _extract_user_name_from_history(history: list[dict[str, Any]] | None) -> str | None:
    if not history:
        return None
    for msg in reversed(history):
        if msg.get("role") == "user":
            m = re.search(r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z0-9_\- ]{0,30})", str(msg.get("content", "")), re.I)
            if m:
                return m.group(1).strip(" .,!?")
    return None


def _try_summarization(user_message: str) -> str | None:
    m = re.match(r"^(?:please\s+)?summarize(?:\s+this|\s+in\s+\d+\s+sentences?)?\s*[:\-]\s*(.+)$", user_message.strip(), re.I | re.S)
    if not m:
        return None
    body = m.group(1).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    if len(sentences) <= 2:
        return f"**Summary:** {body}"
    doc_vec = text_to_tf_vector(body)
    scored = [(cosine_similarity(doc_vec, text_to_tf_vector(s)), idx, s) for idx, s in enumerate(sentences)]
    top = sorted(scored, key=lambda x: x[0], reverse=True)[:2]
    top.sort(key=lambda x: x[1])
    return "**Summary:** " + " ".join(item[2] for item in top)


def _match_corpus_pair(query: str) -> dict[str, Any] | None:
    q_vec = text_to_tf_vector(query)
    q_toks = _content_tokens(query)
    if not q_vec and not q_toks:
        return None

    best_score = 0.0
    best_pair: dict[str, Any] | None = None
    for pair in _CORPUS_PAIRS:
        cos_q = cosine_similarity(q_vec, pair["vec"])
        cos_qa = cosine_similarity(q_vec, pair["qa_vec"])
        # IDF-weighted keyword overlap handles paraphrased general-knowledge queries cleanly
        overlap_num = sum(_IDF.get(t, 1.0) for t in (q_toks & pair["content_tokens"]))
        overlap_den = sum(_IDF.get(t, 1.0) for t in q_toks) if q_toks else 1.0
        kw_recall = overlap_num / max(1e-9, overlap_den)

        # Require meaningful lexical overlap when cosine is moderate so unrelated questions don't false-match
        score = max(cos_q, 0.55 * cos_q + 0.45 * kw_recall, 0.70 * cos_qa if kw_recall >= 0.45 else 0.0)
        if score > best_score:
            best_score = score
            best_pair = pair

    if best_pair is not None and best_score >= 0.48:
        return {"pair": best_pair, "score": best_score}
    return None


def _try_web_research_fallback(user_message: str, user_id: str, tools: ToolRegistry) -> dict[str, Any] | None:
    """Attempt NOVA's internal SSRF-safe web_research tool for unseen open-world factual questions."""
    low = user_message.strip().lower()
    is_factual_question = low.endswith("?") or low.startswith(
        ("who ", "what ", "why ", "how ", "when ", "where ", "explain ", "tell me ", "define ")
    )
    if not is_factual_question or len(user_message.strip()) < 6:
        return None
    try:
        res = tools.execute("web_research", user_id, {"query": user_message.strip()})
        if res.get("status") != "ok":
            return None
        payload = res.get("result") or {}
        summary_text = str(payload.get("summary_text", "")).strip()
        links = payload.get("results") or []
        if not summary_text or len(summary_text) < 40:
            return None
        sources = "\n".join(f"- [{lnk['title']}]({lnk['url']})" for lnk in links[:3] if lnk.get("url"))
        answer = f"{summary_text[:900]}"
        if sources:
            answer += f"\n\n**Sources:**\n{sources}"
        return {"text": answer, "source": "nova_web_research"}
    except Exception:
        return None


def synthesize_agent_response(
    user_message: str,
    user_id: str,
    tools: ToolRegistry,
    retrieved_memories: list[dict[str, Any]],
    retrieved_knowledge: list[dict[str, Any]],
    trained_steps: int = 0,
    history: list[dict[str, Any]] | None = None,
    use_tools: bool = True,
) -> dict[str, Any] | None:
    """
    Resolve general questions, basic & advanced math, English-Telugu & multilingual translation,
    user KB documents, and trained curriculum knowledge cleanly in a single coherent response.
    """
    clean = user_message.strip()
    low = re.sub(r"[!.?]+$", "", clean.lower()).strip()

    # 1. Exact greetings & memory-aware conversational turns
    if low in _GREETINGS:
        return {"text": _GREETINGS[low], "source": "nova_conversations"}

    name_intro = re.match(r"^(?:hi[!,. ]+|hello[!,. ]+)?my\s+name\s+is\s+([A-Za-z][A-Za-z0-9_\- ]{0,30})$", clean, re.I)
    if name_intro:
        nm = name_intro.group(1).strip(" .,!?")
        return {
            "text": f"Nice to meet you, **{nm}**! How can I assist you today with math, general questions, English, Telugu translation, or code?",
            "source": "nova_conversations",
        }

    if re.search(r"\bwhat\s+(?:is|was)\s+my\s+name\b", low):
        remembered = _extract_user_name_from_history(history)
        if remembered:
            return {"text": f"You told me your name is **{remembered}**.", "source": "nova_conversation_memory"}

    # 2. Basic & Advanced Math Engine (arithmetic, algebra, calculus, matrices, stats, geometry)
    math_ans = solve_math_query(clean, user_id, tools)
    if math_ans is not None:
        return {"text": math_ans, "source": "nova_advanced_math_engine"}

    # 3. English <-> Telugu & Multilingual Translator
    trans_ans = translate_query(clean)
    if trans_ans is not None:
        return trans_ans

    # 4. Extractive Summarization
    sum_ans = _try_summarization(clean)
    if sum_ans is not None:
        return {"text": sum_ans, "source": "nova_text_summarizer"}

    # 5. Time-sensitive / current-events detection: prefer live Knowledge Base or Live Web over frozen weights
    is_time_sensitive = bool(
        re.search(
            r"\b(?:latest|current|currently|today|recent|recently|now|news|price|version|release|2025|2026)\b",
            low,
        )
    )

    # 6. Prefer live sources for time-sensitive facts; local indexed pages may be stale.
    if is_time_sensitive and use_tools:
        web_ans = _try_web_research_fallback(clean, user_id, tools)
        if web_ans is not None:
            return web_ans

    # 7. User Knowledge Base RAG with source provenance.
    if retrieved_knowledge:
        top_doc = retrieved_knowledge[0]
        if float(top_doc.get("score", 0.0)) >= 0.25:
            cite_parts = [f"Document: `{top_doc['document_name']}`"]
            if top_doc.get("url"):
                cite_parts.append(f"URL: {top_doc['url']}")
            if top_doc.get("reliability"):
                cite_parts.append(f"Trust: `{top_doc['reliability']}`")
            if top_doc.get("fetched_at"):
                cite_parts.append(f"Indexed: `{str(top_doc['fetched_at'])[:19]}`")
            citation_line = " · ".join(cite_parts)
            freshness_note = (
                "\n\n*Live lookup was unavailable; this answer uses the indexed source shown below.*"
                if is_time_sensitive else ""
            )
            return {
                "text": (
                    f"{top_doc['content']}\n\n"
                    f"**Source Citation (Knowledge Base RAG):** {citation_line}{freshness_note}"
                ),
                "source": "nova_knowledge_rag",
            }

    # 8. Match locally curated curriculum before querying the web.
    matched = _match_corpus_pair(clean)
    if matched is not None and not is_time_sensitive:
        pair = matched["pair"]
        return {
            "text": pair["answer"],
            "source": f"nova_curriculum:{pair['dataset']}",
        }

    # 9. Use NOVA's internal live web tool for factual questions not covered locally,
    # regardless of training-step count. Model size must not disable current information.
    if use_tools:
        web_ans = _try_web_research_fallback(clean, user_id, tools)
        if web_ans is not None:
            return web_ans

    # 10. If local checkpoint has substantial training steps (>= 500), allow open-ended neural decoder
    if trained_steps >= 500:
        return None

    # 9. Honest, helpful guidance for unseen open-world queries in pure-Python CPU preview
    mem_hint = (
        f"\n\nRelevant saved memory: *{retrieved_memories[0]['content']}*"
        if retrieved_memories
        else ""
    )
    return {
        "text": (
            f"I received: **\"{clean}\"**.\n\n"
            f"I could not find an exact match in NOVA's local trained knowledge base (`{trained_steps}` CPU steps), "
            "and external commercial LLM APIs are intentionally disabled so NOVA stays 100% independent.\n\n"
            "**What NOVA can handle right now:**\n"
            "- **Basic & Advanced Math:** Arithmetic (`5+7`), percentages (`25% of 160`), linear & quadratic equations (`solve 2x^2 + 3x - 2 = 0`), calculus (`derivative of 3x^3 - 5x^2 + 4x`, `integrate 3x^2 from 0 to 2`), matrices (`determinant of [[1,2],[3,4]]`), combinatorics (`10C3`), and statistics (`mean and variance of 2, 4, 6, 8`).\n"
            "- **English ↔ Telugu & Multilingual Translation:** Try `Translate to Telugu: Good morning, how are you?`, `How do you say water in Telugu?`, or Telugu script to English.\n"
            "- **General Knowledge, Science, Tech & English:** Ask about photosynthesis, gravity, DNA, CPU vs GPU, SQL vs NoSQL, grammar, or upload your own documents in **Memory & Docs** to teach NOVA any custom topic instantaneously.\n"
            "- **Custom Model Training:** Upload additional `.jsonl` Q&A files in **Training Studio** (`nova_chatgpt_omni_curriculum`) or scale to GPU PyTorch weights (`nova_100m_base.json`)."
            f"{mem_hint}"
        ),
        "source": "nova_agent_guidance",
    }
