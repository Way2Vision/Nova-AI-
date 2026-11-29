"""NOVA AI internal English <-> Telugu & multilingual translation engine (corpus + compositional bilingual lexicon)."""

from __future__ import annotations

import re
from typing import Any

from nova_core.data.starter_corpus import DATASET_CORPORA
from nova_core.memory.manager import cosine_similarity, text_to_tf_vector

_QA_PAIR_RE = re.compile(
    r"<\|user\|>(.*?)<\|eos\|>\s*<\|assistant\|>(.*?)<\|eos\|>",
    re.DOTALL,
)

# Multi-word English -> (Telugu script, transliteration) phrases ordered longest-first at match time
_EN_TE_PHRASES: dict[str, tuple[str, str]] = {
    "good morning": ("శుభోదయం", "śubhōdayaṁ"),
    "good afternoon": ("శుభ మధ్యాహ్నం", "śubha madhyāhnaṁ"),
    "good evening": ("శుభ సాయంత్రం", "śubha sāyantraṁ"),
    "good night": ("శుభ రాత్రి", "śubha rātri"),
    "how are you": ("మీరు ఎలా ఉన్నారు", "mīru elā unnāru"),
    "i am fine": ("నేను బాగున్నాను", "nēnu bāgunnānu"),
    "i am good": ("నేను బాగున్నాను", "nēnu bāgunnānu"),
    "thank you very much": ("చాలా ధన్యవాదాలు", "cālā dhanyavādālu"),
    "thank you": ("ధన్యవాదాలు", "dhanyavādālu"),
    "thanks a lot": ("చాలా ధన్యవాదాలు", "cālā dhanyavādālu"),
    "you are welcome": ("మీకు స్వాగతం", "mīku svāgataṁ"),
    "nice to meet you": ("మిమ్మల్ని కలవడం చాలా ఆనందంగా ఉంది", "mimmalni kalavaḍaṁ cālā ānandaṅgā undi"),
    "what is your name": ("మీ పేరు ఏమిటి", "mī pēru ēmiṭi"),
    "my name is": ("నా పేరు", "nā pēru"),
    "please help me": ("దయచేసి నాకు సహాయం చేయండి", "dayacēsi nāku sahāyaṁ cēyaṇḍi"),
    "speak slowly": ("నెమ్మదిగా మాట్లాడండి", "nemmadigā māṭlāḍaṇḍi"),
    "i do not understand": ("నాకు అర్థం కాలేదు", "nāku arthaṁ kālēdu"),
    "i don't understand": ("నాకు అర్థం కాలేదు", "nāku arthaṁ kālēdu"),
    "do you understand": ("మీకు అర్థమైందా", "mīku arthamaindā"),
    "i understand": ("నాకు అర్థమైంది", "nāku arthamaindi"),
    "excuse me": ("క్షమించండి", "kṣamin̄caṇḍi"),
    "see you tomorrow": ("రేపు కలుద్దాం", "rēpu kaluddāṁ"),
    "see you soon": ("త్వరలో కలుద్దాం", "tvaralō kaluddāṁ"),
    "what time is it": ("సమయం ఎంత అయింది", "samayaṁ enta ayindi"),
    "right now": ("ఇప్పుడే", "ippuḍē"),
    "how much": ("ఎంత", "enta"),
    "where is": ("ఎక్కడ ఉంది", "ekkaḍa undi"),
    "i am learning": ("నేను నేర్చుకుంటున్నాను", "nēnu nērcukuṇṭunnānu"),
    "artificial intelligence": ("కృత్రిమ మేధస్సు", "kr̥trima mēdhassu"),
    "machine learning": ("మెషిన్ లెర్నింగ్", "meṣin lerniṅg"),
    "computer science": ("కంప్యూటర్ సైన్స్", "kampyūṭar sains"),
    "happy birthday": ("జన్మదిన శుభాకాంక్షలు", "janmadina śubhākāṅkṣalu"),
    "best wishes": ("శుభాకాంక్షలు", "śubhākāṅkṣalu"),
    "my friend": ("నా స్నేహితుడు / నా స్నేహితురాలు", "nā snēhituḍu / nā snēhiturālu"),
    "every day": ("ప్రతి రోజు", "prati rōju"),
    "glass of water": ("ఒక గ్లాసు నీళ్ళు", "oka glāsu nīḷḷu"),
    "railway station": ("రైల్వే స్టేషన్", "railvē sṭēṣan"),
    "train station": ("రైల్వే స్టేషన్", "railvē sṭēṣan"),
    "no problem": ("పర్వాలేదు", "parvālēdu"),
    "very good": ("చాలా బాగుంది", "cālā bāgundi"),
    "very nice": ("చాలా బాగుంది", "cālā bāgundi"),
    "i love you": ("నేను నిన్ను ప్రేమిస్తున్నాను", "nēnu ninnu prēmistunnānu"),
    "i like": ("నాకు ఇష్టం", "nāku iṣṭaṁ"),
    "i want": ("నాకు కావాలి", "nāku kāvāli"),
    "i need": ("నాకు అవసరం", "nāku avasaraṁ"),
    "i live in": ("నేను ఉంటాను", "nēnu uṇṭānu"),
    "step by step": ("దశలవారీగా", "daśalavārīgā"),
}

# Single-word English -> (Telugu script, transliteration) vocabulary
_EN_TE_WORDS: dict[str, tuple[str, str]] = {
    "hello": ("నమస్కారం", "namaskāraṁ"),
    "hi": ("హలో", "halō"),
    "please": ("దయచేసి", "dayacēsi"),
    "sorry": ("క్షమించండి", "kṣamin̄caṇḍi"),
    "yes": ("అవును", "avunu"),
    "no": ("కాదు", "kādu"),
    "and": ("మరియు", "mariyu"),
    "or": ("లేదా", "lēdā"),
    "but": ("కానీ", "kānī"),
    "because": ("ఎందుకంటే", "endukaṇṭē"),
    "today": ("ఈరోజు", "īrōju"),
    "tomorrow": ("రేపు", "rēpu"),
    "yesterday": ("నిన్న", "ninna"),
    "morning": ("ఉదయం", "udayaṁ"),
    "afternoon": ("మధ్యాహ్నం", "madhyāhnaṁ"),
    "evening": ("సాయంత్రం", "sāyantraṁ"),
    "night": ("రాత్రి", "rātri"),
    "time": ("సమయం", "samayaṁ"),
    "day": ("రోజు", "rōju"),
    "year": ("సంవత్సరం", "saṁvatsaraṁ"),
    "i": ("నేను", "nēnu"),
    "my": ("నా", "nā"),
    "me": ("నన్ను / నాకు", "nannu / nāku"),
    "you": ("మీరు", "mīru"),
    "your": ("మీ", "mī"),
    "we": ("మనం / మేము", "manaṁ / mēmu"),
    "they": ("వారు", "vāru"),
    "he": ("అతను", "atanu"),
    "she": ("ఆమె", "āme"),
    "this": ("ఇది", "idi"),
    "that": ("అది", "adi"),
    "what": ("ఏమిటి", "ēmiṭi"),
    "who": ("ఎవరు", "evaru"),
    "where": ("ఎక్కడ", "ekkaḍa"),
    "when": ("ఎప్పుడు", "eppuḍu"),
    "why": ("ఎందుకు", "enduku"),
    "how": ("ఎలా", "elā"),
    "name": ("పేరు", "pēru"),
    "water": ("నీళ్ళు / జలం", "nīḷḷu / jalaṁ"),
    "food": ("భోజనం / ఆహారం", "bhōjanaṁ / āhāraṁ"),
    "milk": ("పాలు", "pālu"),
    "tea": ("టీ", "ṭī"),
    "coffee": ("కాఫీ", "kāphī"),
    "rice": ("అన్నం / బియ్యం", "annaṁ / biyyaṁ"),
    "house": ("ఇల్లు", "illu"),
    "home": ("ఇల్లు", "illu"),
    "school": ("పాఠశాల", "pāṭhaśāla"),
    "college": ("కళాశాల", "kaḷāśāla"),
    "book": ("పుస్తకం", "pustakaṁ"),
    "books": ("పుస్తకాలు", "pustakālu"),
    "pen": ("కలం", "kalaṁ"),
    "friend": ("స్నేహితుడు / మిత్రుడు", "snēhituḍu / mitruḍu"),
    "friends": ("స్నేహితులు", "snēhitulu"),
    "family": ("కుటుంబం", "kuṭuṁbaṁ"),
    "mother": ("అమ్మ", "amma"),
    "father": ("నాన్న", "nānna"),
    "brother": ("సోదరుడు", "sōdaruḍu"),
    "sister": ("సోదరి", "sōdari"),
    "child": ("పిల్ల", "pilla"),
    "children": ("పిల్లలు", "pillalu"),
    "teacher": ("ఉపాధ్యాయుడు / గురువు", "upādhyāyuḍu / guruvu"),
    "student": ("విద్యార్థి", "vidyārthi"),
    "work": ("పని", "pani"),
    "job": ("ఉద్యోగం", "udyōgaṁ"),
    "money": ("డబ్బు", "ḍabbu"),
    "price": ("ధర", "dhara"),
    "cost": ("ఖర్చు / ధర", "kharcu / dhara"),
    "weather": ("వాతావరణం", "vātāvaraṇaṁ"),
    "sun": ("సూర్యుడు", "sūryuḍu"),
    "moon": ("చంద్రుడు", "candruḍu"),
    "earth": ("భూమి", "bhūmi"),
    "sky": ("ఆకాశం", "ākāśaṁ"),
    "rain": ("వర్షం", "varṣaṁ"),
    "air": ("గాలి", "gāli"),
    "fire": ("నిప్పు", "nippu"),
    "tree": ("చెట్టు", "ceṭṭu"),
    "flower": ("పువ్వు", "puvvu"),
    "city": ("నగరం", "nagaraṁ"),
    "village": ("గ్రామం", "grāmaṁ"),
    "country": ("దేశం", "dēśaṁ"),
    "india": ("భారతదేశం", "bhāratadēśaṁ"),
    "telugu": ("తెలుగు", "telugu"),
    "english": ("ఇంగ్లీష్ / ఆంగ్లం", "iṅglīṣ / āṅglaṁ"),
    "language": ("భాష", "bhāṣa"),
    "mathematics": ("గణితం", "gaṇitaṁ"),
    "math": ("గణితం", "gaṇitaṁ"),
    "science": ("విజ్ఞాన శాస్త్రం", "vijñāna śāstraṁ"),
    "computer": ("కంప్యూటర్", "kampyūṭar"),
    "knowledge": ("జ్ఞానం", "jñānaṁ"),
    "question": ("ప్రశ్న", "praśna"),
    "answer": ("సమాధానం / జవాబు", "samādhānaṁ / javābu"),
    "help": ("సహాయం", "sahāyaṁ"),
    "love": ("ప్రేమ", "prēma"),
    "happiness": ("ఆనందం / సంతోషం", "ānandaṁ / santōṣaṁ"),
    "happy": ("సంతోషంగా", "santōṣaṅgā"),
    "good": ("మంచి / బాగుంది", "man̄ci / bāgundi"),
    "bad": ("చెడు", "ceḍu"),
    "big": ("పెద్ద", "pedda"),
    "small": ("చిన్న", "cinna"),
    "new": ("కొత్త", "kotta"),
    "old": ("పాత", "pāta"),
    "fast": ("వేగంగా", "vēgaṅgā"),
    "slowly": ("నెమ్మదిగా", "nemmadigā"),
    "delicious": ("రుచిగా", "rucigā"),
    "beautiful": ("అందమైన", "andamaina"),
    "welcome": ("స్వాగతం", "svāgataṁ"),
    "learn": ("నేర్చుకోవడం", "nērcukōvaḍaṁ"),
    "read": ("చదవడం", "cadavaḍaṁ"),
    "write": ("రాయడం", "rāyaḍaṁ"),
    "speak": ("మాట్లాడడం", "māṭlāḍaḍaṁ"),
    "go": ("వెళ్ళండి", "veḷḷaṇḍi"),
    "come": ("రండి", "raṇḍi"),
    "eat": ("తినడం", "tinaḍaṁ"),
    "drink": ("తాగడం", "tāgaḍaṁ"),
    "sleep": ("నిద్రపోవడం", "nidrapōvaḍaṁ"),
    "understand": ("అర్థం చేసుకోవడం", "arthaṁ cēsukōvaḍaṁ"),
    "explain": ("వివరించండి", "vivarin̄caṇḍi"),
    "one": ("ఒకటి", "okaṭi"),
    "two": ("రెండు", "reṇḍu"),
    "three": ("మూడు", "mūḍu"),
    "four": ("నాలుగు", "nālugu"),
    "five": ("ఐదు", "aidu"),
    "six": ("ఆరు", "āru"),
    "seven": ("ఏడు", "ēḍu"),
    "eight": ("ఎనిమిది", "enimidi"),
    "nine": ("తొమ్మిది", "tommidi"),
    "ten": ("పది", "padi"),
    "hundred": ("వంద", "vanda"),
    "thousand": ("వెయ్యి", "veyyi"),
}

# Build reverse Telugu -> English dictionary from both phrases and words
_TE_EN_LOOKUP: dict[str, str] = {}
for en, (te, _tr) in list(_EN_TE_PHRASES.items()) + list(_EN_TE_WORDS.items()):
    for part in te.split("/"):
        cleaned_te = part.strip()
        if cleaned_te and cleaned_te not in _TE_EN_LOOKUP:
            _TE_EN_LOOKUP[cleaned_te] = en


def _build_corpus_translation_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for ds_id in ("nova_english_telugu", "nova_translation_multilingual"):
        for doc in DATASET_CORPORA.get(ds_id, []):
            for m in _QA_PAIR_RE.finditer(doc):
                q = m.group(1).strip()
                a = m.group(2).strip()
                pairs.append(
                    {
                        "dataset": ds_id,
                        "question": q,
                        "answer": a,
                        "q_low": q.lower(),
                        "vec": text_to_tf_vector(q),
                    }
                )
    return pairs


_TRANS_PAIRS = _build_corpus_translation_pairs()

_LANG_NAMES = ("telugu", "spanish", "french", "german", "hindi", "japanese", "portuguese", "arabic", "english")


def _extract_translation_intent(user_message: str) -> tuple[str | None, str, str]:
    """
    Detect translation requests and return (target_lang, source_lang_hint, source_text).
    Returns (None, '', '') if not a translation request.
    """
    text = user_message.strip()
    low = text.lower()

    # Check Telugu script present in prompt
    has_telugu_script = any("\u0c00" <= ch <= "\u0c7f" for ch in text)
    if has_telugu_script and any(k in low for k in ("translate", "english", "meaning")):
        cleaned = re.sub(
            r"^.*?translate\s+(?:from\s+telugu\s+to\s+english|this\s+to\s+english|to\s+english)?\s*[:\-]?\s*",
            "",
            text,
            flags=re.I,
        ).strip(" '\"“”")
        return "english", "telugu", cleaned or text

    # Explicit "translate ... to <lang>: <phrase>" or "english to telugu: <phrase>"
    for lang in _LANG_NAMES:
        patterns = [
            rf"^(?:please\s+)?translate\s+(?:from\s+english\s+)?(?:to|into)\s+{lang}\s*[:\-]?\s*(.+)$",
            rf"^(?:please\s+)?translate\s+['\"](.+?)['\"]\s+(?:to|into)\s+{lang}\s*\??$",
            rf"^english\s+to\s+{lang}\s*[:\-]?\s*(.+)$",
            rf"^how\s+(?:do\s+you|to)\s+say\s+['\"]?(.+?)['\"]?\s+in\s+{lang}\s*\??$",
            rf"^what\s+is\s+['\"]?(.+?)['\"]?\s+in\s+{lang}\s*\??$",
            rf"^{lang}\s+(?:meaning|translation)\s+(?:of|for)\s+['\"]?(.+?)['\"]?\s*\??$",
        ]
        for pat in patterns:
            m = re.match(pat, text, flags=re.I)
            if m:
                phrase = m.group(1).strip(" '\"“”?.")
                return lang, "english", phrase

    # General fallback when user mentions "translate" + a target language
    if "translate" in low:
        for lang in _LANG_NAMES:
            if lang in low:
                # Try quoted text first
                qm = re.search(r"['\"“](.+?)['\"”]", text)
                phrase = qm.group(1).strip() if qm else text
                return lang, "auto", phrase

    return None, "", ""


def _compose_english_to_telugu(phrase: str) -> dict[str, Any]:
    low = re.sub(r"[?!.]+$", "", phrase.lower()).strip()
    # Direct exact dictionary phrase/word hit
    if low in _EN_TE_PHRASES:
        te, tr = _EN_TE_PHRASES[low]
        return {
            "telugu": te,
            "transliteration": tr,
            "mode": "exact_lexicon",
            "breakdown": [],
        }
    if low in _EN_TE_WORDS:
        te, tr = _EN_TE_WORDS[low]
        return {
            "telugu": te,
            "transliteration": tr,
            "mode": "exact_lexicon",
            "breakdown": [],
        }

    # Greedy multi-word phrase + word-by-word compositional translation
    remaining = low
    # Tokenize cleanly preserving multi-word matches
    sorted_phrases = sorted(_EN_TE_PHRASES.keys(), key=len, reverse=True)
    spans: list[tuple[int, int, str, str, str]] = []
    occupied: list[bool] = [False] * len(remaining)

    for ph in sorted_phrases:
        for m in re.finditer(rf"\b{re.escape(ph)}\b", remaining):
            if not any(occupied[m.start():m.end()]):
                for idx in range(m.start(), m.end()):
                    occupied[idx] = True
                te, tr = _EN_TE_PHRASES[ph]
                spans.append((m.start(), m.end(), ph, te, tr))

    for m in re.finditer(r"[a-zA-Z0-9]+", remaining):
        if any(occupied[m.start():m.end()]):
            continue
        w = m.group(0)
        if w in _EN_TE_WORDS:
            te, tr = _EN_TE_WORDS[w]
            spans.append((m.start(), m.end(), w, te, tr))
        elif w.isdigit():
            spans.append((m.start(), m.end(), w, w, w))
        else:
            spans.append((m.start(), m.end(), w, w, w))

    spans.sort(key=lambda item: item[0])
    known_count = sum(1 for _, _, src, te, _ in spans if te != src or src.isdigit())
    if not spans or known_count == 0:
        return {"telugu": "", "transliteration": "", "mode": "unmatched", "breakdown": []}

    te_sentence = " ".join(item[3].split("/")[0].strip() for item in spans)
    tr_sentence = " ".join(item[4].split("/")[0].strip() for item in spans)
    breakdown = [
        f"- **{src}** → `{te}` (*{tr}*)"
        for _, _, src, te, tr in spans
        if te != src
    ]
    return {
        "telugu": te_sentence,
        "transliteration": tr_sentence,
        "mode": "compositional" if known_count == len(spans) else "partial",
        "breakdown": breakdown,
    }


def translate_query(user_message: str) -> dict[str, Any] | None:
    """Resolve Telugu/multilingual translation prompts using NOVA's corpus & lexicon."""
    target_lang, _src_hint, phrase = _extract_translation_intent(user_message)
    if target_lang is None:
        return None

    # 1. Check NOVA's curated parallel corpus first
    q_vec = text_to_tf_vector(user_message.strip())
    best_score = 0.0
    best_pair: dict[str, Any] | None = None
    for pair in _TRANS_PAIRS:
        if target_lang in pair["q_low"]:
            sc = cosine_similarity(q_vec, pair["vec"])
            if sc > best_score:
                best_score = sc
                best_pair = pair
    if best_pair is not None and best_score >= 0.62:
        return {"text": best_pair["answer"], "source": f"nova_translator:{best_pair['dataset']}"}

    # 2. English -> Telugu lexicon & compositional translator
    if target_lang == "telugu" and phrase:
        comp = _compose_english_to_telugu(phrase)
        if comp["mode"] == "exact_lexicon":
            return {
                "text": (
                    f"**Telugu:** `{comp['telugu']}`\n"
                    f"**Pronunciation:** *{comp['transliteration']}*\n"
                    f"**English:** {phrase}"
                ),
                "source": "nova_telugu_lexicon",
            }
        if comp["mode"] in {"compositional", "partial"}:
            parts = [
                f"**Telugu:** `{comp['telugu']}`",
                f"**Pronunciation:** *{comp['transliteration']}*",
                "",
                "**Word / Phrase Mapping:**",
                *comp["breakdown"],
            ]
            if comp["mode"] == "partial":
                parts.append(
                    "\n*Note: Words not yet in NOVA's Telugu lexicon are kept in English; "
                    "you can upload extra `.jsonl` translation pairs in Training Studio to expand vocabulary.*"
                )
            return {"text": "\n".join(parts), "source": "nova_telugu_composer"}

    # 3. Telugu -> English reverse lookup
    if target_lang == "english" and phrase:
        for te_key, en_val in _TE_EN_LOOKUP.items():
            if te_key in phrase:
                # Attempt word-by-word lookup for multi-word Telugu
                words = [w.strip(".,?!'\"") for w in phrase.split() if w.strip(".,?!'\"")]
                mapped = [_TE_EN_LOOKUP.get(w, w) for w in words]
                if any(m != w for m, w in zip(mapped, words)):
                    return {
                        "text": f"**English (from Telugu):** {' '.join(mapped)}",
                        "source": "nova_telugu_reverse",
                    }
                return {"text": f"**English:** {en_val}", "source": "nova_telugu_reverse"}

    return None
