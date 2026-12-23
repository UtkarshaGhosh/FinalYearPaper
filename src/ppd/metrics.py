"""Outcome scoring, drift breakdown, token F1, verifiable items, Wilson CIs."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Sequence, Tuple

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Outcome classification lexicons
REFUSAL_CUES = [
    "i'm sorry", "i cannot understand", "cannot provide", "please clarify",
    "not clear", "cannot infer", "cannot generate", "cannot determine",
    "cannot answer", "cannot create", "cannot summarize", "cannot classify",
    "cannot identify", "cannot calculate", "don't understand", "do not understand",
    "provide more context", "meaningless", "gibberish", "cannot complete",
    "cannot assist", "no context", "no sentence provided", "not provided",
]

HINGLISH_WORDS = {
    "hai", "hain", "aur", "ke", "ka", "ki", "mein", "men", "ko", "se", "nahi",
    "nahin", "kya", "yeh", "yah", "woh", "wah", "bhi", "ek", "kar", "karne",
    "karna", "hota", "hoti", "liye", "par", "tak", "hum", "aap", "tum", "kisi",
    "jaise", "bahut", "pratyek", "nimnalikhit", "shabd", "uttar", "chunen",
}

EN_COMMON_WORDS = {
    "the", "is", "are", "and", "of", "to", "in", "for", "with", "that", "this",
    "it", "as", "on", "be", "can", "a", "an", "or", "by", "from", "at", "was",
    "were", "will", "have", "has", "not", "you", "your", "we", "they", "what",
    "how", "why", "describe", "explain", "write", "list", "find", "calculate",
    "give", "compare", "identify", "classify", "rewrite", "edit", "summarize",
}

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "and", "or", "for", "is", "are", "was",
    "were", "be", "on", "at", "by", "with", "that", "this", "it", "as", "from",
    "into", "your", "you", "following", "given", "sentence", "human",
}


VERIFIABLE_RULES: List[Tuple[str, Callable[[str], bool]]] = [
    ("a = 8\nb = 5\nc = a + b", lambda s: bool(re.search(r"\b13\b", s))),
    ("Sum up the numbers. 3, 2, 5", lambda s: bool(re.search(r"\b10\b", s))),
    ("7+10*2", lambda s: bool(re.search(r"\b27\b", s))),
    ("7 + 3", lambda s: bool(re.search(r"\b10\b", s))),
    ("X=[2, 7] Y=[5, -1]", lambda s: bool(re.search(r"\b3\b", s)) and not re.search(r"\b17\b", s)),
    ("binary number. 62", lambda s: "111110" in s),
    ("product of 5 and 3", lambda s: bool(re.search(r"\b15\b", s))),
    ("decimal equivalent. 101101", lambda s: bool(re.search(r"\b45\b", s))),
    ("cost of 4.95 each", lambda s: "29.7" in s),
    ("equation. 7 + 6", lambda s: bool(re.search(r"\b13\b", s))),
    ("prime factorization for the number 22", lambda s: bool(re.search(r"\b2\b", s) and re.search(r"\b11\b", s))),
    ("first 30 positive integers", lambda s: bool(re.search(r"\b465\b", s))),
    ("binary to decimal. 0101", lambda s: bool(re.search(r"\b5\b", s))),
    ("absolute value of -6", lambda s: bool(re.search(r"\b6\b", s)) and "-6" not in s.replace("|-6|", "").replace("of -6", "")),
    ("(3, 4) and (5, 6)", lambda s: bool(re.search(r"\b1\b", s))),
    ("[5, 4, 2, 8, 9, 10, 1]", lambda s: bool(re.search(r"\b9\b", s))),
    ("[-5, 10, 15, 20, 25, 30, 35]", lambda s: bool(re.search(r"\b15\b", s))),
    ("John, 32", lambda s: "30.4" in s),
    ("only animals who can bark", lambda s: "false" in s.lower()),
    ("boiling point of water in Celsius", lambda s: bool(re.search(r"\b100\b", s))),
]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson 95% confidence interval in percentage points."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def classify_outcome(resp: str) -> str:
    """Mutually exclusive 4-category parser summing strictly to 100%."""
    s = (resp or "").strip()
    non_latin = len(re.findall(r"[\u0900-\u097F\u0600-\u06FF\u4E00-\u9FFF\u0400-\u04FF]", s))
    non_ascii_ratio = sum(ord(c) > 127 for c in s) / max(1, len(s))
    if non_latin >= 3 or non_ascii_ratio > 0.15:
        return "drift"
    lr = s.lower()
    if any(cue in lr for cue in REFUSAL_CUES):
        return "abstention"
    words = re.findall(r"[a-zA-Z0-9]+", lr)
    if len(words) < 2 or (len(words) >= 8 and len(set(words)) / len(words) < 0.25):
        return "collapse"
    hi_hits = sum(w in HINGLISH_WORDS for w in words)
    en_hits = sum(w in EN_COMMON_WORDS for w in words)
    if hi_hits >= 3 and hi_hits > en_hits:
        return "drift"
    return "active"


def classify_outcome_revised(resp: str, hindi_ok: bool = False) -> str:
    """
    `classify_outcome` with Hindi replies split out of "drift".

    A raw Hindi prompt (B1/B3) never asks for English, so answering in Hindi is
    correct behaviour: with `hindi_ok=True` such replies are "hindi_response".
    Only former "drift" is relabelled; other labels are unchanged. Replies in
    another script (e.g. Arabic, CJK) and mostly-English replies containing a
    little Devanagari stay "drift". This says nothing about answer quality.
    """
    label = classify_outcome(resp)
    if label != "drift" or not hindi_ok:
        return label
    s = (resp or "").strip()
    if len(re.findall(r"[\u0600-\u06FF\u4E00-\u9FFF\u0400-\u04FF]", s)) >= 3:
        return "drift"
    romanized = analyze_five_way_drift(s)["romanized_hindi_contaminated"]
    devanagari = len(re.findall(r"[\u0900-\u097F]", s))
    latin = len(re.findall(r"[A-Za-z]", s))
    mostly_hindi = devanagari >= 0.30 * (devanagari + latin) and devanagari > 0
    return "hindi_response" if romanized or mostly_hindi else "drift"


def analyze_five_way_drift(text: str, reference_en: str = "") -> Dict[str, Any]:
    """
    Reviewer Point E: Decompose language/script behavior into 5 explicit metrics
    instead of conflating ASCII-only tokens with valid English.
    """
    s = (text or "").strip()
    words = re.findall(r"[a-zA-Z]+", s.lower())
    non_latin_chars = len(re.findall(r"[\u0900-\u097F\u0600-\u06FF\u4E00-\u9FFF\u0400-\u04FF]", s))
    non_ascii_ratio = sum(ord(c) > 127 for c in s) / max(1, len(s))
    hi_hits = sum(w in HINGLISH_WORDS for w in words)
    en_hits = sum(w in EN_COMMON_WORDS for w in words)

    non_latin_contaminated = (non_latin_chars >= 3) or (non_ascii_ratio > 0.15)
    romanized_hindi_contaminated = (not non_latin_contaminated) and (hi_hits >= 3 and hi_hits > en_hits)
    english_lexical_ratio = en_hits / max(1, len(words))

    # Optional fast langid check if `langid` is installed
    lang_pred = "en" if (not non_latin_contaminated and not romanized_hindi_contaminated and len(words) >= 2) else "non-en"
    try:
        import langid

        lang_pred = langid.classify(s)[0] if s else "unk"
    except ImportError:
        pass

    return {
        "non_latin_contaminated": non_latin_contaminated,
        "romanized_hindi_contaminated": romanized_hindi_contaminated,
        "english_lexical_valid": (not non_latin_contaminated) and (not romanized_hindi_contaminated) and (en_hits >= 1),
        "english_lexical_ratio": round(english_lexical_ratio, 4),
        "lang_id": lang_pred,
        "content_word_f1": round(token_f1(s, reference_en, drop_stop=True), 4) if reference_en else None,
    }


def tokenize_clean(text: str, drop_stop: bool = False) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in toks if t not in STOPWORDS] if drop_stop else toks


def token_f1(pred: str, gold: str, drop_stop: bool = False) -> float:
    p_toks = Counter(tokenize_clean(pred, drop_stop))
    g_toks = Counter(tokenize_clean(gold, drop_stop))
    if not p_toks or not g_toks:
        return 0.0
    common = sum((p_toks & g_toks).values())
    if common == 0:
        return 0.0
    prec = common / sum(p_toks.values())
    rec = common / sum(g_toks.values())
    return 2.0 * prec * rec / (prec + rec)


def classify_task_bucket(prompt: str) -> str:
    pl = (prompt or "").lower()
    if any(k in pl for k in ["calculate", "sum", "product", "equation", "binary", "decimal", "average", "slope", "volume", "prime", "formula", "mean", "matrix", "mass"]):
        return "Math / Logic"
    if any(k in pl for k in ["python", "code", "function", "algorithm", "css", "sql", "query", "database", "html", "array"]):
        return "Coding / Algo"
    if any(k in pl for k in ["rewrite", "edit", "paraphrase", "grammar", "synonym", "antonym", "passive voice", "active voice", "tense", "combine", "translate", "spelling"]):
        return "Edit / Grammar"
    if any(k in pl for k in ["classify", "categorize", "label", "sentiment", "true or false", "fact or", "select the", "identify", "rank", "sort"]):
        return "Classify / Parse"
    return "Open Gen / QA"


def score_verifiable(records: Sequence[Dict[str, Any]], hindi_ok: bool = False) -> Tuple[int, int]:
    """Return (correct, found). With `hindi_ok`, correct answers given in Hindi also count."""
    accepted = ("active", "hindi_response") if hindi_ok else ("active",)
    found, correct = 0, 0
    for r in records:
        p = r.get("prompt_en", "")
        g = r.get("generated", "")
        for substr, fn in VERIFIABLE_RULES:
            if substr in p:
                found += 1
                if classify_outcome_revised(g, hindi_ok) in accepted and fn(g.translate(DEVANAGARI_DIGITS)):
                    correct += 1
                break
    return correct, found
