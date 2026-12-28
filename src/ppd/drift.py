"""
Language of the replies (reviewer point E), with a trained language identifier.

Every reply gets exactly one class:
  english          identified as English
  hindi            mostly Devanagari, or identified as Hindi in Devanagari
  romanized_hindi  Latin script, identified as Hindi or another South Asian language
  other_language   any other script, or Latin script identified as another language
  undetermined     fewer than MIN_WORDS words, program code, or no confident label

and four independent measures: contamination by a second script, share of known
English words, mean probability of English, and overlap with the English prompt
against a shuffled reference. These describe language, not answer quality.

GlotLID v4 is used because it has Latin-script labels for Hindi (`hin_Latn`), which
lid.176 and langid lack. Short Romanized Hindi is often labelled as a neighbouring
language, so all South Asian Latin labels are pooled: every input here is Hindi.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

from .config import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR
from .data import load_split
from .g2p import devanagari_to_roman
from .metrics import EN_COMMON_WORDS, HINGLISH_WORDS, classify_outcome_revised, token_f1, wilson_ci

GLOTLID_REPO = "cis-lmu/glotlid"
GLOTLID_FILE = "model_v4.bin"
GLOTLID_REVISION = "239893c93463dda1119e118891efe60ccf0062bf"
CLASSES = ("english", "hindi", "romanized_hindi", "other_language", "undetermined")
SOUTH_ASIAN = frozenset(
    "hin hif urd pan guj mar ben asm ory npi nep san bho mai mag awa hne raj mwr doi kas snd kok gom "
    "sin tam tel kan mal tcy bgc bns".split()
)
MIN_WORDS = 3
MIN_CONFIDENCE = 0.5
TOP_LABELS = 20
ZIPF_KNOWN = 3.0  # at least once per million words of English

Predictor = Callable[[str], Dict[str, float]]


@lru_cache(maxsize=1)
def load_glotlid() -> Predictor:
    """GlotLID v4 (781 MB, Apache-2.0 plus notices). `GLOTLID_PATH` points to a local copy."""
    import fasttext

    path = os.environ.get("GLOTLID_PATH")
    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(GLOTLID_REPO, GLOTLID_FILE, revision=GLOTLID_REVISION)
    model = fasttext.load_model(path)

    def predict(text: str) -> Dict[str, float]:
        labels, probs = model.predict(" ".join(text.split()), k=TOP_LABELS)
        return {label.replace("__label__", ""): float(p) for label, p in zip(labels, probs)}

    return predict


def script_counts(text: str) -> Counter:
    """Letters per script: latin, devanagari or other."""
    out: Counter = Counter()
    for ch in text or "":
        if "\u0900" <= ch <= "\u097f":
            out["devanagari"] += 1
        elif ch.isalpha():
            out["latin" if "LATIN" in unicodedata.name(ch, "") else "other"] += 1
    return out


def reply_language(text: str, predict: Predictor) -> Dict[str, Any]:
    """Class of one reply, plus the probabilities behind it. The dominant script decides first."""
    scripts = script_counts(text)
    letters = sum(scripts.values())
    mixed = letters > 0 and sum(n >= 3 for n in scripts.values()) > 1
    base = {"mixed_script": mixed, "p_english": 0.0, "p_romanized": 0.0, "top": None}
    if letters == 0:
        return {"class": "undetermined", **base}
    main = scripts.most_common(1)[0][0]
    if main == "devanagari":
        return {"class": "hindi", **base}
    if main == "other":
        return {"class": "other_language", **base}
    probs = predict(text)
    p_en = probs.get("eng_Latn", 0.0)
    p_rom = sum(p for lab, p in probs.items() if lab.endswith("_Latn") and lab[:3] in SOUTH_ASIAN)
    p_hindi = sum(p for lab, p in probs.items() if lab.endswith("_Deva"))
    # Another language needs one confident label of its own: summing the small leftovers
    # of many labels would call an unclear English list "other". Code (zxx) is no language.
    p_other = max((p for lab, p in probs.items() if lab != "eng_Latn" and lab[:3] not in SOUTH_ASIAN | {"zxx"}), default=0.0)
    base.update(p_english=round(p_en, 4), p_romanized=round(p_rom, 4), top=max(probs, key=probs.get) if probs else None)
    best, label = max((p_en, "english"), (p_rom, "romanized_hindi"), (p_hindi, "hindi"), (p_other, "other_language"))
    if len(re.findall(r"[^\W\d_]{2,}", text)) < MIN_WORDS or best < MIN_CONFIDENCE:
        label = "undetermined"
    return {"class": label, **base}


def known_english_share(text: str) -> float:
    """
    Share of Latin-script words that are ordinary English words (wordfreq, Zipf >= 3).
    wordfreq's English list contains common Hinglish words, so those are not counted.
    """
    from wordfreq import zipf_frequency

    words = re.findall(r"[a-z]+(?:'[a-z]+)?", (text or "").lower())
    hinglish = HINGLISH_WORDS - EN_COMMON_WORDS - {"men", "par"}
    return sum(w not in hinglish and zipf_frequency(w, "en") >= ZIPF_KNOWN for w in words) / len(words) if words else 0.0


def drift_report(records: Sequence[Dict[str, Any]], predict: Predictor, lexical: bool = True) -> Dict[str, Any]:
    texts = [r["generated"] or "" for r in records]
    found = [reply_language(t, predict) for t in texts]
    n = len(records)
    counts = Counter(f["class"] for f in found)
    old = [classify_outcome_revised(t, True) for t in texts]
    golds = [r.get("prompt_en") or "" for r in records]
    latin = [f for f in found if f["top"]]
    report: Dict[str, Any] = {
        "n": n,
        "pct": {c: round(100 * counts[c] / n, 1) for c in CLASSES},
        "ci95": {c: [round(x, 1) for x in wilson_ci(counts[c], n)] for c in CLASSES},
        "mixed_script_pct": round(100 * sum(f["mixed_script"] for f in found) / n, 1),
        "mean_p_english_latin_replies": round(float(np.mean([f["p_english"] for f in latin])), 3) if latin else None,
        "counted_active_but_not_english": dict(Counter(f["class"] for f, o in zip(found, old) if o == "active" and f["class"] != "english")),
        "top_other_labels": Counter(f["top"] for f in found if f["class"] == "other_language").most_common(5),
    }
    if lexical:
        shares = [known_english_share(t) for t, f in zip(texts, found) if f["top"]]
        report["known_english_words_pct"] = round(100 * float(np.mean(shares)), 1) if shares else None
    if n > 1 and all(golds):
        # Rotations pair every reply with prompts it does not belong to.
        shifts = [s for s in (1, 7, 31, 101, 211) if s < n]
        report["prompt_overlap_f1"] = {
            "matched": round(100 * float(np.mean([token_f1(t, g, True) for t, g in zip(texts, golds)])), 1),
            "shuffled": round(100 * float(np.mean([
                token_f1(t, golds[(i + s) % n], True) for s in shifts for i, t in enumerate(texts)
            ])), 1),
        }
    return report


def validate_on_known_text(predict: Predictor, data_dir: str = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """The identifier on val_500 text whose language is known. Nothing is tuned on the result."""
    prompts = [r["prompts"] for r in load_split(os.path.join(data_dir, "val_500.json"))]
    known = {
        "english": [p["en"] for p in prompts],
        "hindi": [p["hi_native"] for p in prompts],
        "romanized_hindi": [devanagari_to_roman(p["hi_native"]) for p in prompts],
    }
    out = {}
    for truth, texts in known.items():
        counts = Counter(reply_language(t, predict)["class"] for t in texts)
        out[truth] = {"n": len(texts), "recall_pct": round(100 * counts[truth] / len(texts), 1), "classes": dict(counts)}
    return out


def run_drift_report(paths: Sequence[str], out_path: str, data_dir: str = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; choose another --out")
    predict = load_glotlid()
    report = {
        "identifier": f"{GLOTLID_REPO}/{GLOTLID_FILE}@{GLOTLID_REVISION[:12]}",
        "rules": {"min_words": MIN_WORDS, "min_confidence": MIN_CONFIDENCE, "zipf_known": ZIPF_KNOWN},
        "validation_val_500": validate_on_known_text(predict, data_dir),
        "logs": {},
    }
    for truth, v in report["validation_val_500"].items():
        print(f"known {truth:<16} recall {v['recall_pct']:5.1f}%  {v['classes']}")
    print(f"{'log':<62} " + " ".join(f"{c[:9]:>9}" for c in CLASSES))
    for path in paths:
        r = drift_report(load_split(path), predict)
        report["logs"][os.path.relpath(path, DEFAULT_RESULTS_DIR).replace(os.sep, "/")] = r
        print(f"{path[-62:]:<62} " + " ".join(f"{r['pct'][c]:9.1f}" for c in CLASSES))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"Saved {out_path}")
    return report
