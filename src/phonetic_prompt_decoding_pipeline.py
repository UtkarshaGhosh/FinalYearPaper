script_content = r'''#!/usr/bin/env python3
"""
================================================================================
Masked Phonetic-to-Lexical Prompt Decoding on Micro-Compute
================================================================================
All-in-one, sectioned research pipeline for GitHub & reproducible experiments.

Paper:
    "Masked Phonetic-to-Lexical Prompt Decoding on Micro-Compute:
     A Diagnostic Study of Token Fertility and Hubness in Frozen Multilingual LLMs"

Sections:
    SECTION 0 : Configuration, Constants & Reproducibility Helpers
    SECTION 1 : Deterministic Devanagari G2P (IPA) & Romanization (ITRANS)
    SECTION 2 : Dataset Loading, Split Overlap Audit & Natural Hindi Curation
    SECTION 3 : Model Architecture (CrossAttentivePhoneticAdapter), Masking & CTC
    SECTION 4 : Zero-LLM-Backprop Training (CE, IDF-Weighted CE, InfoNCE)
    SECTION 5 : Unified Baselines (B1-B4) & Adapter Inference (Embedding Sandwich)
    SECTION 6 : Evaluation, 5-Way Drift Breakdown, Fidelity, Verifiable & Wilson CI
    SECTION 7 : Mathematical Hubness Diagnostics (Radovanovic S_Nk, k in {1,5,10})
    SECTION 8 : Publication Figure Generator (300-DPI fig2_outcomes.png)
    SECTION 9 : Unified Command-Line Interface (argparse)

Quick Usage:
    python phonetic_prompt_decoding_pipeline.py self-test
    python phonetic_prompt_decoding_pipeline.py reproduce
    python phonetic_prompt_decoding_pipeline.py fertility
    python phonetic_prompt_decoding_pipeline.py curate-natural
    python phonetic_prompt_decoding_pipeline.py train --loss ce --seed 42
    python phonetic_prompt_decoding_pipeline.py train --loss idf_ce --seed 42
    python phonetic_prompt_decoding_pipeline.py train --loss infonce --seed 42
    python phonetic_prompt_decoding_pipeline.py baselines
    python phonetic_prompt_decoding_pipeline.py eval-adapter --checkpoint direct_aligned_ipa_adapter.pth
================================================================================
"""

from __future__ import annotations

# ==============================================================================
# SECTION 0: CONFIGURATION, IMPORTS & REPRODUCIBILITY HELPERS
# ==============================================================================
import argparse
import csv
import inspect
import json
import math
import os
import random
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Heavy ML/plotting dependencies are imported lazily inside functions where
# needed so that `self-test` and lightweight JSON/CSV commands work anywhere.

DEFAULT_DATA_DIR = "data"
DEFAULT_RESULTS_DIR = "results"
DEFAULT_FIG_PATH = os.path.join("paper", "Images", "fig2_outcomes.png")

QWEN_MODEL_NAME = "Qwen/Qwen1.5-4B-Chat"
MBERT_MODEL_NAME = "bert-base-multilingual-cased"
OPUS_MT_MODEL_NAME = "Helsinki-NLP/opus-mt-hi-en"

# Verified reference constants from the matched N=500 benchmark
QWEN_VOCAB_SIZE = 151_936
QWEN_EMBED_DIM = 2560
MBERT_HIDDEN_DIM = 768
DEFAULT_MAX_IPA_LEN = 96
DEFAULT_NUM_SLOTS = 36
DEFAULT_MAX_INJECTED = 24
DEFAULT_TAU = 20.0
DEFAULT_PAD_WEIGHT = 0.05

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


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Return CUDA device if available, else CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pretrained_with_dtype(model_cls, model_name: str, fp16: bool = True, **kwargs):
    """Load HF models cleanly across Transformers v4 (`torch_dtype`) and v5+ (`dtype`)."""
    import torch

    if fp16:
        sig = inspect.signature(model_cls.from_pretrained)
        if "dtype" in sig.parameters:
            kwargs["dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = torch.float16
    return model_cls.from_pretrained(model_name, **kwargs)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def devanagari_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    dev = sum("\u0900" <= c <= "\u097F" for c in letters)
    return dev / len(letters)


# ==============================================================================
# SECTION 1: DETERMINISTIC DEVANAGARI G2P (IPA) & ROMANIZATION (ITRANS)
# ==============================================================================
IPA_INDEP_VOWELS = {
    "अ": "ə", "आ": "ɑː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː",
    "ऋ": "rɪ", "ए": "eː", "ऐ": "ɛː", "ओ": "oː", "औ": "ɔː",
    "ऑ": "ɒ", "ऍ": "ɛ",
}
IPA_MATRAS = {
    "ा": "ɑː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː", "ृ": "rɪ",
    "े": "eː", "ै": "ɛː", "ो": "oː", "ौ": "ɔː", "ॉ": "ɒ", "ॅ": "ɛ",
}
IPA_CONSONANTS = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
    "य": "j", "र": "r", "ल": "l", "व": "ʋ", "श": "ʃ", "ष": "ʂ",
    "स": "s", "ह": "ɦ",
    "क़": "q", "ख़": "x", "ग़": "ɣ", "ज़": "z", "ड़": "ɽ", "ढ़": "ɽʱ",
    "फ़": "f", "ळ": "ɭ",
}
IPA_MISC = {
    "ं": "n", "ँ": "̃", "ः": "h", "।": ".", "॥": ".",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

ITRANS_INDEP_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
ITRANS_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
ITRANS_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh",
    "फ़": "f", "ळ": "l",
}
ITRANS_MISC = {
    "ं": "n", "ँ": "n", "ः": "h", "।": ".", "॥": ".",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}


def _convert_devanagari(
    text: str,
    vowels: Dict[str, str],
    matras: Dict[str, str],
    consonants: Dict[str, str],
    misc: Dict[str, str],
    schwa: str,
) -> str:
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Handle nukta consonant ligatures (e.g., क + \u093c)
        if i + 1 < n and text[i + 1] == "\u093c" and (ch + "\u093c") in consonants:
            ch = ch + "\u093c"
            i += 1

        if ch in consonants:
            base = consonants[ch]
            if i + 1 < n and text[i + 1] == "\u094d":  # virama / halant
                out.append(base)
                i += 2
                continue
            elif i + 1 < n and text[i + 1] in matras:
                out.append(base + matras[text[i + 1]])
                i += 2
                continue
            else:
                # Word-final schwa deletion
                end_of_word = (i + 1 == n) or not ("\u0900" <= text[i + 1] <= "\u097F")
                out.append(base if end_of_word else base + schwa)
        elif ch in vowels:
            out.append(vowels[ch])
        elif ch in misc:
            out.append(misc[ch])
        elif ch != "\u094d":
            out.append(ch)
        i += 1
    return "".join(out)


def devanagari_to_ipa(text: str) -> str:
    """Rule-based deterministic Devanagari -> IPA G2P converter."""
    return _convert_devanagari(
        text, IPA_INDEP_VOWELS, IPA_MATRAS, IPA_CONSONANTS, IPA_MISC, schwa="ə"
    )


def devanagari_to_roman(text: str) -> str:
    """Rule-based deterministic Devanagari -> ITRANS-style Romanized Hindi."""
    return _convert_devanagari(
        text, ITRANS_INDEP_VOWELS, ITRANS_MATRAS, ITRANS_CONSONANTS, ITRANS_MISC, schwa="a"
    )


# ==============================================================================
# SECTION 2: DATASET LOADING, SPLIT DEDUP AUDIT & NATURAL HINDI CURATION
# ==============================================================================
def load_split(path: str) -> List[Dict[str, Any]]:
    """Load JSON split supporting standard list-of-dicts schema (`item['prompts']`)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list):
                return val
    return data


def get_prompt_fields(item: Dict[str, Any]) -> Tuple[str, str, str]:
    """Extract (en, hi_native, hi_ipa) gracefully across dataset schemas."""
    p = item.get("prompts", item)
    en = p.get("en", p.get("prompt_en", ""))
    hi_native = p.get("hi_native", p.get("hi", ""))
    hi_ipa = p.get("hi_ipa", "") or (devanagari_to_ipa(hi_native) if hi_native else "")
    return en, hi_native, hi_ipa


def audit_split_overlaps(data_dir: str = DEFAULT_DATA_DIR, extra_files: Sequence[str] = ()) -> None:
    """Audit internal duplicates and cross-split overlaps (Reviewer Point A #6)."""
    print("\n" + "=" * 76)
    print("DEDUPLICATION & CROSS-SPLIT OVERLAP AUDIT")
    print("=" * 76)
    splits: Dict[str, Tuple[int, set, set]] = {}
    for fname in ["train_4k.json", "val_500.json", "test_500.json", *extra_files]:
        path = fname if os.path.exists(fname) else os.path.join(data_dir, fname)
        if not os.path.exists(path):
            continue
        rows = load_split(path)
        en_set, hi_set = set(), set()
        for r in rows:
            en, hi, _ = get_prompt_fields(r)
            if en:
                en_set.add(normalize_ws(en))
            if hi:
                hi_set.add(normalize_ws(hi))
        tag = os.path.basename(path)
        splits[tag] = (len(rows), en_set, hi_set)
        print(f"{tag:<32} | Rows: {len(rows):4d} | Unique EN: {len(en_set):4d} | Unique HI: {len(hi_set):4d}")

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            en_ov = len(splits[n1][1] & splits[n2][1])
            hi_ov = len(splits[n1][2] & splits[n2][2])
            print(f"Overlap {n1} vs {n2}: EN={en_ov}, HI={hi_ov}")


def curate_natural_hindi(data_dir: str = DEFAULT_DATA_DIR, n_aya: int = 200, seed: int = 42) -> None:
    """
    Essential 1: Curate real human-written Hindi (CohereLabs/aya_dataset) and
    human-post-edited parallel Hindi-English (CohereLabs/aya_evaluation_suite).
    """
    from datasets import get_dataset_config_names, load_dataset

    os.makedirs(data_dir, exist_ok=True)

    # Track 1: Pure Native Human-Written Hindi (CohereLabs/aya_dataset)
    print("Streaming CohereLabs/aya_dataset (hin, original-annotations)...")
    aya_stream = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True)
    candidates, seen = [], set()
    for row in aya_stream:
        if row.get("language_code") != "hin":
            continue
        ann_type = str(row.get("annotation_type", "")).lower()
        if ann_type and "original" not in ann_type:
            continue
        inp = (row.get("inputs") or "").strip()
        words = inp.split()
        if not (5 <= len(words) <= 45) or devanagari_ratio(inp) < 0.70:
            continue
        norm = normalize_ws(inp)
        if norm in seen:
            continue
        seen.add(norm)
        candidates.append({
            "id": f"aya_hi_{len(candidates):04d}",
            "source": "CohereLabs/aya_dataset (hin, original-annotations)",
            "prompts": {
                "en": "",
                "hi_native": inp,
                "hi_ipa": devanagari_to_ipa(inp),
            },
            "reference_response_hi": (row.get("targets") or "").strip(),
            "word_count": len(words),
        })
        if len(candidates) >= max(600, n_aya * 3):
            break

    rng = np.random.default_rng(seed)
    if len(candidates) > n_aya:
        idxs = sorted(rng.choice(len(candidates), size=n_aya, replace=False).tolist())
        aya_selected = [candidates[i] for i in idxs]
    else:
        aya_selected = candidates

    aya_out = os.path.join(data_dir, f"natural_hindi_aya_{len(aya_selected)}.json")
    with open(aya_out, "w", encoding="utf-8") as f:
        json.dump(aya_selected, f, ensure_ascii=False, indent=2)
    print(f"Saved {aya_out} (N = {len(aya_selected)})")

    # Export expert-review CSV
    csv_out = os.path.join(data_dir, "natural_hindi_for_expert_review.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "hi_native", "hi_ipa", "word_count", "naturalness_1_to_5", "domain_tag", "expert_notes"])
        for x in aya_selected:
            w.writerow([x["id"], x["prompts"]["hi_native"], x["prompts"]["hi_ipa"], x["word_count"], "", "", ""])
    print(f"Saved {csv_out}")

    # Track 2: Human-Edited Parallel Hindi-English (CohereLabs/aya_evaluation_suite)
    configs = get_dataset_config_names("CohereLabs/aya_evaluation_suite")
    print("Detected aya_evaluation_suite configs:", configs)
    dolly_hi: List[Dict[str, Any]] = []
    try:
        cfg_edit = [c for c in configs if "human_edited" in c or "human-edited" in c][0]
        cfg_mt = [c for c in configs if "machine_translated" in c or "machine-translated" in c][0]
        ds_edit = load_dataset("CohereLabs/aya_evaluation_suite", cfg_edit, split="test")
        ds_mt = load_dataset("CohereLabs/aya_evaluation_suite", cfg_mt, split="test")

        en_by_sid = {
            r["source_id"]: (r.get("inputs") or "").strip()
            for r in ds_mt if r.get("language") == "eng"
        }
        for r in ds_edit:
            if r.get("language") == "hin":
                sid = r.get("source_id")
                hi_txt = (r.get("inputs") or "").strip()
                en_txt = en_by_sid.get(sid, "")
                if hi_txt and en_txt:
                    dolly_hi.append({
                        "id": f"aya_dolly_hi_{r.get('id', len(dolly_hi))}",
                        "source_id": sid,
                        "source": f"CohereLabs/aya_evaluation_suite ({cfg_edit}, hin)",
                        "prompts": {
                            "en": en_txt,
                            "hi_native": hi_txt,
                            "hi_ipa": devanagari_to_ipa(hi_txt),
                        },
                    })
    except Exception as exc:
        print(f"[Warning] Could not assemble dolly_human_edited: {exc}")

    dolly_out = os.path.join(data_dir, f"human_edited_dolly_hi_{len(dolly_hi)}.json")
    with open(dolly_out, "w", encoding="utf-8") as f:
        json.dump(dolly_hi, f, ensure_ascii=False, indent=2)
    print(f"Saved {dolly_out} (N = {len(dolly_hi)})")

    audit_split_overlaps(data_dir, extra_files=[aya_out, dolly_out])


# ==============================================================================
# SECTION 3: MODEL ARCHITECTURE, ASCII CODEBOOK MASK & CTC DEDUPLICATION
# ==============================================================================
def build_ascii_codebook_mask(qwen_tokenizer, vocab_size: int):
    """
    Build a principled, zero-leakage binary English ASCII mask M in {0,1}^{|V|}.
    Permits clean ASCII alphanumeric/punctuation tokens; excludes CJK, Arabic,
    Devanagari, control tokens, and special ChatML tokens.
    """
    import torch

    mask = torch.zeros(vocab_size, dtype=torch.bool)
    special_ids = set(getattr(qwen_tokenizer, "all_special_ids", []))
    valid_re = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"()\-/+*=_%]+$")

    limit = min(vocab_size, len(qwen_tokenizer))
    for tid in range(limit):
        if tid in special_ids:
            continue
        piece = qwen_tokenizer.decode([tid], skip_special_tokens=False)
        if piece and valid_re.match(piece) and piece.strip() != "":
            mask[tid] = True
    return mask


def ctc_deduplicate_ids(
    token_ids: Sequence[int],
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_INJECTED,
) -> List[int]:
    """
    CTC-style consecutive duplicate collapse (y_t != y_{t-1}) with optional
    pad/EOS stripping and truncation to `max_tokens`.
    """
    deduped: List[int] = []
    prev = None
    skip_ids = {x for x in (pad_token_id, eos_token_id) if x is not None}
    for tid in token_ids:
        tid_int = int(tid)
        if tid_int in skip_ids:
            prev = tid_int
            continue
        if tid_int != prev:
            deduped.append(tid_int)
            prev = tid_int
        if len(deduped) >= max_tokens:
            break
    return deduped


def build_adapter_model(
    num_slots: int = DEFAULT_NUM_SLOTS,
    qwen_dim: int = QWEN_EMBED_DIM,
    unfreeze_last_k_layers: int = 2,
    use_cross_attention: bool = True,
    use_l2_norm: bool = True,
    mbert_name: str = MBERT_MODEL_NAME,
):
    """Factory returning an instantiated `CrossAttentivePhoneticAdapter`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class CrossAttentivePhoneticAdapter(nn.Module):
        """
        Non-Autoregressive (NAR) Phonetic-to-Lexical Prompt Decoder.
        Encodes IPA via partially frozen mBERT, resamples to `num_slots` via
        linear interpolation prior + learnable slot queries + 8-head cross-attention,
        and projects into Qwen's 2560-D native embedding space.
        """

        def __init__(self) -> None:
            super().__init__()
            self.num_slots = num_slots
            self.use_cross_attention = use_cross_attention
            self.use_l2_norm = use_l2_norm

            self.encoder = AutoModel.from_pretrained(mbert_name)
            hidden_dim = self.encoder.config.hidden_size  # 768

            # Freeze all mBERT parameters, then selectively unfreeze last K encoder layers
            for param in self.encoder.parameters():
                param.requires_grad = False
            if unfreeze_last_k_layers > 0:
                total_layers = len(self.encoder.encoder.layer)
                for layer_idx in range(total_layers - unfreeze_last_k_layers, total_layers):
                    for param in self.encoder.encoder.layer[layer_idx].parameters():
                        param.requires_grad = True

            self.slot_queries = nn.Parameter(torch.randn(1, num_slots, hidden_dim) * 0.02)

            if use_cross_attention:
                self.resampler = nn.TransformerDecoderLayer(
                    d_model=hidden_dim,
                    nhead=8,
                    dim_feedforward=hidden_dim * 4,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
            else:
                self.resampler = None

            self.projector = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 1024),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(1024, qwen_dim),
            )

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            # Monotonic positional prior via linear interpolation (B, L_ipa, 768) -> (B, num_slots, 768)
            prior = F.interpolate(
                enc_out.transpose(1, 2), size=self.num_slots, mode="linear", align_corners=False
            ).transpose(1, 2)
            queries = prior + self.slot_queries.expand(enc_out.size(0), -1, -1)

            if self.resampler is not None:
                key_padding_mask = attention_mask == 0
                resampled = self.resampler(
                    tgt=queries,
                    memory=enc_out,
                    memory_key_padding_mask=key_padding_mask,
                )
            else:
                resampled = queries

            projected = self.projector(resampled)
            if self.use_l2_norm:
                projected = F.normalize(projected, p=2, dim=-1)
            return projected

    return CrossAttentivePhoneticAdapter()


# ==============================================================================
# SECTION 4: ZERO-LLM-BACKPROP TRAINING (CE, IDF-WEIGHTED CE, & INFONCE)
# ==============================================================================
def compute_train_idf_weights(
    train_rows: List[Dict[str, Any]],
    qwen_tokenizer,
    vocab_size: int,
    pad_token_id: int,
    pad_weight: float = DEFAULT_PAD_WEIGHT,
    max_slots: int = DEFAULT_NUM_SLOTS,
):
    """
    Compute Inverse Document Frequency (IDF) class weights strictly on train_4k
    to suppress high-frequency function-word hubs (' the', ' of', 'Human').
    """
    import torch

    doc_freq = np.zeros(vocab_size, dtype=np.float64)
    n_docs = len(train_rows)
    for row in train_rows:
        en, _, _ = get_prompt_fields(row)
        tids = set(qwen_tokenizer.encode(en, add_special_tokens=False)[:max_slots])
        for tid in tids:
            if 0 <= tid < vocab_size:
                doc_freq[tid] += 1.0

    # Smooth IDF normalized around mean ~ 1.0 over observed tokens
    idf = np.log((n_docs + 1.0) / (doc_freq + 1.0)) + 1.0
    observed = doc_freq > 0
    if observed.any():
        idf = idf / idf[observed].mean()
    weights = torch.tensor(idf, dtype=torch.float32)
    weights[pad_token_id] = pad_weight
    return weights


def train_adapter(
    data_dir: str = DEFAULT_DATA_DIR,
    save_path: str = "direct_aligned_ipa_adapter.pth",
    loss_type: str = "ce",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 4e-4,
    weight_decay: float = 0.01,
    tau: float = DEFAULT_TAU,
    num_slots: int = DEFAULT_NUM_SLOTS,
    unfreeze_layers: int = 2,
    use_cross_attention: bool = True,
    use_l2_norm: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train CrossAttentivePhoneticAdapter directly against Qwen's frozen,
    normalized input embedding matrix (zero backpropagation through Qwen's
    32 transformer layers). Supports:
      - `ce`      : uniform active-token cross-entropy (w_pad = 0.05)
      - `idf_ce`  : train-only IDF-weighted cross-entropy (Essential 2)
      - `infonce` : contrastive InfoNCE over ASCII codebook / in-batch targets (Essential 2)
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(seed)
    device = get_device()

    train_rows = load_split(os.path.join(data_dir, "train_4k.json"))
    val_rows = load_split(os.path.join(data_dir, "val_500.json"))

    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    pad_id = qwen_tok.pad_token_id

    # Extract Qwen's frozen input embedding matrix and free the 4B transformer immediately
    print(f"Extracting frozen embedding matrix from {QWEN_MODEL_NAME}...")
    qwen_tmp = load_pretrained_with_dtype(
        AutoModelForCausalLM, QWEN_MODEL_NAME, fp16=True, device_map="cpu"
    )
    qwen_emb = qwen_tmp.get_input_embeddings().weight.detach().float().clone()
    vocab_size, qwen_dim = qwen_emb.shape
    del qwen_tmp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    norm_emb = F.normalize(qwen_emb, p=2, dim=-1).to(device)  # (|V|, 2560)
    ascii_mask = build_ascii_codebook_mask(qwen_tok, vocab_size).to(device)

    class ParallelIPADataset(Dataset):
        def __init__(self, rows: List[Dict[str, Any]]) -> None:
            self.items = [get_prompt_fields(r) for r in rows]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Tuple[str, str]:
            en, _, ipa = self.items[idx]
            return ipa, en

    def collate_fn(batch: List[Tuple[str, str]]):
        ipas, ens = zip(*batch)
        enc = mbert_tok(
            list(ipas),
            padding="max_length",
            truncation=True,
            max_length=DEFAULT_MAX_IPA_LEN,
            return_tensors="pt",
        )
        targets = torch.full((len(ens), num_slots), pad_id, dtype=torch.long)
        for i, text in enumerate(ens):
            ids = qwen_tok.encode(text, add_special_tokens=False)[:num_slots]
            if ids:
                targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return enc["input_ids"], enc["attention_mask"], targets

    train_loader = DataLoader(ParallelIPADataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(ParallelIPADataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    adapter = build_adapter_model(
        num_slots=num_slots,
        qwen_dim=qwen_dim,
        unfreeze_last_k_layers=unfreeze_layers,
        use_cross_attention=use_cross_attention,
        use_l2_norm=use_l2_norm,
    ).to(device)

    trainable_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in adapter.parameters())
    print(f"Adapter params -> Trainable: {trainable_params/1e6:.2f}M / Total: {total_params/1e6:.2f}M")

    # Configure class weights
    if loss_type == "idf_ce":
        class_weights = compute_train_idf_weights(
            train_rows, qwen_tok, vocab_size, pad_id, DEFAULT_PAD_WEIGHT, num_slots
        ).to(device)
    else:
        class_weights = torch.ones(vocab_size, dtype=torch.float32, device=device)
        class_weights[pad_id] = DEFAULT_PAD_WEIGHT

    optimizer = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        adapter.train()
        tr_loss = 0.0
        for input_ids, attn_mask, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [{loss_type}]", leave=False):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                h = adapter(input_ids, attn_mask)  # (B, S, D)
                h_norm = F.normalize(h, p=2, dim=-1) if use_l2_norm else h

                if loss_type in ("ce", "idf_ce"):
                    logits = tau * torch.matmul(h_norm.float(), norm_emb.t())  # (B, S, |V|)
                    loss = F.cross_entropy(
                        logits.view(-1, vocab_size),
                        targets.view(-1),
                        weight=class_weights,
                    )
                elif loss_type == "infonce":
                    # Contrastive InfoNCE over non-padding slots against positive + sampled ASCII negatives
                    flat_h = h_norm.float().view(-1, qwen_dim)
                    flat_y = targets.view(-1)
                    active = flat_y != pad_id
                    if active.sum() == 0:
                        continue
                    q_vec = flat_h[active]
                    pos_ids = flat_y[active]
                    pos_emb = norm_emb[pos_ids]  # (N_act, D)

                    # Combine in-batch unique target tokens + 2048 random ASCII negatives
                    ascii_ids = torch.nonzero(ascii_mask, as_tuple=False).squeeze(-1)
                    neg_idx = ascii_ids[torch.randint(0, ascii_ids.numel(), (2048,), device=device)]
                    cand_ids = torch.unique(torch.cat([pos_ids, neg_idx]))
                    cand_emb = norm_emb[cand_ids]  # (C, D)

                    sim = tau * torch.matmul(q_vec, cand_emb.t())  # (N_act, C)
                    # Map each pos_id to its column index in cand_ids
                    pos_col = torch.searchsorted(cand_ids, pos_ids)
                    loss = F.cross_entropy(sim, pos_col)
                else:
                    raise ValueError(f"Unsupported loss_type: {loss_type}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())

        tr_loss /= max(1, len(train_loader))

        # Validation pass
        adapter.eval()
        val_loss = 0.0
        with torch.no_grad():
            for input_ids, attn_mask, targets in val_loader:
                input_ids, attn_mask, targets = input_ids.to(device), attn_mask.to(device), targets.to(device)
                h = adapter(input_ids, attn_mask)
                h_norm = F.normalize(h, p=2, dim=-1) if use_l2_norm else h
                logits = tau * torch.matmul(h_norm.float(), norm_emb.t())
                v_loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), weight=class_weights)
                val_loss += float(v_loss.item())
        val_loss /= max(1, len(val_loader))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
        print(f"Epoch {epoch:02d}/{epochs} | train_loss: {tr_loss:.4f} | val_loss: {val_loss:.4f}")

    elapsed_min = (time.time() - t_start) / 60.0
    peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0

    ckpt = {
        "state_dict": adapter.state_dict(),
        "config": {
            "loss_type": loss_type,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "tau": tau,
            "num_slots": num_slots,
            "unfreeze_layers": unfreeze_layers,
            "use_cross_attention": use_cross_attention,
            "use_l2_norm": use_l2_norm,
            "seed": seed,
            "trainable_params": trainable_params,
            "elapsed_min": round(elapsed_min, 2),
            "peak_vram_gb": round(peak_gb, 2),
        },
        "history": history,
    }
    torch.save(ckpt, save_path)
    print(f"Saved checkpoint -> {save_path} ({elapsed_min:.2f} min | Peak VRAM: {peak_gb:.2f} GB)")
    return ckpt["config"]


# ==============================================================================
# SECTION 5: UNIFIED BASELINES (B1-B4) & ADAPTER INFERENCE (EMBEDDING SANDWICH)
# ==============================================================================
def run_unified_baselines(
    dataset_path: str = os.path.join(DEFAULT_DATA_DIR, "test_500.json"),
    results_dir: str = DEFAULT_RESULTS_DIR,
    batch_size: int = 8,
) -> None:
    """
    Evaluate B1 (Devanagari), B2 (Raw IPA), B3 (Romanized ITRANS), and
    B4 (OpusMT Translate-Test) on the exact same split with latency & VRAM logs.
    """
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, MarianMTModel, MarianTokenizer

    os.makedirs(results_dir, exist_ok=True)
    device = get_device()
    rows = load_split(dataset_path)

    en_list, hi_list, ipa_list = [], [], []
    for r in rows:
        en, hi, ipa = get_prompt_fields(r)
        en_list.append(en)
        hi_list.append(hi)
        ipa_list.append(ipa)

    roman_list = [devanagari_to_roman(s) for s in hi_list]

    # Translate-Test via OpusMT (76M)
    print(f"Translating {len(hi_list)} prompts with {OPUS_MT_MODEL_NAME}...")
    mt_tok = MarianTokenizer.from_pretrained(OPUS_MT_MODEL_NAME)
    mt_model = MarianMTModel.from_pretrained(OPUS_MT_MODEL_NAME).to(device).eval()
    t0 = time.time()
    mt_en_list: List[str] = []
    with torch.no_grad():
        for i in tqdm(range(0, len(hi_list), 32), desc="OpusMT hi->en"):
            enc = mt_tok(hi_list[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            gen = mt_model.generate(**enc, max_new_tokens=96)
            mt_en_list.extend(mt_tok.batch_decode(gen, skip_special_tokens=True))
    mt_ms = (time.time() - t0) / max(1, len(hi_list)) * 1000.0
    print(f"OpusMT latency: {mt_ms:.1f} ms/prompt")
    del mt_model, mt_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen Qwen1.5-4B-Chat
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    qwen_tok.padding_side = "left"
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen = load_pretrained_with_dtype(
        AutoModelForCausalLM, QWEN_MODEL_NAME, fp16=True, device_map="auto"
    ).eval()

    def _run_batch(prompts: List[str], tag: str, extra_ms_per_prompt: float = 0.0) -> None:
        outs: List[str] = []
        formatted = [
            qwen_tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
        t_start = time.time()
        with torch.no_grad():
            for i in tqdm(range(0, len(formatted), batch_size), desc=tag):
                enc = qwen_tok(
                    formatted[i : i + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                ).to(qwen.device)
                gen = qwen.generate(
                    **enc,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=qwen_tok.pad_token_id,
                )
                new_toks = gen[:, enc["input_ids"].shape[1] :]
                outs.extend(qwen_tok.batch_decode(new_toks, skip_special_tokens=True))
        qwen_ms = (time.time() - t_start) / max(1, len(prompts)) * 1000.0

        records = [
            {
                "prompt_en": en_list[i],
                "input": prompts[i],
                "generated": outs[i],
                "outcome": classify_outcome(outs[i]),
                "latency_ms_total": round(qwen_ms + extra_ms_per_prompt, 2),
            }
            for i in range(len(prompts))
        ]
        out_path = os.path.join(results_dir, f"unified_{len(prompts)}_{tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f"Saved {out_path} | Total latency: {qwen_ms + extra_ms_per_prompt:.1f} ms/prompt")

    _run_batch(hi_list, "b1_devanagari")
    _run_batch(ipa_list, "b2_raw_ipa")
    _run_batch(roman_list, "b3_romanized")
    _run_batch(mt_en_list, "b4_translate_test", extra_ms_per_prompt=mt_ms)


def evaluate_adapter_checkpoint(
    checkpoint_path: str,
    dataset_path: str = os.path.join(DEFAULT_DATA_DIR, "test_500.json"),
    out_path: str = os.path.join(DEFAULT_RESULTS_DIR, "test_results_direct_aligned.json"),
    use_mask: bool = True,
    use_ctc: bool = True,
    max_injected: int = DEFAULT_MAX_INJECTED,
) -> None:
    """
    Evaluate a trained CrossAttentivePhoneticAdapter via ChatML Embedding Sandwich
    with end-to-end latency profiling (mBERT + adapter + Qwen decoder).
    """
    import torch
    import torch.nn.functional as F
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    rows = load_split(dataset_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    qwen = load_pretrained_with_dtype(
        AutoModelForCausalLM, QWEN_MODEL_NAME, fp16=True, device_map="auto"
    ).eval()
    emb_layer = qwen.get_input_embeddings()
    norm_emb = F.normalize(emb_layer.weight.detach().float(), p=2, dim=-1).to(device)
    vocab_size, qwen_dim = norm_emb.shape

    adapter = build_adapter_model(
        num_slots=cfg.get("num_slots", DEFAULT_NUM_SLOTS),
        qwen_dim=qwen_dim,
        unfreeze_last_k_layers=cfg.get("unfreeze_layers", 2),
        use_cross_attention=cfg.get("use_cross_attention", True),
        use_l2_norm=cfg.get("use_l2_norm", True),
    ).to(device)
    adapter.load_state_dict(state_dict, strict=False)
    adapter.eval()

    ascii_mask = build_ascii_codebook_mask(qwen_tok, vocab_size).to(device)

    # Precompute frozen ChatML prefix and suffix embeddings ("Embedding Sandwich")
    prefix_text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    suffix_text = "<|im_end|>\n<|im_start|>assistant\n"
    prefix_ids = qwen_tok.encode(prefix_text, add_special_tokens=False, return_tensors="pt").to(qwen.device)
    suffix_ids = qwen_tok.encode(suffix_text, add_special_tokens=False, return_tensors="pt").to(qwen.device)
    with torch.no_grad():
        prefix_emb = emb_layer(prefix_ids)
        suffix_emb = emb_layer(suffix_ids)

    records: List[Dict[str, Any]] = []
    enc_times, dec_times = [], []

    with torch.no_grad():
        for r in tqdm(rows, desc="Evaluating Adapter"):
            en, _, ipa = get_prompt_fields(r)

            t0 = time.time()
            enc = mbert_tok(
                [ipa], padding="max_length", truncation=True, max_length=DEFAULT_MAX_IPA_LEN, return_tensors="pt"
            ).to(device)
            h = adapter(enc["input_ids"], enc["attention_mask"])[0]  # (S, D)
            sims = torch.matmul(F.normalize(h.float(), p=2, dim=-1), norm_emb.t())
            if use_mask:
                sims = sims.masked_fill(~ascii_mask.unsqueeze(0), -1e9)
            raw_ids = sims.argmax(dim=-1).tolist()

            if use_ctc:
                snapped_ids = ctc_deduplicate_ids(
                    raw_ids, qwen_tok.pad_token_id, qwen_tok.eos_token_id, max_tokens=max_injected
                )
            else:
                snapped_ids = raw_ids[:max_injected]

            if not snapped_ids:
                snapped_ids = [raw_ids[0]]
            snapped_text = qwen_tok.decode(snapped_ids, skip_special_tokens=True).strip()
            enc_times.append((time.time() - t0) * 1000.0)

            t1 = time.time()
            inj_tensor = torch.tensor([snapped_ids], dtype=torch.long, device=qwen.device)
            inj_emb = emb_layer(inj_tensor)
            full_emb = torch.cat([prefix_emb, inj_emb, suffix_emb], dim=1)
            attn_mask = torch.ones(full_emb.shape[:2], dtype=torch.long, device=qwen.device)
            gen = qwen.generate(
                inputs_embeds=full_emb,
                attention_mask=attn_mask,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=qwen_tok.pad_token_id,
            )
            generated = qwen_tok.decode(gen[0], skip_special_tokens=True).strip()
            dec_times.append((time.time() - t1) * 1000.0)

            records.append({
                "prompt_en": en,
                "snapped_ids": snapped_ids,
                "snapped_keywords": snapped_text,
                "generated": generated,
                "outcome": classify_outcome(generated),
                "drift_5way": analyze_five_way_drift(generated, en),
            })

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(
        f"Saved {out_path} | Mean mBERT+Adapter latency: {np.mean(enc_times):.1f} ms | "
        f"Mean Qwen decode latency: {np.mean(dec_times):.1f} ms | "
        f"Total: {np.mean(enc_times) + np.mean(dec_times):.1f} ms/prompt"
    )


# ==============================================================================
# SECTION 6: EVALUATION, 5-WAY DRIFT, FIDELITY, VERIFIABLE & WILSON 95% CI
# ==============================================================================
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


def score_verifiable(records: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    found, correct = 0, 0
    for r in records:
        p = r.get("prompt_en", "")
        g = r.get("generated", "")
        for substr, fn in VERIFIABLE_RULES:
            if substr in p:
                found += 1
                if classify_outcome(g) == "active" and fn(g):
                    correct += 1
                break
    return correct, found


def run_fertility_audit(
    data_dir: str = DEFAULT_DATA_DIR,
    results_dir: str = DEFAULT_RESULTS_DIR,
) -> None:
    """Compute exact Qwen BPE + mBERT fertility table on test_500.json."""
    from transformers import AutoTokenizer

    test_rows = load_split(os.path.join(data_dir, "test_500.json"))
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)

    en_lens, hi_lens, ipa_q_lens, ipa_m_lens, rom_lens = [], [], [], [], []
    for r in test_rows:
        en, hi, ipa = get_prompt_fields(r)
        en_lens.append(len(qwen_tok.encode(en, add_special_tokens=False)))
        hi_lens.append(len(qwen_tok.encode(hi, add_special_tokens=False)))
        ipa_q_lens.append(len(qwen_tok.encode(ipa, add_special_tokens=False)))
        ipa_m_lens.append(len(mbert_tok.encode(ipa, add_special_tokens=False)))
        rom_lens.append(len(qwen_tok.encode(devanagari_to_roman(hi), add_special_tokens=False)))

    rows = [
        ("English Reference (Qwen BPE)", en_lens),
        ("Native Devanagari (Qwen BPE)", hi_lens),
        ("Raw IPA String (Qwen BPE)", ipa_q_lens),
        ("Romanized ITRANS (Qwen BPE)", rom_lens),
        ("Raw IPA Front-End (mBERT Enc.)", ipa_m_lens),
    ]

    ours_path = os.path.join(results_dir, "test_results_direct_aligned.json")
    if os.path.exists(ours_path):
        ours = load_split(ours_path)
        inj_lens = [len(qwen_tok.encode(r.get("snapped_keywords", ""), add_special_tokens=False)) for r in ours]
        rows.append(("Snapped Prefix (Ours, Qwen Input)", inj_lens))

    mt_path = os.path.join(results_dir, "unified_500_b4_translate_test.json")
    if os.path.exists(mt_path):
        mt = load_split(mt_path)
        mt_lens = [len(qwen_tok.encode(r.get("input", ""), add_special_tokens=False)) for r in mt]
        rows.append(("Translate-Test OpusMT (Qwen BPE)", mt_lens))

    mean_en = float(np.mean(en_lens))
    print("\n" + "=" * 78)
    print(f"TOKEN FERTILITY AUDIT (N = {len(en_lens)})")
    print("=" * 78)
    for name, arr in rows:
        print(f"{name:<38} | Mean: {np.mean(arr):5.2f} | Med: {np.median(arr):4.1f} | Ratio: {np.mean(arr)/mean_en:4.2f}x")


# ==============================================================================
# SECTION 7: MATHEMATICAL HUBNESS DIAGNOSTICS (RADOVANOVIC S_Nk)
# ==============================================================================
def compute_hubness_skewness(
    emitted_token_ids: Sequence[int],
    vocab_size: int = QWEN_VOCAB_SIZE,
) -> Dict[str, Any]:
    """
    Compute exact Radovanovic et al. (2010) occurrence skewness S_N1 over the
    full population of size `vocab_size`, plus concentration statistics and a
    uniform random-assignment baseline for comparison (Reviewer Point C).

    Formula:
        S_{N_k} = E[(N_k(v) - mu)^3] / sigma^3
    where N_k(v) is the count of times vocabulary item v appears in the
    k-nearest neighbors across all emitted query slots.
    """
    counts = np.zeros(vocab_size, dtype=np.float64)
    for tid in emitted_token_ids:
        if 0 <= int(tid) < vocab_size:
            counts[int(tid)] += 1.0

    total = float(counts.sum())
    if total == 0:
        return {"S_N": 0.0, "top10_share_pct": 0.0, "top50_share_pct": 0.0, "unique_tokens": 0}

    mu = counts.mean()
    sigma = counts.std()
    skew = float(np.mean(((counts - mu) / (sigma + 1e-12)) ** 3))

    sorted_c = np.sort(counts)
    top10_share = float(sorted_c[-10:].sum() / total * 100.0)
    top50_share = float(sorted_c[-50:].sum() / total * 100.0)
    unique_used = int((counts > 0).sum())

    # Uniform random reference baseline with identical total emissions over vocab_size
    rng = np.random.default_rng(42)
    rand_ids = rng.integers(0, vocab_size, size=int(total))
    rand_counts = np.bincount(rand_ids, minlength=vocab_size).astype(np.float64)
    r_mu, r_sig = rand_counts.mean(), rand_counts.std()
    rand_skew = float(np.mean(((rand_counts - r_mu) / (r_sig + 1e-12)) ** 3))

    top_indices = np.argsort(counts)[-10:][::-1]
    top10_ids = [(int(i), int(counts[i])) for i in top_indices if counts[i] > 0]

    return {
        "S_N": round(skew, 2),
        "random_baseline_S_N": round(rand_skew, 2),
        "total_emissions": int(total),
        "unique_tokens": unique_used,
        "top10_share_pct": round(top10_share, 2),
        "top50_share_pct": round(top50_share, 2),
        "top10_id_counts": top10_ids,
    }


def compute_multi_k_hubness(
    query_vectors: np.ndarray,
    codebook_vectors: np.ndarray,
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[int, Dict[str, Any]]:
    """
    Compute exact S_{N_k} across multiple k values (Reviewer Point C #5) given
    L2-normalized query vectors (M, D) and vocabulary codebook (|V|, D).
    """
    sims = query_vectors @ codebook_vectors.T  # (M, |V|)
    vocab_size = codebook_vectors.shape[0]
    results: Dict[int, Dict[str, Any]] = {}
    for k in ks:
        topk_idx = np.argpartition(-sims, kth=min(k, vocab_size - 1), axis=1)[:, :k]
        results[k] = compute_hubness_skewness(topk_idx.ravel().tolist(), vocab_size=vocab_size)
    return results


# ==============================================================================
# SECTION 8: PUBLICATION FIGURE GENERATOR (300-DPI fig2_outcomes.png)
# ==============================================================================
def plot_unified_outcomes(plot_rows: Dict[str, List[float]], out_path: str = DEFAULT_FIG_PATH) -> None:
    """Render the watermark-free 300-DPI Figure 2 directly from evaluated counts."""
    import matplotlib.pyplot as plt

    labels = list(plot_rows.keys())
    data = np.array([plot_rows[k] for k in labels], dtype=np.float64)
    colors = ["#2b7bba", "#f2b857", "#d6453d", "#8c8c8c"]
    cat_names = [
        "Active English Execution",
        "Confusion-Driven Abstention",
        "Script / Language Drift",
        "Decoding Collapse",
    ]

    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
    y = np.arange(len(labels), dtype=np.float64)
    if len(labels) == 6:
        y[-1] += 0.25  # Extra breathing room before external Translate-Test baseline
    left = np.zeros(len(labels))

    for j in range(4):
        vals = data[:, j]
        ax.barh(
            y, vals, left=left, height=0.62,
            color=colors[j], edgecolor="white", linewidth=0.8,
            label=cat_names[j], zorder=3,
        )
        for i, v in enumerate(vals):
            if v >= 5.5:
                txt_color = "white" if j in (0, 2) else "#1a1a1a"
                ax.text(
                    left[i] + v / 2.0, y[i], f"{v:.1f}%",
                    va="center", ha="center",
                    fontsize=8.5, fontweight="bold", color=txt_color, zorder=4,
                )
        left += vals

    if len(labels) == 6:
        ax.axhline(4.62, color="#666666", linestyle=":", linewidth=1.0, zorder=2)
        ax.barh([y[4]], [100.0], left=[0.0], height=0.62, facecolor="none", edgecolor="#111111", linewidth=1.2, zorder=5)

    ax.set_yticks(y)
    ticks = ax.set_yticklabels(labels, fontsize=9.2)
    if len(ticks) >= 5:
        ticks[4].set_fontweight("bold")

    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 10)])
    ax.set_xlabel("Percentage of Evaluated Prompts (N = 500 Matched Test Set)")
    ax.set_title("Unified Outcome Distribution on Frozen Qwen1.5-4B-Chat (N = 500)", fontweight="bold", pad=28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", color="#cccccc", alpha=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=8.5)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved publication figure -> {out_path}")


def reproduce_all_tables_and_fig(
    results_dir: str = DEFAULT_RESULTS_DIR,
    fig_path: str = DEFAULT_FIG_PATH,
    export_human_csv: bool = False,
) -> None:
    """Reproduce all unified tables, Wilson CIs, 5-way drift, fidelity, and Figure 2."""
    conditions = [
        ("B1: Native Devanagari\n(Direct BPE)", "unified_500_b1_devanagari.json"),
        ("B2: Raw IPA Text\n(No Adapter)", "unified_500_b2_raw_ipa.json"),
        ("B3: Romanized Hindi\n(ITRANS Bypass)", "unified_500_b3_romanized.json"),
        ("A1: Unmasked Quantized\n(No Mask)", "test_500_results_quantized.json"),
        ("Ours: Masked Direct\nLexical Alignment", "test_results_direct_aligned.json"),
        ("B4: Translate-Test\n(OpusMT 76M Baseline)", "unified_500_b4_translate_test.json"),
    ]

    print("\n" + "=" * 108)
    print(f"{'Condition':<34} | {'N':>3} | {'Active [95% CI]':>19} | {'Abst':>6} | {'Drift':>6} | {'Coll':>5} | {'Verif (n=20)':>14}")
    print("=" * 108)

    plot_rows: Dict[str, List[float]] = {}
    for label, fname in conditions:
        path = os.path.join(results_dir, fname)
        if not os.path.exists(path):
            print(f"{label.replace(chr(10), ' '):<34} | [MISSING: {path}]")
            continue
        data = load_split(path)
        n = len(data)
        cats = [classify_outcome(r.get("generated", "")) for r in data]
        a, ab, dr, co = (cats.count(k) for k in ("active", "abstention", "drift", "collapse"))
        lo, hi = wilson_ci(a, n)
        vc, vf = score_verifiable(data)
        v_str = f"{vc:2d}/{vf} ({vc/vf*100:4.1f}%)" if vf > 0 else "N/A"
        print(
            f"{label.replace(chr(10), ' '):<34} | {n:3d} | {a/n*100:5.2f}% [{lo:4.1f}, {hi:4.1f}] | "
            f"{ab/n*100:5.2f}% | {dr/n*100:5.2f}% | {co/n*100:4.2f}% | {v_str:>14}"
        )
        plot_rows[label] = [a / n * 100.0, ab / n * 100.0, dr / n * 100.0, co / n * 100.0]

    # Prompt Reconstruction Fidelity + Task Breakdown for Ours
    ours_path = os.path.join(results_dir, "test_results_direct_aligned.json")
    if os.path.exists(ours_path):
        ours = load_split(ours_path)
        all_f1 = [token_f1(r.get("snapped_keywords", ""), r.get("prompt_en", ""), False) for r in ours]
        cnt_f1 = [token_f1(r.get("snapped_keywords", ""), r.get("prompt_en", ""), True) for r in ours]
        verb_m = [
            1.0 if (tokenize_clean(r.get("prompt_en", ""))[:1] and
                    tokenize_clean(r.get("prompt_en", ""))[0] in tokenize_clean(r.get("snapped_keywords", ""))[:2])
            else 0.0
            for r in ours
        ]
        print("\n" + "=" * 78)
        print(f"PROMPT RECONSTRUCTION FIDELITY (Ours, N = {len(ours)})")
        print("=" * 78)
        print(f"All-Token F1           : {np.mean(all_f1)*100:.2f}%")
        print(f"Content-Word F1 (no sw): {np.mean(cnt_f1)*100:.2f}%")
        print(f"Leading Action-Verb    : {np.mean(verb_m)*100:.2f}%")

        buckets: Dict[str, List[Tuple[float, float]]] = {}
        for r, f1a, f1c in zip(ours, all_f1, cnt_f1):
            buckets.setdefault(classify_task_bucket(r.get("prompt_en", "")), []).append((f1a, f1c))
        print("-" * 78)
        print(f"{'Task Bucket':<18} | {'N':>4} | {'All-F1':>8} | {'Content-F1':>10}")
        for b_name, vals in sorted(buckets.items()):
            print(f"{b_name:<18} | {len(vals):4d} | {np.mean([v[0] for v in vals])*100:7.1f}% | {np.mean([v[1] for v in vals])*100:9.1f}%")

        if export_human_csv:
            rng = np.random.default_rng(42)
            idxs = rng.choice(len(ours), size=min(50, len(ours)), replace=False)
            csv_path = os.path.join(results_dir, "human_eval_50.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["idx", "task_type", "prompt_en", "snapped_keywords", "generated", "intent_preserved_0_1_2", "task_correct_0_1_2"])
                for idx in idxs:
                    r = ours[idx]
                    w.writerow([int(idx), classify_task_bucket(r.get("prompt_en", "")), r.get("prompt_en", ""), r.get("snapped_keywords", ""), r.get("generated", ""), "", ""])
            print(f"Exported human evaluation sheet -> {csv_path}")

    if plot_rows:
        plot_unified_outcomes(plot_rows, out_path=fig_path)


def run_self_test() -> None:
    """Fast offline verification of all pure-Python pipeline components."""
    # 1. Deterministic G2P & Romanization
    sample_hi = "भारत की राजधानी क्या है?"
    ipa = devanagari_to_ipa(sample_hi)
    rom = devanagari_to_roman(sample_hi)
    assert len(ipa) > 0 and len(rom) > 0 and devanagari_ratio(sample_hi) > 0.9

    # 2. Wilson 95% CI sanity check against verified paper value (218/500 = 43.60%)
    lo, hi = wilson_ci(218, 500)
    assert abs(lo - 39.32) < 0.1 and abs(hi - 47.98) < 0.1

    # 3. Outcome classifier & 5-way drift breakdown
    assert classify_outcome("Python is an interpreted language.") == "active"
    assert classify_outcome("I'm sorry, I cannot understand your message.") == "abstention"
    assert classify_outcome("यह हिंदी में उत्तर है।") == "drift"
    assert classify_outcome("Aapne vichaar se sahamat nahi hoon, main kuchh samajh rahi hun.") == "drift"
    d5 = analyze_five_way_drift("Aapne vichaar se sahamat nahi hoon, main kuchh samajh rahi hun.")
    assert d5["romanized_hindi_contaminated"] is True and d5["non_latin_contaminated"] is False

    # 4. CTC deduplication & Token F1
    assert ctc_deduplicate_ids([10, 10, 5, 5, 5, 2, 10], pad_token_id=5, max_tokens=24) == [10, 2, 10]
    assert token_f1("Describe the of in sentences", "Describe the solar system", drop_stop=True) < 0.6

    # 5. Hubness skewness & multi-k test
    hub = compute_hubness_skewness([1] * 800 + [2] * 150 + list(range(3, 53)), vocab_size=10000)
    assert hub["S_N"] > 50.0 and hub["top10_share_pct"] > 90.0
    q = np.eye(4, 8, dtype=np.float32)
    cb = np.eye(8, 8, dtype=np.float32)
    mk = compute_multi_k_hubness(q, cb, ks=(1, 3))
    assert 1 in mk and 3 in mk

    print("[PASS] All self-tests passed cleanly:")
    print(f"  Sample Devanagari : {sample_hi}")
    print(f"  Deterministic IPA : {ipa}")
    print(f"  Romanized ITRANS  : {rom}")
    print(f"  Wilson CI 218/500 : [{lo:.2f}%, {hi:.2f}%]")
    print(f"  Synthetic Hub S_N1: {hub['S_N']} (random baseline: {hub['random_baseline_S_N']})")


# ==============================================================================
# SECTION 9: UNIFIED COMMAND-LINE INTERFACE (ARGPARSE)
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified pipeline for Masked Phonetic-to-Lexical Prompt Decoding."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("self-test", help="Run fast offline verification of G2P, CI, drift, and hubness.")

    p_rep = sub.add_parser("reproduce", help="Reproduce N=500 tables, Wilson CIs, fidelity, and Figure 2.")
    p_rep.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p_rep.add_argument("--fig-path", default=DEFAULT_FIG_PATH)
    p_rep.add_argument("--export-human-csv", action="store_true")

    p_fert = sub.add_parser("fertility", help="Run Qwen BPE + mBERT token fertility audit.")
    p_fert.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_fert.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)

    p_nat = sub.add_parser("curate-natural", help="Curate Natural Hindi Aya-200 & Dolly-200 + dedup audit.")
    p_nat.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_nat.add_argument("--n-aya", type=int, default=200)
    p_nat.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train", help="Train CrossAttentivePhoneticAdapter (ce / idf_ce / infonce).")
    p_tr.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_tr.add_argument("--save-path", default="direct_aligned_ipa_adapter.pth")
    p_tr.add_argument("--loss", choices=["ce", "idf_ce", "infonce"], default="ce")
    p_tr.add_argument("--epochs", type=int, default=15)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=4e-4)
    p_tr.add_argument("--tau", type=float, default=DEFAULT_TAU)
    p_tr.add_argument("--num-slots", type=int, default=DEFAULT_NUM_SLOTS)
    p_tr.add_argument("--unfreeze-layers", type=int, default=2)
    p_tr.add_argument("--no-cross-attn", action="store_true")
    p_tr.add_argument("--no-l2", action="store_true")
    p_tr.add_argument("--seed", type=int, default=42)

    p_base = sub.add_parser("baselines", help="Run unified B1-B4 baselines on GPU.")
    p_base.add_argument("--dataset", default=os.path.join(DEFAULT_DATA_DIR, "test_500.json"))
    p_base.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p_base.add_argument("--batch-size", type=int, default=8)

    p_eval = sub.add_parser("eval-adapter", help="Evaluate trained adapter checkpoint on GPU.")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--dataset", default=os.path.join(DEFAULT_DATA_DIR, "test_500.json"))
    p_eval.add_argument("--out", default=os.path.join(DEFAULT_RESULTS_DIR, "test_results_direct_aligned.json"))
    p_eval.add_argument("--no-mask", action="store_true")
    p_eval.add_argument("--no-ctc", action="store_true")
    p_eval.add_argument("--max-injected", type=int, default=DEFAULT_MAX_INJECTED)

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command == "self-test":
        run_self_test()
    elif args.command == "reproduce":
        reproduce_all_tables_and_fig(args.results_dir, args.fig_path, args.export_human_csv)
    elif args.command == "fertility":
        run_fertility_audit(args.data_dir, args.results_dir)
    elif args.command == "curate-natural":
        curate_natural_hindi(args.data_dir, args.n_aya, args.seed)
    elif args.command == "train":
        train_adapter(
            data_dir=args.data_dir,
            save_path=args.save_path,
            loss_type=args.loss,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            tau=args.tau,
            num_slots=args.num_slots,
            unfreeze_layers=args.unfreeze_layers,
            use_cross_attention=not args.no_cross_attn,
            use_l2_norm=not args.no_l2,
            seed=args.seed,
        )
    elif args.command == "baselines":
        run_unified_baselines(args.dataset, args.results_dir, args.batch_size)
    elif args.command == "eval-adapter":
        evaluate_adapter_checkpoint(
            checkpoint_path=args.checkpoint,
            dataset_path=args.dataset,
            out_path=args.out,
            use_mask=not args.no_mask,
            use_ctc=not args.no_ctc,
            max_injected=args.max_injected,
        )


if __name__ == "__main__":
    main()
'''

out_file = "phonetic_prompt_decoding_pipeline.py"
with open(out_file, "w", encoding="utf-8") as f:
    f.write(script_content)

import py_compile, subprocess, sys
py_compile.compile(out_file, doraise=True)
res = subprocess.run([sys.executable, out_file, "self-test"], capture_output=True, text=True, check=True)
print("Syntax check: PASSED")
print(res.stdout)
print("Total lines:", len(script_content.splitlines()))
