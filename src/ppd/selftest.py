"""Fast offline checks: no GPU, network or model download."""
from __future__ import annotations

import os

import numpy as np

from .config import DEFAULT_DATA_DIR, REPO_ROOT, devanagari_ratio
from .data import SPLIT_FILES, load_split, verify_g2p_manifest
from .g2p import devanagari_to_ipa, devanagari_to_roman
from .hubness import compute_hubness_skewness, compute_multi_k_hubness
from .metrics import (
    analyze_five_way_drift,
    classify_outcome,
    classify_outcome_revised,
    score_verifiable,
    token_f1,
    wilson_ci,
)
from .model import ctc_deduplicate_ids

def run_self_test() -> None:
    """Fast offline verification of all pure-Python pipeline components."""
    # 1. Deterministic G2P & Romanization
    sample_hi = "भारत की राजधानी क्या है?"
    ipa = devanagari_to_ipa(sample_hi)
    rom = devanagari_to_roman(sample_hi)
    assert len(ipa) > 0 and len(rom) > 0 and devanagari_ratio(sample_hi) > 0.9

    # The pinned G2P must regenerate the committed splits, and leave no Devanagari letters.
    assert ipa == "b\u0324a\u02d0rt\u0259 ki\u02d0 ra\u02d0d\u0361\u0292d\u0324a\u02d0ni\u02d0 kja\u02d0 \u0266\u00e6\u02d0?", ipa
    data_dir = os.path.join(REPO_ROOT, DEFAULT_DATA_DIR)
    verify_g2p_manifest(data_dir)
    for fname in SPLIT_FILES:
        for row in load_split(os.path.join(data_dir, fname)):
            p = row["prompts"]
            assert p["hi_ipa_legacy"] and p["hi_ipa"] == devanagari_to_ipa(p["hi_native"]), row["id"]
            assert devanagari_ratio(p["hi_ipa"]) == 0.0, row["id"]

    # 2. Wilson 95% CI sanity check against verified paper value (218/500 = 43.60%)
    lo, hi = wilson_ci(218, 500)
    assert abs(lo - 39.32) < 0.1 and abs(hi - 47.98) < 0.1

    # 3. Outcome classifier & 5-way drift breakdown
    assert classify_outcome("Python is an interpreted language.") == "active"
    assert classify_outcome("I'm sorry, I cannot understand your message.") == "abstention"
    assert classify_outcome("यह हिंदी में उत्तर है।") == "drift"
    hinglish = "Yeh ek accha vichaar hai aur hum aap ke liye kar rahe hain."
    assert classify_outcome(hinglish) == "drift"
    d5 = analyze_five_way_drift(hinglish)
    # Known recall gap, pinned rather than hidden: the frozen lexicon behind the
    # published numbers finds only 2 hits (< 3) here, so this counts as "active".
    assert classify_outcome("Aapne vichaar se sahamat nahi hoon, main kuchh samajh rahi hun.") == "active"
    assert d5["romanized_hindi_contaminated"] is True and d5["non_latin_contaminated"] is False

    # Hindi replies to raw Hindi prompts are not drift; everything else keeps its label.
    for text, plain, relaxed in [
        ("यह हिंदी में उत्तर है।", "drift", "hindi_response"),
        (hinglish, "drift", "hindi_response"),
        ("१०१०", "drift", "hindi_response"),
        ("یہ اردو میں جواب ہے۔", "drift", "drift"),
        ("这是一个中文回答。", "drift", "drift"),
        ("The word नमस्ते is a common greeting used by many people in India today.", "drift", "drift"),
        ("Python is an interpreted language.", "active", "active"),
        ("I'm sorry, I cannot understand your message.", "abstention", "abstention"),
        ("", "collapse", "collapse"),
    ]:
        assert classify_outcome(text) == plain, text
        assert classify_outcome_revised(text) == plain, text
        assert classify_outcome_revised(text, hindi_ok=True) == relaxed, text
    item = [{"prompt_en": "7 + 3", "generated": "उत्तर १० है।"}]
    assert score_verifiable(item) == (0, 1) and score_verifiable(item, hindi_ok=True) == (1, 1)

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
