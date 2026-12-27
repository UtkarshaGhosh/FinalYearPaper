"""Fast offline checks: no GPU, network or model download."""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIG_PATH,
    DEFAULT_RESULTS_DIR,
    REPO_ROOT,
    default_run_dir,
    devanagari_ratio,
)
from .data import SPLIT_FILES, load_split, verify_g2p_manifest
from .eval import CONDITIONS, left_pad_embeddings, with_english_instruction
from .g2p import devanagari_to_ipa, devanagari_to_roman
from .hubness import (
    compute_hubness_skewness,
    compute_multi_k_hubness,
    matched_baselines,
    skewness,
    token_provenance,
)
from .paper import NUMBERS_PATH
from .metrics import (
    analyze_five_way_drift,
    classify_outcome,
    classify_outcome_revised,
    score_verifiable,
    token_f1,
    wilson_ci,
)
from .model import ctc_deduplicate_ids
from .timing import StageTimer

def _check_matched_hubness() -> None:
    """A Zipfian sample must look normal, and a hub must stand out, against its own baseline."""
    size = 5000
    unigram = 1.0 / np.arange(1, size + 1)
    gold = np.random.default_rng(0).multinomial(4000, unigram / unigram.sum()).astype(float)
    base = matched_baselines(2000, gold, unigram, draws=50)
    assert base["uniform"]["hi95"] < base["frequency_matched"]["lo95"]
    zipf = np.random.default_rng(1).multinomial(2000, unigram / unigram.sum()).astype(float)
    assert skewness(zipf) < 1.1 * base["frequency_matched"]["hi95"]
    hub = np.full(size, 0.0)
    hub[:50], hub[7] = 20.0, 1000.0
    assert skewness(hub) > base["frequency_matched"]["hi95"]

    # Token 9 is never a target, always last, and only wins once padding is masked.
    gold_ids = {"train_4k": [[1, 2, 3]] * 4, "val_500": [], "test_500": [[1, 2], [1, 2, 3, 4]]}
    p = token_provenance(9, "x", [[1, 2, 9], [1, 2, 3]], gold_ids, [[1, 2, 0], [1, 2, 3]], [[1, 2, 9], [1, 2, 3]], pad_id=0)
    assert (p["emitted"], p["gold_train"], p["mean_relative_position"]) == (1, 0, 1.0)
    assert p["slots_where_pad_won_before_mask_pct"] == 100.0
    assert p["mean_gold_len_with"] == 2.0 and p["mean_gold_len_without"] == 4.0


def _check_published_logs() -> None:
    """The scorer behind the paper must keep giving the paper's counts."""
    expected = {  # active, abstention, drift, collapse, verifiable correct
        "unified_500_b1_devanagari.json": (19, 1, 478, 2, 2),
        "unified_500_b2_raw_ipa.json": (102, 316, 78, 4, 1),
        "test_500_results_quantized.json": (1, 477, 22, 0, 0),
        "test_results_direct_aligned.json": (218, 272, 0, 10, 0),
        "unified_500_b4_translate_test.json": (412, 83, 1, 4, 11),
    }
    for fname, want in expected.items():
        rows = load_split(os.path.join(REPO_ROOT, DEFAULT_RESULTS_DIR, fname))
        cats = [classify_outcome(r["generated"]) for r in rows]
        got = tuple(cats.count(c) for c in ("active", "abstention", "drift", "collapse"))
        assert (*got, score_verifiable(rows)[0]) == want, (fname, got)


def _check_paper_table(tex: str) -> None:
    """Every outcome row in the paper must equal paper_numbers.json."""
    with open(os.path.join(REPO_ROOT, NUMBERS_PATH), encoding="utf-8") as f:
        outcomes = json.load(f)["outcomes"]
    for prompt, rows in outcomes.items():
        for name, r in rows.items():
            if name.startswith(("legacy", "original")) or name == "adapter-mean":
                continue
            lo, hi = r["active_ci"]
            cells = [f"{r['active']:.1f} [{lo:.1f}, {hi:.1f}]"]
            cells += [f"{r[c]:.1f}" for c in ("hindi_response", "abstention", "drift", "collapse", "on_topic")]
            cells.append(r["verifiable"].split("/")[0])
            assert " & ".join(cells) in tex, f"paper table differs from the logs: {prompt} {name}"


def _check_repo_layout() -> None:
    with open(os.path.join(REPO_ROOT, "paper", "main.tex"), encoding="utf-8") as f:
        tex = f.read()
    assert tex.isascii(), "main.tex must stay ASCII"
    assert "Images/fig2_outcomes.png" in tex
    _check_paper_table(tex)
    assert os.path.exists(os.path.join(REPO_ROOT, DEFAULT_FIG_PATH))
    for figure in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if not os.path.exists(os.path.join(REPO_ROOT, "paper", figure)):
            print(f"[WARN] paper/{figure} is missing: main.tex will not compile")


def _check_inference_helpers() -> None:
    assert with_english_instruction("7 + 3 \n") == "7 + 3\n\nAnswer in English."
    assert {c for c, v in CONDITIONS.items() if v.hindi_ok} == {"b1", "b3"}
    assert {c for c, v in CONDITIONS.items() if v.ask_english} == {"b1_en", "b3_en"}
    assert default_run_dir("Qwen/Qwen1.5-4B-Chat", "4bit").endswith(os.path.join("phase0", "qwen1.5-4b-chat_4bit"))
    try:
        import torch
    except ImportError:
        print("[SKIP] torch is not installed: padding and timer checks not run")
        return
    batch, mask = left_pad_embeddings([torch.ones(2, 3), torch.ones(4, 3)])
    assert mask.tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]] and batch[0, :2].abs().sum() == 0
    timer = StageTimer()
    for name in ("a", "b", "a"):
        with timer.stage(name):
            pass
    ms = timer.ms_per_prompt(2)
    assert set(ms) == {"a", "b", "total"} and all(v >= 0 for v in ms.values())


def run_self_test() -> None:
    """Fast offline verification of all pure-Python pipeline components."""
    # 1. Deterministic G2P & Romanization
    sample_hi = "भारत की राजधानी क्या है?"
    ipa = devanagari_to_ipa(sample_hi)
    rom = devanagari_to_roman(sample_hi)
    assert len(ipa) > 0 and len(rom) > 0 and devanagari_ratio(sample_hi) > 0.9

    # The pinned G2P must regenerate the committed splits, and leave no Devanagari letters.
    assert ipa == "b\u0324a\u02d0r\u0259t ki\u02d0 ra\u02d0d\u0361\u0292d\u0324a\u02d0ni\u02d0 kja\u02d0 \u0266\u00e6\u02d0?", ipa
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

    _check_matched_hubness()
    _check_published_logs()
    _check_repo_layout()
    _check_inference_helpers()

    print("[PASS] All self-tests passed cleanly:")
    print(f"  Sample Devanagari : {sample_hi}")
    print(f"  Deterministic IPA : {ipa}")
    print(f"  Romanized ITRANS  : {rom}")
    print(f"  Wilson CI 218/500 : [{lo:.2f}%, {hi:.2f}%]")
    print(f"  Synthetic Hub S_N1: {hub['S_N']} (random baseline: {hub['random_baseline_S_N']})")
