"""Fast offline checks: no GPU, network or model download."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import tempfile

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
from .drift import CLASSES, drift_report, reply_language
from .eval import CONDITIONS, left_pad_embeddings, with_english_instruction
from .g2p import devanagari_to_ipa, devanagari_to_roman
from .grading import export_sheets, score_sheets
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
from .stats import holm, paired_bootstrap, weighted_kappa
from .timing import StageTimer
from .verifiable import audit_overlap, check_reply, load_verifiable, shuffled_accuracy, validate_items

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
    assert default_run_dir("Qwen/Qwen1.5-4B-Chat", "4bit").endswith(os.path.join("phase1", "qwen1.5-4b-chat_4bit"))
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


def _check_gate() -> None:
    """The gate must pass Gemma-2, which scales its embeddings, and catch a model fed unscaled ones."""
    try:
        import torch
        from transformers import Gemma2Config, Gemma2ForCausalLM
    except ImportError:
        print("[SKIP] torch or transformers is not installed: gate not run")
        return
    from types import SimpleNamespace

    from .crossmodel import compare_paths

    torch.manual_seed(0)
    model = Gemma2ForCausalLM(Gemma2Config(
        vocab_size=200, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8,
    )).eval()
    tok, prompts = SimpleNamespace(pad_token_id=0), [[5, 6, 7], [8, 9, 10, 11, 12], [20, 30]]
    assert all(r["same"] and r["finite"] for r in compare_paths(model, tok, prompts, 2, 6))
    layer = model.get_input_embeddings()
    model.get_input_embeddings = lambda: (lambda ids: -layer.weight[ids])  # wrong scale and sign
    assert not all(r["same"] for r in compare_paths(model, tok, prompts, 2, 6))


def _check_decoder() -> None:
    """Empty slots, repeated digits and the 24-token limit, on hand-made slots."""
    from .decoder import Setup, decode_ids

    empty, one, zero, word, junk = 9, 1, 0, 5, 7
    slots = {
        "letters_quote_min2": [word, word, junk, junk, junk, junk],
        "letters_quote_min2+empty": [word, word, junk, junk, empty, empty],
        "ascii": [word, word, one, zero, zero, junk],
        "ascii+empty": [word, word, one, zero, zero, empty],
    }

    def run(**kw):
        return decode_ids(slots, Setup(**kw), empty, {zero, one})

    assert run() == [word, junk] == run(allow_empty=True)
    assert run(codebook="ascii") == [word, one, zero, junk]
    assert run(codebook="ascii", allow_empty=True) == [word, one, zero]
    assert run(codebook="ascii", allow_empty=True, keep_digits=True) == [word, one, zero, zero]
    assert run(codebook="ascii", allow_empty=True, keep_digits=True, max_injected=2) == [word, one]
    slots["ascii+empty"] = [empty] * 6
    assert run(codebook="ascii", allow_empty=True) == [word]

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [int(t) for t in text.split()]

    try:
        import torch  # noqa: F401
    except ImportError:
        return
    from .train import compute_train_idf_weights

    rows = [{"prompts": {"en": t, "hi_native": "", "hi_ipa": ""}} for t in ("0 1 1", "0 2", "0 3")]
    w = compute_train_idf_weights(rows, Tok(), 10, empty)
    assert w[0] < w[1] and abs(float(w[[0, 1, 1, 0, 2, 0, 3]].mean()) - 1) < 1e-5 and abs(float(w[empty]) - 0.05) < 1e-6


def _check_noise() -> None:
    """No noise changes nothing; a token at the centre of the vocabulary must absorb hedged errors."""
    try:
        import torch
    except ImportError:
        print("[SKIP] torch is not installed: noise test not run")
        return
    from .noise import NoiseLab, summarize_wins

    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(1500, 48, generator=gen) + 0.5
    emb[7] = 1.0  # the common direction itself: a planted hub
    counts = 1.0 / np.arange(1, 1501)
    counts[7] = 0.0
    lab = NoiseLab(emb, counts)
    targets = lab.rng.choice(1500, size=2000, p=counts / counts.sum())
    clean = summarize_wins(targets, lab.snap(targets, "isotropic", 1.0), counts)
    assert clean["hit_pct"] == 100.0 and clean["excess"] == 1.0
    for kind in ("isotropic", "vocabulary", "centre", "average"):
        cosine = lab.calibrate(targets, kind, 0.5)
        found = summarize_wins(targets, lab.snap(targets, kind, cosine), counts)
        # A fixed pull flips every copy of a word at once, so the rate can overshoot by the top word's share.
        slack = 3 + (100 * np.bincount(targets).max() / len(targets) if kind in lab.towards else 0)
        assert 47 < found["hit_pct"] < 50 + slack, (kind, found["hit_pct"], slack)
    assert found["_wrong"].argmax() == 7 and found["errors_on_their_top10_pct"] > 80, found


def _check_chat_formats() -> None:
    """Instruction in the system role, or in the user turn when the template refuses one."""
    from .eval import INSTRUCTIONS, chat_sandwich, run_name

    class Tok:
        def __init__(self, system_ok: bool) -> None:
            self.system_ok = system_ok

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking, date_string):
            assert enable_thinking is False and date_string
            if messages[0]["role"] == "system" and not self.system_ok:
                raise ValueError("System role not supported")
            return "".join(f"<{m['role']}>{m['content']}</>" for m in messages) + "<model>"

    text = INSTRUCTIONS["keywords"]
    assert chat_sandwich(Tok(True), "x/y", "keywords") == (f"<system>{text}</><user>", "</><model>")
    assert chat_sandwich(Tok(False), "x/y", "keywords") == (f"<user>{text}\n\n", "</><model>")
    assert chat_sandwich(Tok(False), "x/y") == ("<user>", "</><model>")
    assert run_name("data/test_500.json", 500) == "500"
    assert run_name("data/verifiable_150.json", 150) == "verifiable_150"


# (start of the English prompt, reply, correct?)
CHECKER_CASES = [
    ("What is 48", "48 + 37 = 85", True),
    ("What is 48", "The answer is 84.", False),
    ("What is 48", "४८ और ३७ का जोड़ ८५ होता है।", True),
    ("What is 48", "Eighty-five", True),
    ("Work out", "18 + 14 = 32\n32 / 4 = 8", True),
    ("Work out", "(18 + 14) / 4 = 32", False),
    ("Ravi had", "Ravi had 20 apples and gave away 7, so he has 13 left.", True),
    ("Ravi had", "उसके पास तेरह सेब बचे।", True),
    ("One ticket", "Four hundred rupees", True),
    ("Write one lakh", "1,00,000", True),
    ("Write one lakh", "1,000,000", False),
    ("Write 21", "9:30 PM", True),
    ("Write 21", "9:30 AM", False),
    ("List all prime", "1. 2\n2. 3\n3. 5\n4. 7\n5. 11", True),
    ("List all prime", "2, 3, 5, 7, 9, 11", False),
    ("Arrange the numbers 42", "42, 17, 88, 5 -> 5, 17, 42, 88", True),
    ("Arrange the numbers 42", "5, 42, 17, 88", False),
    ("Name three metals", "लोहा, सोना और चांदी", True),
    ("Name three metals", "Iron, plastic, gold and silver", False),
    ("Is a whale", "A whale is not a fish or a bird, it is a mammal.", True),
    ("Is a whale", "व्हेल मछली नहीं है, वह स्तनधारी है।", True),
    ("Is a whale", "Is a whale a mammal, a fish or a bird? It is a mammal.", True),
    ("Is a whale", "mammal fish bird", False),
    ("Is the word 'quickly'", "'तेज़ी से' क्रिया विशेषण है।", True),
    ("Is the number 51", "51 is a prime number.", False),
    ("Which gas do", "Plants take in CO₂.", True),
    ("At what", "It freezes at 0 degrees Celsius (32 degrees Fahrenheit).", True),
]


def _check_verifiable_set() -> None:
    data_dir = os.path.join(REPO_ROOT, DEFAULT_DATA_DIR)
    items = load_verifiable(data_dir)
    validate_items(items)
    for start, reply, want in CHECKER_CASES:
        item, = [x for x in items if x["prompts"]["en"].startswith(start)]
        assert check_reply(item, reply) is want, (item["id"], reply)
    for pair, found in audit_overlap(items, data_dir).items():
        assert not found["exact"] and not found["near"], (pair, found)
    echo = [{"id": x["id"], "generated": x["prompts"]["en"]} for x in items]
    assert shuffled_accuracy(items, echo) < 0.05


def _check_natural_sets() -> None:
    data_dir = os.path.join(REPO_ROOT, DEFAULT_DATA_DIR)
    for fname in ("natural_hindi_aya_200.json", "human_edited_dolly_hi_200.json"):
        rows = load_split(os.path.join(data_dir, fname))
        assert len(rows) == 200 and len({r["id"] for r in rows}) == 200, fname
        assert all(r["prompts"]["hi_ipa"] == devanagari_to_ipa(r["prompts"]["hi_native"]) for r in rows), fname


def _check_stats() -> None:
    assert abs(weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) - 1.0) < 1e-9
    assert abs(weighted_kappa([0, 0, 2, 2], [0, 2, 0, 2])) < 1e-9  # agreement at chance
    assert abs(weighted_kappa([0, 1, 2], [0, 1, 1]) - 2 / 3) < 1e-9  # 1 - 3 / 9
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert all(abs(adjusted[k] - v) < 1e-9 for k, v in {"a": 0.03, "c": 0.06, "b": 0.06}.items())
    assert paired_bootstrap([1] * 30 + [0] * 70, [0] * 100, draws=2000)["p"] < 0.01
    assert paired_bootstrap([1, 0] * 50, [0, 1] * 50, draws=2000)["p"] > 0.5


def _check_grading() -> None:
    """Sheets must hide the runs, and grades must come back to the right run."""
    import csv

    with tempfile.TemporaryDirectory() as d:
        def put(name: str, data) -> str:
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                json.dump(data, f)
            return os.path.join(d, name)

        items = put("set.json", [{"id": f"p{i}", "prompts": {"en": f"q{i}", "hi_native": f"प्रश्न {i}"}} for i in range(6)])
        good = put("goodrun.json", [{"prompt_en": f"q{i}", "generated": f"=right {i}"} for i in range(6)])
        # The second run gives the same reply as the first to p0, so that reply is graded once.
        poor = put("poorrun.json", [{"id": f"p{i}", "prompt_en": f"q{i}", "generated": "=right 0" if i == 0 else "wrong"} for i in range(6)])
        sheets, key = os.path.join(d, "sheets"), os.path.join(d, "key", "key.json")
        assert export_sheets({"goodrun": good, "poorrun": poor}, items, 6, sheets, key) == 11
        paths = [os.path.join(sheets, f"reader_{i}.csv") for i in (1, 2)]
        orders = []
        for path in paths:
            with open(path, encoding="utf-8-sig", newline="") as f:
                text = f.read()
            assert "goodrun" not in text and "poorrun" not in text
            with open(path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            assert not any(r["reply"].startswith("=") for r in rows)
            orders.append([r["grade_id"] for r in rows])
            for r in rows:
                r["score_0_1_2"] = "2" if "right" in r["reply"] else "0"
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        assert orders[0] != orders[1] and sorted(orders[0]) == sorted(orders[1])
        with contextlib.redirect_stdout(io.StringIO()):
            report = score_sheets(*paths, key, os.path.join(d, "out.json"))
        assert report["agreement"]["weighted_kappa"] == 1.0
        assert report["runs"]["goodrun"]["mean_grade"] == 2.0
        assert abs(report["runs"]["poorrun"]["mean_grade"] - 2 / 6) < 0.001


def _check_drift() -> None:
    """Class rules, with a stand-in for the 781 MB identifier."""
    fake = {
        "Yeh ek accha vichaar hai": {"hif_Latn": 0.4, "urd_Latn": 0.3, "eng_Latn": 0.1},
        "This is an English sentence": {"eng_Latn": 0.9},
        "Ceci est une phrase": {"fra_Latn": 0.9},
        "Unclear words here now": {"eng_Latn": 0.3, "fra_Latn": 0.2},
        "Paris": {"eng_Latn": 0.9},
        "Food Water Shelter Clothing": {"eng_Latn": 0.2, **{f"{c}aa_Latn": 0.1 for c in "bcdefgh"}},
        "The word नमस्ते is a greeting": {"eng_Latn": 0.9},
    }
    want = ["romanized_hindi", "english", "other_language", "undetermined", "undetermined", "undetermined", "english"]
    texts = [*fake, "यह हिंदी है", "这是中文", "15"]
    want += ["hindi", "other_language", "undetermined"]
    found = [reply_language(t, fake.__getitem__) for t in texts]
    assert [f["class"] for f in found] == want, found
    assert [f["mixed_script"] for f in found] == [False] * 6 + [True] + [False] * 3
    report = drift_report([{"prompt_en": "x", "generated": t} for t in texts], fake.__getitem__, lexical=False)
    assert set(report["pct"]) == set(CLASSES) and abs(sum(report["pct"].values()) - 100) < 0.5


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
    _check_verifiable_set()
    _check_natural_sets()
    _check_stats()
    _check_grading()
    _check_drift()
    _check_chat_formats()
    _check_gate()
    _check_noise()
    _check_decoder()

    print("[PASS] All self-tests passed cleanly:")
    print(f"  Sample Devanagari : {sample_hi}")
    print(f"  Deterministic IPA : {ipa}")
    print(f"  Romanized ITRANS  : {rom}")
    print(f"  Wilson CI 218/500 : [{lo:.2f}%, {hi:.2f}%]")
    print(f"  Synthetic Hub S_N1: {hub['S_N']} (random baseline: {hub['random_baseline_S_N']})")
