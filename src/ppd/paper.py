"""Every number in paper/main.tex that comes from a Phase 0 log, in one place."""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np

from .config import DEFAULT_DATA_DIR, DEFAULT_FIG_PATH, DEFAULT_LLM, DEFAULT_NUM_SLOTS, DEFAULT_RESULTS_DIR, MBERT_MODEL_NAME
from .data import get_prompt_fields, load_split
from .figures import plot_architecture, plot_outcomes
from .g2p import devanagari_to_roman
from .hubness import count_ids, describe_counts, matched_baselines, target_pad_id
from .model import build_ascii_codebook_mask
from .metrics import (
    classify_outcome_revised,
    classify_task_bucket,
    score_verifiable,
    token_f1,
    tokenize_clean,
    wilson_ci,
)

RUN_DIR = os.path.join(DEFAULT_RESULTS_DIR, "phase0", "qwen1.5-4b-chat_fp16")
NUMBERS_PATH = os.path.join(DEFAULT_RESULTS_DIR, "phase0", "paper_numbers.json")
FIG_DIR = os.path.dirname(DEFAULT_FIG_PATH)
SEEDS = (42, 43, 44)
ADAPTER = "adapter_ce_hi_ipa_seed{}"
OUTCOMES = ("active", "hindi_response", "abstention", "drift", "collapse")
RUNS = {
    "none": {
        "B1": "unified_500_b1_devanagari", "B1-EN": "unified_500_b1_en_devanagari",
        "B2": "unified_500_b2_raw_ipa",
        "B3": "unified_500_b3_romanized", "B3-EN": "unified_500_b3_en_romanized",
        "B4": "unified_500_b4_translate_test",
        **{f"adapter-{s}": ADAPTER.format(s) for s in SEEDS},
        "original": "adapter_published_ckpt",
        **{f"legacy-{s}": f"adapter_repro_legacy_seed{s}" for s in SEEDS},
    },
    "keywords": {
        "B1": "unified_500_b1_devanagari_keywords", "B2": "unified_500_b2_raw_ipa_keywords",
        "B3": "unified_500_b3_romanized_keywords", "B4": "unified_500_b4_translate_test_keywords",
        **{f"adapter-{s}": ADAPTER.format(s) + "_keywords" for s in SEEDS},
        "original": "adapter_published_ckpt_keywords_64",
        "original-96": "adapter_published_ckpt_keywords_96",
    },
}


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired booleans."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"only_first": only_a, "only_second": only_b, "p": float(f"{p:.2g}")}


def on_topic(record: Dict[str, Any]) -> bool:
    """Active and sharing at least one content word with the English source prompt."""
    if classify_outcome_revised(record["generated"], True) != "active":
        return False
    gold = set(tokenize_clean(record["prompt_en"], drop_stop=True))
    return bool(gold & set(tokenize_clean(record["generated"], drop_stop=True)))


def outcome_row(records: List[Dict]) -> Dict[str, Any]:
    """Shares under one parser for every condition; Hindi replies are their own class."""
    n = len(records)
    cats = Counter(classify_outcome_revised(r["generated"], True) for r in records)
    correct, found = score_verifiable(records, True)
    return {
        "n": n,
        **{c: round(100 * cats[c] / n, 2) for c in OUTCOMES},
        "active_ci": [round(x, 1) for x in wilson_ci(cats["active"], n)],
        "on_topic": round(100 * sum(map(on_topic, records)) / n, 1),
        "verifiable": f"{correct}/{found}",
        "verifiable_ci": [round(x, 1) for x in wilson_ci(correct, found)],
    }


def verb_match(pred: str, gold: str) -> bool:
    first = tokenize_clean(gold)[:1]
    return bool(first) and first[0] in tokenize_clean(pred)[:2]


def fidelity(preds: List[str], golds: List[str]) -> Dict[str, Any]:
    all_f1 = [100 * token_f1(p, g) for p, g in zip(preds, golds)]
    content = [100 * token_f1(p, g, True) for p, g in zip(preds, golds)]
    buckets: Dict[str, List[int]] = {}
    for i, g in enumerate(golds):
        buckets.setdefault(classify_task_bucket(g), []).append(i)
    return {
        "all_f1": round(float(np.mean(all_f1)), 2),
        "content_f1": round(float(np.mean(content)), 2),
        "verb_match": round(100 * float(np.mean([verb_match(p, g) for p, g in zip(preds, golds)])), 1),
        "buckets": {
            b: [len(ix), round(float(np.mean([all_f1[i] for i in ix])), 1), round(float(np.mean([content[i] for i in ix])), 1)]
            for b, ix in sorted(buckets.items())
        },
    }


def _collapse_repeats(ids: List[int], limit: int = 24) -> List[int]:
    return [t for i, t in enumerate(ids) if i == 0 or t != ids[i - 1]][:limit]


def decoder_variants(records: List[Dict], golds: List[str], tok, pad_id: int, mask: np.ndarray, train_ids: List[int]) -> Dict[str, Any]:
    """Prompt reconstruction from the same logged slots under other decoding rules."""
    masked = [[slot[0] for slot in r["slot_topk_ids"]] for r in records]
    free = [r["slot_unmasked_ids"] for r in records]
    rules = {
        "as_run": [_collapse_repeats(m) for m in masked],
        "padding_dropped": [_collapse_repeats([t for t, u in zip(m, f) if u != pad_id]) for m, f in zip(masked, free)],
        "no_mask_padding_dropped": [_collapse_repeats([u for u in f if u != pad_id]) for f in free],
    }
    out = {k: {m: v for m, v in fidelity([tok.decode(x) for x in ids], golds).items() if m != "buckets"} for k, ids in rules.items()}
    train = count_ids(train_ids, mask.size)[mask]
    for k in ("as_run", "padding_dropped"):  # both stay inside the mask
        counts = count_ids([t for ids in rules[k] for t in ids], mask.size)[mask]
        out[k]["hubness_k1"] = describe_counts(counts)
        out[k]["frequency_matched_S_N1"] = matched_baselines(int(counts.sum()), train, train)["frequency_matched"]
        out[k]["prefix_tokens"] = round(float(np.mean([len(ids) for ids in rules[k]])), 2)
    slots = sum(map(len, free))
    wants_pad = sum(u == pad_id for f in free for u in f)
    changed = sum(u != m and u != pad_id for f, mm in zip(free, masked) for u, m in zip(f, mm))
    out["slots_wanting_padding_pct"] = round(100 * wants_pad / slots, 1)
    out["other_slots_changed_by_mask_pct"] = round(100 * changed / (slots - wants_pad), 1)
    out["identical_to_logged_ids"] = sum(a == r["snapped_ids"] for a, r in zip(rules["as_run"], records))
    return out


def _lengths(tok, texts: List[str]) -> List[int]:
    return [len(tok.encode(t, add_special_tokens=False)) for t in texts]


def mbert_cosine(texts: Dict[str, List[str]], golds: List[str], seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Mean-pooled mBERT cosine with the right English prompt, and with a random other one."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    model = AutoModel.from_pretrained(MBERT_MODEL_NAME).eval()

    def embed(batch_texts: List[str]) -> "torch.Tensor":
        out = []
        for i in range(0, len(batch_texts), 50):
            enc = tok(batch_texts[i : i + 50], padding=True, truncation=True, max_length=128, return_tensors="pt")
            with torch.no_grad():
                hidden = model(**enc).last_hidden_state
            keep = enc["attention_mask"][..., None]
            out.append((hidden * keep).sum(1) / keep.sum(1))
        return torch.nn.functional.normalize(torch.cat(out), dim=-1)

    gold = embed(golds)
    shuffled = gold[torch.randperm(len(golds), generator=torch.Generator().manual_seed(seed))]
    out = {}
    for name, value in texts.items():
        emb = embed(value)
        out[name] = {"matched": round(float((emb * gold).sum(-1).mean()), 3), "shuffled": round(float((emb * shuffled).sum(-1).mean()), 3)}
    return out


def compute_paper_numbers(run_dir: str = RUN_DIR, data_dir: str = DEFAULT_DATA_DIR, llm: str = DEFAULT_LLM) -> Dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(llm)
    mbert = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    test = [get_prompt_fields(r) for r in load_split(os.path.join(data_dir, "test_500.json"))]
    golds = [r[0] for r in test]

    runs, metas = {}, {}
    for prompt, files in RUNS.items():
        for name, stem in files.items():
            with open(os.path.join(run_dir, stem + ".json"), encoding="utf-8") as f:
                payload = json.load(f)
            runs[prompt, name], metas[prompt, name] = payload["records"], payload["meta"]
            if [r["prompt_en"] for r in payload["records"]] != golds:
                raise ValueError(f"{stem}: prompts differ from test_500.json")
            if payload["meta"].get("instruction", "none") != prompt:
                raise ValueError(f"{stem}: instruction is not {prompt!r}")

    out: Dict[str, Any] = {"outcomes": {p: {n: outcome_row(runs[p, n]) for n in files} for p, files in RUNS.items()}}
    for prompt, rows in out["outcomes"].items():
        act = [rows[f"adapter-{s}"]["active"] for s in SEEDS]
        topic = [rows[f"adapter-{s}"]["on_topic"] for s in SEEDS]
        rows["adapter-mean"] = {
            "active": round(float(np.mean(act)), 1), "active_sd": round(float(np.std(act, ddof=1)), 1),
            "on_topic": round(float(np.mean(topic)), 1),
            **{c: round(float(np.mean([rows[f"adapter-{s}"][c] for s in SEEDS])), 1) for c in OUTCOMES[1:]},
        }
    legacy = [out["outcomes"]["none"][f"legacy-{s}"]["active"] for s in SEEDS]
    out["legacy_active_mean_sd"] = [round(float(np.mean(legacy)), 1), round(float(np.std(legacy, ddof=1)), 1)]

    active = {k: [classify_outcome_revised(r["generated"], True) == "active" for r in v] for k, v in runs.items()}
    out["mcnemar_active"] = {
        f"{p}: {a} vs {b}": mcnemar(active[p, a], active[p, b])
        for p in RUNS for a in [f"adapter-{s}" for s in SEEDS] for b in ("B2", "B3", "B4")
    }
    for name in ("original", *[f"adapter-{s}" for s in SEEDS]):
        out["mcnemar_active"][f"{name}: keywords vs none"] = mcnemar(active["keywords", name], active["none", name])

    out["fidelity"] = {
        n: fidelity([r["snapped_keywords"] for r in runs["none", n]], golds)
        for n in ("original", *[f"adapter-{s}" for s in SEEDS], *[f"legacy-{s}" for s in SEEDS])
    }
    out["fidelity"]["B4"] = fidelity([r["input"] for r in runs["none", "B4"]], golds)
    vocab_size = AutoConfig.from_pretrained(llm).vocab_size
    mask = build_ascii_codebook_mask(tok, vocab_size, metas["none", "adapter-42"]["codebook"]).numpy()
    train_ids = [
        t for r in load_split(os.path.join(data_dir, "train_4k.json"))
        for t in tok.encode(get_prompt_fields(r)[0], add_special_tokens=False)[:DEFAULT_NUM_SLOTS]
    ]
    out["decoder"] = {
        f"adapter-{s}": decoder_variants(runs["none", f"adapter-{s}"], golds, tok, target_pad_id(metas["none", f"adapter-{s}"], tok), mask, train_ids)
        for s in SEEDS
    }

    cos_texts = {n: [r["snapped_keywords"] for r in runs["none", n]] for n in ("original", *[f"adapter-{s}" for s in SEEDS])}
    out["mbert_cosine"] = mbert_cosine({**cos_texts, "B4": [r["input"] for r in runs["none", "B4"]]}, golds)
    topic = {k: [on_topic(r) for r in v] for k, v in runs.items()}
    out["mcnemar_on_topic"] = {
        "none: B1-EN vs B4": mcnemar(topic["none", "B1-EN"], topic["none", "B4"]),
        "keywords: B1 vs B4": mcnemar(topic["keywords", "B1"], topic["keywords", "B4"]),
        **{f"{p}: adapter-{s} vs {b}": mcnemar(topic[p, f"adapter-{s}"], topic[p, b]) for p in RUNS for s in SEEDS for b in ("B2", "B3")},
    }

    en, ipa = golds, [r[2] for r in test]
    texts = {
        "english": en, "devanagari": [r[1] for r in test], "ipa": ipa,
        "romanized": [devanagari_to_roman(r[1]) for r in test],
        "opus_mt": [r["input"] for r in runs["none", "B4"]],
    }
    lengths = {k: _lengths(tok, v) for k, v in texts.items()}
    lengths["mbert_ipa"] = _lengths(mbert, ipa)
    for s in SEEDS:
        lengths[f"prefix_adapter-{s}"] = [len(r["snapped_ids"]) for r in runs["none", f"adapter-{s}"]]
    base = float(np.mean(lengths["english"]))
    out["fertility"] = {
        k: {"mean": round(float(np.mean(v)), 2), "median": float(np.median(v)), "ratio": round(float(np.mean(v)) / base, 2)}
        for k, v in lengths.items()
    }
    out["test_prompts_with_digits"] = sum(any(c.isdigit() for c in g) for g in golds)
    out["test_prompts_over_36_tokens"] = sum(n > 36 for n in lengths["english"])
    out["test_prompts_over_24_tokens"] = sum(n > 24 for n in lengths["english"])
    return out


def write_paper_assets(out_path: str = NUMBERS_PATH, fig_dir: str = FIG_DIR, run_dir: str = RUN_DIR) -> None:
    numbers = compute_paper_numbers(run_dir)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(numbers, f, indent=1)
        f.write("\n")
    print(f"Saved {out_path}")
    plot_outcomes(numbers["outcomes"], os.path.join(fig_dir, "fig2_outcomes.png"))
    plot_architecture(os.path.join(fig_dir, "fig2_architecture.png"))
