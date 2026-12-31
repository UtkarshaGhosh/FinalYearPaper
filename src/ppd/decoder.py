"""
Decoder choice on Qwen1.5 (Phase 1, step 4). Uses val_500 only, by construction.

`decoder-slots` runs a checkpoint once and stores each slot's nearest token under every
mask, with and without the empty token. No LLM is loaded. `decoder-compare` then scores
any decoder setup offline and applies the selection rule fixed in CLAUDE.md:

  1. climb LADDER from the published decoder; keep a change only if it raises content-word
     F1 with a 95% interval above zero (seeds averaged within each prompt);
  2. with that decoder, replace `ce` only by a loss whose 97.5% interval against it is above
     zero (two comparisons); if both are, take the larger mean.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set

import numpy as np

from .config import DEFAULT_DATA_DIR, DEFAULT_LLM, DEFAULT_MAX_IPA_LEN, DEFAULT_NUM_SLOTS, MBERT_MODEL_NAME, get_device
from .data import get_prompt_fields, load_split
from .hubness import count_ids, describe_counts, skewness
from .metrics import token_f1, tokenize_clean
from .model import build_ascii_codebook_mask, ctc_deduplicate_ids, digit_token_ids, empty_token_id
from .stats import paired_bootstrap

MASKS = ("letters_quote_min2", "ascii")
BASE_LOSS = "ce"


class Setup(NamedTuple):
    codebook: str = "letters_quote_min2"
    allow_empty: bool = False
    keep_digits: bool = False
    max_injected: int = 24


# Each change is tried on top of the ones already kept.
LADDER = (
    ("allow empty slots", {"allow_empty": True}),
    ("digits and punctuation", {"codebook": "ascii"}),
    ("keep repeated digits", {"keep_digits": True}),
    ("no 24-token limit", {"max_injected": DEFAULT_NUM_SLOTS}),
)


def _key(codebook: str, allow_empty: bool) -> str:
    return codebook + ("+empty" if allow_empty else "")


def decode_ids(slots: Dict[str, Sequence[int]], setup: Setup, empty_id: int, digits: Set[int]) -> List[int]:
    keep = ctc_deduplicate_ids(
        slots[_key(setup.codebook, setup.allow_empty)], empty_id, max_tokens=setup.max_injected,
        keep_repeats=digits if setup.keep_digits else (),
    )
    return keep or [slots[setup.codebook][0]]


def export_slots(
    checkpoint: str, out_path: Optional[str] = None, llm: str = DEFAULT_LLM, data_dir: str = DEFAULT_DATA_DIR,
    batch_size: int = 16,
) -> str:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from .config import load_input_embeddings
    from .eval import _load_adapter

    name = os.path.splitext(os.path.basename(checkpoint))[0]
    out_path = out_path or os.path.join("results", "phase1", "decoder", f"{llm.split('/')[-1].lower()}_{name}.json")
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; logs are never overwritten")
    device = get_device()
    tok, mbert_tok = AutoTokenizer.from_pretrained(llm), AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    emb = F.normalize(load_input_embeddings(llm), dim=-1).to(device)
    adapter, cfg, ipa_field = _load_adapter(checkpoint, llm, None, emb.shape[1], device)
    empty_id = empty_token_id(tok, cfg)
    blocked = {}
    for codebook in MASKS:
        mask = build_ascii_codebook_mask(tok, emb.shape[0], codebook)
        blocked[codebook] = ~mask.to(device)
        with_empty = mask.clone()
        with_empty[empty_id] = True
        blocked[_key(codebook, True)] = ~with_empty.to(device)

    ipas = [get_prompt_fields(r, ipa_field)[2] for r in load_split(os.path.join(data_dir, "val_500.json"))]
    records: List[Dict[str, List[int]]] = []
    with torch.no_grad():
        for lo in range(0, len(ipas), batch_size):
            enc = mbert_tok(
                ipas[lo:lo + batch_size], padding="max_length", truncation=True, max_length=DEFAULT_MAX_IPA_LEN,
                return_tensors="pt",
            ).to(device)
            sims = F.normalize(adapter(enc["input_ids"], enc["attention_mask"]).float(), dim=-1) @ emb.t()
            best = {k: sims.masked_fill(b, -1e9).argmax(-1).tolist() for k, b in blocked.items()}
            records += [{k: v[i] for k, v in best.items()} for i in range(len(sims))]
    with open(checkpoint, "rb") as f:
        history = torch.load(f, map_location="cpu", weights_only=True).get("history")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"dataset": "val_500", "llm": llm, "empty_id": empty_id, "config": cfg, "history": history,
                   "records": records}, f)
        f.write("\n")
    print(f"Saved {out_path}")
    return out_path


def score_setup(records, setup: Setup, empty_id: int, tok, digits: Set[int], gold: Sequence[str]) -> Dict[str, Any]:
    ids = [decode_ids(r, setup, empty_id, digits) for r in records]
    texts = [tok.decode(x, skip_special_tokens=True).strip() for x in ids]
    numbers = [({t for t in tokenize_clean(g) if t.isdigit()}, set(tokenize_clean(p))) for g, p in zip(gold, texts)]
    numbers = [(g, p) for g, p in numbers if g]
    return {
        "content": [100 * token_f1(p, g, drop_stop=True) for p, g in zip(texts, gold)],
        "all": [100 * token_f1(p, g) for p, g in zip(texts, gold)],
        "number_recall_pct": 100 * float(np.mean([len(g & p) / len(g) for g, p in numbers])) if numbers else None,
        "mean_tokens": float(np.mean([len(x) for x in ids])),
        "ids": [t for x in ids for t in x],
        "texts": texts,
    }


def compare_decoders(paths: Sequence[str], out_path: Optional[str] = None, data_dir: str = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    if out_path and os.path.exists(out_path):
        raise FileExistsError(out_path)
    runs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            runs.append(json.load(f))
    llms = {r["llm"] for r in runs}
    if len(llms) != 1 or any(r["dataset"] != "val_500" for r in runs):
        raise ValueError("compare runs of one LLM on val_500")
    by_loss: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_loss[r["config"]["loss_type"]].append(r)
    seeds = {loss: sorted(r["config"]["seed"] for r in rs) for loss, rs in by_loss.items()}
    if any(len(set(s)) != len(s) for s in seeds.values()):
        raise ValueError(f"the same loss and seed appear twice: {seeds}")
    if BASE_LOSS not in seeds or any(s != seeds[BASE_LOSS] for s in seeds.values()):
        raise ValueError(f"every loss needs the same seeds as {BASE_LOSS}: {seeds}")
    ignore = {"loss_type", "seed", "elapsed_min", "peak_vram_gb"}
    if len({json.dumps({k: v for k, v in r["config"].items() if k not in ignore}, sort_keys=True) for r in runs}) != 1:
        raise ValueError("the runs differ in more than loss and seed")

    tok = AutoTokenizer.from_pretrained(llms.pop())
    size = len(tok)
    digits = digit_token_ids(tok, size)
    gold = [get_prompt_fields(r)[0] for r in load_split(os.path.join(data_dir, "val_500.json"))]
    masks = {c: build_ascii_codebook_mask(tok, size, c).numpy() for c in MASKS}

    def counts(name: str) -> np.ndarray:
        rows = load_split(os.path.join(data_dir, f"{name}.json"))
        return count_ids([t for r in rows for t in tok.encode(get_prompt_fields(r)[0], add_special_tokens=False)[:DEFAULT_NUM_SLOTS]], size)

    val_counts, train_counts = counts("val_500"), counts("train_4k")
    rng = np.random.default_rng(42)

    def frequency_skew(n: int, mask: np.ndarray, draws: int = 50) -> float:
        p = train_counts[mask] / train_counts[mask].sum()
        return float(np.mean([skewness(rng.multinomial(n, p).astype(float)) for _ in range(draws)]))

    rows: List[Dict[str, Any]] = []

    def evaluate(loss: str, label: str, setup: Setup) -> np.ndarray:
        scored = [score_setup(r["records"], setup, r["empty_id"], tok, digits, gold) for r in by_loss[loss]]
        mask, hubs, ratios = masks[setup.codebook], [], []
        for s in scored:
            inside = count_ids(s["ids"], size)[mask]
            hubs.append(describe_counts(inside))
            ratios.append(hubs[-1]["S_N"] / frequency_skew(int(inside.sum()), mask))
        rows.append({
            "loss": loss, "decoder": label, **setup._asdict(),
            "content_f1": round(float(np.mean([s["content"] for s in scored])), 2),
            "content_f1_seeds": [round(float(np.mean(s["content"])), 2) for s in scored],
            "all_token_f1": round(float(np.mean([s["all"] for s in scored])), 2),
            "number_recall_pct": round(float(np.mean([s["number_recall_pct"] for s in scored])), 2),
            "mean_tokens": round(float(np.mean([s["mean_tokens"] for s in scored])), 2),
            "unique_tokens": round(float(np.mean([h["unique_tokens"] for h in hubs])), 1),
            "top10_share_pct": round(float(np.mean([h["top10_share_pct"] for h in hubs])), 2),
            "S_N1_over_frequency": round(float(np.mean(ratios)), 2),
            "examples": scored[0]["texts"][:5],
        })
        return np.mean([s["content"] for s in scored], axis=0)

    chosen, label = Setup(), "published"
    best = evaluate(BASE_LOSS, label, chosen)
    steps = []
    for name, change in LADDER:
        candidate = chosen._replace(**change)
        scores = evaluate(BASE_LOSS, f"{label} + {name}", candidate)
        d = paired_bootstrap(scores, best)
        steps.append({"change": name, "kept": d["lo95"] > 0, **{k: round(v, 4) for k, v in d.items()}})
        if d["lo95"] > 0:
            chosen, label, best = candidate, f"{label} + {name}", scores
    losses = []
    winner, top = BASE_LOSS, 0.0
    for loss in sorted(set(by_loss) - {BASE_LOSS}):
        d = paired_bootstrap(evaluate(loss, label, chosen), best, level=97.5)
        better = d["lo"] > 0
        losses.append({"loss": loss, "better": better, **{k: round(v, 4) for k, v in d.items()}})
        if better and d["diff"] > top:
            winner, top = loss, d["diff"]
    report = {
        "dataset": "val_500", "seeds": seeds[BASE_LOSS], "gold_mean_tokens": round(float(val_counts.sum() / len(gold)), 2),
        "decoder_steps": steps, "loss_comparisons": losses, "chosen_decoder": chosen._asdict(), "chosen_loss": winner,
        "losses_compared": sorted(by_loss), "rows": rows,
    }

    print(f"val_500, seeds {seeds[BASE_LOSS]}, gold prompts average {report['gold_mean_tokens']} tokens")
    print(f"{'content':>8}{'all':>7}{'numbers%':>10}{'tokens':>8}{'unique':>8}{'top10%':>8}{'S_N1/freq':>11}  loss / decoder")
    for r in rows:
        print(f"{r['content_f1']:8.2f}{r['all_token_f1']:7.2f}{r['number_recall_pct']:10.1f}{r['mean_tokens']:8.1f}"
              f"{r['unique_tokens']:8.0f}{r['top10_share_pct']:8.1f}{r['S_N1_over_frequency']:11.2f}  {r['loss']} / {r['decoder']}")
    for s in steps:
        print(f"{'KEEP' if s['kept'] else 'drop'}  {s['change']}: {s['diff']:+.2f} [{s['lo95']:+.2f}, {s['hi95']:+.2f}]")
    for s in losses:
        print(f"{'better' if s['better'] else 'no gain'}  {s['loss']} vs {BASE_LOSS}: {s['diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] (97.5%)")
    print(f"Chosen: {chosen} | loss {winner}")
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print(f"Saved {out_path}")
    return report
