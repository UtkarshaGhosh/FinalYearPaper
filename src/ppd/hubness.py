"""Hubness diagnostics (Radovanovic occurrence skewness S_Nk)."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import DEFAULT_DATA_DIR, DEFAULT_LLM, DEFAULT_NUM_SLOTS, QWEN_VOCAB_SIZE, load_input_embeddings
from .data import get_prompt_fields, load_split
from .model import build_ascii_codebook_mask, token_text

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


# ------------------------------------------------------------------------------
# Controlled hubness report: is the emitted skew more than Zipfian English?
# ------------------------------------------------------------------------------
BASELINE_DRAWS = 200


def target_pad_id(meta: Dict[str, Any], tokenizer) -> Optional[int]:
    """Token that filled empty target slots in training; not always the tokenizer's pad token."""
    if meta.get("checkpoint_config", {}).get("pad_target") == "eos":
        return tokenizer.eos_token_id
    return meta.get("pad_token_id", tokenizer.pad_token_id)


def skewness(counts: np.ndarray) -> float:
    """Population skewness E[(N - mu)^3] / sigma^3 of an occurrence vector."""
    sigma = counts.std()
    return float((((counts - counts.mean()) / sigma) ** 3).mean()) if sigma > 0 else 0.0


def count_ids(ids: Sequence[int], vocab_size: int) -> np.ndarray:
    return np.bincount(np.asarray(ids, dtype=np.int64), minlength=vocab_size).astype(np.float64)


def describe_counts(counts: np.ndarray) -> Dict[str, Any]:
    total = counts.sum()
    return {
        "S_N": round(skewness(counts), 2),
        "emissions": int(total),
        "unique_tokens": int((counts > 0).sum()),
        "top10_share_pct": round(float(np.sort(counts)[-10:].sum() / max(total, 1) * 100), 2),
    }


def _summary(values: List[float]) -> Dict[str, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"mean": round(float(np.mean(values)), 2), "lo95": round(float(lo), 2), "hi95": round(float(hi), 2)}


def _occurrences(token_counts: np.ndarray, neighbours: Optional[np.ndarray], size: int) -> np.ndarray:
    """N_k over the codebook when token v is queried `token_counts[v]` times."""
    if neighbours is None:  # k = 1: a query's nearest codebook entry is itself
        return token_counts
    used = np.flatnonzero(token_counts)
    out = np.zeros(size)
    np.add.at(out, neighbours[used].ravel(), np.repeat(token_counts[used], neighbours.shape[1]))
    return out


def matched_baselines(
    n_emitted: int,
    gold: np.ndarray,
    unigram: np.ndarray,
    neighbours: Optional[np.ndarray] = None,
    draws: int = BASELINE_DRAWS,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    S_N of three references with exactly `n_emitted` queries each (skewness grows
    with sample size, so unequal totals are not comparable):
      - gold_subsampled: tokens drawn without replacement from the gold prompts
      - frequency_matched: i.i.d. draws from the TRAINING unigram distribution
      - uniform: i.i.d. draws over the whole codebook
    All vectors are indexed by codebook position, not vocabulary id.
    """
    rng = np.random.default_rng(seed)
    size = gold.size
    flat_gold = np.repeat(np.arange(size), gold.astype(np.int64))
    m_gold = min(n_emitted, flat_gold.size)
    p = unigram / unigram.sum()
    out: Dict[str, List[float]] = {"gold_subsampled": [], "frequency_matched": [], "uniform": []}
    for _ in range(draws):
        samples = {
            "gold_subsampled": count_ids(rng.choice(flat_gold, size=m_gold, replace=False), size),
            "frequency_matched": rng.multinomial(n_emitted, p).astype(np.float64),
        }
        if neighbours is None:
            samples["uniform"] = count_ids(rng.integers(0, size, size=n_emitted), size)
        for name, counts in samples.items():
            out[name].append(skewness(_occurrences(counts, neighbours, size)))
    return {k: _summary(v) for k, v in out.items() if v}


def token_provenance(
    token_id: int,
    text: str,
    emitted: List[List[int]],
    gold: Dict[str, List[List[int]]],
    unmasked_slots: Optional[List[List[int]]] = None,
    masked_slots: Optional[List[List[int]]] = None,
    pad_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Where an emitted token comes from: training targets, or trailing pad slots?"""
    n_emit = sum(seq.count(token_id) for seq in emitted)
    n_train = sum(seq.count(token_id) for seq in gold["train_4k"])
    has = [token_id in seq for seq in emitted]
    lengths = [len(seq) for seq in gold["test_500"][: len(emitted)]]
    positions = [i / max(1, len(seq) - 1) for seq in emitted for i, t in enumerate(seq) if t == token_id]
    total_emit = sum(map(len, emitted))
    total_train = sum(map(len, gold["train_4k"]))
    out = {
        "token_id": token_id,
        "text": text,
        "emitted": n_emit,
        "gold_test": sum(seq.count(token_id) for seq in gold["test_500"]),
        "gold_val": sum(seq.count(token_id) for seq in gold["val_500"]),
        "gold_train": n_train,
        # Smoothed by one training occurrence so unseen tokens stay finite.
        "over_emission_vs_train": round((n_emit / total_emit) / ((n_train + 1) / total_train), 1),
        "mean_relative_position": round(float(np.mean(positions)), 3) if positions else None,
        "mean_gold_len_with": round(float(np.mean([n for n, h in zip(lengths, has) if h])), 2) if any(has) else None,
        "mean_gold_len_without": round(float(np.mean([n for n, h in zip(lengths, has) if not h])), 2)
        if not all(has) else None,
    }
    if unmasked_slots and masked_slots:
        wanted = [u for us, ms in zip(unmasked_slots, masked_slots) for u, m in zip(us, ms) if m == token_id]
        if wanted:
            out["slots_snapped_here"] = len(wanted)
            out["slots_where_pad_won_before_mask_pct"] = round(100.0 * wanted.count(pad_id) / len(wanted), 1)
    return out


def _codebook_neighbours(norm_emb, codebook_ids: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """
    Codebook positions of the k nearest entries (self included), nearest first,
    for the codebook positions in `queries`. Other rows are left at -1.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    book = norm_emb[torch.as_tensor(codebook_ids)].to(device)
    out = np.full((codebook_ids.size, k), -1, dtype=np.int64)
    for chunk in np.array_split(queries, max(1, queries.size // 1024)):
        sims = book[torch.as_tensor(chunk, device=device)] @ book.t()
        out[chunk] = sims.topk(k, dim=-1).indices.cpu().numpy()
    return out


def run_hubness_report(
    results_path: str,
    data_dir: str = DEFAULT_DATA_DIR,
    llm: str = DEFAULT_LLM,
    ks: Sequence[int] = (1, 5, 10),
    with_embeddings: bool = False,
    out_path: Optional[str] = None,
    tokenizer=None,
    vocab_size: Optional[int] = None,
    codebook: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare hubness of emitted tokens with the gold references they should equal.

    Population: only ids the run's mask can emit (the full vocabulary inflates S_N
    with entries that can never occur). Gold and training tokens outside the mask
    are dropped and counted. k = 1 needs just a tokenizer; k > 1 needs
    `with_embeddings` and, for the adapter row, a log with `slot_topk_ids`.
    """
    if tokenizer is None:
        from transformers import AutoConfig, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(llm)
        # The embedding table can be padded beyond the tokenizer's own size.
        vocab_size = getattr(AutoConfig.from_pretrained(llm), "vocab_size", None)
    with open(results_path, encoding="utf-8") as f:
        payload = json.load(f)
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
    if meta.get("llm", llm) != llm:
        raise ValueError(f"{results_path} was produced with {meta['llm']}, not {llm}")
    records = load_split(results_path)

    def encode(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    exact = "snapped_ids" in records[0]
    emitted = [r["snapped_ids"] if exact else encode(r["snapped_keywords"]) for r in records]
    slots = meta.get("checkpoint_config", {}).get("num_slots", DEFAULT_NUM_SLOTS)
    gold = {
        name: [encode(get_prompt_fields(r)[0])[:slots] for r in load_split(os.path.join(data_dir, f"{name}.json"))]
        for name in ("train_4k", "val_500", "test_500")
    }

    norm_emb = None
    vocab_size = vocab_size or len(tokenizer)
    if with_embeddings:
        import torch.nn.functional as F

        norm_emb = F.normalize(load_input_embeddings(llm), p=2, dim=-1)
        vocab_size = norm_emb.shape[0]
    codebook = codebook or meta.get("codebook") or "ascii"
    mask = build_ascii_codebook_mask(tokenizer, vocab_size, codebook).numpy()
    codebook_ids = np.flatnonzero(mask)

    flat = {
        "emitted": [t for seq in emitted for t in seq],
        "gold": [t for seq in gold["test_500"][: len(records)] for t in seq],
        "train": [t for seq in gold["train_4k"] for t in seq],
    }
    full = {k: count_ids(v, vocab_size) for k, v in flat.items()}
    inside = {k: v[mask] for k, v in full.items()}

    report: Dict[str, Any] = {
        "results": results_path,
        "llm": llm,
        "population": f"ids permitted by the '{codebook}' mask",
        "population_size": int(mask.sum()),
        "vocab_size": vocab_size,
        "emitted_ids": "logged" if exact else "re-tokenized from snapped_keywords (approximate)",
        "dropped_outside_mask": {k: int(full[k].sum() - inside[k].sum()) for k in full},
        "S_N1_full_vocab": {k: round(skewness(full[k]), 2) for k in ("emitted", "gold")},
        "k": {},
    }
    n_emitted = int(inside["emitted"].sum())
    report["k"]["1"] = {
        "emitted": describe_counts(inside["emitted"]),
        "gold": describe_counts(inside["gold"]),
        "baselines_same_n": matched_baselines(n_emitted, inside["gold"], inside["train"]),
    }

    has_slots = "slot_topk_ids" in records[0]
    larger_ks = [k for k in ks if k > 1]
    if larger_ks and norm_emb is not None:
        queries = np.flatnonzero(inside["gold"] + inside["train"])
        all_neighbours = _codebook_neighbours(norm_emb, codebook_ids, queries, max(larger_ks))
    for k in larger_ks:
        if norm_emb is None:
            print(f"[Skip] k = {k} needs --embeddings")
            continue
        neighbours = all_neighbours[:, :k]
        entry: Dict[str, Any] = {
            "gold": describe_counts(_occurrences(inside["gold"], neighbours, codebook_ids.size)),
        }
        n_queries = n_emitted
        if has_slots and meta.get("use_mask", True):
            top = [t for r in records for slot in r["slot_topk_ids"] for t in slot[:k]]
            entry["emitted_all_slots"] = describe_counts(count_ids(top, vocab_size)[mask])
            n_queries = len(top) // k
        entry["baselines_same_n"] = matched_baselines(n_queries, inside["gold"], inside["train"], neighbours)
        report["k"][str(k)] = entry

    unmasked = [r["slot_unmasked_ids"] for r in records] if has_slots else None
    masked = [[s[0] for s in r["slot_topk_ids"]] for r in records] if has_slots else None
    top_ids = [int(i) for i in np.argsort(-full["emitted"], kind="stable")[:10]]
    human = [int(i) for i in range(len(tokenizer)) if mask[i] and token_text(tokenizer, i).strip() == "Human"]
    pad_id = target_pad_id(meta, tokenizer)
    report["provenance"] = [
        token_provenance(t, token_text(tokenizer, t), emitted, gold, unmasked, masked, pad_id)
        for t in dict.fromkeys(top_ids + human)
    ]
    train_slots = slots * len(gold["train_4k"])
    report["pad_share_of_training_slots_pct"] = round(100.0 * (1 - len(flat["train"]) / train_slots), 2)
    if norm_emb is not None and pad_id is not None:
        # If a trailing slot points at the pad embedding, the mask forces its nearest ASCII neighbour.
        sims = (norm_emb[codebook_ids] @ norm_emb[pad_id]).numpy()
        order = np.argsort(-sims)
        rank = {int(codebook_ids[j]): i + 1 for i, j in enumerate(order)}
        report["ascii_neighbours_of_pad"] = [
            {"text": token_text(tokenizer, int(codebook_ids[j])), "cosine": round(float(sims[j]), 4)} for j in order[:10]
        ]
        for p in report["provenance"]:
            p["rank_as_pad_neighbour"] = rank.get(p["token_id"])

    _print_report(report)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"Saved {out_path}")
    return report


def _print_report(report: Dict[str, Any]) -> None:
    print(f"\nHUBNESS | {report['results']}")
    print(f"population {report['population_size']} of {report['vocab_size']} ids | emitted ids: {report['emitted_ids']}")
    print(f"outside mask, dropped: {report['dropped_outside_mask']} | full-vocab S_N1: {report['S_N1_full_vocab']}")
    for k, entry in report["k"].items():
        print(f"\nk = {k}")
        for name, d in entry.items():
            if name == "baselines_same_n":
                for b, v in d.items():
                    print(f"  {b:<18} S_N {v['mean']:8.2f}  95% [{v['lo95']:.2f}, {v['hi95']:.2f}]")
            else:
                print(f"  {name:<18} S_N {d['S_N']:8.2f}  n {d['emissions']}  unique {d['unique_tokens']}  top-10 {d['top10_share_pct']}%")
    print(f"\nPROVENANCE (pad = {report['pad_share_of_training_slots_pct']}% of training slots)")
    print(f"{'token':<14}{'emitted':>8}{'train':>7}{'test':>6}{'over-emit':>11}{'rel.pos':>9}{'gold len with/without':>23}")
    for p in report["provenance"]:
        pos = "-" if p["mean_relative_position"] is None else f"{p['mean_relative_position']:.2f}"
        lens = f"{p['mean_gold_len_with']} / {p['mean_gold_len_without']}"
        print(f"{p['text']!r:<14}{p['emitted']:>8}{p['gold_train']:>7}{p['gold_test']:>6}{p['over_emission_vs_train']:>10}x{pos:>9}{lens:>23}")
    for n in report.get("ascii_neighbours_of_pad", []):
        print(f"  near pad: {n['text']!r} cos {n['cosine']}")
