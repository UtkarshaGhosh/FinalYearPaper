"""Hubness diagnostics (Radovanovic occurrence skewness S_Nk)."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from .config import QWEN_VOCAB_SIZE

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
