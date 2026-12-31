"""Paired tests and agreement scores for the Phase 1 analysis."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], draws: int = 10_000, seed: int = 0, level: float = 95.0
) -> Dict[str, float]:
    """
    Mean of a - b over the same prompts, resampling prompts.

    `a` and `b` hold one value per prompt; average adapter seeds within a prompt
    first. `lo`/`hi` bound the `level`% interval. The p-value is two-sided, from resamples centred on zero difference.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    means = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = (100 - level) / 2
    lo_level, hi_level = np.percentile(means, [tail, 100 - tail])
    extreme = int(np.sum(np.abs(means - d.mean()) >= abs(d.mean()) - 1e-12))
    return {"diff": float(d.mean()), "lo95": float(lo), "hi95": float(hi), "lo": float(lo_level), "hi": float(hi_level),
            "p": (extreme + 1) / (draws + 1)}


def holm(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values for one family of tests."""
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p_values) - rank) * p))
        adjusted[name] = running
    return adjusted


def weighted_kappa(a: Sequence[int], b: Sequence[int], levels: int = 3) -> float:
    """Cohen's kappa with quadratic weights; NaN when a reader used one grade for everything."""
    table = np.zeros((levels, levels))
    np.add.at(table, (np.asarray(a, int), np.asarray(b, int)), 1)
    table /= table.sum()
    grid = np.arange(levels)
    weight = (grid[:, None] - grid[None, :]) ** 2
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    if max(rows.max(), cols.max()) == 1.0:
        return float("nan")
    return float(1.0 - (weight * table).sum() / (weight * np.outer(rows, cols)).sum())


def agreement(a: Sequence[int], b: Sequence[int], clusters: Sequence[Any], draws: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Exact agreement and weighted kappa, with an interval that resamples whole prompts."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    groups: Dict[Any, list] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    blocks = [np.array(g) for g in groups.values()]
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(draws):
        ix = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        ks.append(weighted_kappa(a[ix], b[ix]))
    ks = [k for k in ks if k == k]
    lo, hi = np.percentile(ks, [2.5, 97.5]) if ks else (float("nan"),) * 2
    return {
        "n": len(a), "exact_pct": round(100 * float(np.mean(a == b)), 1),
        "weighted_kappa": round(weighted_kappa(a, b), 3), "kappa_ci95": [round(float(lo), 3), round(float(hi), 3)],
    }
