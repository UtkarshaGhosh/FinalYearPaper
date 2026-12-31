"""
Hubness without a decoder (Phase 1, step 3).

Take correct token embeddings, move each to a chosen cosine from its target, snap to
the nearest token the mask allows, and compare the tokens that win with the tokens
that were asked for. The queried tokens are the frequency-matched reference, so any
excess skew comes from the errors. Noise directions:

  isotropic   the same in every dimension: the geometry of the embedding table alone
  vocabulary  Gaussian with the covariance of the allowed embeddings
  centre      towards the plain mean of the allowed embeddings, ignoring frequency
  average     towards the frequency-weighted mean training embedding, as when a
              decoder hedges between likely words

Queries are drawn from training-token frequency, uniformly from the mask, and, given an
adapter log, are exactly the target tokens of its slots at its own hit rate. Noise
levels are calibrated on hit rate, which makes models comparable. Nothing is trained.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DEFAULT_DATA_DIR, DEFAULT_NUM_SLOTS, cached_revision, get_device, load_input_embeddings
from .data import get_prompt_fields, load_split
from .hubness import skewness
from .model import build_ascii_codebook_mask, token_text

KINDS = ("isotropic", "vocabulary", "centre", "average")
HIT_LEVELS = (0.9, 0.7, 0.5, 0.3, 0.1)
PILOT = 2000  # queries used to calibrate a noise level
COMMON = 100  # "common words": the most frequent allowed training tokens


class NoiseLab:
    """Allowed embeddings (unit length) and the noise directions built from them."""

    def __init__(self, emb, train_counts: np.ndarray, seed: int = 0) -> None:
        import torch
        import torch.nn.functional as F

        self.emb = F.normalize(emb.float(), dim=-1)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=emb.device).manual_seed(seed)
        weights = torch.tensor(train_counts / train_counts.sum(), dtype=torch.float32, device=emb.device)
        self.towards = {"average": weights @ self.emb, "centre": self.emb.mean(dim=0)}
        centred = self.emb - self.towards["centre"]
        values, vectors = torch.linalg.eigh((centred.T @ centred / len(centred)).double())
        self.shape = (vectors * values.clamp(min=0).sqrt()).float()

    def snap(self, targets: np.ndarray, kind: str, cosine: float, batch: int = 1024) -> np.ndarray:
        """Winning token for each target after moving it to exactly `cosine` from its embedding."""
        import torch
        import torch.nn.functional as F

        out = []
        for lo in range(0, len(targets), batch):
            e = self.emb[torch.as_tensor(targets[lo:lo + batch], device=self.emb.device)]
            if kind in self.towards:
                u = self.towards[kind].expand_as(e)
            else:
                u = torch.randn(e.shape, generator=self.gen, device=e.device)
                if kind == "vocabulary":
                    u = u @ self.shape.T
            u = F.normalize(u - (u * e).sum(-1, keepdim=True) * e, dim=-1)
            q = cosine * e + (1.0 - cosine**2) ** 0.5 * u
            out.append((q @ self.emb.T).argmax(dim=-1).cpu().numpy())
        return np.concatenate(out)

    def calibrate(self, targets: np.ndarray, kind: str, hit_rate: float, steps: int = 12) -> float:
        """Cosine at which about `hit_rate` of the targets still win."""
        lo, hi = 0.0, 1.0
        for _ in range(steps):
            mid = (lo + hi) / 2
            if (self.snap(targets, kind, mid) == targets).mean() < hit_rate:
                lo = mid
            else:
                hi = mid
        return hi


def summarize_wins(targets: np.ndarray, wins: np.ndarray, train_counts: np.ndarray) -> Dict[str, Any]:
    size = len(train_counts)
    asked = np.bincount(targets, minlength=size).astype(float)
    won = np.bincount(wins, minlength=size).astype(float)
    errors = wins[wins != targets]
    wrong = np.bincount(errors, minlength=size)
    common = np.argsort(-train_counts, kind="stable")[:COMMON]
    share = (lambda k: 100 * float(k) / len(errors)) if len(errors) else (lambda k: 0.0)
    asked_s = skewness(asked)
    return {
        "hit_pct": 100 * float(np.mean(wins == targets)),
        "S_N": skewness(won), "S_N_reference": asked_s, "excess": skewness(won) / asked_s if asked_s else 0.0,
        "unique": int((won > 0).sum()), "unique_reference": int((asked > 0).sum()),
        "top10_pct": 100 * float(np.sort(won)[-10:].sum() / won.sum()),
        "top10_reference_pct": 100 * float(np.sort(asked)[-10:].sum() / asked.sum()),
        "errors_on_common_words_pct": share(wrong[common].sum()),
        "errors_on_training_words_pct": share(wrong[train_counts > 0].sum()),
        "errors_on_their_top10_pct": share(np.sort(wrong)[-10:].sum()),
        "_wrong": wrong,
    }


def _merge(runs: List[Dict[str, Any]], names: Sequence[str]) -> Dict[str, Any]:
    """Mean over noise draws, the range of S_N, and the tokens that absorb most errors."""
    out: Dict[str, Any] = {
        k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0] if not k.startswith("_")
    }
    out["S_N_range"] = [round(f(r["S_N"] for r in runs), 1) for f in (min, max)]
    wrong = sum(r["_wrong"] for r in runs)
    out["top_errors"] = [[names[i], int(wrong[i])] for i in np.argsort(-wrong, kind="stable")[:8] if wrong[i]]
    return out


def adapter_slots(
    path: str, gold: Sequence[Sequence[int]], position: np.ndarray, empty_id: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    (target, winner) of every real slot of an adapter log, as indices into the mask.
    Padding slots and slots whose target the mask forbids are left out: no decoder could
    get them right, and Phase 0 showed that padding creates hubs of its own.
    A real slot left empty counts as its best word.
    """
    records = load_split(path)
    if len(records) != len(gold):
        raise ValueError(f"{path}: {len(records)} records for {len(gold)} prompts")
    pairs = [
        (position[t], position[slot[slot[0] == empty_id]])
        for r, ids in zip(records, gold) for t, slot in zip(ids, r["slot_topk_ids"]) if position[t] >= 0
    ]
    targets, wins = (np.array(x, dtype=np.int64) for x in zip(*pairs))
    if (wins < 0).any():
        raise ValueError(f"{path} was decoded with another mask")
    return targets, wins


def run_noise_report(
    llm: str, out_path: Optional[str] = None, codebook: str = "letters_quote_min2", n: int = 5000, draws: int = 5,
    adapter_logs: Sequence[str] = (), data_dir: str = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    out_path = out_path or os.path.join("results", "phase1", "noise", f"{llm.rstrip('/').split('/')[-1].lower()}.json")
    if os.path.exists(out_path):
        raise FileExistsError(out_path)
    tok = AutoTokenizer.from_pretrained(llm)
    emb = load_input_embeddings(llm)
    mask = build_ascii_codebook_mask(tok, emb.shape[0], codebook).numpy()
    ids = np.flatnonzero(mask)
    position = np.full(emb.shape[0], -1)
    position[ids] = np.arange(len(ids))
    names = [token_text(tok, int(i)) for i in ids]

    def targets_of(name: str) -> List[List[int]]:
        rows = load_split(os.path.join(data_dir, f"{name}.json"))
        return [tok.encode(get_prompt_fields(r)[0], add_special_tokens=False)[:DEFAULT_NUM_SLOTS] for r in rows]

    train = Counter(int(position[t]) for seq in targets_of("train_4k") for t in seq if position[t] >= 0)
    counts = np.zeros(len(ids))
    counts[list(train)] = list(train.values())
    device = get_device()
    lab = NoiseLab(emb[torch.as_tensor(ids)].to(device), counts)
    del emb

    report: Dict[str, Any] = {
        "llm": llm, "revision": cached_revision(llm), "codebook": codebook, "allowed_tokens": len(ids),
        "training_tokens_seen": int((counts > 0).sum()), "n": n, "draws": draws, "device": device.type,
        "chance_common_words_pct": round(100 * COMMON / len(ids), 2), "noise": {}, "adapter": {},
    }
    freq = counts / counts.sum()
    sources = {
        "training_frequency": lambda: lab.rng.choice(len(ids), size=n, p=freq),
        "uniform": lambda: lab.rng.integers(0, len(ids), size=n),
    }
    pilot = lab.rng.choice(len(ids), size=PILOT, p=freq)
    for kind in KINDS:
        levels = [(f"hit_{int(100 * h)}", lab.calibrate(pilot, kind, h)) for h in HIT_LEVELS] + [("pure_noise", 0.0)]
        for source, draw in sources.items():
            for level, cosine in levels:
                runs = []
                for _ in range(draws):
                    targets = draw()
                    runs.append(summarize_wins(targets, lab.snap(targets, kind, cosine), counts))
                entry = {"cosine": round(cosine, 4), **_merge(runs, names)}
                report["noise"].setdefault(source, {}).setdefault(kind, {})[level] = entry
        _print_rows(f"{llm} | {kind} noise | words drawn by training frequency", report["noise"]["training_frequency"][kind])

    gold = targets_of("test_500") if adapter_logs else []
    for path in adapter_logs:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)["meta"]
        if meta["llm"] != llm or meta["codebook"] != codebook:
            raise ValueError(f"{path} used {meta['llm']} with mask {meta['codebook']}")
        targets, wins = adapter_slots(path, gold, position, meta.get("empty_token_id"))
        entry = {"adapter": _merge([summarize_wins(targets, wins, counts)], names)}
        hit = float(np.mean(targets == wins))
        for kind in KINDS:
            cosine = lab.calibrate(lab.rng.choice(targets, size=min(PILOT, len(targets)), replace=False), kind, hit)
            runs = [summarize_wins(targets, lab.snap(targets, kind, cosine), counts) for _ in range(draws)]
            entry[kind] = {"cosine": round(cosine, 4), **_merge(runs, names)}
        entry["slots"] = len(targets)
        name = os.path.splitext(os.path.basename(path))[0]
        report["adapter"][name] = entry
        _print_rows(f"{name}: {len(targets)} real slots, noise at the adapter's hit rate", {k: v for k, v in entry.items() if k != "slots"})

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"Saved {out_path}")
    return report


def _print_rows(title: str, rows: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n{title}\n{'':<12}{'hit%':>6}{'S_N1':>8}{'ref':>8}{'ratio':>7}{'top10%':>8}{'ref':>7}{'err common%':>13}  top errors")
    for name, r in rows.items():
        top = ", ".join(repr(t) for t, _ in r["top_errors"][:4])
        print(f"{name:<12}{r['hit_pct']:6.1f}{r['S_N']:8.1f}{r['S_N_reference']:8.1f}{r['excess']:7.2f}"
              f"{r['top10_pct']:8.1f}{r['top10_reference_pct']:7.1f}{r['errors_on_common_words_pct']:13.1f}  {top}")
