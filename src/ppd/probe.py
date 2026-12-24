"""Identify how an undocumented adapter checkpoint was built, without running the LLM."""
from __future__ import annotations

import json
import os
from collections import Counter
from itertools import product
from typing import Any, Dict, List, Optional

from .config import DEFAULT_LLM, DEFAULT_MAX_IPA_LEN, DEFAULT_TAU, MBERT_MODEL_NAME, get_device, load_input_embeddings
from .data import get_prompt_fields, load_split
from .eval import _load_adapter
from .metrics import token_f1
from .model import build_ascii_codebook_mask, ctc_deduplicate_ids

# Settings that leave no trace in the weights.
_UNTRACED = {
    "activation": ("gelu", "relu"),
    "norm_first": (True, False),
    "proj_activation": ("gelu", "relu", "silu", "tanh"),
    "prior": ("add", "none", "residual"),
    "memory_mask": (True, False),
}


def _describe(ckpt: Any) -> Dict[str, Any]:
    """Saved settings, layer shapes, and which mBERT parts differ from the public weights."""
    import torch
    from transformers import AutoModel

    wrapped = isinstance(ckpt, dict) and "state_dict" in ckpt
    state = ckpt["state_dict"] if wrapped else ckpt
    base = AutoModel.from_pretrained(MBERT_MODEL_NAME).state_dict()
    trained = set()
    for key, value in state.items():
        name = key.removeprefix("encoder.")
        if key.startswith("encoder.") and name in base and base[name].shape == value.shape:
            if not torch.allclose(value.float(), base[name].float(), atol=1e-6):
                trained.add(".".join(name.split(".")[:3]))
    return {
        "saved_config": repr(ckpt.get("config")) if wrapped else None,
        "saved_history": repr(ckpt.get("history")) if wrapped else None,
        "mbert_parts_trained": sorted(trained),
        "shapes": {k: list(v.shape) for k, v in state.items() if not k.startswith("encoder.")},
    }


def probe_checkpoint(
    checkpoint_path: str,
    published_path: str,
    dataset_path: str,
    out_path: str,
    limit: Optional[int] = None,
    screen: int = 64,
    finalists: int = 3,
) -> Dict[str, Any]:
    """
    Find the wiring that makes a checkpoint reproduce the published log.

    Every combination is screened on the first `screen` prompts, then the best few
    decode all of them. The reported loss (cross-entropy against the English
    tokens, padding excluded) is independent evidence: wrong wiring raises it.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    report = _describe(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    print(json.dumps({k: v for k, v in report.items() if k != "shapes"}, indent=1))

    device = get_device()
    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    tok = AutoTokenizer.from_pretrained(DEFAULT_LLM)
    norm_emb = F.normalize(load_input_embeddings(DEFAULT_LLM), p=2, dim=-1).to(device)
    blocked = ~build_ascii_codebook_mask(tok, norm_emb.shape[0]).to(device)
    rows = load_split(dataset_path)[:limit]
    published = load_split(published_path)[: len(rows)]
    if [r["prompt_en"] for r in published] != [get_prompt_fields(r)[0] for r in rows]:
        raise ValueError("the published log and the dataset hold different prompts")
    want = [r["snapped_keywords"].strip() for r in published]
    human = tok.encode("Human", add_special_tokens=False)[0]
    adapter, _, _ = _load_adapter(checkpoint_path, DEFAULT_LLM, None, norm_emb.shape[1], device)

    targets = torch.full((len(rows), adapter.num_slots), -100)
    for i, row in enumerate(rows):
        ids = tok.encode(get_prompt_fields(row)[0], add_special_tokens=False)[: adapter.num_slots]
        targets[i, : len(ids)] = torch.tensor(ids)
    targets = targets.to(device)

    # The encoder does not depend on the wiring, so it runs once per IPA field.
    encoded = {}
    for ipa_field in ("hi_ipa_legacy", "hi_ipa"):
        batches = []
        for lo in range(0, len(rows), 16):
            enc = mbert_tok(
                [get_prompt_fields(r, ipa_field)[2] for r in rows[lo : lo + 16]],
                padding="max_length", truncation=True, max_length=DEFAULT_MAX_IPA_LEN, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                states = adapter.encoder(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                ).last_hidden_state
            batches.append((states, enc["attention_mask"]))
        encoded[ipa_field] = batches

    def decode(ipa_field: str, variant: Dict[str, Any], n: int) -> Dict[str, Any]:
        adapter.rewire(**variant)
        got: List[str] = []
        human_wanted: Counter = Counter()
        loss_sum = 0.0
        for b, (states, mask) in enumerate(encoded[ipa_field]):
            lo = 16 * b
            if lo >= n:
                break
            take = min(16, n - lo)
            with torch.no_grad():
                h = F.normalize(adapter.decode_slots(states[:take], mask[:take]).float(), p=2, dim=-1)
                sims = h @ norm_emb.t()
                loss_sum += F.cross_entropy(
                    DEFAULT_TAU * sims.flatten(0, 1), targets[lo : lo + take].flatten(), reduction="sum"
                ).item()
            unmasked = sims.argmax(dim=-1)
            masked = sims.masked_fill(blocked, -1e9).argmax(dim=-1)
            human_wanted.update(unmasked[masked == human].tolist())
            for ids in masked.tolist():
                keep = ctc_deduplicate_ids(ids, tok.pad_token_id, tok.eos_token_id) or [ids[0]]
                got.append(tok.decode(keep, skip_special_tokens=True).strip())
        return {
            "ipa_field": ipa_field,
            "variant": variant,
            "n": n,
            "identical_to_published": sum(g == w for g, w in zip(got, want)),
            "token_f1_to_published": round(sum(token_f1(g, w) for g, w in zip(got, want)) / n, 4),
            "loss_active_tokens": round(loss_sum / int((targets[:n] != -100).sum()), 4),
            "human_slots": sum(human_wanted.values()),
            "human_slots_wanted": [[tok.decode([t]), c] for t, c in human_wanted.most_common(5)],
            "examples": got[:3],
        }

    def rank(r: Dict[str, Any]):
        return (-r["identical_to_published"], -r["token_f1_to_published"], r["loss_active_tokens"])

    def show(r: Dict[str, Any]) -> None:
        print(
            f"identical {r['identical_to_published']}/{r['n']}  F1 {r['token_f1_to_published']:.3f}  "
            f"loss {r['loss_active_tokens']:.3f}  {r['ipa_field']} {r['variant']}", flush=True
        )

    n_screen = min(screen, len(rows))
    screened = [
        decode(ipa_field, dict(zip(_UNTRACED, values)), n_screen)
        for ipa_field in encoded
        for values in product(*_UNTRACED.values())
    ]
    screened.sort(key=rank)
    print(f"Screened {len(screened)} combinations on {n_screen} prompts; best:")
    for r in screened[:5]:
        show(r)
    print("lowest loss:")
    show(min(screened, key=lambda r: r["loss_active_tokens"]))

    final = sorted((decode(r["ipa_field"], r["variant"], len(rows)) for r in screened[:finalists]), key=rank)
    print(f"Best {len(final)} on all {len(rows)} prompts:")
    for r in final:
        show(r)
    print("  ours     :", final[0]["examples"][0])
    print("  published:", want[0])
    best = dict(final[0])
    best["identified"] = best["identical_to_published"] >= 0.9 * len(rows)
    ffn = report["shapes"].get("cross_attn.linear1.weight") or report["shapes"]["resampler.linear1.weight"]
    first = report["shapes"].get("projection.0.weight") or report["shapes"]["projector.0.weight"]
    best["variant"] = {
        **best["variant"], "ffn_dim": ffn[0], "proj_norm": "before" if len(first) == 1 else "after"
    }
    print("IDENTIFIED" if best["identified"] else "NOT IDENTIFIED", json.dumps(best["variant"]))
    report.update(best=best, finalists=final, screened=screened)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"Saved {out_path}")
    return report
