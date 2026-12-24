"""Identify how an undocumented adapter checkpoint was built, without running the LLM."""
from __future__ import annotations

import json
import os
from collections import Counter
from itertools import product
from typing import Any, Dict, List, Optional

from .config import DEFAULT_LLM, DEFAULT_MAX_IPA_LEN, MBERT_MODEL_NAME, get_device, load_input_embeddings
from .data import get_prompt_fields, load_split
from .eval import _load_adapter
from .model import build_ascii_codebook_mask, ctc_deduplicate_ids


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
    checkpoint_path: str, published_path: str, dataset_path: str, out_path: str, limit: Optional[int] = None
) -> Dict[str, Any]:
    """
    Decode the prompts under every activation, norm order and IPA field, and count
    snapped prompts identical to the published log. A variant near 100% is the
    original. Also reports what masked 'Human' slots preferred before the mask.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    report = _describe(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    print(json.dumps(report, indent=1))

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
    human = next(i for i in tok.encode("Human", add_special_tokens=False))

    results: List[Dict[str, Any]] = []
    for ipa_field, activation, norm_first in product(
        ("hi_ipa_legacy", "hi_ipa"), ("gelu", "relu"), (True, False)
    ):
        variant = {"activation": activation, "norm_first": norm_first}
        adapter, _, _ = _load_adapter(checkpoint_path, DEFAULT_LLM, ipa_field, norm_emb.shape[1], device, variant)
        got: List[str] = []
        human_wanted: Counter = Counter()
        for lo in range(0, len(rows), 16):
            enc = mbert_tok(
                [get_prompt_fields(r, ipa_field)[2] for r in rows[lo : lo + 16]],
                padding="max_length", truncation=True, max_length=DEFAULT_MAX_IPA_LEN, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                h = F.normalize(adapter(enc["input_ids"], enc["attention_mask"]).float(), p=2, dim=-1)
                sims = h @ norm_emb.t()
            unmasked = sims.argmax(dim=-1)
            masked = sims.masked_fill(blocked, -1e9).argmax(dim=-1)
            human_wanted.update(unmasked[masked == human].tolist())
            for ids in masked.tolist():
                keep = ctc_deduplicate_ids(ids, tok.pad_token_id, tok.eos_token_id) or [ids[0]]
                got.append(tok.decode(keep, skip_special_tokens=True).strip())
        same = sum(g == w for g, w in zip(got, want))
        results.append({
            "ipa_field": ipa_field,
            **variant,
            "identical_to_published": same,
            "n": len(rows),
            "human_slots": sum(human_wanted.values()),
            "human_slots_wanted": [[tok.decode([t]), c] for t, c in human_wanted.most_common(5)],
            "examples": got[:3],
        })
        order = "pre-norm" if norm_first else "post-norm"
        print(f"{ipa_field:<14} {activation} {order:<9} identical: {same}/{len(rows)}  e.g. {got[0]!r}", flush=True)
    report["variants"] = sorted(results, key=lambda r: -r["identical_to_published"])
    print("published e.g.", repr(want[0]))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"Saved {out_path}")
    return report
