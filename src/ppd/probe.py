"""Identify how an undocumented adapter checkpoint was built, without running the LLM."""
from __future__ import annotations

import json
import os
from collections import Counter
from difflib import SequenceMatcher
from itertools import product
from typing import Any, Dict, List, Optional

import numpy as np

from .config import CODEBOOKS, DEFAULT_LLM, DEFAULT_TAU, MBERT_MODEL_NAME, PAD_TARGETS, get_device, load_input_embeddings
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

_IPA_LENGTHS = (96, 128)

# Rule-based converter the authors' notebooks applied at test time. The training
# data came from Epitran, so using this one is a train/test mismatch.
_NB_VOWELS = {
    "अ": "ə", "आ": "aː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː", "ऋ": "rɪ", "ए": "eː", "ऐ": "ɛː", "ओ": "oː",
    "औ": "ɔː", "ा": "aː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː", "ृ": "rɪ", "े": "eː", "ै": "ɛː", "ो": "oː",
    "ौ": "ɔː", "्": "", "ं": "\u0303", "ँ": "\u0303", "ः": "h",
}
_NB_CONSONANTS = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ", "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ", "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m", "य": "j", "र": "r", "ल": "l", "व": "ʋ", "श": "ʃ",
    "ष": "ʂ", "स": "s", "ह": "ɦ",
}


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def notebook_rule_ipa(text: str) -> str:
    out: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in _NB_CONSONANTS:
            follows = i + 1 < len(text) and text[i + 1] in _NB_VOWELS
            out.append(_NB_CONSONANTS[ch] + (_NB_VOWELS[text[i + 1]] if follows else "ə"))
            i += 2 if follows else 1
        else:
            out.append(_NB_VOWELS.get(ch, ch))
            i += 1
    return "".join(out)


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
    finalists: int = 5,
) -> Dict[str, Any]:
    """
    Find the wiring that makes a checkpoint reproduce the published log.

    Every wiring is screened on the first `screen` prompts with a loose and a strict
    mask; the best wirings are then tried with every mask, and the best few
    combinations decode all prompts. Ranking uses mean text similarity, because a
    single short prompt can match exactly by chance. The reported loss (cross-entropy against the English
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
    blocked = {name: ~build_ascii_codebook_mask(tok, norm_emb.shape[0], name).to(device) for name in CODEBOOKS}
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

    # The encoder does not depend on the wiring, so it runs once per input.
    ipa_texts = {f: [get_prompt_fields(r, f)[2] for r in rows] for f in ("hi_ipa_legacy", "hi_ipa")}
    ipa_texts["notebook_rules"] = [notebook_rule_ipa(get_prompt_fields(r)[1]) for r in rows]
    encoded = {}
    for ipa_field, max_len in product(ipa_texts, _IPA_LENGTHS):
        batches = []
        for lo in range(0, len(rows), 16):
            enc = mbert_tok(
                ipa_texts[ipa_field][lo : lo + 16],
                padding="max_length", truncation=True, max_length=max_len, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                states = adapter.encoder(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                ).last_hidden_state
            batches.append((states, enc["attention_mask"]))
        encoded[ipa_field, max_len] = batches

    def decode(ipa_field: str, max_len: int, variant: Dict[str, Any], n: int, codebooks) -> List[Dict[str, Any]]:
        adapter.rewire(**variant)
        got: Dict[str, List[str]] = {c: [] for c in codebooks}
        human_wanted: Dict[str, Counter] = {c: Counter() for c in codebooks}
        unmasked_wins: Counter = Counter()
        loss_sum = 0.0
        for b, (states, mask) in enumerate(encoded[ipa_field, max_len]):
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
            unmasked_wins.update(unmasked.flatten().tolist())
            for c in codebooks:
                masked = sims.masked_fill(blocked[c], -1e9).argmax(dim=-1)
                human_wanted[c].update(unmasked[masked == human].tolist())
                for ids in masked.tolist():
                    keep = ctc_deduplicate_ids(ids, tok.pad_token_id, tok.eos_token_id) or [ids[0]]
                    got[c].append(tok.decode(keep, skip_special_tokens=True).strip())
        return [{
            "codebook": c,
            "ipa_field": ipa_field,
            "max_ipa_len": max_len,
            "variant": variant,
            "n": n,
            "identical_to_published": sum(g == w for g, w in zip(got[c], want)),
            "similarity_to_published": round(sum(_similarity(g, w) for g, w in zip(got[c], want)) / n, 4),
            "token_f1_to_published": round(sum(token_f1(g, w) for g, w in zip(got[c], want)) / n, 4),
            "loss_active_tokens": round(loss_sum / int((targets[:n] != -100).sum()), 4),
            "human_slots": sum(human_wanted[c].values()),
            "human_slots_wanted": [[tok.decode([t]), c] for t, c in human_wanted[c].most_common(5)],
            "slots_won_before_mask": {t: unmasked_wins[tok.convert_tokens_to_ids(t)] for t in PAD_TARGETS.values()},
            "examples": got[c][:12],
        } for c in codebooks]

    def save_slots(path: str, wirings) -> None:
        """Top candidates per slot, so the mask can be worked out later without the checkpoint."""
        arrays: Dict[str, Any] = {"wirings": np.array([json.dumps(w) for w in wirings])}
        for i, (ipa_field, max_len, variant) in enumerate(wirings):
            adapter.rewire(**variant)
            top, raw = [], []
            for states, mask in encoded[ipa_field, max_len]:
                with torch.no_grad():
                    sims = F.normalize(adapter.decode_slots(states, mask).float(), p=2, dim=-1) @ norm_emb.t()
                raw.append(sims.topk(8, dim=-1).indices.cpu())
                top.append(sims.masked_fill(blocked["ascii"], -1e9).topk(100, dim=-1).indices.cpu())
            arrays[f"ascii_top100_{i}"] = torch.cat(top).int().numpy()
            arrays[f"unmasked_top8_{i}"] = torch.cat(raw).int().numpy()
        np.savez_compressed(path, **arrays)

    def rank(r: Dict[str, Any]):
        return (-r["similarity_to_published"], -r["identical_to_published"], r["loss_active_tokens"])

    def show(r: Dict[str, Any]) -> None:
        print(
            f"identical {r['identical_to_published']}/{r['n']}  similarity {r['similarity_to_published']:.3f}  "
            f"loss {r['loss_active_tokens']:.3f}  {r['codebook']}  {r['ipa_field']} len {r['max_ipa_len']} {r['variant']}", flush=True
        )

    n_screen = min(screen, len(rows))
    screened = [
        r
        for ipa_field, max_len in encoded
        for values in product(*_UNTRACED.values())
        for r in decode(ipa_field, max_len, dict(zip(_UNTRACED, values)), n_screen, ("ascii", "letters_quote_min2"))
    ]
    screened.sort(key=rank)
    wirings = []
    for r in screened:
        key = (r["ipa_field"], r["max_ipa_len"], r["variant"])
        if key not in wirings:
            wirings.append(key)
    screened += [
        r for key in wirings[:12] for r in decode(*key, n_screen, [c for c in CODEBOOKS if c not in ("ascii", "letters_quote_min2")])
    ]
    screened.sort(key=rank)
    print(f"Screened {len(screened)} combinations on {n_screen} prompts; best:")
    for r in screened[:5]:
        show(r)
    print("lowest loss:")
    show(min(screened, key=lambda r: r["loss_active_tokens"]))

    final = sorted((
        decode(r["ipa_field"], r["max_ipa_len"], r["variant"], len(rows), [r["codebook"]])[0]
        for r in screened[:finalists]
    ), key=rank)
    print(f"Best {len(final)} on all {len(rows)} prompts:")
    for r in final:
        show(r)
    for g, w in zip(final[0]["examples"][:5], want):
        print(f"  ours     : {g!r}\n  published: {w!r}")
    best = dict(final[0])
    print("  'Human' slots wanted:", best["human_slots_wanted"])
    print("  slots won before the mask:", best["slots_won_before_mask"])
    best["identified"] = best["identical_to_published"] >= 0.9 * len(rows)
    ffn = report["shapes"].get("cross_attn.linear1.weight") or report["shapes"]["resampler.linear1.weight"]
    first = report["shapes"].get("projection.0.weight") or report["shapes"]["projector.0.weight"]
    best["variant"] = {
        **best["variant"], "ffn_dim": ffn[0], "proj_norm": "before" if len(first) == 1 else "after"
    }
    print("IDENTIFIED" if best["identified"] else "NOT IDENTIFIED", best["codebook"], json.dumps(best["variant"]))
    report.update(best=best, finalists=final, screened=screened)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    slots_path = os.path.splitext(out_path)[0] + "_slots.npz"
    save_slots(slots_path, wirings[:3])
    print(f"Saved {out_path} and {slots_path}")
    return report
