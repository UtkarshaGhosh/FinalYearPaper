"""
Checks before a new LLM is used (Phase 1, step 2).

`audit_tokenizers` needs no weights: chat format, leading spaces, mask coverage.
`run_gate` loads the model: the adapter feeds embeddings while the baselines feed
token ids, so the two paths must give the same greedy replies to the same prompt.
Both read val_500 and train_4k only.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import CODEBOOKS, DEFAULT_DATA_DIR, DEFAULT_NUM_SLOTS, default_run_dir
from .data import get_prompt_fields, load_split
from .eval import INSTRUCTIONS, _load_tokenizer, _versions, chat_sandwich, left_pad_embeddings
from .model import build_ascii_codebook_mask, token_text


MAX_EMPTY = 0.1


def _encode(tok, text: str) -> List[int]:
    return tok.encode(text, add_special_tokens=False)


def split_encoding(tok, llm: str, instruction: str, prompts: Sequence[str]) -> List[Dict[str, List[int]]]:
    """
    Token ids of each formatted prompt, tokenized whole (baselines) and in three parts
    (adapter). They may differ by a token at the joins, which the audit counts.
    """
    prefix, suffix = chat_sandwich(tok, llm, instruction)
    head, tail = _encode(tok, prefix), _encode(tok, suffix)
    return [{"whole": _encode(tok, prefix + p + suffix), "parts": head + _encode(tok, p) + tail} for p in prompts]


def _write(path: str, report: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"Saved {path}")


def audit_one(llm: str, train_en: Sequence[str], val: Sequence[Sequence[str]]) -> Dict[str, Any]:
    from transformers import AutoConfig

    tok = _load_tokenizer(llm)
    cfg = AutoConfig.from_pretrained(llm)
    vocab = cfg.vocab_size
    gold = [t for en in train_en for t in _encode(tok, en)[:DEFAULT_NUM_SLOTS]]
    counts = Counter(gold)
    lost = [t for t in counts if token_text(tok, t) != tok.decode([t], skip_special_tokens=False)]
    masks = {}
    for name in ("ascii", "letters_quote_min2"):
        mask = build_ascii_codebook_mask(tok, vocab, name).numpy()
        blocked = Counter({t: c for t, c in counts.items() if not mask[t]})
        masks[name] = {
            "tokens": int(mask.sum()),
            "train_gold_covered_pct": round(100 * float(np.mean(mask[gold])), 2),
            "most_blocked": [[token_text(tok, t), c] for t, c in blocked.most_common(8)],
        }
    prompts = [text for row in val for text in row[:2]]
    joins = {
        i: sum(e["whole"] != e["parts"] for e in split_encoding(tok, llm, i, prompts)) for i in INSTRUCTIONS
    }
    return {
        "revision": getattr(cfg, "_commit_hash", None),
        "vocab_size": vocab, "tokenizer_len": len(tok), "tied_embeddings": bool(cfg.tie_word_embeddings),
        "pad": tok.pad_token, "eos": tok.eos_token,
        "chat": {i: list(chat_sandwich(tok, llm, i)) for i in INSTRUCTIONS},
        "gold_tokens_losing_space_when_decoded_alone_pct": round(100 * sum(counts[t] for t in lost) / len(gold), 1),
        "round_trip_ok_pct": round(100 * float(np.mean([
            tok.decode(_encode(tok, p), skip_special_tokens=True).strip() == p.strip() for p in prompts
        ])), 1),
        "prompts_tokenized_differently_in_parts": {"of": len(prompts), **joins},
        "masks": masks,
    }


def audit_tokenizers(llms: Sequence[str], out_path: str, data_dir: str = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    if os.path.exists(out_path):
        raise FileExistsError(out_path)
    train_en = [get_prompt_fields(r)[0] for r in load_split(os.path.join(data_dir, "train_4k.json"))]
    val = [get_prompt_fields(r) for r in load_split(os.path.join(data_dir, "val_500.json"))]
    report = {}
    for llm in llms:
        r = report[llm] = audit_one(llm, train_en, val)
        cover = ", ".join(f"{k} {v['tokens']:,} tokens / {v['train_gold_covered_pct']}% of gold" for k, v in r["masks"].items())
        print(f"{llm}\n  masks: {cover}\n  lost spaces {r['gold_tokens_losing_space_when_decoded_alone_pct']}% | "
              f"round trip {r['round_trip_ok_pct']}% | split differs {r['prompts_tokenized_differently_in_parts']}")
    _write(out_path, report)
    return report


def compare_paths(model, tok, sequences: Sequence[List[int]], batch_size: int, max_new_tokens: int) -> List[Dict[str, Any]]:
    """Greedy new tokens for each id sequence, fed once as ids and once as embeddings."""
    import torch

    emb = model.get_input_embeddings()
    kwargs = dict(
        max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, repetition_penalty=1.0
    )
    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for lo in range(0, len(sequences), batch_size):
            batch = sequences[lo:lo + batch_size]
            width = max(map(len, batch))
            ids = torch.tensor([[tok.pad_token_id] * (width - len(s)) + s for s in batch], device=model.device)
            mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in batch], device=model.device)
            # Through the layer, never its weight: some models (Gemma) scale here.
            embeds, embeds_mask = left_pad_embeddings([emb(torch.tensor(s, device=model.device)) for s in batch])
            finite = torch.isfinite(model(input_ids=ids, attention_mask=mask).logits[:, -1].float()).all(dim=-1).tolist()
            a = model.generate(input_ids=ids, attention_mask=mask, **kwargs)[:, width:].tolist()
            b = model.generate(inputs_embeds=embeds, attention_mask=embeds_mask, **kwargs).tolist()
            for x, y, ok in zip(a, b, finite):
                rows.append({"same": x == y, "finite": ok, "ids": x, "embeds": y})
    return rows


def run_gate(
    llm: str, quant: str = "none", n: int = 16, batch_size: int = 8, max_new_tokens: int = 32,
    data_dir: str = DEFAULT_DATA_DIR, out_path: Optional[str] = None,
) -> bool:
    """
    Pass only if every reply is identical, every first-token score is finite, and at most
    MAX_EMPTY of the replies are empty (equal empty replies would prove nothing).
    """
    from .config import load_llm

    out_path = out_path or os.path.join(default_run_dir(llm, quant), "gate.json")
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; delete it to repeat the gate")
    tok = _load_tokenizer(llm)
    model = load_llm(llm, quant)
    val = [get_prompt_fields(r) for r in load_split(os.path.join(data_dir, "val_500.json"))[:n]]
    prompts = [text for row in val for text in row[:2]]
    report: Dict[str, Any] = {
        "llm": llm, "quant": quant, "dtype": str(model.dtype), "revision": getattr(model.config, "_commit_hash", None),
        **_versions(), "prompts": len(prompts), "max_new_tokens": max_new_tokens, "settings": {},
    }
    for instruction in INSTRUCTIONS:
        encoded = [e["parts"] for e in split_encoding(tok, llm, instruction, prompts)]
        rows = compare_paths(model, tok, encoded, batch_size, max_new_tokens)
        texts = [tok.decode(r["ids"], skip_special_tokens=True).strip() for r in rows]
        report["settings"][instruction] = {
            "identical": sum(r["same"] for r in rows), "finite": sum(r["finite"] for r in rows),
            "empty_replies": sum(not t for t in texts),
            "mismatches": [
                {"prompt": p, "ids": t, "embeds": tok.decode(r["embeds"], skip_special_tokens=True).strip()}
                for p, t, r in zip(prompts, texts, rows) if not r["same"]
            ],
            "samples": [{"prompt": p, "reply": t} for p, t in list(zip(prompts, texts))[:6]],
        }
    settings = report["settings"].values()
    report["passed"] = all(
        s["identical"] == s["finite"] == len(prompts) and s["empty_replies"] <= MAX_EMPTY * len(prompts) for s in settings
    )
    for name, s in report["settings"].items():
        print(f"instruction={name}: {s['identical']}/{len(prompts)} identical, {s['finite']} finite, {s['empty_replies']} empty")
        for x in s["samples"][:4]:
            print(f"   {x['prompt'][:60]!r} -> {x['reply'][:90]!r}")
    print("GATE PASSED" if report["passed"] else "GATE FAILED")
    _write(out_path, report)
    return report["passed"]
