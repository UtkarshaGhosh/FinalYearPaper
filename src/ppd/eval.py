"""GPU inference: text baselines and adapter evaluation."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

import numpy as np

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_INJECTED,
    DEFAULT_MAX_IPA_LEN,
    DEFAULT_NUM_SLOTS,
    DEFAULT_RESULTS_DIR,
    MBERT_MODEL_NAME,
    OPUS_MT_MODEL_NAME,
    QWEN_MODEL_NAME,
    get_device,
    load_pretrained_with_dtype,
)
from .data import get_prompt_fields, load_split
from .g2p import devanagari_to_roman
from .metrics import analyze_five_way_drift, classify_outcome
from .model import build_adapter_model, build_ascii_codebook_mask, ctc_deduplicate_ids

def run_unified_baselines(
    dataset_path: str = os.path.join(DEFAULT_DATA_DIR, "test_500.json"),
    results_dir: str = DEFAULT_RESULTS_DIR,
    batch_size: int = 8,
) -> None:
    """
    Evaluate B1 (Devanagari), B2 (Raw IPA), B3 (Romanized ITRANS), and
    B4 (OpusMT Translate-Test) on the exact same split with latency & VRAM logs.
    """
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, MarianMTModel, MarianTokenizer

    os.makedirs(results_dir, exist_ok=True)
    device = get_device()
    rows = load_split(dataset_path)

    en_list, hi_list, ipa_list = [], [], []
    for r in rows:
        en, hi, ipa = get_prompt_fields(r)
        en_list.append(en)
        hi_list.append(hi)
        ipa_list.append(ipa)

    roman_list = [devanagari_to_roman(s) for s in hi_list]

    # Translate-Test via OpusMT (76M)
    print(f"Translating {len(hi_list)} prompts with {OPUS_MT_MODEL_NAME}...")
    mt_tok = MarianTokenizer.from_pretrained(OPUS_MT_MODEL_NAME)
    mt_model = MarianMTModel.from_pretrained(OPUS_MT_MODEL_NAME).to(device).eval()
    t0 = time.time()
    mt_en_list: List[str] = []
    with torch.no_grad():
        for i in tqdm(range(0, len(hi_list), 32), desc="OpusMT hi->en"):
            enc = mt_tok(hi_list[i : i + 32], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            gen = mt_model.generate(**enc, max_new_tokens=96)
            mt_en_list.extend(mt_tok.batch_decode(gen, skip_special_tokens=True))
    mt_ms = (time.time() - t0) / max(1, len(hi_list)) * 1000.0
    print(f"OpusMT latency: {mt_ms:.1f} ms/prompt")
    del mt_model, mt_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen Qwen1.5-4B-Chat
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    qwen_tok.padding_side = "left"
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen = load_pretrained_with_dtype(
        AutoModelForCausalLM, QWEN_MODEL_NAME, fp16=True, device_map="auto"
    ).eval()

    def _run_batch(prompts: List[str], tag: str, extra_ms_per_prompt: float = 0.0) -> None:
        outs: List[str] = []
        formatted = [
            qwen_tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
        t_start = time.time()
        with torch.no_grad():
            for i in tqdm(range(0, len(formatted), batch_size), desc=tag):
                enc = qwen_tok(
                    formatted[i : i + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                ).to(qwen.device)
                gen = qwen.generate(
                    **enc,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=qwen_tok.pad_token_id,
                )
                new_toks = gen[:, enc["input_ids"].shape[1] :]
                outs.extend(qwen_tok.batch_decode(new_toks, skip_special_tokens=True))
        qwen_ms = (time.time() - t_start) / max(1, len(prompts)) * 1000.0

        records = [
            {
                "prompt_en": en_list[i],
                "input": prompts[i],
                "generated": outs[i],
                "outcome": classify_outcome(outs[i]),
                "latency_ms_total": round(qwen_ms + extra_ms_per_prompt, 2),
            }
            for i in range(len(prompts))
        ]
        out_path = os.path.join(results_dir, f"unified_{len(prompts)}_{tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f"Saved {out_path} | Total latency: {qwen_ms + extra_ms_per_prompt:.1f} ms/prompt")

    _run_batch(hi_list, "b1_devanagari")
    _run_batch(ipa_list, "b2_raw_ipa")
    _run_batch(roman_list, "b3_romanized")
    _run_batch(mt_en_list, "b4_translate_test", extra_ms_per_prompt=mt_ms)


def evaluate_adapter_checkpoint(
    checkpoint_path: str,
    dataset_path: str = os.path.join(DEFAULT_DATA_DIR, "test_500.json"),
    out_path: str = os.path.join(DEFAULT_RESULTS_DIR, "test_results_direct_aligned.json"),
    use_mask: bool = True,
    use_ctc: bool = True,
    max_injected: int = DEFAULT_MAX_INJECTED,
) -> None:
    """
    Evaluate a trained CrossAttentivePhoneticAdapter via ChatML Embedding Sandwich
    with end-to-end latency profiling (mBERT + adapter + Qwen decoder).
    """
    import torch
    import torch.nn.functional as F
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    rows = load_split(dataset_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    qwen = load_pretrained_with_dtype(
        AutoModelForCausalLM, QWEN_MODEL_NAME, fp16=True, device_map="auto"
    ).eval()
    emb_layer = qwen.get_input_embeddings()
    norm_emb = F.normalize(emb_layer.weight.detach().float(), p=2, dim=-1).to(device)
    vocab_size, qwen_dim = norm_emb.shape

    adapter = build_adapter_model(
        num_slots=cfg.get("num_slots", DEFAULT_NUM_SLOTS),
        qwen_dim=qwen_dim,
        unfreeze_last_k_layers=cfg.get("unfreeze_layers", 2),
        use_cross_attention=cfg.get("use_cross_attention", True),
        use_l2_norm=cfg.get("use_l2_norm", True),
    ).to(device)
    adapter.load_state_dict(state_dict, strict=False)
    adapter.eval()

    ascii_mask = build_ascii_codebook_mask(qwen_tok, vocab_size).to(device)

    # Precompute frozen ChatML prefix and suffix embeddings ("Embedding Sandwich")
    prefix_text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    suffix_text = "<|im_end|>\n<|im_start|>assistant\n"
    prefix_ids = qwen_tok.encode(prefix_text, add_special_tokens=False, return_tensors="pt").to(qwen.device)
    suffix_ids = qwen_tok.encode(suffix_text, add_special_tokens=False, return_tensors="pt").to(qwen.device)
    with torch.no_grad():
        prefix_emb = emb_layer(prefix_ids)
        suffix_emb = emb_layer(suffix_ids)

    records: List[Dict[str, Any]] = []
    enc_times, dec_times = [], []

    with torch.no_grad():
        for r in tqdm(rows, desc="Evaluating Adapter"):
            en, _, ipa = get_prompt_fields(r)

            t0 = time.time()
            enc = mbert_tok(
                [ipa], padding="max_length", truncation=True, max_length=DEFAULT_MAX_IPA_LEN, return_tensors="pt"
            ).to(device)
            h = adapter(enc["input_ids"], enc["attention_mask"])[0]  # (S, D)
            sims = torch.matmul(F.normalize(h.float(), p=2, dim=-1), norm_emb.t())
            if use_mask:
                sims = sims.masked_fill(~ascii_mask.unsqueeze(0), -1e9)
            raw_ids = sims.argmax(dim=-1).tolist()

            if use_ctc:
                snapped_ids = ctc_deduplicate_ids(
                    raw_ids, qwen_tok.pad_token_id, qwen_tok.eos_token_id, max_tokens=max_injected
                )
            else:
                snapped_ids = raw_ids[:max_injected]

            if not snapped_ids:
                snapped_ids = [raw_ids[0]]
            snapped_text = qwen_tok.decode(snapped_ids, skip_special_tokens=True).strip()
            enc_times.append((time.time() - t0) * 1000.0)

            t1 = time.time()
            inj_tensor = torch.tensor([snapped_ids], dtype=torch.long, device=qwen.device)
            inj_emb = emb_layer(inj_tensor)
            full_emb = torch.cat([prefix_emb, inj_emb, suffix_emb], dim=1)
            attn_mask = torch.ones(full_emb.shape[:2], dtype=torch.long, device=qwen.device)
            gen = qwen.generate(
                inputs_embeds=full_emb,
                attention_mask=attn_mask,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=qwen_tok.pad_token_id,
            )
            generated = qwen_tok.decode(gen[0], skip_special_tokens=True).strip()
            dec_times.append((time.time() - t1) * 1000.0)

            records.append({
                "prompt_en": en,
                "snapped_ids": snapped_ids,
                "snapped_keywords": snapped_text,
                "generated": generated,
                "outcome": classify_outcome(generated),
                "drift_5way": analyze_five_way_drift(generated, en),
            })

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(
        f"Saved {out_path} | Mean mBERT+Adapter latency: {np.mean(enc_times):.1f} ms | "
        f"Mean Qwen decode latency: {np.mean(dec_times):.1f} ms | "
        f"Total: {np.mean(enc_times) + np.mean(dec_times):.1f} ms/prompt"
    )
