"""Adapter training against frozen input embeddings (CE, IDF-CE, InfoNCE)."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_IPA_LEN,
    DEFAULT_NUM_SLOTS,
    DEFAULT_PAD_WEIGHT,
    DEFAULT_TAU,
    DEFAULT_VARIANT,
    DEFAULT_LLM,
    MBERT_MODEL_NAME,
    get_device,
    half_precision,
    load_input_embeddings,
    set_seed,
)
from .data import get_prompt_fields, load_split
from .g2p import G2P_ID
from .model import build_adapter_model, build_ascii_codebook_mask

def compute_train_idf_weights(
    train_rows: List[Dict[str, Any]],
    qwen_tokenizer,
    vocab_size: int,
    pad_token_id: int,
    pad_weight: float = DEFAULT_PAD_WEIGHT,
    max_slots: int = DEFAULT_NUM_SLOTS,
):
    """
    Compute Inverse Document Frequency (IDF) class weights strictly on train_4k
    to suppress high-frequency function-word hubs (' the', ' of'). The mean weight of a
    training token is 1, so empty slots weigh the same share of the loss as under `ce`.
    """
    import torch

    doc_freq = np.zeros(vocab_size, dtype=np.float64)
    occurrences = np.zeros(vocab_size, dtype=np.float64)
    n_docs = len(train_rows)
    for row in train_rows:
        en, _, _ = get_prompt_fields(row)
        tids = qwen_tokenizer.encode(en, add_special_tokens=False)[:max_slots]
        np.add.at(occurrences, tids, 1.0)
        doc_freq[list(set(tids))] += 1.0

    idf = np.log((n_docs + 1.0) / (doc_freq + 1.0)) + 1.0
    idf /= np.average(idf, weights=occurrences)
    weights = torch.tensor(idf, dtype=torch.float32)
    weights[pad_token_id] = pad_weight
    return weights


def train_adapter(
    data_dir: str = DEFAULT_DATA_DIR,
    save_path: str = "direct_aligned_ipa_adapter.pth",
    loss_type: str = "ce",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 4e-4,
    weight_decay: float = 0.01,
    tau: float = DEFAULT_TAU,
    num_slots: int = DEFAULT_NUM_SLOTS,
    unfreeze_layers: int = 2,
    use_cross_attention: bool = True,
    use_l2_norm: bool = True,
    seed: int = 42,
    llm: str = DEFAULT_LLM,
    ipa_field: str = "hi_ipa",
    variant: Optional[Dict[str, Any]] = None,
    pad_target: str = "pad",
) -> Dict[str, Any]:
    """
    Train CrossAttentivePhoneticAdapter directly against the LLM's frozen,
    normalized input embedding matrix (zero backpropagation through its
    transformer layers). Supports:
      - `ce`      : uniform active-token cross-entropy (w_pad = 0.05)
      - `idf_ce`  : train-only IDF-weighted cross-entropy (Essential 2)
      - `infonce` : contrastive InfoNCE against in-batch targets + random ASCII tokens (Essential 2)
    All three give empty slots weight w_pad, so each can learn to leave a slot empty.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer

    if os.path.exists(save_path):
        raise FileExistsError(f"{save_path} exists; choose another --save-path")
    set_seed(seed)
    device = get_device()

    train_rows = load_split(os.path.join(data_dir, "train_4k.json"))
    val_rows = load_split(os.path.join(data_dir, "val_500.json"))

    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    qwen_tok = AutoTokenizer.from_pretrained(llm)
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    pad_id = {"pad": qwen_tok.pad_token_id, "eos": qwen_tok.eos_token_id}[pad_target]

    print(f"Extracting frozen embedding matrix from {llm}...")
    qwen_emb = load_input_embeddings(llm)
    vocab_size, qwen_dim = qwen_emb.shape

    norm_emb = F.normalize(qwen_emb, p=2, dim=-1).to(device)  # (|V|, 2560)
    ascii_mask = build_ascii_codebook_mask(qwen_tok, vocab_size).to(device)

    class ParallelIPADataset(Dataset):
        def __init__(self, rows: List[Dict[str, Any]]) -> None:
            self.items = [get_prompt_fields(r, ipa_field) for r in rows]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Tuple[str, str]:
            en, _, ipa = self.items[idx]
            return ipa, en

    def collate_fn(batch: List[Tuple[str, str]]):
        ipas, ens = zip(*batch)
        enc = mbert_tok(
            list(ipas),
            padding="max_length",
            truncation=True,
            max_length=DEFAULT_MAX_IPA_LEN,
            return_tensors="pt",
        )
        targets = torch.full((len(ens), num_slots), pad_id, dtype=torch.long)
        for i, text in enumerate(ens):
            ids = qwen_tok.encode(text, add_special_tokens=False)[:num_slots]
            if ids:
                targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return enc["input_ids"], enc["attention_mask"], targets

    train_loader = DataLoader(ParallelIPADataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(ParallelIPADataset(val_rows), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    adapter = build_adapter_model(
        num_slots=num_slots,
        qwen_dim=qwen_dim,
        unfreeze_last_k_layers=unfreeze_layers,
        use_cross_attention=use_cross_attention,
        use_l2_norm=use_l2_norm,
        variant=variant,
    ).to(device)

    trainable_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in adapter.parameters())
    print(f"Adapter params -> Trainable: {trainable_params/1e6:.2f}M / Total: {total_params/1e6:.2f}M")

    # Configure class weights
    if loss_type == "idf_ce":
        class_weights = compute_train_idf_weights(
            train_rows, qwen_tok, vocab_size, pad_id, DEFAULT_PAD_WEIGHT, num_slots
        ).to(device)
    else:
        class_weights = torch.ones(vocab_size, dtype=torch.float32, device=device)
        class_weights[pad_id] = DEFAULT_PAD_WEIGHT

    optimizer = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        adapter.train()
        tr_loss = 0.0
        for input_ids, attn_mask, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [{loss_type}]", leave=False):
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=half_precision()):
                h = adapter(input_ids, attn_mask)  # (B, S, D)
                h_norm = F.normalize(h, p=2, dim=-1) if use_l2_norm else h

                if loss_type in ("ce", "idf_ce"):
                    logits = tau * torch.matmul(h_norm.float(), norm_emb.t())  # (B, S, |V|)
                    loss = F.cross_entropy(
                        logits.view(-1, vocab_size),
                        targets.view(-1),
                        weight=class_weights,
                    )
                elif loss_type == "infonce":
                    q_vec = h_norm.float().view(-1, qwen_dim)
                    pos_ids = targets.view(-1)
                    # Combine in-batch unique target tokens + 2048 random ASCII negatives
                    ascii_ids = torch.nonzero(ascii_mask, as_tuple=False).squeeze(-1)
                    neg_idx = ascii_ids[torch.randint(0, ascii_ids.numel(), (2048,), device=device)]
                    cand_ids = torch.unique(torch.cat([pos_ids, neg_idx]))
                    cand_emb = norm_emb[cand_ids]  # (C, D)

                    sim = tau * torch.matmul(q_vec, cand_emb.t())  # (B * S, C)
                    # Map each pos_id to its column index in cand_ids
                    pos_col = torch.searchsorted(cand_ids, pos_ids)
                    loss = F.cross_entropy(sim, pos_col, weight=class_weights[cand_ids])
                else:
                    raise ValueError(f"Unsupported loss_type: {loss_type}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())

        tr_loss /= max(1, len(train_loader))

        # Validation pass
        adapter.eval()
        val_loss = 0.0
        with torch.no_grad():
            for input_ids, attn_mask, targets in val_loader:
                input_ids, attn_mask, targets = input_ids.to(device), attn_mask.to(device), targets.to(device)
                h = adapter(input_ids, attn_mask)
                h_norm = F.normalize(h, p=2, dim=-1) if use_l2_norm else h
                logits = tau * torch.matmul(h_norm.float(), norm_emb.t())
                v_loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), weight=class_weights)
                val_loss += float(v_loss.item())
        val_loss /= max(1, len(val_loader))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
        print(f"Epoch {epoch:02d}/{epochs} | train_loss: {tr_loss:.4f} | val_loss: {val_loss:.4f}")

    elapsed_min = (time.time() - t_start) / 60.0
    peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0

    ckpt = {
        # The frozen mBERT layers are public and unchanged, so only trained weights are stored.
        "state_dict": {k: p.detach().cpu() for k, p in adapter.named_parameters() if p.requires_grad},
        "trained_only": True,
        "config": {
            "llm": llm,
            "ipa_field": ipa_field,
            "g2p": G2P_ID if ipa_field == "hi_ipa" else "legacy",
            "device": device.type,
            "autocast": str(half_precision()),
            "loss_type": loss_type,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "tau": tau,
            "num_slots": num_slots,
            "unfreeze_layers": unfreeze_layers,
            "use_cross_attention": use_cross_attention,
            "use_l2_norm": use_l2_norm,
            "pad_target": pad_target,
            "variant": {**DEFAULT_VARIANT, **(variant or {})},
            "seed": seed,
            "trainable_params": trainable_params,
            "elapsed_min": round(elapsed_min, 2),
            "peak_vram_gb": round(peak_gb, 2),
        },
        "history": history,
    }
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(ckpt, save_path)
    print(f"Saved checkpoint -> {save_path} ({elapsed_min:.2f} min | Peak VRAM: {peak_gb:.2f} GB)")
    return ckpt["config"]
