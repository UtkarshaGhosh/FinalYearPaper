"""Adapter architecture, ASCII codebook mask and CTC-style dedup."""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from .config import DEFAULT_FFN_DIM, DEFAULT_MAX_INJECTED, DEFAULT_NUM_SLOTS, MBERT_MODEL_NAME, QWEN_EMBED_DIM

def build_ascii_codebook_mask(qwen_tokenizer, vocab_size: int):
    """
    Build a principled, zero-leakage binary English ASCII mask M in {0,1}^{|V|}.
    Permits clean ASCII alphanumeric/punctuation tokens; excludes CJK, Arabic,
    Devanagari, control tokens, and special ChatML tokens.
    """
    import torch

    mask = torch.zeros(vocab_size, dtype=torch.bool)
    special_ids = set(getattr(qwen_tokenizer, "all_special_ids", []))
    valid_re = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"()\-/+*=_%]+$")

    limit = min(vocab_size, len(qwen_tokenizer))
    for tid in range(limit):
        if tid in special_ids:
            continue
        piece = qwen_tokenizer.decode([tid], skip_special_tokens=False)
        if piece and valid_re.match(piece) and piece.strip() != "":
            mask[tid] = True
    return mask


def ctc_deduplicate_ids(
    token_ids: Sequence[int],
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_INJECTED,
) -> List[int]:
    """
    CTC-style consecutive duplicate collapse (y_t != y_{t-1}) with optional
    pad/EOS stripping and truncation to `max_tokens`.
    """
    deduped: List[int] = []
    prev = None
    skip_ids = {x for x in (pad_token_id, eos_token_id) if x is not None}
    for tid in token_ids:
        tid_int = int(tid)
        if tid_int in skip_ids:
            prev = tid_int
            continue
        if tid_int != prev:
            deduped.append(tid_int)
            prev = tid_int
        if len(deduped) >= max_tokens:
            break
    return deduped


def build_adapter_model(
    num_slots: int = DEFAULT_NUM_SLOTS,
    qwen_dim: int = QWEN_EMBED_DIM,
    unfreeze_last_k_layers: int = 2,
    use_cross_attention: bool = True,
    use_l2_norm: bool = True,
    mbert_name: str = MBERT_MODEL_NAME,
    ffn_dim: int = DEFAULT_FFN_DIM,
    activation: str = "gelu",
    norm_first: bool = True,
):
    """Factory returning an instantiated `CrossAttentivePhoneticAdapter`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class CrossAttentivePhoneticAdapter(nn.Module):
        """
        Non-Autoregressive (NAR) Phonetic-to-Lexical Prompt Decoder.
        Encodes IPA via partially frozen mBERT, resamples to `num_slots` via
        linear interpolation prior + learnable slot queries + 8-head cross-attention,
        and projects into Qwen's 2560-D native embedding space.
        """

        def __init__(self) -> None:
            super().__init__()
            self.num_slots = num_slots
            self.use_cross_attention = use_cross_attention
            self.use_l2_norm = use_l2_norm

            self.encoder = AutoModel.from_pretrained(mbert_name)
            hidden_dim = self.encoder.config.hidden_size  # 768

            # Freeze all mBERT parameters, then selectively unfreeze last K encoder layers
            for param in self.encoder.parameters():
                param.requires_grad = False
            if unfreeze_last_k_layers > 0:
                total_layers = len(self.encoder.encoder.layer)
                for layer_idx in range(total_layers - unfreeze_last_k_layers, total_layers):
                    for param in self.encoder.encoder.layer[layer_idx].parameters():
                        param.requires_grad = True

            self.slot_queries = nn.Parameter(torch.randn(1, num_slots, hidden_dim) * 0.02)

            if use_cross_attention:
                self.resampler = nn.TransformerDecoderLayer(
                    d_model=hidden_dim,
                    nhead=8,
                    dim_feedforward=ffn_dim,
                    dropout=0.1,
                    activation=activation,
                    batch_first=True,
                    norm_first=norm_first,
                )
            else:
                self.resampler = None

            self.projector = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 1024),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(1024, qwen_dim),
            )

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            # Monotonic positional prior via linear interpolation (B, L_ipa, 768) -> (B, num_slots, 768)
            prior = F.interpolate(
                enc_out.transpose(1, 2), size=self.num_slots, mode="linear", align_corners=False
            ).transpose(1, 2)
            queries = prior + self.slot_queries.expand(enc_out.size(0), -1, -1)

            if self.resampler is not None:
                key_padding_mask = attention_mask == 0
                resampled = self.resampler(
                    tgt=queries,
                    memory=enc_out,
                    memory_key_padding_mask=key_padding_mask,
                )
            else:
                resampled = queries

            projected = self.projector(resampled)
            if self.use_l2_norm:
                projected = F.normalize(projected, p=2, dim=-1)
            return projected

    return CrossAttentivePhoneticAdapter()
