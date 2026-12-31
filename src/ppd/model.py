"""Adapter architecture, ASCII codebook mask and CTC-style dedup."""
from __future__ import annotations

import re
from typing import Any, Collection, Dict, List, Optional, Sequence, Set

from .config import CODEBOOKS, DEFAULT_MAX_INJECTED, DEFAULT_NUM_SLOTS, DEFAULT_VARIANT, MBERT_MODEL_NAME, QWEN_EMBED_DIM

_BYTE_PIECE = re.compile(r"<0x[0-9A-Fa-f]{2}>")


def token_text(tok, tid: int) -> str:
    """
    Text of one token as it reads inside a sentence. SentencePiece decoders may drop the
    leading space of a lone token (Phi-3 does), so it is read from the vocabulary piece.
    """
    text = tok.decode([tid], skip_special_tokens=False)
    piece = tok.convert_ids_to_tokens(tid)
    if isinstance(piece, str) and piece.startswith("\u2581") and not text.startswith(" "):
        return piece.replace("\u2581", " ")
    return text


def build_ascii_codebook_mask(qwen_tokenizer, vocab_size: int, codebook: str = "ascii"):
    """
    Build a principled, zero-leakage binary English ASCII mask M in {0,1}^{|V|}.
    Permits clean ASCII alphanumeric/punctuation tokens; excludes CJK, Arabic,
    Devanagari, control tokens, and special ChatML tokens.
    """
    import torch

    mask = torch.zeros(vocab_size, dtype=torch.bool)
    special_ids = set(getattr(qwen_tokenizer, "all_special_ids", []))
    chars, min_chars = CODEBOOKS[codebook]
    valid_re = re.compile(f"^[{chars}]+$")

    limit = min(vocab_size, len(qwen_tokenizer))
    for tid in range(limit):
        if tid in special_ids:
            continue
        # Raw-byte fallbacks such as <0x41> duplicate letters; the tokenizers never use them for ASCII.
        if _BYTE_PIECE.fullmatch(str(qwen_tokenizer.convert_ids_to_tokens(tid))):
            continue
        piece = token_text(qwen_tokenizer, tid)
        if piece and valid_re.match(piece) and len(piece.strip()) >= min_chars:
            mask[tid] = True
    return mask


def digit_token_ids(tok, vocab_size: int) -> Set[int]:
    return {i for i in range(min(vocab_size, len(tok))) if re.fullmatch(r"\s*[0-9]+", token_text(tok, i))}


def empty_token_id(tok, config: Dict[str, Any]) -> int:
    """The token that filled unused target slots when this checkpoint was trained."""
    eos = config.get("pad_target") == "eos" or tok.pad_token_id is None
    return tok.eos_token_id if eos else tok.pad_token_id


def ctc_deduplicate_ids(
    token_ids: Sequence[int],
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_INJECTED,
    keep_repeats: Collection[int] = (),
) -> List[int]:
    """
    CTC-style consecutive duplicate collapse (y_t != y_{t-1}) with optional
    pad/EOS stripping and truncation to `max_tokens`. Tokens in `keep_repeats` are never
    merged: "100" is the tokens 1, 0, 0 in some vocabularies.
    """
    deduped: List[int] = []
    prev = None
    skip_ids = {x for x in (pad_token_id, eos_token_id) if x is not None}
    for tid in token_ids:
        tid_int = int(tid)
        if tid_int in skip_ids:
            prev = tid_int
            continue
        if tid_int != prev or tid_int in keep_repeats:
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
    variant: Optional[Dict[str, Any]] = None,
):
    """Factory returning an instantiated `CrossAttentivePhoneticAdapter`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    unknown = set(variant or {}) - set(DEFAULT_VARIANT)
    if unknown:
        raise ValueError(f"unknown adapter variant settings: {sorted(unknown)}")
    v = {**DEFAULT_VARIANT, **(variant or {})}
    proj_acts = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}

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
            self.prior = v["prior"]
            self.memory_mask = v["memory_mask"]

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
                    dim_feedforward=v["ffn_dim"],
                    dropout=0.1,
                    activation=v["activation"],
                    batch_first=True,
                    norm_first=v["norm_first"],
                )
            else:
                self.resampler = None

            proj_act = proj_acts[v["proj_activation"]]()
            if v["proj_norm"] == "before":
                self.projector = nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, 1024),
                    proj_act,
                    nn.Dropout(0.1),
                    nn.Linear(1024, qwen_dim),
                )
            else:
                self.projector = nn.Sequential(
                    nn.Linear(hidden_dim, 1024), proj_act, nn.LayerNorm(1024), nn.Linear(1024, qwen_dim)
                )

        def rewire(self, activation: str, norm_first: bool, proj_activation: str, prior: str, memory_mask: bool) -> None:
            """Change the settings that leave no trace in the weights (used by the checkpoint probe)."""
            self.resampler.activation = {"gelu": F.gelu, "relu": F.relu}[activation]
            self.resampler.norm_first = norm_first
            idx = next(i for i, m in enumerate(self.projector) if isinstance(m, tuple(proj_acts.values())))
            self.projector[idx] = proj_acts[proj_activation]()
            self.prior = prior
            self.memory_mask = memory_mask

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return self.decode_slots(enc_out, attention_mask)

        def decode_slots(self, enc_out: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            # Monotonic positional prior via linear interpolation (B, L_ipa, 768) -> (B, num_slots, 768)
            prior = F.interpolate(
                enc_out.transpose(1, 2), size=self.num_slots, mode="linear", align_corners=False
            ).transpose(1, 2)
            queries = self.slot_queries.expand(enc_out.size(0), -1, -1)
            if self.prior == "add":
                queries = prior + queries

            if self.resampler is not None:
                key_padding_mask = attention_mask == 0 if self.memory_mask else None
                resampled = self.resampler(
                    tgt=queries,
                    memory=enc_out,
                    memory_key_padding_mask=key_padding_mask,
                )
            else:
                resampled = queries
            if self.prior == "residual":
                resampled = resampled + prior

            projected = self.projector(resampled)
            if self.use_l2_norm:
                projected = F.normalize(projected, p=2, dim=-1)
            return projected

    return CrossAttentivePhoneticAdapter()
