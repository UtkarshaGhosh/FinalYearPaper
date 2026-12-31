"""Constants, model names and small shared helpers."""
from __future__ import annotations

import inspect
import os
import random
import re

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA_DIR = "data"
DEFAULT_RESULTS_DIR = "results"
DEFAULT_FIG_PATH = os.path.join("paper", "Images", "fig2_outcomes.png")

QWEN_MODEL_NAME = "Qwen/Qwen1.5-4B-Chat"
DEFAULT_LLM = QWEN_MODEL_NAME
QUANT_CHOICES = ("none", "bf16", "8bit", "4bit")
MBERT_MODEL_NAME = "bert-base-multilingual-cased"
OPUS_MT_MODEL_NAME = "Helsinki-NLP/opus-mt-hi-en"

# Verified reference constants from the matched N=500 benchmark
QWEN_VOCAB_SIZE = 151_936
QWEN_EMBED_DIM = 2560
MBERT_HIDDEN_DIM = 768
DEFAULT_MAX_IPA_LEN = 96
DEFAULT_NUM_SLOTS = 36
# Inference masks: allowed characters, and minimum length without surrounding space.
# "ascii" is the documented mask. The published log contains no digits and no
# one-character tokens, so it used a stricter one. "letters_quote_min2" reproduces it;
# the other *_min2 letter masks do so equally well.
_ASCII_CHARS = r"A-Za-z0-9\s.,!?;:'\"()\-/+*=_%"
CODEBOOKS = {
    "ascii": (_ASCII_CHARS, 1),
    "ascii_min2": (_ASCII_CHARS, 2),
    "letters_basic_min2": (r"A-Za-z\s.,!?'\-", 2),
    "letters_ending_min2": (r"A-Za-z\s.,!?'", 2),
    "letters_quote_min2": (r"A-Za-z\s.,'", 2),
    "letters_quote": (r"A-Za-z\s.,'", 1),
}

# How the adapter's layers are wired. The published checkpoint used another variant;
# `probe-checkpoint` identifies it and `--variant` applies it.
DEFAULT_VARIANT = {
    "ffn_dim": 3072,             # cross-attention feed-forward width
    "activation": "gelu",        # cross-attention activation: gelu | relu
    "norm_first": True,          # normalize before (True) or after each sublayer
    "proj_norm": "before",       # projector LayerNorm: before or after its first linear layer
    "proj_activation": "gelu",   # gelu | relu | silu | tanh
    "prior": "add",              # interpolated states: add to queries | none | residual after attention
    "memory_mask": True,         # hide IPA padding from cross-attention
}
DEFAULT_MAX_INJECTED = 24
DEFAULT_TAU = 20.0
# Token that fills unused target slots. The authors' notebooks set pad = eos, i.e.
# <|im_end|>; its nearest ASCII-mask neighbour is 'Human', <|endoftext|>'s is ')\n\n'.
PAD_TARGETS = {"pad": "<|endoftext|>", "eos": "<|im_end|>"}
DEFAULT_PAD_WEIGHT = 0.05


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Return CUDA device if available, else CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dtype_key(model_cls) -> str:
    return "dtype" if "dtype" in inspect.signature(model_cls.from_pretrained).parameters else "torch_dtype"


def load_pretrained_with_dtype(model_cls, model_name: str, fp16: bool = True, **kwargs):
    """Load HF models cleanly across Transformers v4 (`torch_dtype`) and v5+ (`dtype`)."""
    import torch

    if fp16:
        sig = inspect.signature(model_cls.from_pretrained)
        if "dtype" in sig.parameters:
            kwargs["dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = torch.float16
    return model_cls.from_pretrained(model_name, **kwargs)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def devanagari_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    dev = sum("\u0900" <= c <= "\u097F" for c in letters)
    return dev / len(letters)


def half_precision():
    """FP16 on GPU. CPUs have no fast FP16 kernels, so they use BF16 instead."""
    import torch

    return torch.float16 if torch.cuda.is_available() else torch.bfloat16


def run_slug(llm: str, quant: str = "none") -> str:
    """
    Directory name for one LLM + precision, e.g. `qwen1.5-4b-chat_fp16`.
    Unquantized CPU runs get `_cpu-bf16`, so they never mix with GPU results.
    """
    precision = quant
    if quant == "none":
        import torch

        precision = "fp16" if torch.cuda.is_available() else "cpu-bf16"
    return f"{llm.rstrip('/').split('/')[-1].lower()}_{precision}"


def default_run_dir(llm: str, quant: str = "none") -> str:
    """New runs go here so they never overwrite the published or Phase 0 logs."""
    return os.path.join(DEFAULT_RESULTS_DIR, "phase1", run_slug(llm, quant))


def cached_revision(llm: str):
    """Commit of the downloaded model, read from the cache path; None for a local folder."""
    from huggingface_hub import try_to_load_from_cache

    if os.path.isdir(llm):
        return None
    path = try_to_load_from_cache(llm, "config.json")
    return os.path.basename(os.path.dirname(path)) if isinstance(path, str) else None


def load_llm(llm: str, quant: str = "none"):
    """Load a frozen causal LM in FP16, in BF16 (for models that overflow in FP16), or in 8-/4-bit."""
    import torch
    from transformers import AutoModelForCausalLM

    if quant in ("none", "bf16"):
        dtype = half_precision() if quant == "none" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(llm, **{_dtype_key(AutoModelForCausalLM): dtype}, device_map="auto")
    elif quant in QUANT_CHOICES:
        from transformers import BitsAndBytesConfig

        if quant == "8bit":
            bnb = BitsAndBytesConfig(load_in_8bit=True)
        else:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        model = load_pretrained_with_dtype(
            AutoModelForCausalLM, llm, fp16=True, device_map="auto", quantization_config=bnb
        )
    else:
        raise ValueError(f"unknown quant: {quant}")
    return model.eval()


def load_input_embeddings(llm: str):
    """
    Return the LLM's input embedding matrix as float32 on CPU.

    Reads only the shard holding it, so 7B+ models fit in Colab RAM. The FP16
    round trip matches what `from_pretrained(dtype=float16)` gives. Falls back to
    a full load when the repo has no recognizable safetensors embedding.
    """
    import json

    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from safetensors import safe_open

    def fetch(name: str) -> str:
        return os.path.join(llm, name) if os.path.isdir(llm) else hf_hub_download(llm, name)

    try:
        try:
            with open(fetch("model.safetensors.index.json"), encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            shards = {k: v for k, v in weight_map.items() if k.endswith("embed_tokens.weight")}
        except (EntryNotFoundError, FileNotFoundError):
            with safe_open(fetch("model.safetensors"), "pt") as f:
                shards = {k: "model.safetensors" for k in f.keys() if k.endswith("embed_tokens.weight")}
        if len(shards) == 1:
            key, shard = next(iter(shards.items()))
            with safe_open(fetch(shard), "pt") as f:
                return f.get_tensor(key).to(torch.float16).float()
    except (EntryNotFoundError, FileNotFoundError):
        pass

    from transformers import AutoModelForCausalLM

    model = load_pretrained_with_dtype(AutoModelForCausalLM, llm, fp16=True, device_map="cpu")
    return model.get_input_embeddings().weight.detach().float().clone()
