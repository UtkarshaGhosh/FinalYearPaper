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
MBERT_MODEL_NAME = "bert-base-multilingual-cased"
OPUS_MT_MODEL_NAME = "Helsinki-NLP/opus-mt-hi-en"

# Verified reference constants from the matched N=500 benchmark
QWEN_VOCAB_SIZE = 151_936
QWEN_EMBED_DIM = 2560
MBERT_HIDDEN_DIM = 768
DEFAULT_MAX_IPA_LEN = 96
DEFAULT_NUM_SLOTS = 36
DEFAULT_MAX_INJECTED = 24
DEFAULT_TAU = 20.0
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
