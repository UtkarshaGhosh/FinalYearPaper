"""Per-stage wall-clock timing with CUDA synchronization."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict


def cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageTimer:
    """Accumulates seconds per named stage; the GPU is drained at both edges."""

    def __init__(self) -> None:
        self.seconds: Dict[str, float] = defaultdict(float)

    @contextmanager
    def stage(self, name: str):
        cuda_sync()
        start = time.perf_counter()
        yield
        cuda_sync()
        self.seconds[name] += time.perf_counter() - start

    def ms_per_prompt(self, n: int) -> Dict[str, float]:
        out = {k: round(v / n * 1000.0, 3) for k, v in self.seconds.items()}
        out["total"] = round(sum(self.seconds.values()) / n * 1000.0, 3)
        return out


def first_token_clock():
    """
    Stopping criterion that never stops, but timestamps the first generated token.
    That splits `generate` into prefill (time to first token) and decode without
    running the prompt twice.
    """
    import torch
    from transformers import StoppingCriteria

    class FirstTokenClock(StoppingCriteria):
        at = None

        def __call__(self, input_ids, scores, **kwargs):
            if self.at is None:
                cuda_sync()
                self.at = time.perf_counter()
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    return FirstTokenClock()
