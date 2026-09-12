"""Phase 14 — learning-rate schedule: linear warmup then cosine decay.

Why this shape (GPT-3 paper):
  * WARMUP: AdamW's second moment is unreliable in the first steps, so
    huge initial updates can destabilise; ramping the LR linearly for
    `warmup_iters` steps avoids that.
  * COSINE DECAY: after warmup the LR follows a cosine from max_lr down to
    min_lr. The smooth decay lets late training take fine, safe steps:
    the model converges into a minimum instead of bouncing around it.
"""

from __future__ import annotations

import math
from typing import Optional


def lr_at_step(
    step: int,
    max_iters: int,
    warmup_iters: int = 0,
    max_lr: float = 3e-4,
    min_lr: float = 1e-5,
) -> float:
    """Learning rate at integer training step (0-indexed).

    step < warmup_iters : linear ramp 0 -> max_lr
    step >= max_iters   : min_lr (pinned)
    otherwise           : min_lr + 0.5*(1+cos(pi*t))*(max_lr-min_lr)
                          with t = (step-warmup)/(max_iters-warmup)
    """
    if not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative int, got {step!r}")
    if max_lr <= 0 or min_lr < 0 or min_lr > max_lr:
        raise ValueError(f"need 0 <= min_lr <= max_lr, got {min_lr=}, {max_lr=}")
    if warmup_iters < 0 or warmup_iters > max_iters:
        raise ValueError(
            f"warmup_iters must be in [0, max_iters], got {warmup_iters}"
        )

    if warmup_iters > 0 and step < warmup_iters:
        return max_lr * (step + 1) / warmup_iters      # linear ramp
    if max_iters > 0 and step >= max_iters:
        return min_lr
    progress = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


class CosineSchedule:
    """Callable object: schedule(step) -> lr. Drop-in for the trainer."""

    def __init__(
        self,
        max_iters: int,
        warmup_iters: int = 0,
        max_lr: float = 3e-4,
        min_lr: float = 1e-5,
    ):
        self.max_iters = int(max_iters)
        self.warmup_iters = int(warmup_iters)
        self.max_lr = float(max_lr)
        self.min_lr = float(min_lr)

    def __call__(self, step: int) -> float:
        return lr_at_step(step, self.max_iters, self.warmup_iters,
                          self.max_lr, self.min_lr)

    def describe(self) -> str:
        return (f"warmup {self.warmup_iters} -> cosine {self.max_lr:.1e} "
                f"-> {self.min_lr:.1e} over {self.max_iters} iters")