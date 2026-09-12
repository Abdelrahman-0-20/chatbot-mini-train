"""Phase 18 — evaluation metrics, computed by hand.

perplexity(CE) = exp(CE)

The maths: cross-entropy is the average negative log-probability of the
correct token: CE = -E[log p(x_t | context)]. Then

    PPL = e^{CE} = e^{-E[log p]} = (prod_t 1/p_t)^{1/T}

i.e. the geometric mean of 1/p_t over all predicted tokens. A token the
model gives p=1/4 is "4 choices" — PPL=4.

Implementation notes / guards:
  * CE can overflow exp() for degenerate models; we clamp PPL to fin.
  * Batches are drawn deterministically (fixed seed) so repeated evals are
    comparable (no sampling noise in the report).
  * Evaluation NEVER uses the training split.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from phase14.trainer import gpu_memory_mb


def perplexity_from_ce(ce: float) -> float:
    """PPL = e^CE, clamped so huge CE -> inf instead of float overflow."""
    if not math.isfinite(ce):
        return float("inf")
    if ce > 100.0:
        return float("inf")
    return math.exp(ce)


def uniform_perplexity(vocab_size: int) -> float:
    """The random-baseline PPL: uniform over V tokens has PPL=V (CE=ln V)."""
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
    return float(vocab_size)


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    dataset,
    *,
    batch_size: int,
    device: torch.device,
    eval_batches: int = 50,
    seed: int = 0,
) -> Tuple[float, float]:
    """Model's held-out CE and PPL.

    Returns (mean_ce, ppl). `dataset` is the validation split; batches are
    deterministic (same seed) so scores are comparable across runs.
    """
    if dataset is None or len(dataset) == 0:
        raise ValueError("evaluation needs a non-empty (validation) dataset")
    model.eval()
    ces = []
    for _ in range(eval_batches):
        x, y = dataset.get_batch(batch_size, seed=seed)
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        ces.append(loss.item())
    model.train()
    ce = sum(ces) / len(ces)
    return ce, perplexity_from_ce(ce)


@torch.no_grad()
def measure_throughput(
    model: nn.Module,
    dataset,
    *,
    batch_size: int,
    device: torch.device,
    iters: int = 20,
) -> Tuple[float, int]:
    """(tokens/sec, n_tokens) of forward passes (generation-side proxy)."""
    import time
    model.eval()
    n_tokens = 0
    t0 = time.time()
    for _ in range(iters):
        x, _ = dataset.get_batch(batch_size, seed=0)
        n_tokens += x.numel()
        model(x.to(device))
    elapsed = max(time.time() - t0, 1e-9)
    model.train()
    return n_tokens / elapsed, n_tokens


def report(
    *,
    ce: float, ppl: float, vocab_size: int, n_tokens: int, elapsed_s: float,
    device: torch.device, gpu_mem_mb: Optional[float],
) -> str:
    """Formatted honest report, including the random baseline."""
    base = uniform_perplexity(vocab_size)
    lines = [
        "=" * 60,
        "MYGPT evaluation report",
        "=" * 60,
        f"  cross-entropy              : {ce:.4f} nats/token",
        f"  perplexity                 : {ppl:.2f}",
        f"  random baseline (PPL=V)    : {base:.0f}",
        f"  improvement vs random      : {base / max(ppl, 1e-9):.1f}x better",
        f"  tokens evaluated           : {n_tokens}",
        f"  throughput                 : {n_tokens / max(elapsed_s, 1e-9):.0f} tok/s ({device})",
        f"  peak GPU memory            : "
        f"{gpu_mem_mb:.0f} MB" if gpu_mem_mb is not None else "  peak GPU memory            : n/a (CPU)",
        "",
        "  HONEST LIMITATION (Rule 9): perplexity is NOT intelligence.",
        "  It measures prediction quality within THIS vocab and corpus,",
        "  and rewards easy, predictable text. Use it to tell whether",
        "  training is working — not to claim the model 'understands'.",
    ]
    return "\n".join(lines)