"""Phase 13 — initialisation strategies, variance math, and measurement.

The one-line variance law:
    y = Wx  (W: [fan_out, fan_in])   =>   Var(y) = fan_in * Var(w) * Var(x)
when W and x are independent, mean-0. So a Gaussian init with std sigma
scales activation variance by fan_in * sigma^2 per layer. That single
formula explains Xavier (~1/sqrt(fan_in)), Kaiming, and GPT-2's 0.02.

Strategies implemented (configurable per module class):
    gpt2           - normal(0, 0.02) everywhere (GPT-2's choice)
    xavier_uniform - U(-a, a), a = sqrt(6/(fan_in+fan_out))
    kaiming        - Kaiming uniform (ReLU-oriented)
    zeros          - everything zero (the DEAD baseline, for teaching)
    scale          - normal(0, std) with a custom std (for the
                     exploding/vanishing demonstration)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from phase5.embeddings import PositionEmbedding, TokenEmbedding


# ---------------------------------------------------------------------------
# The initialiser
# ---------------------------------------------------------------------------


def _apply_to_linear(m: nn.Linear, strategy: str, std: float) -> None:
    if strategy == "zeros":
        nn.init.zeros_(m.weight)
    elif strategy == "xavier_uniform":
        nn.init.xavier_uniform_(m.weight)
    elif strategy == "kaiming":
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
    elif strategy in ("gpt2", "scale"):
        nn.init.normal_(m.weight, mean=0.0, std=std)
    else:
        raise ValueError(f"unknown init strategy {strategy!r}")
    if m.bias is not None:
        nn.init.zeros_(m.bias)


def init_weights(
    model: nn.Module,
    strategy: str = "gpt2",
    std: float = 0.02,
    ln_scale: float = 1.0,
) -> nn.Module:
    """Apply `strategy` to every Linear + embedding in `model`.

    LayerNorm gamma/beta are left as identity (gamma=1, beta=0); with
    ``ln_scale`` you may scale gamma (used by the residual-scale variant
    in research, not enabled here).
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            _apply_to_linear(m, strategy, std)
        elif isinstance(m, (TokenEmbedding, PositionEmbedding)):
            if strategy == "zeros":
                nn.init.zeros_(m.weight)
            elif strategy in ("gpt2", "scale"):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif strategy == "xavier_uniform":
                nn.init.xavier_uniform_(m.weight)
            elif strategy == "kaiming":
                nn.init.kaiming_uniform_(m.weight)
    return model


# ---------------------------------------------------------------------------
# Variance measurement through the stack
# ---------------------------------------------------------------------------


def activation_stds(model: nn.Module, x: torch.Tensor) -> List[float]:
    """Standard deviation of the hidden state after EACH block.

    x: [B, T, C]. Returns one std per block + the final LayerNorm output.
    A healthy init keeps these bounded and slowly shrinking; a bad one
    explodes (inf/nan) or collapses (-> 0).
    """
    model.eval()
    stds: List[float] = []
    with torch.no_grad():
        h = model.token_embedding(x) + model.position_embedding(x.size(1), x.device)
        for block in model.blocks:
            h = block(h)
            s = h.std().item()
            stds.append(0.0 if s != s else s)      # nan -> 0.0 for display
        h = model.ln_f(h)
        s = h.std().item()
        stds.append(0.0 if s != s else s)
    return stds


def gradient_ratio_at_input(model: nn.Module, x: torch.Tensor, seed: int = 0
                            ) -> float:
    """How much of the loss gradient reaches the model's first trainable
    layer. We read the gradient of `token_embedding.weight` — the exact
    tensor the optimiser will update (Phase 14) — and normalise by
    sqrt(numel) so a healthy init gives ~1.
    """
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    logits, _ = model(x)
    targets = torch.randint(0, model.vocab_size, x.shape)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, model.vocab_size), targets.reshape(-1))
    loss.backward()
    g = model.token_embedding.weight.grad      # a true leaf: populated
    return g.flatten().norm().item() / math.sqrt(g.numel())


# ---------------------------------------------------------------------------
# Parameter counting (the brief's utility)
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Total trainable scalar parameters (the definitive 'size' number)."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be nn.Module, got {type(model).__name__}")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: nn.Module) -> Dict[str, int]:
    """Rough per-part breakdown for the demo: embeddings / blocks / head."""
    parts: Dict[str, int] = {}
    if hasattr(model, "token_embedding"):
        parts["token_embedding"] = model.token_embedding.weight.numel()
        parts["position_embedding"] = model.position_embedding.weight.numel()
    if hasattr(model, "blocks"):
        parts["blocks"] = sum(count_parameters(b) for b in model.blocks)
    parts["ln_f"] = count_parameters(getattr(model, "ln_f", nn.Identity()))
    head = getattr(model, "lm_head", None)
    if head is not None:
        tok = getattr(model, "token_embedding", None)
        if tok is not None and head.weight is tok.weight:
            parts["lm_head"] = 0      # TIED: shares token_embedding's matrix
        else:
            parts["lm_head"] = head.weight.numel()
    return parts


def format_parameters(n: int) -> str:
    if n < 1_000:
        return str(n)
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    return f"{n / 1e3:.2f}K"