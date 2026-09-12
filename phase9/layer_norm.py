"""Phase 9 — LayerNorm, from scratch, with a PyTorch equivalence proof.

Math (for an input x of shape [..., C]):

    mean  = x.mean(-1)                         shape [..., 1]
    var   = x.var(-1, unbiased=False)          biased variance: E[(x-m)^2]
    x_hat = (x - mean) / sqrt(var + eps)
    y     = x_hat * gamma + beta               gamma, beta: [C] learnable

WHY IT IS DONE THIS WAY
-----------------------
  * Normalising over C (per position) — not over the batch — fits
    autoregressive/online use (BatchNorm leaks batch statistics and is
    awkward at batch=1; LayerNorm never depends on batch size).
  * biased variance (divide by C, not C-1): LayerNorm uses the population
    statistic; matches PyTorch exactly.
  * +eps: sqrt(var) can be 0 (e.g. a run of identical tokens); eps=1e-5
    keeps division finite.
  * gamma/beta affine: without it, normalisation maps any rescaling of the
    input to the same output — information about scale is deleted. The
    affine gives the layer back the freedom to choose ANY scale/shift,
    initialised to identity (gamma=1, beta=0), learned during training.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def normalize_math(x: torch.Tensor, eps: float = 1e-5) -> Tuple[torch.Tensor,
                                                                torch.Tensor,
                                                                torch.Tensor]:
    """Pure normalisation (no affine). Returns (x_hat, mean, var)."""
    mean = x.mean(dim=-1, keepdim=True)                     # [..., 1]
    var = x.var(dim=-1, keepdim=True, unbiased=False)       # [..., 1]
    x_hat = (x - mean) / torch.sqrt(var + eps)              # [..., C]
    return x_hat, mean, var


class LayerNorm(nn.Module):
    """Manual LayerNorm: normalise then apply learnable gamma/beta.

    Forward shapes: input [..., C] -> output [..., C]. When C is the
    hidden dimension of a token vector, this normalises every token
    independently (that is what the transformer uses it for).
    """

    def __init__(self, ndim: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        if ndim < 1:
            raise ValueError(f"ndim must be >= 1, got {ndim}")
        self.ndim = ndim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        # Learnable scale/shift: identity init (gamma=1, beta=0).
        if elementwise_affine:
            self.gamma = nn.Parameter(torch.ones(ndim))
            self.beta = nn.Parameter(torch.zeros(ndim))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) != self.ndim:
            raise ValueError(
                f"input last dim {x.size(-1)} != ndim {self.ndim}"
            )
        x_hat, _, _ = normalize_math(x, self.eps)
        if not self.elementwise_affine:
            return x_hat
        return x_hat * self.gamma + self.beta

    def extra_repr(self) -> str:
        return f"ndim={self.ndim}, eps={self.eps}"


def match_pytorch(x: torch.Tensor, ndim: int, eps: float = 1e-5, rtol: float = 1e-5):
    """Compare against torch.nn.LayerNorm on the same input.

    Returns (max_abs_diff, max_rel_diff) as floats, for diagnostics.
    """
    ours = LayerNorm(ndim, eps=eps)(x)
    ref = nn.LayerNorm(ndim, eps=eps)(x)
    diff = (ours - ref).abs()
    return diff.max().item(), (diff / (ref.abs() + 1e-12)).max().item()