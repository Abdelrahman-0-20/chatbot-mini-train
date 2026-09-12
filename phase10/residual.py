"""Phase 10 — residual connections and why they make depth trainable.

THE ONE-LINE MATH
-----------------
    y = x + f(x)          =>         dy/dx = I + df/dx

The Jacobian of a residual layer is the *identity plus* the layer's
derivative. When f is near-zero (a freshly initialized block of Linear
layers with small weights), df/dx is small and dy/dx ~ I — the gradient
passes through the residual ESSENTIALLY unchanged. Stack L residuals:

    dy_L/dx_0  ~  product over layers of (I + df_i/dx)

The product of (I + small) is near I — NOT near a product of many small
numbers. Compare this to a plain stack where each factor is df_i/dx alone:
the product shrinks (or grows) exponentially with depth.

This is *why* the modern transformer can be 12+ blocks deep: each block
only needs to learn a small *correction* f(x), because the information
"what was here before" rides the identity path for free.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# The component
# ---------------------------------------------------------------------------


class ResidualConnection(nn.Module):
    """y = x + sublayer(x). Wraps ANY nn.Module.

    Shape contract: x [..., D] -> y [..., D] (sublayer must preserve shape).
    """

    def __init__(self, sublayer: nn.Module):
        super().__init__()
        if not isinstance(sublayer, nn.Module):
            raise TypeError(f"sublayer must be nn.Module, got {type(sublayer).__name__}")
        self.sublayer = sublayer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sublayer(x)      # the residual is this one line

    def extra_repr(self) -> str:
        return "y = x + sublayer(x)"


def residual_block(sublayer: nn.Module) -> nn.Module:
    """Functional alias: residual_block(attn) == x + attn(x)."""
    return ResidualConnection(sublayer)


# ---------------------------------------------------------------------------
# Gradient-flow measurement (the empirical proof)
# ---------------------------------------------------------------------------

def _sublayer(dim: int, seed: int) -> nn.Sequential:
    """A representative 'Transformer-ish' sublayer: Linear-GELU-Linear,
    with small init so f starts near zero (like Phase 13 defaults)."""
    torch.manual_seed(seed)
    m = nn.Sequential(
        nn.Linear(dim, dim),
        nn.GELU(),
        nn.Linear(dim, dim),
    )
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0.0, 0.02)
    return m


def measure_stack_gradient_flow(
    n_blocks: int, dim: int, residual: bool, seed: int = 0
) -> float:
    """Backprop from an arbitrary loss through `n_blocks` sublayers (with or
    without residuals) and return the L2 gradient norm at the INPUT,
    normalised by the norm at the output (ratio ~1 = healthy flow).

    Plain stacks: ratio shrinks exponentially with depth (vanishing).
    Residual stacks: stays close to 1 (the identity shortcut).
    """
    torch.manual_seed(seed)
    x = torch.randn(4, dim, requires_grad=True)

    current = x
    layers: List[nn.Module] = []
    for i in range(n_blocks):
        f = _sublayer(dim, seed=seed * 1000 + i)
        layers.append(f)
        current = (current + f(current)) if residual else f(current)
    out = current
    loss = (out ** 2).mean()

    # gradient of the loss w.r.t the input
    loss.backward()
    grad_in = x.grad
    # gradient 'arriving' at the output (recompute without the input hook:
    # instead we measure dLoss/doutput analytically = 2*out/(B*D))
    grad_out = (2.0 * out / (out.numel())).flatten()
    norm_in = grad_in.flatten().norm().item()
    norm_out = grad_out.norm().item()
    return norm_in / max(norm_out, 1e-12)