"""Phase 8 — the Transformer feed-forward network (per-token MLP).

WHY AN MLP AT ALL?
------------------
Attention is a *linear mixing*: output = weights @ V — a convex
combination of values. No matter how many heads, the attention output is
still linear in the inputs. The layer as a whole must be non-linear to
learn anything interesting; the MLP supplies that non-linearity (through
its activation), applied identically to every position (T independent
rows of the batch).

WHY EXPAND THE CHANNELS FIRST (the expansion ratio)?
----------------------------------------------------
C -> r*C -> C with r = 4 (GPT-2). The hidden layer gives the block room
to do richer channel mixing: the first Linear recombines all C channels
into a wider representation, the non-linearity gates it, the second
Linear compresses back. r is a pure capacity dial: more hidden channels
= more parameters, more expressivity per block, more computation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from phase8.activations import build_activation


class FeedForward(nn.Module):
    """Linear -> activation -> Linear, applied per position.

    Shapes (B batch, T sequence, C = n_embd, r = mlp_expansion):
        x       [B, T, C]
        hidden  [B, T, C*r]
        out     [B, T, C]

    Parameter count (bias=True convention):
        (C * rC) + rC        first  Linear weight + bias
      + (rC * C) + C         second Linear weight + bias
        = 2 * C * rC + rC + C
    """

    def __init__(
        self,
        n_embd: int,
        mlp_expansion: float = 4.0,
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(mlp_expansion, (int, float)) or mlp_expansion < 1.0:
            raise ValueError(
                f"mlp_expansion must be >= 1.0, got {mlp_expansion!r}"
            )
        self.n_embd = n_embd
        self.hidden = int(n_embd * mlp_expansion)     # the expansion dial
        self.activation_name = activation

        self.fc1 = nn.Linear(n_embd, self.hidden)
        self.activation = build_activation(activation)
        self.fc2 = nn.Linear(self.hidden, n_embd)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.fc1(x))     # [B, T, rC]
        return self.dropout(self.fc2(hidden))     # [B, T, C]

    def parameter_count(self) -> int:
        """Exact for the (bias=True) convention, as a formula you can trust."""
        C, rC = self.n_embd, self.hidden
        return 2 * C * rC + rC + C

    def parameter_count_actual(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)