"""Phase 11 — the Transformer block: everything from Phases 5-10, assembled.

    x [B,T,C]
      -> LN1 -> Causal MHA -> + x        (residual 1)
      -> LN2 -> FeedForward -> + x       (residual 2)
      -> [B,T,C]

GPT-2 pre-LN layout: the residual paths are CLEAN (no norm on them), and
each sublayer sees a normalised input. This was chosen in phase10: the
identity path stays exactly the identity, which is what keeps deep stacks
trainable.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from phase7.multi_head_attention import MultiHeadAttention
from phase8.activations import build_activation
from phase8.feed_forward import FeedForward
from phase9.layer_norm import LayerNorm


class TransformerBlock(nn.Module):
    """One complete transformer block, independently usable.

    Parameters
    ----------
    n_embd:      model dimension C
    n_head:      attention heads (C % n_head == 0)
    dropout:     dropout probability applied inside the sublayers
    mlp_expansion: MLP hidden-width factor (4.0 = GPT-2 default)
    activation:  "gelu" | "gelu_tanh" | "relu"
    norm_first:  "pre" (normalise before each sublayer) or "post"
    norm_eps:    LayerNorm epsilon
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        dropout: float = 0.0,
        mlp_expansion: float = 4.0,
        activation: str = "gelu",
        norm_first: str = "pre",
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        if norm_first not in {"pre", "post"}:
            raise ValueError(f"norm_first must be 'pre' or 'post', got {norm_first!r}")

        self.n_embd = n_embd
        self.n_head = n_head
        self.norm_first = norm_first

        self.ln1 = LayerNorm(n_embd, eps=norm_eps)
        self.attn = MultiHeadAttention(n_embd, n_head, dropout)
        self.ln2 = LayerNorm(n_embd, eps=norm_eps)
        self.ffn = FeedForward(n_embd, mlp_expansion, activation, dropout)
        # Residuals are implemented inline as x + sublayer(norm(x)).

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_first == "pre":
            x = x + self.attn(self.ln1(x))     # residual 1
            x = x + self.ffn(self.ln2(x))      # residual 2
        else:  # post-LN (original Transformer layout, for comparison)
            x = self.ln2(x + self.attn(self.ln1(x)))
            x = self.ln1(x + self.ffn(x))
            # NOTE: post-LN closest to the original paper, but the norms
            # sit ON the residual path — less stable to train (phase 16).
        return x


def block_parameter_count(block: nn.Module) -> int:
    return sum(p.numel() for p in block.parameters() if p.requires_grad)