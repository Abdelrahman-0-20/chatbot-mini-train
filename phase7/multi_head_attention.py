"""Phase 7 — multi-head attention, both views, from scratch.

============================================================
WHY MULTIPLE HEADS (the intuition)
============================================================
Every head is a full attention mechanism with its OWN Q/K/V projections,
but its vectors live in a small subspace (head_dim = C / H channels).
Consequences:

  1. Capacity split. H heads of D channels can specialise: one head may
     track syntactic neighbours, another fine-grained coreference, another
     get obsessed with positions or quotes. No single attention pattern
     has to explain everything — the model can hedge across heads.

  2. Different from bagging. The heads are NOT averaged — their outputs
     are CONCATENATED (D-per-head again) and mixed by a learnable output
     projection, so later layers can weight each head per context.

  3. Head dim matters. H heads split the C channels: H=1 is Phase 6,
     H>1 trades per-head richness for diversity. The config's n_head is
     exactly this divisor.

============================================================
ONE SET OF WEIGHTS, TWO CODE PATHS
============================================================
The fused projection Wq has shape [C, C]. Head h's projection is precisely
rows h*D .. (h+1)*D of Wq — a slice, not a separate copy. This module
implements:

  * forward_fused()   — the production vectorised path (C viewed as H*D)
  * forward_loop()    — a plain Python loop slicing Wq/Wk/Wv per head

Both paths share the same parameters, so they are *numerically identical*
— a property the tests assert directly.

SIZES (B batch, T sequence, C = n_embd, H heads, D = C/H):
    x            [B, T, C]
    q_h, k_h, v_h [B, T, D]
    attn_h        [B, T, T]
    out_h         [B, T, D]
    concatenate   [B, T, C]
    out = proj    [B, T, C]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from phase6.attention import (
    attention_scores,
    causal_mask,
    scaled_dot_product_attention,
    stable_softmax,
)


# ---------------------------------------------------------------------------
# 1. ONE head, made obvious (standalone, pedagogical)
# ---------------------------------------------------------------------------


class AttentionHead(nn.Module):
    """A single attention head: its own small Q/K/V projections.

    Exactly Phase 6's mechanism, reading `x` through D-wide projections
    instead of C-wide ones.
    """

    def __init__(self, n_embd: int, head_dim: int, dropout: float = 0.0):
        super().__init__()
        self.head_dim = head_dim
        self.q = nn.Linear(n_embd, head_dim, bias=False)  # Q = XWq, [B,T,D]
        self.k = nn.Linear(n_embd, head_dim, bias=False)
        self.v = nn.Linear(n_embd, head_dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = scaled_dot_product_attention(self.q(x), self.k(x), self.v(x),
                                           causal=True)     # [B, T, D]
        return self.dropout(out)


# ---------------------------------------------------------------------------
# 2. The complete multi-head module
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(
                f"n_embd={n_embd} must be divisible by n_head={n_head} "
                f"(head_dim = n_embd // n_head must be an integer)"
            )
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # Fused projections (the ONE set of weights).
        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.k = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    # -- helper: head h's projection weights as [D, C] views ---------------

    def _head_slice(self, weight: nn.Parameter, h: int) -> torch.Tensor:
        """Rows h*D..(h+1)*D of a fused [C, C] weight -> [D, C] view."""
        start = h * self.head_dim
        return weight[start:start + self.head_dim].contiguous()

    def head_weights(self, role: str) -> list:
        """The H per-head projection matrices for 'q' | 'k' | 'v'."""
        w = {"q": self.q.weight, "k": self.k.weight, "v": self.v.weight}[role]
        return [self._head_slice(w, h) for h in range(self.n_head)]

    # -- fused: the production shape --------------------------------------

    def forward_fused(self, x: torch.Tensor) -> torch.Tensor:
        """One projection, C channels, viewed as H blocks of D."""
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # [B, H, T, D] -- attention for ALL heads at once.
        y = scaled_dot_product_attention(q, k, v, causal=True)  # [B,H,T,D]
        y = y.transpose(1, 2).contiguous().view(B, T, C)        # [B,T,C]
        return self.dropout(self.proj(y))                      # [B,T,C]

    # -- explicit: Python loop over head slices (same weights) ------------

    def forward_loop(self, x: torch.Tensor) -> torch.Tensor:
        """One head at a time via slices of the shared projections.

        q_h = x @ Wq[h*D:(h+1)*D].T   -- the 'clear' formulation.
        """
        outs = []
        for h in range(self.n_head):
            q = x @ self._head_slice(self.q.weight, h).T     # [B,T,D]
            k = x @ self._head_slice(self.k.weight, h).T     # [B,T,D]
            v = x @ self._head_slice(self.v.weight, h).T     # [B,T,D]
            outs.append(scaled_dot_product_attention(q, k, v, causal=True))
        concat = torch.cat(outs, dim=-1)                      # [B,T,C]
        return self.dropout(self.proj(concat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_fused(x)

    # -- diagnostic: raw attention weights per head ------------------------

    @torch.no_grad()
    def head_attentions(self, x: torch.Tensor) -> torch.Tensor:
        """Attention matrices for every head: [B, H, T, T]."""
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        scores = attention_scores(q, k)
        scores = scores.masked_fill(causal_mask(T, x.device), float("-inf"))
        return stable_softmax(scores, dim=-1)                 # [B, H, T, T]