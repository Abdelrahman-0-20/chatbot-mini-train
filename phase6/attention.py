"""Phase 6 — self-attention from first principles.

============================================================
THE FOUR-STAGE PIPELINE
============================================================
Given a sequence of vectors X: [B, T, C], attention computes, for every
position i, a weighted mix of the OTHER positions' information:

  1. Q = XWq, K = XWk, V = XWv          -- three linear projections
     q[B,T,d], k[B,T,d], v[B,T,d]       (d = head dim here)

  2. scores[i, j] = q[i] . k[j] / sqrt(d_k)
     "how relevant is token j TO token i?"  ->  [B, T, T]

  3. causal mask: scores[i, j] = -inf for j > i (future).
     Softmax then turns -inf into 0 probability.

  4. out[i] = softmax(scores[i, :]) . V
     out[i] = sum_j attention[i,j] * v[j]
     i.e. pull the VALUES of the most-relevant tokens, weighted.

============================================================
WHY SCALE BY 1 / sqrt(d_k)  (numerical stability)
============================================================
If each coordinate of q and k has variance ~1, then their dot product has
variance ~d_k (sum of d_k independent products). As d_k grows, the raw
scores spread wider, softmax saturates toward one-hot rows, and the
gradients through softmax shrink -> vanishing gradients at init. Dividing
by sqrt(d_k) re-normalises the variance of every score to ~1. The demo
shows this happening with real numbers.

============================================================
THE CAUSAL MASK
============================================================
During training we see all tokens, but each position may only attend to
itself and earlier positions. The mask is the strictly-upper-triangular
(bool) matrix; masked positions get -inf, which softmax maps to exactly 0:
attention[i, j] = 0 for all j > i. This is the "no future-token leakage"
property that the tests verify three different ways.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. A manual, numerically stable softmax
# ---------------------------------------------------------------------------


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """softmax with the max-subtraction trick.

    softmax(z)[i] = exp(z[i] - max z) / sum_j exp(z[j] - max z)

    Subtracting the row maximum keeps every exponent <= 0, so exp() cannot
    overflow to inf. The result is mathematically identical to the naive
    definition: the shift cancels in the fraction.
    """
    z = x - x.max(dim=dim, keepdim=True).values   # each <= 0
    e = torch.exp(z)
    return e / e.sum(dim=dim, keepdim=True)


# ---------------------------------------------------------------------------
# 2. The raw attention scores (exposed for the mask/stability tests)
# ---------------------------------------------------------------------------


def attention_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """scaled dot-product: (q . k^T) / sqrt(d_k). q, k: [..., T, D]."""
    d_k = q.size(-1)
    return q @ k.transpose(-2, -1) / math.sqrt(d_k)   # [..., T, T]


def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    """Strictly-upper-triangular bool mask [T, T]: True = future (block)."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1)


# ---------------------------------------------------------------------------
# 3. The full attention function, stage by stage
# ---------------------------------------------------------------------------


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """The whole mechanism. q, k, v: [..., T, D] -> out: [..., T, D]."""
    scores = attention_scores(q, k)                  # [..., T, T]
    if causal:
        T = q.size(-2)
        mask = causal_mask(T, q.device)
        scores = scores.masked_fill(mask, float("-inf"))
    attention = stable_softmax(scores, dim=-1)       # [..., T, T]
    return attention @ v                             # [..., T, D]


# ---------------------------------------------------------------------------
# 4. The nn.Module: learned projections + projection out
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Single-head-equivalent view with the standard projections fused.

    With n_head = 1 this is exactly the function above with learnable
    Q/K/V. With n_head > 1 the C axis is viewed as H blocks of D = C/H
    (Phase 7 studies that split explicitly); the math per head is the same.
    """

    def __init__(self, n_embd: int, n_head: int = 1, dropout: float = 0.0):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd={n_embd} must be divisible by n_head={n_head}")
        self.n_embd, self.n_head = n_embd, n_head
        self.head_dim = n_embd // n_head

        # Q = XWq, K = XWk, V = XWv  (bias=False: GPT-2 convention)
        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.k = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # [B, H, T, D] -> attention per head -> [B, H, T, D]
        y = scaled_dot_product_attention(q, k, v, causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)   # concat heads
        return self.dropout(self.proj(y))


# ---------------------------------------------------------------------------
# 5. Diagnostics used by the demo and tests
# ---------------------------------------------------------------------------


def attention_entropy(attention: torch.Tensor) -> torch.Tensor:
    """Entropy of each attention row: H = -sum p log p (nats).

    Close to ln(T) = uniform attention; close to 0 = one-hot attention.
    Higher is 'more diffuse', lower is 'more peaked'.
    """
    p = attention.clamp_min(1e-12)
    return -(p * p.log()).sum(dim=-1)


def attention_row_sums(attention: torch.Tensor) -> torch.Tensor:
    return attention.sum(dim=-1)