#!/usr/bin/env python
"""Phase 6 — walk the attention maths with real numbers.

Run:  python phase6/demo.py

Prints a tiny worked example (X of 4 tokens), then the numerical proof
that 1/sqrt(d_k) scaling matters for stability.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from phase6.attention import (
    attention_entropy,
    attention_scores,
    causal_mask,
    scaled_dot_product_attention,
    stable_softmax,
)


def main() -> int:
    torch.manual_seed(0)

    print("=" * 64)
    print("1) WORKED EXAMPLE — 4 tokens, head dim 3")
    print("=" * 64)
    T, D = 4, 3
    Wq = torch.randn(D, D, requires_grad=True)
    Wk = torch.randn(D, D, requires_grad=True)
    Wv = torch.randn(D, D, requires_grad=True)
    X = torch.randn(1, T, D)                       # [B, T, C]

    q = X @ Wq                                     # Q = XWq
    k = X @ Wk                                     # K = XWk
    v = X @ Wv                                     # V = XWv
    print(f"  X shape            : {tuple(X.shape)}  (batch, time, embd)")
    print(f"  Q shape            : {tuple(q.shape)}   -- Q = XWq")
    print(f"  K shape            : {tuple(k.shape)}   -- K = XWk")
    print(f"  V shape            : {tuple(v.shape)}   -- V = XWv")

    scores = attention_scores(q, k)                # [B, T, T]
    print(f"  scores shape       : {tuple(scores.shape)}  (QK^T/sqrt(d))")
    mask = causal_mask(T, torch.device("cpu"))
    print(f"  causal mask (1=blocked):\n{mask.int()}")

    masked = scores.masked_fill(mask, float("-inf"))
    print(f"  masked scores[0] (rows):\n{torch.round(masked[0], decimals=2)}")
    att = stable_softmax(masked, dim=-1)
    print(f"  attention[0] rows sum to 1: "
          f"{att[0].sum(dim=-1).tolist()}")
    out = att @ v
    print(f"  output shape       : {tuple(out.shape)}  (attn @ V)")

    print()
    print("=" * 64)
    print("2) WHY SCALE BY 1/sqrt(d_k) — stability proof")
    print("=" * 64)
    for d in (8, 64, 128, 512):
        torch.manual_seed(1)
        qq = torch.randn(1, 32, d)
        kk = torch.randn(1, 32, d)
        raw = (qq @ kk.transpose(-2, -1))            # UNScaled
        sc = attention_scores(qq, kk)                # scaled
        entropy_raw = attention_entropy(stable_softmax(raw, -1)).mean().item()
        entropy_sc = attention_entropy(stable_softmax(sc, -1)).mean().item()
        print(f"  d={d:4d} | score std unscaled={raw.std().item():7.2f} "
              f"scaled={sc.std().item():6.2f} | attention entropy "
              f"unscaled={entropy_raw:5.2f} scaled={entropy_sc:5.2f}")

    print("""
  Reading the table: without scaling, score std grows like sqrt(d) and
  the attention rows collapse toward one-hot (entropy -> 0) as d grows.
  That is softmax saturation: gradients vanish and learning stalls.
  The 1/sqrt(d_k) scaling pins score std ≈ 1 for every d, and keeps the
  attention distribution diffuse enough to actually learn.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())