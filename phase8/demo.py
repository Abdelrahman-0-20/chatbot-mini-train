#!/usr/bin/env python
"""Phase 8 — demo: the MLP in numbers.

Run:  python phase8/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from phase8.activations import GELU, GELUTanh, ReLU
from phase8.feed_forward import FeedForward


def main() -> int:
    torch.manual_seed(0)

    print("=" * 64)
    print("1) shapes (B, T, C) and the expansion ratio")
    print("=" * 64)
    B, T, C, r = 2, 6, 32, 4
    mlp = FeedForward(n_embd=C, mlp_expansion=r, activation="gelu")
    x = torch.randn(B, T, C)
    hidden = mlp.activation(mlp.fc1(x))
    out = mlp(x)
    print(f"  input x             : {tuple(x.shape)}")
    print(f"  hidden (after fc1+a): {tuple(hidden.shape)}   (C*r = {C*r})")
    print(f"  output              : {tuple(out.shape)}")

    print()
    print("=" * 64)
    print("2) parameter count formula")
    print("=" * 64)
    for r in (1.0, 2.0, 4.0, 8.0):
        m = FeedForward(n_embd=C, mlp_expansion=r)
        formula = m.parameter_count()
        actual = m.parameter_count_actual()
        print(f"  r={r:4.1f}  hidden={m.hidden:4d}  formula={formula:6d}  "
              f"actual={actual:6d}  match={formula == actual}")
    print("  formula: 2*C*rC + rC + C")

    print()
    print("=" * 64)
    print("3) activation curves (the non-linearity in the middle)")
    print("=" * 64)
    xs = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    g, gt, rl = GELU()(xs), GELUTanh()(xs), ReLU()(xs)
    print("   x      |         GELU | GELU_tanh |      ReLU")
    for i, v in enumerate(xs.tolist()):
        print(f"  {v:6.1f}  | {g[i].item():10.4f} | {gt[i].item():10.4f} "
              f"| {rl[i].item():9.4f}")
    print(f"  |GELU - GELU_tanh| max : {(g - gt).abs().max().item():.4f} "
          f"(approx within ~1e-3)")
    print("  GELU is smooth and can be negative; ReLU clips everything < 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())