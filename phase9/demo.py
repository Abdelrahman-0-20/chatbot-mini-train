#!/usr/bin/env python
"""Phase 9 — demo: LayerNorm in numbers, and the PyTorch equivalence.

Run:  python phase9/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from phase9.layer_norm import LayerNorm, match_pytorch, normalize_math


def main() -> int:
    torch.manual_seed(0)
    B, T, C = 3, 8, 16

    print("=" * 64)
    print("1) normalisation: mean -> 0, var -> 1, whatever the input scale")
    print("=" * 64)
    for scale, shift in ((1.0, 0.0), (3.0, 7.0), (0.1, -2.0)):
        x = torch.randn(B, T, C) * scale + shift
        xhat, mean, var = normalize_math(x)
        print(f"  input mean={x.mean().item():7.2f} std={x.std().item():6.2f} "
              f"-> xhat mean={xhat.mean().item():+.3e} "
              f"var={xhat.var().item():.4f}")

    print()
    print("=" * 64)
    print("2) the learnable affine (gamma, beta)")
    print("=" * 64)
    ln = LayerNorm(C)
    x = torch.randn(2, C)
    y_identity = ln(x)
    print(f"  fresh layer: gamma={ln.gamma[:3].tolist()} "
          f"beta={ln.beta[:3].tolist()}")
    print(f"  identity init -> output std {y_identity.std().item():.4f} "
          f"(normalised input)")
    ln.gamma.data.fill_(2.0)
    ln.beta.data.fill_(0.5)
    y_shifted = ln(x)
    print(f"  after gamma=2, beta=0.5 -> mean {y_shifted.mean().item():.4f} "
          f"std {y_shifted.std().item():.4f}")

    print()
    print("=" * 64)
    print("3) numerical equivalence vs torch.nn.LayerNorm (the brief's ask)")
    print("=" * 64)
    for ndim in (8, 16, 64, 128):
        torch.manual_seed(1)
        xx = torch.randn(2, 32, ndim) * 2.5 + 1.0
        md, mrd = match_pytorch(xx, ndim)
        print(f"  ndim={ndim:4d}: max abs diff {md:.3e}  max rel diff {mrd:.3e}")
    x_ref = torch.randn(4, 6, 12)
    ours = LayerNorm(12)(x_ref)
    theirs = nn.LayerNorm(12)(x_ref)
    print(f"  allclose: {torch.allclose(ours, theirs, atol=1e-5)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())