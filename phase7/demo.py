#!/usr/bin/env python
"""Phase 7 — demo: heads in action.

Run:  python phase7/demo.py

Shows a real-sized multi-head attention on synthetic input:
  1. explicit (loop) vs fused (vectorised) implementations agree exactly.
  2. every head produces a DIFFERENT attention pattern (even at init).
  3. the shapes at each stage.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from phase6.attention import attention_entropy
from phase7.multi_head_attention import MultiHeadAttention


def main() -> int:
    torch.manual_seed(0)
    B, T, C, H = 2, 12, 64, 4
    mha = MultiHeadAttention(n_embd=C, n_head=H)
    x = torch.randn(B, T, C)

    print("=" * 64)
    print(f"1) shapes  (B={B}, T={T}, C={C}, H={H}, D={C // H})")
    print("=" * 64)
    print(f"  input x             : {tuple(x.shape)}")
    print(f"  each head out       : [{B}, {T}, {C // H}]   (head_dim = C/H)")
    print(f"  concatenated heads  : [{B}, {T}, {C}]")
    out = mha(x)
    print(f"  after output proj   : {tuple(out.shape)}")

    print()
    print("=" * 64)
    print("2) explicit (loop) == fused (vectorised)")
    print("=" * 64)
    explicit = mha.forward_loop(x)
    fused = mha.forward_fused(x)
    print(f"  max |loop - fused|  : {(explicit - fused).abs().max().item():.3e}")
    print(f"  identical?          : {torch.allclose(explicit, fused, atol=1e-6)}")

    print()
    print("=" * 64)
    print("3) heads disagree (that is the point)")
    print("=" * 64)
    att = mha.head_attentions(x)          # [B, H, T, T]
    print("  attention entropy per head (higher = more diffuse):")
    for h in range(H):
        e = attention_entropy(att[0, h]).mean().item()
        print(f"    head {h}: mean entropy {e:.4f}")
    # where does each head look? argmax of each row, averaged
    for h in range(H):
        focus = att[0, h].argmax(dim=-1)  # most attended position per row
        print(f"    head {h}: favourite past position at row T-1 -> "
              f"{focus[-1].item()}")
    print("  Different heads -> different patterns. Training sharpens this")
    print("  specialisation into syntax / coreference / position readers.")

    return 0


if __name__ == "__main__":
    sys.exit(main())