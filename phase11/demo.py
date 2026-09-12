#!/usr/bin/env python
"""Phase 11 — demo: one block, numbers.

Run:  python phase11/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from phase11.block import TransformerBlock, block_parameter_count


def main() -> int:
    torch.manual_seed(0)
    B, T, C, H = 2, 8, 64, 4
    block = TransformerBlock(n_embd=C, n_head=H, dropout=0.0, mlp_expansion=4.0)
    x = torch.randn(B, T, C)
    y = block(x)

    print("=" * 62)
    print("architecture of ONE transformer block")
    print("=" * 62)
    print(f"  input        : {tuple(x.shape)}")
    print(f"  output       : {tuple(y.shape)}   (shape preserved)")
    print(f"  parameters   : {block_parameter_count(block):,}")
    print(f"  breakdown    :")
    print(f"    ln1/ln2     : {block_parameter_count(block.ln1):,} + "
          f"{block_parameter_count(block.ln2):,}   (gamma+beta each)")
    print(f"    attention   : {block_parameter_count(block.attn):,}")
    print(f"    feed-forward: {block_parameter_count(block.ffn):,}")
    total_manual = (block_parameter_count(block.ln1) + block_parameter_count(block.ln2)
                    + block_parameter_count(block.attn) + block_parameter_count(block.ffn))
    print(f"  manual sum == actual : {total_manual == block_parameter_count(block)}")

    # gradient sanity through the whole block
    x2 = torch.randn(B, T, C, requires_grad=True)
    block(x2).sum().backward()
    print(f"  dLoss/dx finite      : {torch.isfinite(x2.grad).all().item()}")
    print(f"  grad norm            : {x2.grad.norm().item():.4f}  (alive: residuals)")

    # block stacks 8 deep -> shape still preserved
    model = torch.nn.Sequential(*[TransformerBlock(C, H, 0.0) for _ in range(8)])
    with torch.no_grad():
        deep = model(torch.randn(1, 8, C))
    print(f"  8 stacked blocks out : {tuple(deep.shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())