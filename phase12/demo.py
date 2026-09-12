#!/usr/bin/env python
"""Phase 12 — demo: MYGPT assembled and breathing.

Run:  python phase12/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from phase12.gpt import GPT, GPTConfig


def main() -> int:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=300, block_size=128, n_layer=4,
                    n_head=4, n_embd=128, dropout=0.0, tie_weights=True)
    model = GPT(cfg)

    print("=" * 66)
    print("MYGPT — complete model")
    print("=" * 66)
    print(f"  {cfg.summary()}")
    print(f"  parameters (tied)  : {model.parameter_count():,}")

    untied = GPT(GPTConfig(**{**cfg.__dict__, "tie_weights": False}))
    print(f"  parameters (untied): {untied.parameter_count():,}  "
          f"(tie saves {untied.parameter_count() - model.parameter_count():,})")

    print()
    print("=" * 66)
    print("forward pass")
    print("=" * 66)
    x = torch.randint(0, cfg.vocab_size, (2, 16))          # [B, T]
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, y)
    print(f"  token ids   : {tuple(x.shape)}")
    print(f"  logits      : {tuple(logits.shape)}   <- [B, T, vocab_size]")
    print(f"  loss        : {loss.item():.4f}   (starts near ln(V)≈{__import__('math').log(cfg.vocab_size):.3f})")

    print()
    print("=" * 66)
    print("generation (untrained -> randomised text, honestly)")
    print("=" * 66)
    prompt = torch.tensor([[50, 51, 52]])
    out = model.generate(prompt, max_new_tokens=40, temperature=1.0)
    print(f"  prompt + 40 tokens shape: {tuple(out.shape)}  ids in [0,{cfg.vocab_size}) "
          f": {out.min().item() >= 0 and out.max().item() < cfg.vocab_size}")
    print("  (random weights -> random tokens; training in Phase 14 changes this)")
    return 0


if __name__ == "__main__":
    sys.exit(main())