#!/usr/bin/env python
"""Phase 13 — demo: init strategies measured, not asserted.

Run:  python phase13/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from phase12.gpt import GPT, GPTConfig
from phase13.init import (
    activation_stds,
    count_parameters,
    format_parameters,
    gradient_ratio_at_input,
    init_weights,
    parameter_breakdown,
)


def main() -> int:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=300, block_size=32, n_layer=4, n_head=4,
                    n_embd=64, tie_weights=True)
    x = torch.randint(0, cfg.vocab_size, (2, 32))

    print("=" * 66)
    print("0) the variance law: Var(y) = fan_in * sigma^2 * Var(x)")
    print("=" * 66)
    fan_in = 64
    xr = torch.randn(10_000, fan_in)
    sigma = 0.05
    w = torch.randn(fan_in, fan_in) * sigma
    v_out = (xr @ w).var().item()
    v_pred = fan_in * sigma ** 2 * xr.var().item()
    print(f"  measured Var(out)     : {v_out:.4f}")
    print(f"  predicted fan_in*s^2  : {v_pred:.4f}   (match = the law)")

    print()
    print("=" * 66)
    print("1) activation std through 4 blocks (+final LN)")
    print("=" * 66)
    print(f"  {'strategy':<16} {'b1':>8} {'b2':>8} {'b3':>8} {'b4':>8} {'ln_f':>8}  verdict")
    for strat, std in (("zeros", 0.02), ("gpt2", 0.02), ("scale", 0.2),
                       ("xavier_uniform", 0.02)):
        model = init_weights(GPT(cfg), strat, std=std)
        ss = activation_stds(model, x)
        bad = any(s < 1e-9 for s in ss) or any(s > 1e6 for s in ss)
        print(f"  {strat:<16} "
              + " ".join(f"{s:8.4f}" if s < 1e4 else f"{'inf/nan!':>8}" for s in ss)
              + f"  {'DEAD' if bad else 'ok'}")

    print()
    print("=" * 66)
    print("2) gradient flow at input (1.0 = healthy, Phase 10 metric)")
    print("=" * 66)
    for strat, std in (("zeros", 0.02), ("gpt2", 0.02), ("scale", 0.5)):
        model = init_weights(GPT(cfg), strat, std=std)
        r = gradient_ratio_at_input(model, x)
        print(f"  {strat:<16} (std={std}) : {r:10.4f}")

    print()
    print("=" * 66)
    print("3) parameter count (the brief's utility)")
    print("=" * 66)
    model = GPT(cfg)
    n = count_parameters(model)
    print(f"  MYGPT parameters : {n:,}  ({format_parameters(n)})")
    for part, c in parameter_breakdown(model).items():
        print(f"    {part:<18}: {c:>9,}  ({format_parameters(c)})")
    print("  (tied head counted once: lm_head has no extra storage)")
    return 0


if __name__ == "__main__":
    sys.exit(main())