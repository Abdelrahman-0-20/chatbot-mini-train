#!/usr/bin/env python
"""Phase 10 — demo: watch gradients survive depth WITH residuals and
collapse WITHOUT them.

Run:  python phase10/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase10.residual import measure_stack_gradient_flow


def main() -> int:
    print("=" * 70)
    print("gradient ratio at the INPUT vs the OUTPUT  (1.0 = flows perfectly)")
    print("=" * 70)
    print(f"{'blocks':>6} | {'plain stack':>12} | {'residual stack':>14}")
    print("-" * 46)
    for n in (1, 2, 4, 8, 16, 32):
        plain = measure_stack_gradient_flow(n, 64, residual=False, seed=3)
        resid = measure_stack_gradient_flow(n, 64, residual=True, seed=3)
        print(f"{n:6d} | {plain:12.3e} | {resid:14.4f}")
    print("-" * 46)
    print("""
Reading the table:
  * plain stack: the ratio decays geometrically — 8 blocks ~ 1e-5,
    32 blocks ~ 1e-12. The gradient the FIRST block needs to learn is
    essentially gone; training the deep stack stalls (vanishing gradients).
  * residual stack: the ratio stays ~ 1.0 at every depth. The identity
    path carries the gradient through unchanged; each block only learns a
    small correction on top.
Both stacks have the same number of parameters and the same expressive
architecture — the ONLY difference is the skip connection.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())