#!/usr/bin/env python
"""Phase 15 — demo: measure mixed precision before trusting it.

Run:  python phase15/demo.py [--device auto]

On a CUDA box this trains a tiny model ~150 steps in fp32, bf16 and fp16
and reports final loss + wall time for each. On CPU it prints the fp32
reference and explains why the others are GPU-only.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase12.gpt import GPT, GPTConfig  # noqa: E402
from phase15.mixed_precision import build_step, is_bf16_supported  # noqa: E402
from phase15.mixed_precision import Precision  # noqa: E402


def run_one(dtype: str, device: torch.device, iters: int) -> tuple:
    set_seed(0)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=60, block_size=16, n_layer=2, n_head=2,
                          n_embd=32)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    prec = Precision(dtype).resolve(device)
    step = build_step(opt, prec, list(model.parameters()), grad_clip=1.0)

    x = torch.randint(0, 60, (8, 16)).to(device)
    y = torch.randint(0, 60, (8, 16)).to(device)
    t0 = time.time()
    final_loss = float("nan")
    for _ in range(iters):
        with prec.autocast():
            logits, loss = model(x, y)
        step(loss)
        final_loss = loss.item()
    elapsed = time.time() - t0
    return final_loss, elapsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = torch.device(resolve_device(args.device))

    print(f"device: {device}   bf16 native: {is_bf16_supported()}")
    print(f"{'dtype':<6} {'final loss':>12} {'seconds':>9}   verdict")

    if device.type != "cuda":
        _, t32 = run_one("fp32", device, 150)
        print(f"{'fp32':<6} {'cpu-ref':>12} {t32:9.3f}   (reference)")
        print("fp16/bf16 need CUDA (mixed precision is a GPU feature).")
        return 0

    results = {}
    for dtype in ("fp32", "bf16", "fp16"):
        loss, elapsed = run_one(dtype, device, 150)
        results[dtype] = (loss, elapsed)
        ok = "ok" if (loss == loss and abs(loss - results["fp32"][0]) < 1.0) else "DIFF?!"
        print(f"{dtype:<6} {loss:12.4f} {elapsed:9.3f}   {ok}")

    base = results["fp32"][1]
    for dtype in ("bf16", "fp16"):
        print(f"  {dtype}: {base / max(results[dtype][1], 1e-9):.2f}x vs fp32 wall time")
    return 0


if __name__ == "__main__":
    sys.exit(main())