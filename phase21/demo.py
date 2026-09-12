#!/usr/bin/env python
"""Phase 21 — profile MYGPT and report bottlenecks.

Usage (from the project root):
    python phase21/demo.py                            # fresh small GPT on CPU
    python phase21/demo.py --checkpoint checkpoints/cook/cook-books_last.pt
    python phase21/demo.py --checkpoint ... --device cuda --iters 100

Measurements: forward pass, generation, data loading, GPU memory,
op-level profile (torch.profiler), CPU%. Ends with a bottleneck->fix table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase12.gpt import GPT, GPTConfig  # noqa: E402
from phase16.checkpoint import load_checkpoint  # noqa: E402
from phase2.prepare_data import run_pipeline  # noqa: E402
from phase21.profiler import (  # noqa: E402
    cpu_percent,
    gpu_name,
    make_bottleneck_table,
    measure_data_loading,
    measure_forward,
    measure_generation,
    profile_ops,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile MYGPT.")
    p.add_argument("--checkpoint", default=None,
                   help="checkpoint to profile (else a fresh small GPT)")
    p.add_argument("--config", default=str(ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=None,
                   help="forward sequence length (default: model block_size)")
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--gen-new", type=int, default=100)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(0)
    device = torch.device(resolve_device(args.device))

    if args.checkpoint:
        ckpt = load_checkpoint(args.checkpoint)
        arch = ckpt.get("config", {}).get("arch")
        if arch is None:
            print(">>> checkpoint has no architecture; retrain with the "
                  "current phase14/train.py")
            return 2
        from phase12.gpt import GPTConfig as C
        mcfg = C(**arch)
        model = GPT(mcfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        source = f"checkpoint {args.checkpoint}"
    else:
        mcfg = GPTConfig(vocab_size=128, block_size=128, n_layer=4,
                         n_head=4, n_embd=128, tie_weights=True)
        model = GPT(mcfg).to(device)
        source = "fresh small GPT"

    print(f"profiling: {mcfg.summary()} | device {device} | {source}")
    gpu = gpu_name(device)
    if gpu:
        print(f"gpu: {gpu}")

    seq_len = args.seq_len or mcfg.block_size
    model.eval()

    fwd_ms, fwd_tps, peak = measure_forward(
        model, args.batch, seq_len, device=device, iters=args.iters)
    gen_ms, gen_tps = measure_generation(
        model, args.prompt_len, args.gen_new, device=device)
    print(f"\nforward {fwd_ms:.2f} ms/iter | {fwd_tps:,.0f} tok/s")
    print(f"generate {args.gen_new} tokens: {gen_ms:.0f} ms | {gen_tps:,.0f} tok/s")

    # data loading (from the phase-2 pipeline of the same corpus)
    try:
        from mygpt.config import Config
        result = run_pipeline(config=Config.from_yaml(args.config))
        data_ms, data_bps = measure_data_loading(result.train_dataset, args.batch)
        print(f"data loading {data_ms:.3f} ms/batch ({data_bps:.0f} batches/s)")
    except Exception as exc:
        data_ms = 0.0
        print(f"data loading: skipped ({exc.__class__.__name__})")

    c = cpu_percent()
    if c is not None:
        print(f"process CPU usage: {c:.0f}%")

    print()
    print(make_bottleneck_table(fwd_ms, fwd_tps, gen_tps, data_ms, peak, device))
    print()
    print("OP-LEVEL PROFILE (top self-time):")
    print(profile_ops(model, args.batch, min(seq_len, 64), device=device,
                      iters=10))
    return 0


if __name__ == "__main__":
    sys.exit(main())