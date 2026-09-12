#!/usr/bin/env python
"""Phase 14 — train MYGPT for real, on CPU or GPU.

Usage (from the project root):
    python phase14/train.py --config configs/debug.yaml          # smoke test
    python phase14/train.py --config configs/tiny.yaml  --iters 3000
    python phase14/train.py --config configs/tiny.yaml  --device cuda
    python phase14/train.py --config configs/tiny.yaml  --device cuda --dtype bf16
    python phase14/train.py --config configs/tiny.yaml  --resume checkpoints/gpt-tiny_last.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import decode_tokens, run_pipeline  # noqa: E402
from phase12.gpt import GPT, GPTConfig, count_parameters  # noqa: E402
from phase14.trainer import Trainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MYGPT (Phase 14).")
    p.add_argument("--config", default=str(ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--dtype", default=None, help="fp32 | fp16 | bf16")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--prompt", default="The ")
    p.add_argument("--resume", default=None, help="checkpoint path to resume from")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    set_seed(cfg.training.seed)
    device = torch.device(resolve_device(args.device or cfg.training.device))

    # ---- data (Phase 2) ----
    try:
        result = run_pipeline(config=cfg,
                              batch_size=args.batch or cfg.training.batch_size)
    except ConfigError as exc:
        print(f"[data] {exc}\n>>> run  python phase2/run.py --sample")
        return 2
    print(result.stats.summary())
    if not result.train_dataset:
        print(">>> corpus too small to train on")
        return 2

    # ---- model (Phase 12) ----
    mcfg = GPTConfig(
        vocab_size=len(result.stoi),
        block_size=cfg.model.block_size,
        n_layer=cfg.model.n_layer,
        n_head=cfg.model.n_head,
        n_embd=cfg.model.n_embd,
        dropout=cfg.model.dropout,
        mlp_expansion=cfg.model.mlp_expansion,
        activation=cfg.model.activation,
        norm_first=cfg.model.norm_first,
        norm_eps=cfg.model.norm_eps,
        tie_weights=cfg.model.tie_weights,
    )
    model = GPT(mcfg).to(device)
    print(f"GPT {mcfg.summary()} | params {count_parameters(model):,} | "
          f"device {device}")

    # ---- trainer (Phase 14) ----
    trainer = Trainer(
        model, result.train_dataset, result.val_dataset,
        device=device,
        batch_size=args.batch or cfg.training.batch_size,
        learning_rate=args.lr or cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        grad_clip=cfg.training.grad_clip,
        max_iters=args.iters or cfg.training.max_iters,
        warmup_iters=cfg.training.warmup_iters,
        min_lr=cfg.training.min_lr,
        eval_interval=cfg.training.eval_interval,
        eval_iters=cfg.training.eval_iters,
        log_interval=cfg.training.log_interval,
        save_interval=cfg.training.save_interval,
        early_stop_patience=cfg.training.early_stop_patience,
        run_dir=args.out_dir or cfg.training.out_dir,
        dtype=args.dtype or cfg.training.dtype,
        run_name=args.run_name or ("gpt-tiny" if "tiny" in args.config else "gpt"),
        seed=cfg.training.seed,
    )
    if args.resume:
        trainer.resume(args.resume)
    print(f"schedule: {trainer.schedule.describe()}")
    print("-" * 72)

    trainer.run()

    # ---- final sample ----
    model.eval()
    # Encode ONLY the chars this char-level tokenizer actually knows
    # (BPE's <UNK> arrives with tokenizer integration in a later phase).
    prompt_chars = [c for c in args.prompt if c in result.stoi]
    if not prompt_chars:
        prompt_chars = next(iter(result.stoi))
    prompt = torch.tensor([result.stoi[c] for c in prompt_chars],
                          dtype=torch.long).unsqueeze(0).to(device)
    out = model.generate(prompt, max_new_tokens=200, temperature=1.0)
    print(f"\nfinal sample from {args.prompt!r}:\n"
          f"{decode_tokens(out[0].tolist(), result.itos)}")
    print(f"\nbest val loss: {trainer.best_val if trainer.best_val < 1e30 else 'n/a'}"
          f"  | logs: {trainer.metrics.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())