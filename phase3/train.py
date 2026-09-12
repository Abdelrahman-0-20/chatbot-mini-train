#!/usr/bin/env python
"""Phase 3 — train the character-level model.

Theory / what happens here (Phase 14 turns this into the professional loop):
  1. Load Phase 2's pipeline -> token streams + SequenceDatasets.
  2. Build CharacterGPT with vocab_size = the corpus vocabulary.
  3. Loop: sample a batch (x, its shifted target y) -> forward -> loss
     -> backward -> clip gradients -> AdamW step.
  4. Every eval_interval iters: average validation loss + a sample.
  5. Save a checkpoint (model + vocab + config).

Usage (from the project root):
    python phase3/train.py                      # configs/debug.yaml, 1000 iters
    python phase3/train.py --config configs/tiny.yaml --iters 3000 --batch 32
    python phase3/train.py --device cuda        # on your RTX 3070 box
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
import torch.nn as nn

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import decode_tokens, run_pipeline  # noqa: E402
from phase3.model import ModelConfig, CharacterGPT, count_parameters  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Phase 3 character model.")
    p.add_argument("--config", default=str(ROOT / "configs" / "debug.yaml"))
    p.add_argument("--iters", type=int, default=None, help="training iterations")
    p.add_argument("--batch", type=int, default=None, help="batch size")
    p.add_argument("--lr", type=float, default=None, help="learning rate")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "phase3_char.pt"),
                   help="checkpoint output path")
    p.add_argument("--prompt", default="The ", help="sample prompt at eval time")
    return p.parse_args()


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    """AdamW with GPT-style decay groups: decay all 2D params (matrices),
    no decay on 1D params (LayerNorm gamma/beta and biases)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)        # weight matrices: apply weight decay
        else:
            no_decay.append(p)     # norms/biases: keep them free
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataset,
    eval_batches: int,
    batch_size: int,
    device: torch.device,
) -> float:
    """Mean cross-entropy over `eval_batches` deterministic batches."""
    model.eval()
    total, n = 0.0, 0
    if dataset is None or len(dataset) == 0:
        return float("nan")
    for _ in range(eval_batches):
        x, y = dataset.get_batch(batch_size, seed=0)  # same batches -> comparable
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def sample_text(
    model: nn.Module, prompt_ids, itos, max_new: int, temperature: float
) -> str:
    out = model.generate(prompt_ids.clone(), max_new_tokens=max_new,
                         temperature=temperature)
    return decode_tokens(out[0].tolist(), itos)


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config)

    seed = args.seed if args.seed is not None else cfg.training.seed
    set_seed(seed)
    # "auto" is a CONFIG value, not a torch.device string; resolve first.
    device = torch.device(resolve_device(args.device or cfg.training.device))

    # ---- Phase 2 pipeline: token streams + datasets ----
    try:
        result = run_pipeline(config=cfg, batch_size=args.batch or cfg.training.batch_size)
    except ConfigError as exc:
        print(f"[pipeline] {exc}")
        print(">>> No data in data/raw. Run:  python phase2/run.py --sample")
        return 2

    print(result.stats.summary())

    if not result.train_dataset:
        print(">>> Training set too small. Add text to data/raw/.")
        return 2

    vocab_size = len(result.stoi)
    seq_len = result.stats.seq_len
    print(f"\nUsing vocab_size={vocab_size}  seq_len={seq_len}  device={device}")

    # ---- model (config-driven, but the REAL vocab comes from the data) ----
    mcfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=cfg.model.block_size,
        n_layer=cfg.model.n_layer,
        n_head=cfg.model.n_head,
        n_embd=cfg.model.n_embd,
        dropout=cfg.model.dropout,
        mlp_expansion=cfg.model.mlp_expansion,
        norm_eps=cfg.model.norm_eps,
        tie_weights=cfg.model.tie_weights,
    )
    model = CharacterGPT(mcfg).to(device)
    n_params = count_parameters(model)
    print(f"CharacterGPT created: {n_params:,} parameters "
          f"({n_params/1e6:.2f}M) on {device}")

    batch = args.batch or cfg.training.batch_size
    lr = args.lr if args.lr is not None else cfg.training.learning_rate
    iters = args.iters or cfg.training.max_iters
    optimizer = build_optimizer(model, lr=lr, weight_decay=cfg.training.weight_decay)

    print(f"\nTraining: {iters} iters, batch={batch}, lr={lr}, seed={seed}")
    print("-" * 70)

    t0 = time.time()
    best_val = float("inf")
    for it in range(1, iters + 1):
        model.train()
        x, y = result.train_dataset.get_batch(batch)       # global RNG advances
        x, y = x.to(device), y.to(device)

        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        optimizer.step()

        if it % args.log_every == 0 or it == 1:
            dt = time.time() - t0
            tok_sec = (it * batch * seq_len) / dt
            print(f"iter {it:5d} | train loss {loss.item():.4f} | "
                  f"tok/s {tok_sec:8.1f} | {dt:.1f}s")

        if it % args.eval_every == 0 or it == iters:
            val = evaluate(model, result.val_dataset, 20, batch, device)
            info = f"iter {it:5d} | val loss {val:.4f}" if val == val else "no val data"
            print(f"           | {info}")
            if val == val and val < best_val:
                best_val = val
            if val == val:
                text = sample_text(model,
                                   torch.tensor([result.stoi[c] for c in args.prompt],
                                                dtype=torch.long, device=device).unsqueeze(0),
                                   result.itos, max_new=100, temperature=1.0)
                print(f"           | sample: {text!r}")

    # ---- checkpoint ----
    ckpt = {
        "model_state": model.state_dict(),
        "stoi": result.stoi,
        "itos": result.itos,
        "model_config": {
            "vocab_size": mcfg.vocab_size, "block_size": mcfg.block_size,
            "n_layer": mcfg.n_layer, "n_head": mcfg.n_head, "n_embd": mcfg.n_embd,
            "dropout": mcfg.dropout, "mlp_expansion": mcfg.mlp_expansion,
            "norm_eps": mcfg.norm_eps, "tie_weights": mcfg.tie_weights,
        },
        "training": {"iters": iters, "batch": batch, "lr": lr, "seed": seed,
                     "final_train_loss": loss.item()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    print(f"\nCheckpoint saved -> {out}")

    final = sample_text(model,
                        torch.tensor([result.stoi[c] for c in args.prompt],
                                     dtype=torch.long, device=device).unsqueeze(0),
                        result.itos, max_new=200, temperature=1.0)
    print(f"\nFinal sample from prompt {args.prompt!r}:\n{final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())