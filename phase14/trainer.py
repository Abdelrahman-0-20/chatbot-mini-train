"""Phase 14 — Trainer: the professional training loop.

Loop anatomy (one optimisation iteration):
    lr = schedule(step); set optimizer
    x, y = batch (phase2 dataset, shifted targets)
    loss = forward          logits, loss = model(x, y)
    loss.backward()
    clip global grad norm (config.grad_clip)      <- no exploding mid-training
    optimizer.step()                              <- AdamW (decay groups)
    every log/eval/save interval: metrics, validation, checkpoint

Metrics tracked per the brief: train loss, val loss, lr, tokens processed,
iterations, wall time, throughput, GPU memory.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from phase14.metrics import MetricsLogger
from phase14.scheduler import CosineSchedule
from phase15.mixed_precision import Precision, build_step
from phase16.checkpoint import (
    build_checkpoint,
    load_checkpoint,
    resume_from,
    save_checkpoint,
)


def build_adamw(
    model: nn.Module, lr: float, weight_decay: float, betas=(0.9, 0.95)
) -> torch.optim.AdamW:
    """AdamW with GPT-style decay groups (from Phase 3, kept here)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr, betas=betas,
    )


def gpu_memory_mb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_ds, val_ds,
        *,
        device: torch.device,
        batch_size: int,
        learning_rate: float,
        weight_decay: float,
        grad_clip: float,
        max_iters: int,
        warmup_iters: int,
        min_lr: float,
        eval_interval: int,
        eval_iters: int,
        log_interval: int,
        save_interval: int,
        early_stop_patience: int = 0,
        run_dir: str = "checkpoints",
        run_name: Optional[str] = None,
        metrics: Optional[MetricsLogger] = None,
        dtype: str = "fp32",
        seed: int = 0,
    ):
        self.model = model.to(device)
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.device = device
        self.batch_size = int(batch_size)
        self.grad_clip = float(grad_clip)
        self.max_iters = int(max_iters)

        self.optimizer = build_adamw(model, learning_rate, weight_decay)
        # Mixed precision (Phase 15): resolves dtype, raises LOUDLY on
        # unsupported hardware, builds the right step (fp16 -> GradScaler).
        self.precision = Precision(dtype).resolve(device)
        self.step_fn = build_step(
            self.optimizer, self.precision, self.model.parameters(), self.grad_clip
        )
        self.schedule = CosineSchedule(
            max_iters, warmup_iters, learning_rate, min_lr
        )
        self.eval_interval, self.eval_iters = eval_interval, eval_iters
        self.log_interval, self.save_interval = log_interval, save_interval
        self.early_stop_patience = int(early_stop_patience)

        self.run_dir = Path(run_dir)
        self.run_name = run_name or f"run_seed{seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # One run folder: metrics.csv sits next to the checkpoints it logs.
        self.metrics = metrics or MetricsLogger(
            str(self.run_dir / "metrics.csv"),
            meta={"run_name": self.run_name, "seed": seed},
        )

        self.iter = 0
        self.best_val = float("inf")
        self._patience_left = self.early_stop_patience
        self._t0 = time.time()
        self._tokens_done = 0

    # -- one optimisation step ---------------------------------------------

    def train_step(self) -> float:
        lr = self.schedule(self.iter)
        for g in self.optimizer.param_groups:
            g["lr"] = lr

        self.model.train()
        x, y = self.train_ds.get_batch(self.batch_size)     # global RNG (seeded)
        x, y = x.to(self.device), y.to(self.device)
        self._tokens_done += x.numel()

        # mixed-precision aware forward (autocast) + backward/clip/step
        with self.precision.autocast():
            _, loss = self.model(x, y)
        self.optimizer.zero_grad(set_to_none=True)
        self.step_fn(loss)

        self.iter += 1
        return loss.item()

    # -- validation ---------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> float:
        """Mean CE over eval_iters deterministic batches (comparable)."""
        if self.val_ds is None or len(self.val_ds) == 0:
            return float("nan")
        self.model.eval()
        losses = []
        for _ in range(self.eval_iters):
            x, y = self.val_ds.get_batch(self.batch_size, seed=0)
            _, loss = self.model(x.to(self.device), y.to(self.device))
            losses.append(loss.item())
        self.model.train()
        return sum(losses) / len(losses)

    # -- checkpoint ---------------------------------------------------------

    def save_checkpoint(self, tag: str = "last", extra: Optional[dict] = None) -> Path:
        """Phase 16 format: model + optimizer + scheduler step + iteration +
        config + RNG + metrics, written atomically."""
        path = self.run_dir / f"{self.run_name}_{tag}.pt"
        payload = build_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            iteration=self.iter,
            lr=(self.schedule(self.iter - 1) if self.iter > 0 else None),
            config={
                "model": self.model.config.summary(),
                "arch": self.model.config.__dict__,
                "dtype": self.precision.precision.dtype,
                "run_name": self.run_name,
            },
            metrics=self.metrics.summary_json(),
            extra=extra,
        )
        return save_checkpoint(payload, str(path))

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Validated load (raises CheckpointError on anything wrong) and
        restore model + optimizer + RNG state + iteration."""
        payload = load_checkpoint(path)
        self.iter = resume_from(payload, self.model, self.optimizer)
        return payload

    def resume(self, path: str) -> int:
        """Full resume: weights, optimizer moments, and EVERY RNG restored.
        Returns the iteration to continue from."""
        payload = self.load_checkpoint(path)
        print(f"[resume] iteration {payload['iteration']} restored from "
              f"{path}")
        return self.iter

    # -- the loop -----------------------------------------------------------

    def run(self, max_iters: Optional[int] = None) -> MetricsLogger:
        max_iters = max_iters or self.max_iters
        stopped_early = False
        while self.iter < max_iters:
            loss = self.train_step()

            if self.iter % self.log_interval == 0 or self.iter == 1:
                elapsed = time.time() - self._t0
                tps = self._tokens_done / max(elapsed, 1e-9)
                mem = gpu_memory_mb(self.device)
                # ALWAYS log the full schema (n/a for absent fields) so the
                # CSV has one stable header from row 1.
                self.metrics.log(
                    iteration=self.iter,
                    train_loss=round(loss, 6),
                    val_loss="n/a",
                    lr=self.schedule(self.iter - 1),
                    tokens=self._tokens_done,
                    elapsed_s=round(elapsed, 2),
                    tok_per_s=round(tps, 1),
                    gpu_mem_mb=(round(mem, 1) if mem is not None else "n/a"),
                )
                print(f"iter {self.iter:6d} | loss {loss:.4f} | "
                      f"lr {self.schedule(self.iter-1):.2e} | "
                      f"tps {tps:9.0f} | {elapsed:.1f}s"
                      + (f" | gpu {mem:.0f}MB" if mem is not None else ""))

            if self.iter % self.eval_interval == 0 or self.iter == max_iters:
                val = self.evaluate()
                if val == val:  # not nan
                    self.metrics.log(iteration=self.iter, train_loss="n/a",
                                     val_loss=round(val, 6))
                    print(f"          | val {val:.4f}", end="")
                    improved = val < self.best_val
                    if improved:
                        self.best_val = val
                        self.save_checkpoint(tag="best")
                        self._patience_left = self.early_stop_patience
                        print("  (best)", end="")
                    else:
                        self._patience_left -= 1
                        print("  (no gain)", end="")
                    print()
                    if self._patience_left == 0 and self.early_stop_patience > 0:
                        print(f"[early stop] no val gain for "
                              f"{self.early_stop_patience} evals at iter {self.iter}")
                        stopped_early = True
                        break
                else:
                    print("          | no val data")

            if self.iter % self.save_interval == 0 or self.iter == max_iters:
                p = self.save_checkpoint(tag="last")
                print(f"          | saved {p.name}")

        if not stopped_early:
            self.save_checkpoint(tag="last")
        return self.metrics