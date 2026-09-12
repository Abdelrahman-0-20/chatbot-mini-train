"""Phase 23 — the SFT training loop.

REUSES the machinery built in Phases 14-16 on purpose (no reinvention):
  * AdamW with GPT-style decay groups       (phase14.trainer.build_adamw)
  * warmup -> cosine LR schedule            (phase14.scheduler.CosineSchedule)
  * mixed precision + GradScaler steps      (phase15.mixed_precision)
  * CSV metrics                             (phase14.metrics.MetricsLogger)
  * atomic, validated checkpoints           (phase16.checkpoint)

What is NEW is the OBJECTIVE: the loss is the Phase 23 masked cross-entropy
over response tokens only (phase23.data.masked_cross_entropy), and the
datasets yield (x, y, mask) triples instead of (x, y) pairs.

A checkpoint saved here is a normal Phase 16 file (same loader, same
`arch`), tagged with "kind": "sft" so the CLI tools can tell it apart from a
pretrained checkpoint.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from phase14.metrics import MetricsLogger
from phase14.scheduler import CosineSchedule
from phase14.trainer import build_adamw, gpu_memory_mb
from phase15.mixed_precision import Precision, build_step
from phase16.checkpoint import (
    build_checkpoint,
    load_checkpoint,
    resume_from,
    save_checkpoint,
)
from phase23.data import masked_cross_entropy, response_accuracy


class SFTTrainer:
    """Fine-tuning loop for instruction data (response-masked objective)."""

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

        # A FRESH optimizer: SFT is a new objective, so the pretraining AdamW
        # moments are intentionally NOT restored (weights-only transfer).
        self.optimizer = build_adamw(model, learning_rate, weight_decay)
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
        self.run_name = run_name or f"sft_seed{seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = metrics or MetricsLogger(
            str(self.run_dir / "metrics.csv"),
            meta={"run_name": self.run_name, "kind": "sft", "seed": seed},
        )

        self.iter = 0
        self.best_val = float("inf")
        self._patience_left = self.early_stop_patience
        self._t0 = time.time()
        self._tokens_done = 0
        self.extra_meta: Dict = {}

    # -- one optimisation step --------------------------------------------------

    def train_step(self) -> float:
        lr = self.schedule(self.iter)
        for g in self.optimizer.param_groups:
            g["lr"] = lr

        self.model.train()
        x, y, mask = self.train_ds.get_batch(self.batch_size)   # global RNG
        x, y, mask = x.to(self.device), y.to(self.device), mask.to(self.device)
        self._tokens_done += x.numel()

        with self.precision.autocast():
            logits, _ = self.model(x)                      # no targets: we mask
        loss = masked_cross_entropy(logits, y, mask)
        self.optimizer.zero_grad(set_to_none=True)
        self.step_fn(loss)

        self.iter += 1
        return loss.item()

    # -- evaluation -------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float]:
        """(mean masked CE, response accuracy) over eval_iters batches."""
        if self.val_ds is None or len(self.val_ds) == 0:
            return float("nan"), float("nan")
        self.model.eval()
        losses = []
        for _ in range(self.eval_iters):
            x, y, mask = self.val_ds.get_batch(self.batch_size, seed=0)
            logits, _ = self.model(x.to(self.device))
            losses.append(
                masked_cross_entropy(logits, y.to(self.device),
                                     mask.to(self.device)).item()
            )
        self.model.train()
        acc = response_accuracy(self.model, self.val_ds, self.batch_size,
                                self.eval_iters, self.device)
        return sum(losses) / len(losses), acc

    # -- checkpoints ------------------------------------------------------------

    def save_checkpoint(self, tag: str = "last") -> Path:
        """Phase 16 format, tagged "kind": "sft" (same loader as pretraining)."""
        path = self.run_dir / f"{self.run_name}_{tag}.pt"
        payload = build_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            iteration=self.iter,
            lr=(self.schedule(self.iter - 1) if self.iter > 0 else None),
            config={
                "model": self.model.config.summary(),
                "arch": self.model.config.__dict__,   # rebuild the SAME arch
                "dtype": self.precision.precision.dtype,
                "run_name": self.run_name,
                "kind": "sft",
            },
            metrics=self.metrics.summary_json(),
            extra=self.extra_meta,
        )
        return save_checkpoint(payload, str(path))

    def load_checkpoint(self, path: str) -> Dict:
        payload = load_checkpoint(path)
        self.iter = resume_from(payload, self.model, self.optimizer)
        return payload

    # -- the loop ---------------------------------------------------------------

    def run(self, max_iters: Optional[int] = None) -> MetricsLogger:
        max_iters = max_iters or self.max_iters
        stopped_early = False
        while self.iter < max_iters:
            loss = self.train_step()

            if self.iter % self.log_interval == 0 or self.iter == 1:
                elapsed = time.time() - self._t0
                tps = self._tokens_done / max(elapsed, 1e-9)
                mem = gpu_memory_mb(self.device)
                self.metrics.log(
                    iteration=self.iter,
                    train_loss=round(loss, 6),
                    val_loss="n/a",
                    val_acc="n/a",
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
                val, acc = self.evaluate()
                if val == val:  # not nan
                    self.metrics.log(iteration=self.iter, train_loss="n/a",
                                     val_loss=round(val, 6),
                                     val_acc=round(acc, 4))
                    print(f"          | val {val:.4f} acc {acc:.3f}", end="")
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