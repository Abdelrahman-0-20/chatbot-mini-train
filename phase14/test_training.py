"""Tests for Phase 14 — the training loop (phase14/test_training.py).

Run:  python -m pytest phase14 -q
"""

from __future__ import annotations

import csv
import math

import pytest
import torch

from phase14.metrics import MetricsLogger, write_json
from phase14.scheduler import CosineSchedule, lr_at_step
from phase14.trainer import Trainer, build_adamw, gpu_memory_mb

from phase2.prepare_data import run_pipeline
from phase12.gpt import GPT, GPTConfig

DEMO_DOCS = [
    "The cat sat on the mat.\nThe dog ran.\n",
    "Rivers flow to the sea.\n",
    "The quick brown fox jumps over the lazy dog.\n",
]


def data(seq=16):
    return run_pipeline(documents=list(DEMO_DOCS), seq_len=seq, val_split=0.33, seed=7)


def model(vocab, n_layer=1):
    return GPT(GPTConfig(vocab_size=vocab, block_size=32, n_layer=n_layer,
                         n_head=2, n_embd=32, tie_weights=True))


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class TestScheduler:
    def test_warmup_linear(self):
        assert abs(lr_at_step(0, 100, 10, 1e-3, 1e-5) - 1e-4) < 1e-12
        assert abs(lr_at_step(4, 100, 10, 1e-3, 1e-5) - 5e-4) < 1e-6
        assert abs(lr_at_step(9, 100, 10, 1e-3, 1e-5) - 1e-3) < 1e-5

    def test_reaches_max_at_warmup_end(self):
        assert abs(lr_at_step(9, 100, 10, 1e-3, 1e-5) - 1e-3) < 1e-4

    def test_cosine_between_bounds(self):
        sched = CosineSchedule(100, 10, 1e-3, 1e-5)
        for step in (10, 20, 50, 80, 99):
            lr = sched(step)
            assert 1e-5 - 1e-9 <= lr <= 1e-3 + 1e-9

    def test_decays_to_min_lr(self):
        sched = CosineSchedule(100, 10, 1e-3, 1e-5)
        assert sched(99) < sched(50)
        assert abs(sched(100) - 1e-5) < 1e-9   # past max_iters -> min
        assert abs(sched(500) - 1e-5) < 1e-9

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="step"):
            lr_at_step(-1, 10)
        with pytest.raises(ValueError, match="min_lr"):
            lr_at_step(0, 10, max_lr=1e-5, min_lr=1e-3)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class TestMetrics:
    def test_csv_writes_and_reloads(self, tmp_path):
        p = tmp_path / "m.csv"
        with MetricsLogger(str(p)) as m:
            m.log(iteration=1, train_loss=0.5)
            m.log(iteration=2, train_loss=0.4)
        rows = list(csv.DictReader(open(p)))
        assert len(rows) == 2
        assert rows[0]["train_loss"] == "0.5"

    def test_schema_drift_rejected(self, tmp_path):
        m = MetricsLogger(str(tmp_path / "m.csv"))
        m.log(iteration=1, train_loss=0.5)
        with pytest.raises(ValueError, match="not in the log"):
            m.log(iteration=2, val_loss=0.4)      # val_loss unknown col
        m.close()

    def test_summary_and_json(self, tmp_path):
        m = MetricsLogger(str(tmp_path / "m.csv"), meta={"run": "x"})
        m.log(iteration=1, train_loss=0.5)
        s = m.summary_json()
        # history keeps native types; only the CSV stringifies them
        assert s["rows"] == 1 and s["last"]["train_loss"] == 0.5
        m.close()
        out = write_json(str(tmp_path / "s.json"), s)
        assert out.is_file() and len(out.read_text()) > 0


# ---------------------------------------------------------------------------
# Optimizer / Trainer
# ---------------------------------------------------------------------------


class TestTrainerParts:
    def test_adamw_decay_groups(self):
        m = model(50)
        opt = build_adamw(m, 1e-3, 0.1)
        wds = {g["weight_decay"] for g in opt.param_groups}
        assert wds == {0.0, 0.1}
        n_decayed = sum(len(g["params"]) for g in opt.param_groups
                        if g["weight_decay"] > 0)
        n_plain = sum(len(g["params"]) for g in opt.param_groups
                      if g["weight_decay"] == 0)
        assert n_decayed > 0 and n_plain > 0    # matrices decay, norms don't

    def test_gpu_memory_none_on_cpu(self):
        assert gpu_memory_mb(torch.device("cpu")) is None


class TestTrainingLoop:
    def _trainer(self, tmp_path, max_iters, **kw):
        d = data()
        m = model(d.stats.vocab_size)
        base = dict(
            batch_size=4, learning_rate=1e-3, weight_decay=0.0, grad_clip=1.0,
            max_iters=max_iters, warmup_iters=5, min_lr=1e-5,
            eval_interval=max_iters + 1, eval_iters=2, log_interval=5,
            save_interval=max_iters + 1, early_stop_patience=0,
            run_dir=str(tmp_path / "ckpts"), run_name="t", seed=0,
        )
        base.update(kw)     # per-test overrides win over defaults
        return Trainer(
            m, d.train_dataset, d.val_dataset,
            device=torch.device("cpu"), **base,
        )

    def test_loss_decreases_and_metrics_written(self, tmp_path):
        tr = self._trainer(tmp_path, 60)
        tr.run()
        assert tr.iter == 60
        rows = tr.metrics.history
        losses = [r["train_loss"] for r in rows
                  if isinstance(r.get("train_loss"), (int, float))]
        assert losses[0] > losses[-1], f"{losses}"
        # every logged row is a row in the csv
        import csv as _csv
        with open(tr.metrics.path) as fh:
            n = len(list(_csv.reader(fh))) - 1
        assert n == len(rows)

    def test_validation_runs_and_best_saved(self, tmp_path):
        tr = self._trainer(tmp_path, 30, eval_interval=10, eval_iters=2,
                           save_interval=10)
        tr.run()
        assert (tr.run_dir / "t_best.pt").exists()       # best val saved
        assert (tr.run_dir / "t_last.pt").exists()
        val_rows = [r["val_loss"] for r in tr.metrics.history
                    if isinstance(r.get("val_loss"), (int, float))]
        assert len(val_rows) == 3                        # iters 10,20,30

    def test_early_stop_halts(self, tmp_path):
        # patience 1 & a val split that the tiny random fit won't improve
        tr = self._trainer(tmp_path, 200, eval_interval=10, eval_iters=2,
                           early_stop_patience=2)
        tr.run()
        assert tr.iter < 200 and tr.iter > 0
        print(f"[early-stop] stopped at iter {tr.iter} (of 200)")

    def test_checkpoint_round_trip(self, tmp_path):
        tr = self._trainer(tmp_path, 20)
        tr.run()
        m2 = model(tr.model.vocab_size)
        trainer2 = Trainer(m2, None, None, device=torch.device("cpu"),
                           batch_size=4, learning_rate=1e-3, weight_decay=0.0,
                           grad_clip=1.0, max_iters=20, warmup_iters=0,
                           min_lr=1e-5, eval_interval=99, eval_iters=1,
                           log_interval=99, save_interval=99,
                           run_dir=str(tmp_path / "ckpts2"), run_name="r")
        trainer2.load_checkpoint(str(tr.run_dir / "t_last.pt"))
        assert trainer2.iter == tr.iter
        for a, b in zip(tr.model.parameters(), trainer2.model.parameters()):
            assert torch.equal(a, b)

    def test_lr_follows_schedule_in_training(self, tmp_path):
        tr = self._trainer(tmp_path, 200, log_interval=1)
        lrs = [tr.schedule(i) for i in range(tr.iter, tr.iter + 12)]
        # warmup linear then falling cosine
        assert lrs[0] < lrs[2] < lrs[5] and lrs[5] > lrs[9]