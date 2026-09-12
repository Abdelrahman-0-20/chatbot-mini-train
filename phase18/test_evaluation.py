"""Tests for Phase 18 — evaluation (phase18/test_evaluation.py).

Run:  python -m pytest phase18 -q
"""

from __future__ import annotations

import math

import pytest
import torch

from phase18.metrics import (
    evaluate_perplexity,
    measure_throughput,
    perplexity_from_ce,
    report,
    uniform_perplexity,
)

from phase12.gpt import GPT, GPTConfig
from phase2.prepare_data import run_pipeline

DEMO_DOCS = [
    "The cat sat on the mat.\nThe dog ran.\n",
    "Rivers flow to the sea.\n",
    "The quick brown fox jumps over the lazy dog.\n",
]


def make_data(val_split=0.5):
    return run_pipeline(documents=list(DEMO_DOCS), seq_len=16,
                        val_split=val_split, seed=7)


def make_model(vocab):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab, block_size=32, n_layer=1,
                         n_head=2, n_embd=32, tie_weights=True))


class TestPerplexityMath:
    def test_identity_and_known_values(self):
        assert perplexity_from_ce(0.0) == 1.0           # perfect model
        assert abs(perplexity_from_ce(math.log(2)) - 2.0) < 1e-9  # coin
        assert abs(perplexity_from_ce(math.log(10)) - 10.0) < 1e-9

    def test_monotonic_in_ce(self):
        assert perplexity_from_ce(0.5) < perplexity_from_ce(1.0) < \
               perplexity_from_ce(2.0)

    def test_overflow_clamped(self):
        assert perplexity_from_ce(1e9) == float("inf")  # no OverflowError
        assert perplexity_from_ce(float("nan")) == float("inf")

    def test_uniform_baseline(self):
        assert uniform_perplexity(50) == 50.0
        assert uniform_perplexity(256) == 256.0
        with pytest.raises(ValueError):
            uniform_perplexity(0)


class TestEvaluationOnKnownBodies:
    def test_untrained_model_is_near_random(self):
        """Random init ~ a uniform model: CE ~ ln(V), PPL ~ V."""
        V = 40
        model = make_model(V)
        ds = make_data().val_dataset
        ce, ppl = evaluate_perplexity(model, ds, batch_size=4,
                                      device=torch.device("cpu"),
                                      eval_batches=10)
        # init loss is ln(V) +/- init noise
        assert abs(ce - math.log(V)) < 0.5
        assert abs(ppl - V) / V < 0.3

    def test_perfect_model_has_ppl_one(self):
        """A model that confidently predicts its own targets -> PPL ~ 1."""
        import torch.nn.functional as F

        class Oracle(torch.nn.Module):
            block_size = 32

            def __init__(self, V):
                super().__init__()
                self.V = V

            def forward(self, idx, targets=None):
                B, T = idx.shape
                z = torch.zeros(B, T, self.V)          # real vocab size
                loss = None
                if targets is not None:
                    z.scatter_(-1, targets.unsqueeze(-1), 25.0)
                    loss = F.cross_entropy(z.view(-1, self.V),
                                           targets.reshape(-1))
                return z, loss

        ds = make_data()
        ce, ppl = evaluate_perplexity(Oracle(ds.stats.vocab_size),
                                      ds.val_dataset, batch_size=4,
                                      device=torch.device("cpu"),
                                      eval_batches=5)
        assert ppl < 1.1


class TestTrainingImprovement:
    def test_ppl_drops_after_fitting(self):
        """The evaluation MACHINERY must reflect real learning: PPL on the
        split the model is trained on collapses after fitting.

        (Deliberately eval on the TRAIN split here: with 3 demo documents a
        held-out split can genuinely get WORSE as the model overfits the
        other window — a real phenomenon, but it would test the wrong
        thing for a unit test of the metrics. Held-out behaviour is the
        evaluate.py CLI's job.)
        """
        torch.manual_seed(0)
        ds = make_data(val_split=0.0)              # train == eval split
        model = make_model(ds.stats.vocab_size)
        dev = torch.device("cpu")

        _, ppl_before = evaluate_perplexity(model, ds.train_dataset,
                                            batch_size=4, device=dev,
                                            eval_batches=8)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(400):
            x, y = ds.train_dataset.get_batch(8)
            opt.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            opt.step()
        _, ppl_after = evaluate_perplexity(model, ds.train_dataset,
                                           batch_size=4, device=dev,
                                           eval_batches=8)
        assert ppl_after < ppl_before * 0.5
        assert ppl_after < uniform_perplexity(ds.stats.vocab_size)


class TestThroughputAndReport:
    def test_throughput_positive_finite(self):
        torch.manual_seed(0)
        ds = make_data()
        model = make_model(ds.stats.vocab_size)
        tps, n = measure_throughput(model, ds.train_dataset, batch_size=8,
                                    device=torch.device("cpu"), iters=3)
        assert tps > 0 and math.isfinite(tps)
        assert n > 0

    def test_report_mentions_baseline_and_limitation(self):
        r = report(ce=2.0, ppl=7.38, vocab_size=40, n_tokens=1000,
                   elapsed_s=1.0, device=torch.device("cpu"), gpu_mem_mb=None)
        assert "40" in r            # random baseline
        assert "not intelligence" in r.lower() or "limitation" in r.lower()
        assert "tok/s" in r