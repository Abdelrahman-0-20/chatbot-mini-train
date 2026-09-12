"""Tests for Phase 21 — profiling (phase21/test_profile.py).

Run:  python -m pytest phase21 -q
"""

from __future__ import annotations

import math

import pytest
import torch

from phase21.profiler import (
    cpu_percent,
    make_bottleneck_table,
    measure_data_loading,
    measure_forward,
    measure_generation,
    profile_ops,
)

from phase12.gpt import GPT, GPTConfig
from phase2.prepare_data import run_pipeline

CPU = torch.device("cpu")


def small_gpt(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2,
                         n_embd=32, tie_weights=True)).eval()


def small_data():
    return run_pipeline(documents=[
        "The cat sat on the mat.\nThe dog ran.\n",
        "Rivers flow to the sea.\n",
    ], seq_len=8, val_split=0.5, seed=7)


class TestMeasureForward:
    def test_positive_and_finite(self):
        ms, tps, peak = measure_forward(small_gpt(), 4, 16, device=CPU,
                                        iters=10, warmup=2)
        assert ms > 0 and math.isfinite(ms)
        assert tps > 0 and math.isfinite(tps)
        assert peak is None                      # CPU -> no gpu memory

    def test_tps_scales_with_tokens(self):
        _, tps_small, _ = measure_forward(small_gpt(), 4, 16, device=CPU,
                                          iters=10, warmup=2)
        _, tps_big, _ = measure_forward(small_gpt(), 8, 16, device=CPU,
                                        iters=10, warmup=2)
        assert tps_big > tps_small               # more tokens per pass


class TestMeasureGeneration:
    def test_generation_speed(self):
        ms, tps = measure_generation(small_gpt(), 4, 10, device=CPU)
        assert ms > 0 and tps > 0
        assert math.isfinite(tps)

    def test_more_tokens_higher_total_time(self):
        ms_few, _ = measure_generation(small_gpt(), 4, 5, device=CPU)
        ms_many, _ = measure_generation(small_gpt(), 4, 40, device=CPU)
        assert ms_many > ms_few


class TestDataLoading:
    def test_loading_speed(self):
        ds = small_data().train_dataset
        ms, bps = measure_data_loading(ds, 4, iters=10)
        assert ms > 0 and bps > 0
        assert math.isfinite(ms) and math.isfinite(bps)

    def test_batches_are_drawn(self):
        ds = small_data().train_dataset
        before = len(ds.tokens)
        measure_data_loading(ds, 2, iters=5)
        assert len(ds.tokens) == before          # no mutation


class TestProfileOps:
    def test_profile_returns_table_string(self):
        table = profile_ops(small_gpt(), 4, 16, device=CPU, iters=3, top=5)
        assert isinstance(table, str) and len(table) > 50
        # mentions a familiar operator family
        assert any(k in table for k in ("mm", "bmm", "softmax", "mul", "add",
                                        "addmm", "einsum"))


class TestReport:
    def test_bottleneck_table_flags_generation(self):
        r = make_bottleneck_table(5.0, 1000.0, 150.0, 0.5, None, CPU)
        assert "KV cache" in r          # generation is slow -> flagged

    def test_table_flags_data_loading(self):
        r = make_bottleneck_table(5.0, 1000.0, 800.0, 3.0, None, CPU)
        assert "data loading is hot" in r

    def test_cpu_percent_is_float_or_none(self):
        c = cpu_percent()
        assert c is None or (isinstance(c, float) and c >= 0.0)

class TestDataLoadingRegression:
    def test_batch_draw_does_not_scale_with_corpus_size(self):
        """Phase 21 fix: get_batch is O(1) — a 5M-token corpus must draw a
        batch in well under a second (the old list(range()) took seconds)."""
        import time as _t
        from phase2.prepare_data import SequenceDataset
        big = SequenceDataset(list(range(5_000_000)), seq_len=128)
        t0 = _t.time()
        x, y = big.get_batch(16)
        elapsed = _t.time() - t0
        assert x.shape == (16, 128) and y.shape == (16, 128)
        assert elapsed < 0.5, f"batch draw took {elapsed:.2f}s — still O(N)?"
