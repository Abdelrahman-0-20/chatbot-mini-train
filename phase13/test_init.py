"""Tests for Phase 13 — weight init (phase13/test_init.py).

Run:  python -m pytest phase13 -q
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from phase12.gpt import GPT, GPTConfig
from phase13.init import (
    activation_stds,
    count_parameters,
    format_parameters,
    gradient_ratio_at_input,
    init_weights,
    parameter_breakdown,
)


def make_model(**kw):
    base = dict(vocab_size=100, block_size=16, n_layer=2, n_head=2, n_embd=32,
                tie_weights=True)
    base.update(kw)
    return GPT(GPTConfig(**base))


X = torch.randint(0, 100, (2, 16))


class TestVarianceLaw:
    def test_linear_variance_law(self):
        """Var(Wx) == fan_in * sigma^2 * Var(x), measured on 10k samples."""
        torch.manual_seed(0)
        fan_in = 64
        x = torch.randn(20_000, fan_in)
        sigma = 0.1
        w = torch.randn(fan_in, fan_in) * sigma
        measured = (x @ w).var()
        predicted = fan_in * sigma ** 2 * x.var()
        assert measured / predicted > 0.9 and measured / predicted < 1.1

    def test_std_grows_with_sqrt_fan_in(self):
        """std(Wx) ~ sigma * sqrt(fan_in) * std(x)."""
        torch.manual_seed(0)
        for fan_in in (16, 64, 256):
            x = torch.randn(30_000, fan_in)
            w = torch.randn(fan_in, fan_in) * 0.05
            measured = (x @ w).std().item()
            expected = 0.05 * math.sqrt(fan_in) * x.std().item()
            assert abs(measured - expected) / expected < 0.1


class TestStrategies:
    def test_zeros_gives_zero_logits(self):
        model = init_weights(make_model(), "zeros")
        model.eval()
        with torch.no_grad():
            logits, _ = model(X)
        assert (logits == 0).all()          # dead: no scale, no gradient
        # and every gradient is zero too (dead on arrival)
        model.zero_grad()
        _, loss = model(X, X)
        loss.backward()
        for p in model.parameters():
            assert (p.grad == 0).all()

    def test_unknown_strategy_rejected(self):
        with pytest.raises(ValueError, match="unknown init strategy"):
            init_weights(make_model(), "spooky")

    def test_gpt2_init_applies_everywhere(self):
        torch.manual_seed(0)
        model = init_weights(make_model(), "gpt2", std=0.02)
        for lin in model.modules():
            if isinstance(lin, nn.Linear) and lin.weight is not model.token_embedding.weight:
                assert abs(lin.weight.std().item() - 0.02) < 0.01
        # tied head shares the embedding matrix
        assert model.lm_head.weight is model.token_embedding.weight


class TestActivationFlow:
    def test_gpt2_init_stays_bounded_through_blocks(self):
        """The reason GPT-2's 0.02 works: activations neither blow up nor
        collapse through the stack."""
        model = init_weights(make_model(n_layer=4, n_embd=32), "gpt2")
        stds = activation_stds(model, X)
        assert len(stds) == 5                     # 4 blocks + final LN
        assert all(1e-3 < s < 10.0 for s in stds)

    def test_large_std_blows_up_activation_scale(self):
        """A big init std pushes activation magnitudes orders of magnitude
        beyond GPT-2's (pre-LN caps the growth but not the damage)."""
        small = init_weights(make_model(n_layer=4, n_embd=32), "gpt2")
        big = init_weights(make_model(n_layer=4, n_embd=32), "scale", std=2.0)
        s_small = activation_stds(small, X)[-2]    # last block, before LN
        s_big = activation_stds(big, X)[-2]
        assert s_big > s_small * 100.0

    def test_gradient_ratio_healthy_with_gpt2(self):
        model = init_weights(make_model(n_layer=4), "gpt2")
        r = gradient_ratio_at_input(model, X)
        # the ratio tracks the init std (0.02): healthy is ~1e-2..1
        assert 0.001 < r < 1.0

    def test_zeros_gradient_ratio_is_zero(self):
        model = init_weights(make_model(n_layer=2), "zeros")
        r = gradient_ratio_at_input(model, X)
        assert r == 0.0         # nothing to learn


class TestParameterCount:
    def test_utility_matches_module_sum(self):
        model = make_model()
        assert count_parameters(model) == sum(
            p.numel() for p in model.parameters() if p.requires_grad)
        assert count_parameters(model) > 0

    def test_breakdown_sums_to_total(self):
        model = make_model()
        bd = parameter_breakdown(model)
        assert sum(bd.values()) == count_parameters(model)
        assert set(bd) == {"token_embedding", "position_embedding",
                           "blocks", "ln_f", "lm_head"}

    def test_rejects_non_module(self):
        with pytest.raises(TypeError, match="Module"):
            count_parameters([1, 2])

    def test_format(self):
        assert format_parameters(500) == "500"
        assert format_parameters(1_200) == "1.20K"
        assert format_parameters(3_400_000) == "3.40M"
        assert format_parameters(7_000_000_000) == "7.00B"


class TestDeterminism:
    def test_same_seed_same_init(self):
        torch.manual_seed(4)
        a = init_weights(make_model(), "gpt2")
        torch.manual_seed(4)
        b = init_weights(make_model(), "gpt2")
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)