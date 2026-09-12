"""Tests for Phase 8 — feed-forward network (phase8/test_feed_forward.py).

Run:  python -m pytest phase8 -q
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import pytest

from phase8.activations import GELU, GELUTanh, ReLU, build_activation
from phase8.feed_forward import FeedForward


class TestShapesAndStructure:
    def test_output_preserves_batch_and_seq(self):
        mlp = FeedForward(n_embd=32, mlp_expansion=4.0)
        x = torch.randn(2, 7, 32)
        assert mlp(x).shape == (2, 7, 32)

    def test_hidden_width_follows_expansion(self):
        for r in (1.0, 2.0, 4.0, 8.0):
            mlp = FeedForward(n_embd=64, mlp_expansion=r)
            assert mlp.hidden == int(64 * r)
            assert mlp.fc1.weight.shape == (mlp.hidden, 64)
            assert mlp.fc2.weight.shape == (64, mlp.hidden)

    def test_batch1_seq1(self):
        mlp = FeedForward(8, 2.0)
        assert mlp(torch.randn(1, 1, 8)).shape == (1, 1, 8)


class TestParameterCount:
    def test_formula_exact(self):
        for C, r in ((16, 1.0), (32, 4.0), (64, 8.0), (12, 2.5)):
            m = FeedForward(n_embd=C, mlp_expansion=r)
            assert m.parameter_count() == m.parameter_count_actual()
            expected = 2 * C * m.hidden + m.hidden + C
            assert m.parameter_count() == expected

    def test_expansion_ratio_is_the_capacity_dial(self):
        small = FeedForward(32, 1.0).parameter_count()
        big = FeedForward(32, 4.0).parameter_count()
        assert big > small
        assert big == 2 * 32 * 128 + 128 + 32


class TestActivationConfigurability:
    def test_build_activation_registry(self):
        for name in ("gelu", "gelu_tanh", "relu"):
            assert isinstance(build_activation(name), torch.nn.Module)

    def test_unknown_activation_rejected(self):
        with pytest.raises(ValueError, match="unknown activation"):
            build_activation("sigmoid_things")

    def test_activation_changes_output(self):
        torch.manual_seed(0)
        x = torch.randn(1, 3, 16)
        a = FeedForward(16, 4.0, activation="gelu")(x)
        b = FeedForward(16, 4.0, activation="relu")(x)
        assert not torch.allclose(a, b)

    def test_matches_phase3_gelu_module(self):
        from phase3.model import GELU as Phase3GELU
        x = torch.randn(5, 7)
        assert torch.allclose(GELU()(x), Phase3GELU()(x), atol=1e-6)


class TestActivationMath:
    def test_gelu_exact_matches_pytorch(self):
        """Our explicit GELU must match F.gelu(approximate='none') exactly."""
        x = torch.randn(64, 32) * 4        # wide range incl. negatives
        assert torch.allclose(GELU()(x), F.gelu(x, approximate="none"),
                              atol=1e-6)

    def test_gelu_grad_matches_pytorch(self):
        x = torch.randn(16, 16, requires_grad=True)
        y = GELU()(x).sum()
        y.backward()
        xg = x.grad.clone()
        x2 = x.detach().clone().requires_grad_(True)
        F.gelu(x2, approximate="none").sum().backward()
        assert torch.allclose(xg, x2.grad, atol=1e-5)

    def test_gelu_values_at_key_points(self):
        g = GELU()
        assert torch.isclose(g(torch.tensor(0.0)), torch.tensor(0.0), atol=1e-6)
        assert torch.isclose(g(torch.tensor(1.0)), torch.tensor(0.84134), atol=1e-4)
        assert g(torch.tensor(-1.0)).item() < 0   # GELU dips negative

    def test_gelu_tanh_close_to_exact(self):
        x = torch.randn(100, 10)
        assert torch.allclose(GELU()(x), GELUTanh()(x), atol=1e-3)

    def test_relu_values(self):
        x = torch.tensor([-2.0, 0.0, 3.0])
        assert torch.equal(ReLU()(x), torch.tensor([0.0, 0.0, 3.0]))


class TestDropout:
    def test_dropout_only_in_train_mode(self):
        torch.manual_seed(0)
        mlp = FeedForward(32, 4.0, dropout=0.5)
        x = torch.randn(4, 8, 32)
        mlp.train()
        t1 = mlp(x)
        t2 = mlp(x)
        mlp.eval()
        e1 = mlp(x)
        e2 = mlp(x)
        assert not torch.equal(t1, t2)        # stochastic in train
        assert torch.equal(e1, e2)            # deterministic in eval

    def test_dropout_zero_is_identity_path(self):
        mlp = FeedForward(8, 2.0, dropout=0.0)
        x = torch.randn(1, 4, 8)
        out = mlp(x)
        assert torch.isfinite(out).all()


class TestGradients:
    def test_all_parameters_learn(self):
        mlp = FeedForward(32, 4.0, activation="gelu")
        mlp(torch.randn(2, 5, 32)).sum().backward()
        for n, p in mlp.named_parameters():
            assert p.grad is not None, n
            assert torch.isfinite(p.grad).all()

    def test_expansion_ratio_validation(self):
        with pytest.raises(ValueError, match="mlp_expansion"):
            FeedForward(16, mlp_expansion=0.5)


class TestDeterminism:
    def test_same_seed_same_weights(self):
        torch.manual_seed(3)
        a = FeedForward(16, 4.0)
        torch.manual_seed(3)
        b = FeedForward(16, 4.0)
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)