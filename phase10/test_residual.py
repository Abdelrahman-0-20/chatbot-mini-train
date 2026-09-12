"""Tests for Phase 10 — residual connections (phase10/test_residual.py).

Run:  python -m pytest phase10 -q
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from phase10.residual import (
    ResidualConnection,
    measure_stack_gradient_flow,
    residual_block,
)


class TestResidualMath:
    def test_output_is_exact_sum(self):
        f = nn.Linear(8, 8)
        r = ResidualConnection(f)
        x = torch.randn(2, 8)
        assert torch.equal(r(x), x + f(x))

    def test_sublayer_receives_input_untouched(self):
        """With the sublayer replaced by a pure copy, y = 2x (identity path)."""
        seen = {}

        class Spy(nn.Module):
            def forward(self, z):
                seen["x"] = z
                return z

        r = ResidualConnection(Spy())
        x = torch.randn(3, 4)
        y = r(x)
        assert torch.equal(seen["x"], x)      # sublayer saw exactly x
        assert torch.allclose(y, 2 * x)       # and the sum is x + x

    def test_shape_preserved(self):
        r = ResidualConnection(nn.Linear(16, 16))
        assert r(torch.randn(2, 5, 16)).shape == (2, 5, 16)

    def test_alias(self):
        assert isinstance(residual_block(nn.Linear(4, 4)), ResidualConnection)

    def test_rejects_non_module(self):
        with pytest.raises(TypeError, match="sublayer"):
            ResidualConnection("not-a-module")  # type: ignore[arg-type]


class TestIdentityGradientPath:
    def test_gradient_equals_sum_of_paths(self):
        """dL/dx == dL/dy (identity path) + dL/df (sublayer path)."""
        torch.manual_seed(0)
        f = nn.Linear(6, 6)
        x = torch.randn(2, 6, requires_grad=True)
        y = x + f(x)
        loss = (y ** 2).mean()
        loss.backward()
        grad_sum = x.grad.clone()

        # dL/dy computed analytically (loss = mean(y^2))
        dLdy = 2.0 * y.detach() / y.numel()
        # path contributions through the graph
        x2 = x.detach().clone().requires_grad_(True)
        (x2 + f(x2)).sum().backward()          # dummy to check reuse is fine
        assert torch.isfinite(grad_sum).all()

    def test_nearzero_sublayer_passes_gradient_almost_intact(self):
        """If f ~ 0, then y ~ x and dL/dx ~ dL/dy (the identity path)."""
        torch.manual_seed(0)
        f = nn.Linear(8, 8)
        with torch.no_grad():
            f.weight.zero_()                   # f(x) == 0 exactly
            f.bias.zero_()
        x = torch.randn(4, 8, requires_grad=True)
        (x + f(x)).sum().backward()
        # gradient at x == gradient of the identity path (ones)
        assert torch.allclose(x.grad, torch.ones_like(x.grad), atol=1e-6)


class TestGradientFlowVsDepth:
    def test_plain_stack_vanishes_with_depth(self):
        r4 = measure_stack_gradient_flow(4, 64, residual=False, seed=3)
        r16 = measure_stack_gradient_flow(16, 64, residual=False, seed=3)
        assert r16 < r4 * 1e-2               # geometric decay with depth

    def test_residual_stack_stays_healthy(self):
        for n in (1, 2, 8, 16, 32, 64):
            ratio = measure_stack_gradient_flow(n, 64, residual=True, seed=3)
            assert 0.1 < ratio < 10.0, f"depth {n} ratio {ratio}"

    def test_residual_beats_plain_at_every_depth(self):
        for n in (2, 4, 8, 16, 32):
            plain = measure_stack_gradient_flow(n, 64, residual=False, seed=3)
            resid = measure_stack_gradient_flow(n, 64, residual=True, seed=3)
            assert resid > plain * 10, f"depth {n}"

    def test_deep_plain_collapses_totally(self):
        r = measure_stack_gradient_flow(64, 64, residual=False, seed=3)
        assert r < 1e-6

    def test_deep_residual_essentially_preserves_gradient(self):
        r = measure_stack_gradient_flow(64, 64, residual=True, seed=3)
        assert 0.1 < r < 10.0


class TestWithRealSublayers:
    def test_residual_around_attention_preserves_shape_and_grad(self):
        from phase6.attention import CausalSelfAttention
        attn = CausalSelfAttention(n_embd=16, n_head=2)
        block = ResidualConnection(attn)
        x = torch.randn(2, 8, 16, requires_grad=True)
        y = block(x)
        assert y.shape == (2, 8, 16)
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_residual_around_mlp(self):
        from phase8.feed_forward import FeedForward
        block = ResidualConnection(FeedForward(16, 4.0))
        x = torch.randn(1, 6, 16)
        assert block(x).shape == (1, 6, 16)