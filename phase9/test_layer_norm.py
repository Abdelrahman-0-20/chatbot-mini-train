"""Tests for Phase 9 — LayerNorm (phase9/test_layer_norm.py).

The brief's required comparison against PyTorch is test_equivalence_*.

Run:  python -m pytest phase9 -q
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from phase9.layer_norm import LayerNorm, match_pytorch, normalize_math


class TestNormalizeStats:
    def test_zero_mean_unit_var_across_shapes(self):
        for shape in ((16,), (2, 16), (3, 7, 16), (2, 3, 4, 16)):
            x = torch.randn(*shape) * 4 + 9          # shifted/scaled input
            xhat, _, _ = normalize_math(x)
            prefix = torch.Size(shape[:-1])
            assert torch.allclose(xhat.mean(-1), torch.zeros(prefix), atol=1e-4)
            # xhat's BIASED variance is exactly 1 by construction:
            #   we divide by the same sample variance we estimate from x.
            assert torch.allclose(xhat.var(-1, unbiased=False),
                                  torch.ones(prefix), atol=1e-3)

    def test_normalisation_is_scale_and_shift_invariant(self):
        """x and (a*x + b) produce the SAME x_hat.

        Tolerances reflect float32 rounding (values ~2, tests input scaled
        by 3 and shifted by 7): the INVARIANT is exact in maths, and holds
        to ~1e-5 in float32 — not to 1e-6.
        """
        x = torch.randn(2, 8)
        a, b = 3.0, 7.0
        xh1, _, _ = normalize_math(x)
        xh2, _, _ = normalize_math(x * a + b)
        assert torch.allclose(xh1, xh2, atol=2e-4)

    def test_zero_variance_is_stable(self):
        """A constant tensor has var=0; +eps keeps it finite."""
        x = torch.ones(3, 8) * 5.0
        xhat, _, _ = normalize_math(x)
        assert torch.isfinite(xhat).all()
        assert torch.allclose(xhat, torch.zeros_like(xhat), atol=1e-5)


class TestModule:
    def test_shapes_preserved(self):
        ln = LayerNorm(16)
        assert ln(torch.randn(2, 5, 16)).shape == (2, 5, 16)
        assert ln(torch.randn(16)).shape == (16,)

    def test_identity_init(self):
        ln = LayerNorm(8)
        x = torch.randn(4, 8) * 3 + 5
        y = ln(x)
        assert torch.allclose(y.mean(-1), torch.zeros(4), atol=1e-4)
        # biased variance of the normalized output is exactly ~1
        assert torch.allclose(y.var(-1, unbiased=False),
                              torch.ones(4), atol=1e-3)

    def test_affine_is_learnable(self):
        ln = LayerNorm(8)
        x = torch.randn(2, 8)
        ln(x).sum().backward()
        assert ln.gamma.grad is not None and ln.beta.grad is not None
        assert torch.isfinite(ln.gamma.grad).all()

    def test_no_affine_mode(self):
        ln = LayerNorm(8, elementwise_affine=False)
        x = torch.randn(2, 8)
        y = ln(x)
        assert torch.allclose(y.mean(-1), torch.zeros(2), atol=1e-5)
        assert list(ln.parameters()) == []       # truly no learnable params

    def test_wrong_last_dim_rejected(self):
        ln = LayerNorm(8)
        with pytest.raises(ValueError, match="ndim"):
            ln(torch.randn(2, 5))                # last dim 5 != 8

    def test_invalid_ndim_rejected(self):
        with pytest.raises(ValueError, match="ndim"):
            LayerNorm(0)


class TestEquivalenceAgainstPyTorch:
    """The brief's requirement: our LayerNorm == torch.nn.LayerNorm."""

    def test_equivalence_random_inputs(self):
        for ndim in (4, 8, 32, 128):
            for shape in ((2, ndim), (3, 7, ndim), (2, 3, 4, ndim)):
                x = torch.randn(*shape) * 2.5 + 0.5
                ours = LayerNorm(ndim)(x)
                theirs = nn.LayerNorm(ndim)(x)
                assert torch.allclose(ours, theirs, atol=1e-5), (ndim, shape)

    def test_equivalence_after_training_affine(self):
        """Also equal once gamma/beta have moved away from init."""
        torch.manual_seed(0)
        ours, theirs = LayerNorm(12), nn.LayerNorm(12)
        for o, t in zip(ours.parameters(), theirs.parameters()):
            t.data = o.data
        ours.gamma.data.normal_()
        ours.beta.data.normal_(0, 0.1)
        # nn.LayerNorm calls its scale/shift weight/bias (not gamma/beta)
        theirs.weight.data.copy_(ours.gamma.data)
        theirs.bias.data.copy_(ours.beta.data)
        x = torch.randn(2, 6, 12) * 3 + 2
        assert torch.allclose(ours(x), theirs(x), atol=1e-5)

    def test_equivalence_gradients(self):
        """dLoss/dx must match PyTorch's LayerNorm gradients as well."""
        torch.manual_seed(0)
        x1 = torch.randn(2, 5, 8, requires_grad=True)
        LayerNorm(8)(x1).sum().backward()
        x2 = x1.detach().clone().requires_grad_(True)
        nn.LayerNorm(8)(x2).sum().backward()
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5)

    def test_match_pytorch_reports_small_diffs(self):
        md, mrd = match_pytorch(torch.randn(2, 16, 24), 24)
        assert md < 1e-5 and mrd < 1e-4


class TestEdgeCases:
    def test_single_position(self):
        ln = LayerNorm(4)
        y = ln(torch.randn(1, 1, 4))
        assert y.shape == (1, 1, 4)
        assert torch.isfinite(y).all()

    def test_deterministic(self):
        torch.manual_seed(0)
        a = LayerNorm(8)(torch.randn(2, 8))
        torch.manual_seed(0)
        b = LayerNorm(8)(torch.randn(2, 8))
        assert torch.equal(a, b)