"""Tests for Phase 6 — self-attention from scratch (phase6/test_attention.py).

The brief for this phase demands tests for:
    shapes, causal mask, numerical stability, gradients, no-future leakage.

Run:  python -m pytest phase6 -q
"""

from __future__ import annotations

import math

import pytest
import torch

from phase6.attention import (
    CausalSelfAttention,
    attention_entropy,
    attention_row_sums,
    attention_scores,
    causal_mask,
    scaled_dot_product_attention,
    stable_softmax,
)


class TestShapes:
    def test_single_call_shapes(self):
        B, T, D = 2, 5, 8
        q, k, v = torch.randn(B, T, D), torch.randn(B, T, D), torch.randn(B, T, D)
        scores = attention_scores(q, k)
        out = scaled_dot_product_attention(q, k, v)
        assert scores.shape == (B, T, T)   # QK^T / sqrt(d_k)
        assert out.shape == (B, T, D)

    def test_module_output_shape(self):
        att = CausalSelfAttention(n_embd=16, n_head=2)
        x = torch.randn(3, 7, 16)
        assert att(x).shape == (3, 7, 16)

    def test_batch1_is_fine(self):
        q = torch.randn(1, 4, 6)
        out = scaled_dot_product_attention(q, q, q)
        assert out.shape == (1, 4, 6)

    def test_head_divisibility_enforced(self):
        with pytest.raises(ValueError, match="divisible"):
            CausalSelfAttention(n_embd=16, n_head=3)


class TestSoftmax:
    def test_manual_matches_torch(self):
        x = torch.randn(8, 10) * 3
        assert torch.allclose(stable_softmax(x, -1),
                              torch.softmax(x, -1), atol=1e-6)

    def test_rows_sum_to_one(self):
        x = torch.randn(6, 9)
        assert torch.allclose(stable_softmax(x, -1).sum(-1),
                              torch.ones(6), atol=1e-6)

    def test_handles_minus_inf_gracefully(self):
        x = torch.randn(4, 5)
        x[0, 2] = float("-inf")          # masked position
        p = stable_softmax(x, -1)
        assert torch.isfinite(p).all()
        assert p[0, 2] == 0.0
        assert torch.allclose(p.sum(-1), torch.ones(4), atol=1e-6)

    def test_handles_large_logits_without_nan(self):
        x = torch.randn(3, 20) * 1e3     # huge logits (unscaled softmax risk)
        p = stable_softmax(x, -1)
        assert torch.isfinite(p).all()
        assert torch.allclose(p.sum(-1), torch.ones(3), atol=1e-3)


class TestCausalMask:
    def test_mask_shape_and_structure(self):
        m = causal_mask(5, torch.device("cpu"))
        assert m.shape == (5, 5)
        assert m.dtype == torch.bool
        # strictly upper triangle is blocked; diagonal and below are free
        assert not m.diagonal().any().item()            # diagonal visible
        assert m[0, 3].item() is True                   # future blocked
        assert m[3, 0].item() is False                  # past visible

    def test_masked_scores_are_minus_inf(self):
        q = torch.randn(1, 6, 8)
        k = torch.randn(1, 6, 8)
        s = attention_scores(q, k)
        mask = causal_mask(6, torch.device("cpu"))
        masked = s.masked_fill(mask, float("-inf"))
        future = masked[0, :, :][torch.triu(torch.ones(6, 6, dtype=torch.bool), 1)]
        assert (future == float("-inf")).all()
        # and the visible entries stayed finite
        assert torch.isfinite(masked[0][~torch.triu(
            torch.ones(6, 6, dtype=torch.bool), 1)]).all()


class TestNoFutureLeakage:
    def test_attention_function_is_causal(self):
        """Position i must not change when FUTURE positions change."""
        B, T, D = 2, 8, 8
        q = torch.randn(B, T, D)
        k = torch.randn(B, T, D)
        v = torch.randn(B, T, D)
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        k2[:, 3:, :] = torch.randn(B, T - 3, D)   # corrupt the future keys
        v2[:, 3:, :] = torch.randn(B, T - 3, D)   # corrupt the future values
        out1 = scaled_dot_product_attention(q, k, v)
        out2 = scaled_dot_product_attention(q2, k2, v2)
        assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-6)

    def test_attention_equals_vectorised_row_mix(self):
        """out[i] == sum_j attention[i,j] v[j] — the weighted sum contract."""
        B, T, D = 2, 4, 6
        q = torch.randn(B, T, D)
        out = scaled_dot_product_attention(q, q, q)
        # manual re-derivation of the masked attention
        scores = attention_scores(q, q)
        mask = causal_mask(T, torch.device("cpu"))
        scores_m = scores.masked_fill(mask, float("-inf"))
        att = torch.softmax(scores_m, dim=-1)
        manual = att @ q
        assert torch.allclose(out, manual, atol=1e-6)


class TestNumericalStability:
    def test_no_nan_with_large_activations(self):
        q = torch.randn(2, 16, 8) * 1e2
        k = torch.randn(2, 16, 8) * 1e2
        v = torch.randn(2, 16, 8)
        out = scaled_dot_product_attention(q, k, v)
        assert torch.isfinite(out).all()

    def test_scaling_pins_score_variance(self):
        """Variance of each score ~ 1 when scaled (vs ~ d_k unscaled)."""
        for d_k in (32, 128, 512):
            q = torch.randn(1, 64, d_k)
            k = torch.randn(1, 64, d_k)
            raw = q @ k.transpose(-2, -1)
            scaled = attention_scores(q, k)
            assert abs(scaled.std().item() - 1.0) < 0.2
            # unscaled std grows like sqrt(d_k): much larger for big d_k
            assert raw.std().item() > scaled.std().item() * 2

    def test_attention_rows_sum_to_one(self):
        q, k, v = torch.randn(3, 10, 16), torch.randn(3, 10, 16), torch.randn(3, 10, 16)
        out = scaled_dot_product_attention(q, k, v)
        if False:  # placeholder to keep the structure of the check explicit
            pass
        # with v = ones, out == row sums of attention == 1
        ones = torch.ones_like(v)
        out_ones = scaled_dot_product_attention(q, k, ones)
        assert torch.allclose(out_ones, torch.ones_like(out_ones), atol=1e-5)


class TestGradients:
    def test_gradients_reach_q_k_v(self):
        q = torch.randn(1, 4, 6, requires_grad=True)
        k = torch.randn(1, 4, 6, requires_grad=True)
        v = torch.randn(1, 4, 6, requires_grad=True)
        out = scaled_dot_product_attention(q, k, v)
        out.sum().backward()
        for t in (q, k, v):
            assert t.grad is not None
            assert torch.isfinite(t.grad).all()
            assert (t.grad != 0).any()

    def test_module_projections_get_gradients(self):
        att = CausalSelfAttention(n_embd=8, n_head=2)
        x = torch.randn(2, 5, 8)
        att(x).sum().backward()
        for name, p in att.named_parameters():
            assert p.grad is not None, f"{name} got no gradient"
            assert torch.isfinite(p.grad).all()


class TestEntropy:
    def test_entropy_monotone_with_peakedness(self):
        uniform = torch.full((1, 3, 3), 1 / 3)
        peaked = torch.tensor([[[1.0, 0.0, 0.0]]])
        assert attention_entropy(uniform).mean() > attention_entropy(peaked).mean()
        assert torch.isclose(attention_entropy(uniform).mean(),
                             torch.tensor(math.log(3)), atol=1e-4)
        assert torch.isclose(attention_entropy(peaked).mean(),
                             torch.tensor(0.0), atol=1e-4)


class TestDeterminism:
    def test_module_deterministic_with_seed(self):
        torch.manual_seed(0)
        a = CausalSelfAttention(16, 2)
        torch.manual_seed(0)
        b = CausalSelfAttention(16, 2)
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)