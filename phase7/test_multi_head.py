"""Tests for Phase 7 — multi-head attention (phase7/test_multi_head.py).

Brief requirements: correct dimensions, causal behaviour, gradients,
GPU compatibility.

Run:  python -m pytest phase7 -q
"""

from __future__ import annotations

import pytest
import torch

from phase6.attention import scaled_dot_product_attention
from phase7.multi_head_attention import AttentionHead, MultiHeadAttention


def make(n_embd=32, n_head=4, dropout=0.0):
    return MultiHeadAttention(n_embd, n_head, dropout)


class TestDimensions:
    def test_output_shape_preserved(self):
        for H in (1, 2, 4, 8):
            mha = make(n_embd=32, n_head=H)
            x = torch.randn(2, 7, 32)
            assert mha(x).shape == (2, 7, 32)

    def test_head_dim_derivation(self):
        assert make(32, 4).head_dim == 8
        assert make(64, 8).head_dim == 8
        assert make(64, 16).head_dim == 4

    def test_single_head_class_products_dimensions(self):
        h = AttentionHead(32, 8)
        x = torch.randn(2, 6, 32)
        assert h.q(x).shape == (2, 6, 8)   # Q = XWq, [B,T,D]
        assert h(x).shape == (2, 6, 8)

    def test_fused_weights_slice_into_heads(self):
        """Head h's projection == rows h*D:(h+1)*D of the fused weight."""
        mha = make(32, 4)
        for h in range(4):
            start = h * 8
            assert torch.equal(mha._head_slice(mha.q.weight, h),
                               mha.q.weight[start:start + 8])
        # head_weights exposes one [D, C] view per role per head
        assert len(mha.head_weights("q")) == 4
        assert mha.head_weights("k")[1].shape == (8, 32)
        assert torch.equal(mha.head_weights("v")[2], mha.v.weight[16:24])

    def test_indivisibility_rejected(self):
        with pytest.raises(ValueError, match="divisible"):
            MultiHeadAttention(31, 4)


class TestCausalBehaviour:
    def test_no_future_leakage_per_head(self):
        mha = make(32, 4)
        mha.eval()
        x1 = torch.randn(1, 8, 32)
        x2 = x1.clone()
        x2[0, 3:] = torch.randn(1, 5, 32)   # corrupt future
        with torch.no_grad():
            a1 = mha.forward_loop(x1)
            a2 = mha.forward_loop(x2)
        assert torch.allclose(a1[0, :3], a2[0, :3], atol=1e-5)

    def test_causality_in_head_attentions(self):
        att = make(32, 2).head_attentions(torch.randn(1, 6, 32))
        # B, H, T, T -- strictly upper triangle must be exactly zero
        tri = torch.triu(torch.ones(6, 6, dtype=torch.bool), 1)
        assert (att[0, :, :, :][:, tri] == 0).all()
        # rows sum to 1
        assert torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)), atol=1e-5)


class TestLoopEqualsFused:
    def test_identical_outputs(self):
        torch.manual_seed(0)
        mha = make(32, 4)
        x = torch.randn(3, 9, 32)
        assert torch.allclose(mha.forward_loop(x), mha.forward_fused(x), atol=1e-6)

    def test_gradients_match(self):
        torch.manual_seed(0)
        mha = make(16, 2)
        x = torch.randn(1, 5, 16)
        mha.forward_loop(x).sum().backward()
        grads_loop = {n: p.grad.clone() for n, p in mha.named_parameters()}
        mha.zero_grad()
        mha.forward_fused(x).sum().backward()
        for n, p in mha.named_parameters():
            assert torch.allclose(grads_loop[n], p.grad, atol=1e-6), n


class TestHeadDiversity:
    def test_heads_produce_different_attention(self):
        """Even at init the heads start as different readers."""
        torch.manual_seed(0)
        att = make(64, 4).head_attentions(torch.randn(1, 12, 64))  # [B,H,T,T]
        pair_dist = 0.0
        for h1 in range(4):
            for h2 in range(h1 + 1, 4):
                pair_dist = max(pair_dist,
                                (att[0, h1] - att[0, h2]).abs().max().item())
        assert pair_dist > 1e-6   # at least two heads genuinely differ

    def test_entropy_varies_across_heads(self):
        torch.manual_seed(1)
        from phase6.attention import attention_entropy
        att = make(64, 4).head_attentions(torch.randn(1, 12, 64))
        entropies = [attention_entropy(att[0, h]).mean().item() for h in range(4)]
        assert max(entropies) - min(entropies) > 1e-3  # not identical heads


class TestGradients:
    def test_every_head_trains(self):
        mha = make(32, 4)
        x = torch.randn(2, 6, 32)
        mha(x).sum().backward()
        names = {n for n, _ in mha.named_parameters()}
        assert names  # something exists
        for name, p in mha.named_parameters():
            assert p.grad is not None, f"{name} has no gradient"
            assert torch.isfinite(p.grad).all()

    def test_output_projection_trains(self):
        mha = make(16, 2)
        mha(torch.randn(1, 4, 16)).sum().backward()
        assert mha.proj.weight.grad is not None


class TestGpuCompatibility:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_and_backward_on_cuda(self):
        mha = make(64, 8).cuda()
        x = torch.randn(2, 16, 64, device="cuda")
        y = mha(x)
        assert y.device.type == "cuda"
        assert y.shape == (2, 16, 64)
        y.sum().backward()
        for p in mha.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_head_attentions_on_cuda(self):
        att = make(32, 2).cuda().head_attentions(torch.randn(1, 8, 32, device="cuda"))
        assert att.device.type == "cuda"


class TestDeterminism:
    def test_seed_gives_identical_weights(self):
        torch.manual_seed(7)
        a = make(16, 2)
        torch.manual_seed(7)
        b = make(16, 2)
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)