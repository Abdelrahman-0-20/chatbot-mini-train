"""Tests for Phase 11 — the Transformer block (phase11/test_block.py).

Run:  python -m pytest phase11 -q
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from phase11.block import TransformerBlock, block_parameter_count


def make_block(**kw):
    base = dict(n_embd=32, n_head=4, dropout=0.0, mlp_expansion=4.0,
                activation="gelu", norm_first="pre", norm_eps=1e-5)
    base.update(kw)
    return TransformerBlock(**base)


class TestShapes:
    def test_shape_preserved(self):
        block = make_block()
        x = torch.randn(2, 7, 32)
        assert block(x).shape == (2, 7, 32)

    def test_batch1_seq1(self):
        block = make_block()
        assert block(torch.randn(1, 1, 32)).shape == (1, 1, 32)

    def test_post_ln_shape_too(self):
        block = make_block(norm_first="post")
        assert block(torch.randn(2, 9, 32)).shape == (2, 9, 32)

    def test_invalid_norm_first(self):
        with pytest.raises(ValueError, match="norm_first"):
            TransformerBlock(32, 4, norm_first="sideways")


class TestStructure:
    def test_attends_to_phase_7_9_10_parts(self):
        block = make_block()
        assert isinstance(block.attn, nn.Module)   # phase7 MHA
        assert block.attn.n_head == 4
        # fatalities: an attention-only block would fail this
        assert block.ln1 is not None and block.ln2 is not None  # phase9 LN

    def test_parameter_count_breakdown_matches_manual(self):
        block = make_block(n_embd=32)
        total = block_parameter_count(block)
        ln_sum = (block.ln1.gamma.numel() * 2 +
                  block.ln2.gamma.numel() * 2)
        attn_sum = block_parameter_count(block.attn)
        ffn_sum = block_parameter_count(block.ffn)
        assert total == ln_sum + attn_sum + ffn_sum

    def test_mlp_expansion_affects_ffn_hidden(self):
        small = make_block(mlp_expansion=1.0).ffn.hidden
        big = make_block(mlp_expansion=8.0).ffn.hidden
        assert big == 8 * small


class TestCausalBehaviour:
    def test_no_future_leakage_through_block(self):
        torch.manual_seed(0)
        block = make_block()
        block.eval()
        x1 = torch.randn(1, 8, 32)
        x2 = x1.clone()
        x2[0, 4:] = torch.randn(1, 4, 32)   # corrupt future
        with torch.no_grad():
            y1 = block(x1)
            y2 = block(x2)
        assert torch.allclose(y1[0, :4], y2[0, :4], atol=1e-5)


class TestGradients:
    def test_every_parameter_learns(self):
        block = make_block()
        block(torch.randn(2, 6, 32)).sum().backward()
        for name, p in block.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all()

    def test_at_identity_init_block_is_almost_copy(self):
        """With LN at identity and a (nearly) zero-initialised sublayer,
        pre-LN output ~ x: the block starts as a no-op on the identity."""
        torch.manual_seed(0)
        block = make_block()
        with torch.no_grad():
            for p in block.parameters():
                if p.dim() >= 2:
                    p.normal_(0.0, 1e-4)
            block.ln1.gamma.fill_(1.0); block.ln1.beta.zero_()
            block.ln2.gamma.fill_(1.0); block.ln2.beta.zero_()
            x = torch.randn(2, 4, 32)
            y = block(x)
        # block ~ x + (tiny)  =>  y ~ x up to the tiny correction
        assert (y - x).abs().max().item() < 1.0


class TestDeterminism:
    def test_same_seed_same_weights(self):
        torch.manual_seed(2)
        a = make_block()
        torch.manual_seed(2)
        b = make_block()
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)


class TestStacking:
    def test_eight_blocks_stack(self):
        torch.manual_seed(0)
        stack = nn.Sequential(*[make_block() for _ in range(8)])
        x = torch.randn(1, 7, 32)
        y = stack(x)
        assert y.shape == (1, 7, 32)
        assert torch.isfinite(y).all()