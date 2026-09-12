"""Tests for Phase 5 — embeddings (phase5/test_phase5.py).

Run:  python -m pytest phase5 -q
"""

from __future__ import annotations

import pytest
import torch

from phase5.embeddings import (
    CombinedEmbedding,
    PositionEmbedding,
    TokenEmbedding,
    cosine_similarity,
    pairwise_similarities,
)


class TestTokenEmbedding:
    def test_shapes(self):
        emb = TokenEmbedding(vocab_size=50, n_embd=16)
        idx = torch.randint(0, 50, (3, 7))
        out = emb(idx)
        assert out.shape == (3, 7, 16)

    def test_lookup_equals_manual_indexing(self):
        emb = TokenEmbedding(50, 16)
        idx = torch.tensor([[3, 17], [42, 3]])
        assert torch.equal(emb(idx), emb.weight[idx])

    def test_lookup_equals_one_hot_view(self):
        emb = TokenEmbedding(50, 16)
        idx = torch.tensor([[3, 17], [42, 3]])
        assert torch.allclose(emb(idx), emb.one_hot_view(idx), atol=1e-6)

    def test_embedding_is_trainable(self):
        """Gradients must reach the table (this is where 'learning' happens)."""
        emb = TokenEmbedding(10, 4)
        idx = torch.tensor([[2]])
        y = emb(idx).sum()
        y.backward()
        assert emb.weight.grad is not None
        non_zero = (emb.weight.grad != 0).sum().item()
        # Only the rows that were used get grads: row 2 has a full grad,
        # every OTHER row stays at zero.
        assert non_zero == 4

    def test_dtype_enforced(self):
        emb = TokenEmbedding(10, 4)
        with pytest.raises(TypeError, match="long"):
            emb(torch.tensor([[1.0]]))

    def test_out_of_range_id_raises(self):
        emb = TokenEmbedding(10, 4)
        with pytest.raises(IndexError):
            emb(torch.tensor([[99]]))

    def test_invalid_size_rejected(self):
        with pytest.raises(ValueError, match=">= 1"):
            TokenEmbedding(0, 4)


class TestPositionEmbedding:
    def test_positions_are_unique(self):
        pos = PositionEmbedding(16, 8)
        p = pos(16, torch.device("cpu"))
        assert p.shape == (16, 8)
        distinct = {tuple(v.tolist()) for v in p}
        assert len(distinct) == 16  # every position its own vector

    def test_partial_lookup_first_t_positions(self):
        pos = PositionEmbedding(16, 8)
        full = pos(16, torch.device("cpu"))
        part = pos(5, torch.device("cpu"))
        assert torch.equal(part, full[:5])

    def test_too_long_rejected(self):
        pos = PositionEmbedding(8, 4)
        with pytest.raises(ValueError, match="block_size"):
            pos(9, torch.device("cpu"))

    def test_negative_rejected(self):
        pos = PositionEmbedding(8, 4)
        with pytest.raises(ValueError, match="non-negative"):
            pos(-1, torch.device("cpu"))


class TestCombinedEmbedding:
    def test_shapes_and_sum_structure(self):
        hide = CombinedEmbedding(50, 32, 12)
        idx = torch.randint(0, 50, (2, 9))
        h = hide(idx)
        assert h.shape == (2, 9, 12)
        # hidden == token_emb + position_emb, exactly
        expect = hide.tok(idx) + hide.pos(9, idx.device)
        assert torch.equal(h, expect)

    def test_same_token_differs_by_position(self):
        hide = CombinedEmbedding(50, 32, 12)
        idx = torch.tensor([[7, 7]])
        h = hide(idx)
        assert not torch.equal(h[0, 0], h[0, 1])

    def test_parameter_count_formula(self):
        hide = CombinedEmbedding(50, 32, 12)
        assert hide.parameter_count() == 50 * 12 + 32 * 12
        assert hide.parameter_count() == sum(p.numel() for p in hide.parameters())


class TestSimilarity:
    def test_cosine_orthogonal_equals_zero(self):
        a = torch.tensor([1.0, 0.0])
        b = torch.tensor([0.0, 1.0])
        assert torch.isclose(cosine_similarity(a, b), torch.tensor(0.0), atol=1e-6)

    def test_cosine_same_direction_equals_one(self):
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([2.0, 4.0])
        assert torch.isclose(cosine_similarity(a, b), torch.tensor(1.0), atol=1e-6)

    def test_pairwise_is_symmetric_diagonal_one(self):
        mat = torch.randn(5, 8)
        s = pairwise_similarities(mat)
        assert s.shape == (5, 5)
        assert torch.allclose(s, s.T)
        assert torch.allclose(torch.diag(s), torch.ones(5), atol=1e-5)

    def test_random_init_embeddings_are_nearly_uncorrelated(self):
        torch.manual_seed(0)
        emb = TokenEmbedding(200, 64)
        s = pairwise_similarities(emb.weight)
        off = s[~torch.eye(200, dtype=torch.bool)]
        # weak random correlations — proves similarity must be learned
        assert off.abs().mean() < 0.3