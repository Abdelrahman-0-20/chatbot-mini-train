"""Tests for the Phase 3 character-level model (phase3/test_phase3.py).

Run:  python -m pytest phase3 -q      (or the full suite)
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from mygpt.config import Config
from mygpt.repro import set_seed
from phase2.prepare_data import build_vocab, documents_to_tokens, run_pipeline
from phase3.model import (
    Block,
    CausalSelfAttention,
    CharacterGPT,
    FeedForward,
    GELU,
    LayerNorm,
    ModelConfig,
    PositionEmbedding,
    TokenEmbedding,
    count_parameters,
    cross_entropy_loss,
    scaled_dot_product_attention,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=40, block_size=32, n_layer=2, n_head=2, n_embd=32,
                dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


def demo_docs() -> list:
    return [
        "The cat sat on the mat.\nThe dog ran.\n",
        "Rivers flow to the sea.\n",
        "The quick brown fox jumps over the lazy dog.\n",
    ]


def make_data(seq_len=16, seed=7):
    return run_pipeline(documents=demo_docs(), seq_len=seq_len,
                        val_split=0.33, seed=seed)


# ---------------------------------------------------------------------------
# Attention maths, from scratch
# ---------------------------------------------------------------------------


class TestScaledDotProductAttention:
    def test_shapes(self):
        q = torch.randn(2, 4, 8)   # [B, T, D]
        k = torch.randn(2, 4, 8)
        v = torch.randn(2, 4, 8)
        out = scaled_dot_product_attention(q, k, v)
        assert out.shape == (2, 4, 8)

    def test_softmax_rows_sum_to_one(self):
        q = torch.randn(3, 5, 6)
        k = torch.randn(3, 5, 6)
        v = torch.randn(3, 5, 6)
        out = scaled_dot_product_attention(q, k, v)
        # out == attention @ v, so we can't read attention directly; instead
        # verify with v = ones: out == row-sums of attention == 1
        out_ones = scaled_dot_product_attention(q, k, torch.ones_like(v))
        assert torch.allclose(out_ones, torch.ones_like(out_ones), atol=1e-5)

    def test_causal_no_future_leakage(self):
        """Position t must NOT depend on tokens at positions > t."""
        B, T, D = 2, 6, 8
        q = torch.randn(B, T, D)
        k = torch.randn(B, T, D)
        v = torch.randn(B, T, D)
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        # Corrupt the FUTURE of the second input pair (positions 3..5)
        v2[:, 3:, :] = torch.randn(B, T - 3, D)
        k2[:, 3:, :] = torch.randn(B, T - 3, D)
        out1 = scaled_dot_product_attention(q, k, v)
        out2 = scaled_dot_product_attention(q2, k2, v2)
        # Outputs at positions 0..2 must be identical (no future info leaks)
        assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-6)

    def test_gradients_flow(self):
        q = torch.randn(1, 3, 4, requires_grad=True)
        k = torch.randn(1, 3, 4, requires_grad=True)
        v = torch.randn(1, 3, 4, requires_grad=True)
        out = scaled_dot_product_attention(q, k, v)
        out.sum().backward()
        for t in (q, k, v):
            assert t.grad is not None
            assert torch.isfinite(t.grad).all()


class TestCausalSelfAttention:
    def test_output_shape(self):
        attn = CausalSelfAttention(n_embd=32, n_head=4, dropout=0.0)
        x = torch.randn(2, 8, 32)
        assert attn(x).shape == (2, 8, 32)

    def test_block_output_shape(self):
        blk = Block(n_embd=32, n_head=4, dropout=0.0)
        x = torch.randn(2, 8, 32)
        assert blk(x).shape == (2, 8, 32)


# ---------------------------------------------------------------------------
# LayerNorm, GELU, embeddings
# ---------------------------------------------------------------------------


class TestLayerNorm:
    def test_zero_mean_unit_var(self):
        ln = LayerNorm(16, eps=1e-5)
        x = torch.randn(3, 5, 16) * 3 + 7     # shifted/scaled input
        y = ln(x)
        mean = y.mean(dim=-1)
        var = y.var(dim=-1, unbiased=False)
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
        assert torch.allclose(var, torch.ones_like(var), atol=1e-3)

    def test_affine_params_change_output(self):
        ln = LayerNorm(8, eps=1e-5)
        x = torch.randn(2, 8)
        base = ln(x)
        ln.gamma.data.fill_(2.0)
        ln.beta.data.fill_(1.0)
        scaled = ln(x)
        assert torch.allclose(scaled, base * 2.0 + 1.0, atol=1e-5)


class TestGELU:
    def test_definition(self):
        x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
        gelu = GELU()
        y = gelu(x)
        # GELU(x) = x * Phi(x). Cross-check a couple of known values.
        assert torch.allclose(y[2], torch.tensor(0.0), atol=1e-6)  # x=0 -> 0
        # x=1 -> Phi(1) = 0.84134
        assert torch.isclose(y[3], torch.tensor(0.84134), atol=1e-4)
        # x=-1 -> negative ~ -0.1587
        assert torch.isclose(y[1], torch.tensor(-0.15866), atol=1e-4)


class TestEmbeddings:
    def test_token_embedding_lookup(self):
        emb = TokenEmbedding(40, 16)
        idx = torch.tensor([[3, 7], [1, 2]])
        out = emb(idx)
        assert out.shape == (2, 2, 16)
        assert torch.equal(out[0, 0], emb.weight[3])

    def test_position_embedding_differs_by_position(self):
        pos = PositionEmbedding(32, 16)
        p = pos(8, torch.device("cpu"))
        assert p.shape == (8, 16)
        assert not torch.equal(p[0], p[1])


# ---------------------------------------------------------------------------
# Whole model
# ---------------------------------------------------------------------------


class TestCharacterGPT:
    def test_forward_shapes_and_loss(self):
        model = CharacterGPT(tiny_cfg())
        x = torch.randint(0, 40, (3, 12))
        y = torch.randint(0, 40, (3, 12))
        logits, loss = model(x, y)
        assert logits.shape == (3, 12, 40)
        assert isinstance(loss, torch.Tensor) and loss.ndim == 0
        assert torch.isfinite(loss)

    def test_loss_without_targets_is_none(self):
        model = CharacterGPT(tiny_cfg())
        logits, loss = model(torch.randint(0, 40, (2, 8)))
        assert loss is None

    def test_input_above_block_size_rejected(self):
        model = CharacterGPT(tiny_cfg(block_size=8))
        with pytest.raises(ValueError, match="block_size"):
            model(torch.randint(0, 40, (1, 9)))

    def test_targets_shape_mismatch_rejected(self):
        model = CharacterGPT(tiny_cfg())
        with pytest.raises(ValueError, match="targets shape"):
            model(torch.randint(0, 40, (2, 8)), torch.randint(0, 40, (2, 9)))

    def test_batch1_and_seq1(self):
        model = CharacterGPT(tiny_cfg())
        logits, loss = model(torch.tensor([[5]]), torch.tensor([[9]]))
        assert logits.shape == (1, 1, 40)
        assert torch.isfinite(loss)

    def test_no_future_leakage_full_model(self):
        """The WHOLE model (not just attention) must be causal."""
        model = CharacterGPT(tiny_cfg(dropout=0.0))
        model.eval()
        x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
        x2 = x1.clone()
        x2[0, 3:] = torch.tensor([8, 9, 8])    # corrupt future (in-range ids)
        with torch.no_grad():
            l1, _ = model(x1)
            l2, _ = model(x2)
        # outputs at positions 0..2 identical -> no future information used
        assert torch.allclose(l1[0, :3], l2[0, :3], atol=1e-5)

    def test_parameter_count_formula(self):
        # With n_layer=0 the only parameters are: token embeddings
        # (40*32), position embeddings (32*32), tied LM head (0) and the
        # final LayerNorm gamma+beta (32+32). Exactly countable by hand.
        cfg = tiny_cfg(vocab_size=40, n_embd=32, n_layer=0, n_head=2, block_size=32)
        model = CharacterGPT(cfg)
        assert count_parameters(model) == 40 * 32 + 32 * 32 + 32 + 32

        # Adding a block must ADD parameters, and the count grows with depth.
        one = count_parameters(CharacterGPT(tiny_cfg(n_layer=1, block_size=32)))
        two = count_parameters(CharacterGPT(tiny_cfg(n_layer=2, block_size=32)))
        assert one < two
        assert two > 40 * 32 + 32 * 32 + 32 + 32

    def test_gradients_finite_after_step(self):
        model = CharacterGPT(tiny_cfg())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, 40, (4, 16))
        y = torch.randint(0, 40, (4, 16))
        _, loss = model(x, y)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()


class TestLossFunction:
    def test_matches_torch_cross_entropy(self):
        logits = torch.randn(4, 10)
        targets = torch.randint(0, 10, (4,))
        mine = cross_entropy_loss(logits, targets)
        theirs = torch.nn.functional.cross_entropy(logits, targets)
        assert torch.allclose(mine, theirs, atol=1e-5)


# ---------------------------------------------------------------------------
# Training: loss must actually DECREASE on a tiny corpus
# ---------------------------------------------------------------------------


class TestTrainingSmoke:
    def test_loss_decreases_and_checkpoint_roundtrips(self, tmp_path):
        set_seed(0)
        result = make_data(seq_len=16, seed=7)
        cfg = tiny_cfg(vocab_size=result.stats.vocab_size, block_size=32,
                       n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        model = CharacterGPT(cfg)

        batch = 4
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        x, y = result.train_dataset.get_batch(batch, seed=1)
        with torch.no_grad():
            _, loss0 = model(x, y)

        for _ in range(120):
            x, y = result.train_dataset.get_batch(batch)
            _, loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        x2, y2 = result.train_dataset.get_batch(batch, seed=1)
        with torch.no_grad():
            _, loss1 = model(x2, y2)
        assert loss1.item() < loss0.item(), \
            f"training did not reduce loss: {loss0.item():.4f} -> {loss1.item():.4f}"

        # ---- checkpoint round-trip ----
        ckpt = {"model_state": model.state_dict(),
                "stoi": result.stoi, "itos": result.itos,
                "model_config": cfg.__dict__}
        p = tmp_path / "ckpt.pt"
        torch.save(ckpt, p)

        loaded = CharacterGPT(tiny_cfg(vocab_size=result.stats.vocab_size,
                                       block_size=32, n_layer=2, n_head=2,
                                       n_embd=32, dropout=0.0))
        loaded.load_state_dict(torch.load(p, weights_only=True)["model_state"])
        with torch.no_grad():
            l_orig, _ = model(x2, y2)
            l_load, _ = loaded(x2, y2)
        assert torch.allclose(l_orig, l_load, atol=1e-6)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


class TestGeneration:
    def test_length_and_valid_tokens(self):
        set_seed(0)
        model = CharacterGPT(tiny_cfg(vocab_size=40, block_size=32))
        prompt = torch.tensor([[5, 6, 7]])
        out = model.generate(prompt, max_new_tokens=17, temperature=1.0)
        assert out.shape == (1, 3 + 17)
        assert out.min().item() >= 0 and out.max().item() < 40

    def test_temperature_rejects_non_positive(self):
        model = CharacterGPT(tiny_cfg())
        with pytest.raises(ValueError, match="temperature"):
            model.generate(torch.tensor([[1]]), max_new_tokens=1, temperature=0.0)
        with pytest.raises(ValueError, match="temperature"):
            model.generate(torch.tensor([[1]]), max_new_tokens=1, temperature=-1.0)

    def test_greedy_is_deterministic_with_seed(self):
        set_seed(0)
        model = CharacterGPT(tiny_cfg())
        a = model.generate(torch.tensor([[3, 4]]), max_new_tokens=10, temperature=1e-6)
        set_seed(0)
        b = model.generate(torch.tensor([[3, 4]]), max_new_tokens=10, temperature=1e-6)
        assert torch.equal(a, b)

    def test_decoded_generation_is_in_vocab_alphabet(self):
        set_seed(1)
        result = make_data(seq_len=16, seed=7)
        model = CharacterGPT(tiny_cfg(vocab_size=result.stats.vocab_size, block_size=32))
        prompt = torch.tensor([[result.stoi["T"], result.stoi["h"], result.stoi["e"]]])
        out = model.generate(prompt, max_new_tokens=50, temperature=0.7)
        text = "".join(result.itos[int(t)] for t in out[0].tolist())
        assert text.startswith("The")
        assert all(c in result.stoi for c in text)  # every char is in vocab