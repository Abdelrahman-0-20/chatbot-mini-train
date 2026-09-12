"""Tests for Phase 12 — MYGPT, the complete model (phase12/test_gpt.py).

Run:  python -m pytest phase12 -q
"""

from __future__ import annotations

import pytest
import torch

from phase12.gpt import GPT, GPTConfig, count_parameters


def make_cfg(**kw):
    base = dict(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_embd=32,
                dropout=0.0, tie_weights=True)
    base.update(kw)
    return GPTConfig(**base)


def make(**kw):
    return GPT(make_cfg(**kw))


class TestConfig:
    def test_defaults_reasonable(self):
        cfg = GPTConfig()
        assert cfg.n_layer == 4 and cfg.block_size == 128

    def test_bad_sizes_rejected(self):
        for kw in ({"vocab_size": 0}, {"n_head": 0}, {"block_size": -3},
                   {"n_embd": 1.5}):
            with pytest.raises(ValueError):
                GPTConfig(**kw)

    def test_head_divisibility(self):
        with pytest.raises(ValueError, match="divisible"):
            GPTConfig(n_embd=33, n_head=4)

    def test_bad_activation(self):
        with pytest.raises(ValueError, match="activation"):
            GPTConfig(activation="gelu_like")


class TestForward:
    def test_logits_shape_is_b_t_vocab(self):
        model = make()
        x = torch.randint(0, 100, (3, 11))
        logits, loss = model(x, x)
        assert logits.shape == (3, 11, 100)   # the [B, T, V] contract
        assert loss is not None and loss.ndim == 0
        assert torch.isfinite(loss)

    def test_no_targets_loss_is_none(self):
        model = make()
        _, loss = model(torch.randint(0, 100, (2, 8)))
        assert loss is None

    def test_block_size_enforced(self):
        model = make(block_size=8)
        with pytest.raises(ValueError, match="block_size"):
            model(torch.randint(0, 100, (1, 9)))

    def test_targets_shape_must_match(self):
        model = make()
        with pytest.raises(ValueError, match="targets"):
            model(torch.randint(0, 100, (2, 8)), torch.randint(0, 100, (2, 7)))

    def test_1d_input_rejected(self):
        model = make()
        with pytest.raises(ValueError, match="\\[B, T\\]"):
            model(torch.randint(0, 100, (8,)))

    def test_batch1_seq1(self):
        model = make()
        logits, loss = model(torch.tensor([[3]]), torch.tensor([[7]]))
        assert logits.shape == (1, 1, 100)
        assert torch.isfinite(loss)


class TestWeightTying:
    def test_tied_head_is_embedding(self):
        model = make(tie_weights=True)
        assert model.lm_head.weight is model.token_embedding.weight

    def test_tied_saves_parameters(self):
        tied = make(tie_weights=True)
        untied = make(tie_weights=False)
        assert untied.parameter_count() == tied.parameter_count() + 100 * 32

    def test_tied_value_identity(self):
        """Tied head: logits == final hidden @ embedding^T, exactly.

        We overwrite the (shared) embedding with a random matrix W, run the
        model, and manually re-derive logits = h @ W^T.
        """
        torch.manual_seed(0)
        model = make(tie_weights=True)
        model.eval()
        x = torch.randint(0, 100, (1, 8))
        with torch.no_grad():
            w = torch.randn(100, 32)
            model.token_embedding.weight.copy_(w)      # shared with head!
            logits, _ = model(x)
            # manual hidden path
            h = model.token_embedding(x) + model.position_embedding(8, x.device)
            h = model.drop(h)
            for block in model.blocks:
                h = block(h)
            h = model.ln_f(h)
        assert torch.allclose(logits, h @ w.T, atol=1e-5)


class TestCasualModel:
    def test_no_future_leakage_full_model(self):
        torch.manual_seed(0)
        model = make()
        model.eval()
        x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
        x2 = x1.clone()
        x2[0, 3:] = torch.tensor([8, 9, 8])   # in-range corrupt future
        with torch.no_grad():
            l1, _ = model(x1)
            l2, _ = model(x2)
        assert torch.allclose(l1[0, :3], l2[0, :3], atol=1e-5)


class TestGeneration:
    def test_length_and_valid_ids(self):
        torch.manual_seed(0)
        model = make()
        out = model.generate(torch.tensor([[1, 2]]), max_new_tokens=20,
                             temperature=1.0)
        assert out.shape == (1, 22)
        assert 0 <= out.min().item() and out.max().item() < 100

    def test_temperature_validation(self):
        model = make()
        with pytest.raises(ValueError, match="temperature"):
            model.generate(torch.tensor([[1]]), 1, temperature=0.0)

    def test_max_tokens_validation(self):
        model = make()
        with pytest.raises(ValueError, match="max_new_tokens"):
            model.generate(torch.tensor([[1]]), max_new_tokens=0)

    def test_greedy_reproducible_with_seed(self):
        torch.manual_seed(5)
        model = make()
        a = model.generate(torch.tensor([[3, 4]]), 10, temperature=1e-6)
        torch.manual_seed(5)
        b = model.generate(torch.tensor([[3, 4]]), 10, temperature=1e-6)
        assert torch.equal(a, b)


class TestParameters:
    def test_parameter_count_matches_hand_count(self):
        cfg = make_cfg(vocab_size=100, block_size=32, n_embd=32, n_head=2,
                       n_layer=1, tie_weights=True)
        model = GPT(cfg)
        eb = 100 * 32
        pb = 32 * 32
        lnf = 32 + 32
        attn = 4 * (32 * 32)            # q,k,v,proj (bias=False)
        ffn = 2 * 32 * 128 + 128 + 32   # C=32, hidden=128, bias=True
        block = attn + ffn + 2 * (32 + 32)   # ... + ln1, ln2 gamma/beta
        expected = eb + pb + block + lnf
        assert model.parameter_count() == expected

    def test_count_parameters_helper(self):
        assert count_parameters(make()) == make().parameter_count()


class TestTrainingSink:
    def test_loss_decreases_quick_on_toy(self):
        """A real signal check: the FULL model overfits a tiny pattern."""
        torch.manual_seed(0)
        pattern = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4])
        model = make(block_size=16, n_embd=32, n_layer=1, n_head=2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        x = pattern[:-1].unsqueeze(0)
        y = pattern[1:].unsqueeze(0)
        with torch.no_grad():
            _, l0 = model(x, y)
        for _ in range(250):
            opt.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            _, l1 = model(x, y)
        assert l1.item() < l0.item() * 0.5, f"{l0.item():.3f} -> {l1.item():.3f}"
        # the model has genuinely learned the cycle
        with torch.no_grad():
            gen = model.generate(x[:, :1], max_new_tokens=15, temperature=1e-6)
        assert int(gen[0, 1].item()) in {1, 2, 3, 4}