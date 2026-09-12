"""Tests for Phase 17 — generation & sampling (phase17/test_generation.py).

Run:  python -m pytest phase17 -q
"""

from __future__ import annotations

import math

import pytest
import torch

from phase17 import sampling
from phase17.generation import generate, generate_text
from phase17.sampling import (
    expected_probs,
    greedy_sample,
    multinomial_sample,
    temperature_weights,
    top_k_mask,
    top_p_mask,
)

from phase12.gpt import GPT, GPTConfig


def demo_logits(seed=0, V=12, T=8):
    torch.manual_seed(seed)
    return torch.randn(4, T, V)


class TestGreedy:
    def test_is_argmax(self):
        z = demo_logits()
        assert torch.equal(greedy_sample(z),
                           z.argmax(dim=-1, keepdim=True))

    def test_deterministic(self):
        z = demo_logits()
        assert torch.equal(greedy_sample(z), greedy_sample(z))


class TestTemperature:
    def test_t_one_is_plain_softmax(self):
        z = demo_logits()
        assert torch.allclose(temperature_weights(z, 1.0),
                              torch.softmax(z, -1), atol=1e-6)

    def test_low_t_concentrates_on_argmax(self):
        z = demo_logits()[:, 0, :]
        p_hot = temperature_weights(z, 0.05)
        assert p_hot.argmax() == z.argmax()
        assert p_hot.max().item() > 0.999          # practically one-hot

    def test_high_t_flattens(self):
        z = demo_logits()[:, 0, :]
        p_flat = temperature_weights(z, 100.0)
        n = z.size(-1)
        # closer to uniform than the T=1 distribution
        l1_hot = (temperature_weights(z, 0.1) - 1 / n).abs().sum()
        l1_flat = (p_flat - 1 / n).abs().sum()
        assert l1_flat < l1_hot

    def test_temperature_sum_to_one(self):
        z = demo_logits()
        assert torch.allclose(temperature_weights(z, 0.3).sum(-1),
                              torch.ones(4, 8), atol=1e-5)

    def test_zero_temperature_rejected(self):
        with pytest.raises(ValueError, match="temperature"):
            temperature_weights(demo_logits(), 0.0)


class TestTopK:
    def test_exactly_k_survivors(self):
        z = demo_logits()
        masked = top_k_mask(z, 3)
        finite = torch.isfinite(masked).sum(-1)
        assert (finite == 3).all()

    def test_survivors_are_the_largest(self):
        z = demo_logits()
        masked = top_k_mask(z, 2)
        for b in range(4):
            for t in range(8):
                kept = z[b, t][torch.isfinite(masked[b, t])]
                rest = z[b, t][~torch.isfinite(masked[b, t])]
                assert (kept.min() >= rest.max())

    def test_k1_is_argmax_only(self):
        z = demo_logits()
        p = expected_probs(z, top_k=1)
        nz = (p > 0).sum(-1)
        assert (nz == 1).all()
        assert (p.argmax(-1) == z.argmax(-1)).all()

    def test_k_geq_vocab_no_filter(self):
        z = demo_logits()
        assert torch.equal(top_k_mask(z, 99), torch.zeros_like(z))

    def test_invalid_k(self):
        with pytest.raises(ValueError, match="top-k"):
            top_k_mask(demo_logits(), 0)


class TestTopP:
    def test_mass_never_below_p(self):
        z = demo_logits()
        p = expected_probs(z, top_p=0.9)
        assert (p.sum(-1) >= 0.9 - 1e-5).all()

    def test_smallest_set(self):
        """For p=1, everything stays; for p tiny, ~1 token survives."""
        z = demo_logits()
        all_kept = expected_probs(z, top_p=1.0)
        assert (all_kept == torch.softmax(z, -1)).all()
        tiny = expected_probs(z, top_p=0.01)
        assert (tiny.sum(-1) >= 0.01 - 1e-5).all()
        assert (tiny > 0).sum(-1).max().item() <= 2

    def test_flat_distribution_keeps_more_than_peaked(self):
        """Nucleus adapts: peaked -> few tokens kept, flat -> many."""
        peaked = torch.tensor([[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
        flat = torch.zeros(1, 1, 8)
        n_peaked = (expected_probs(peaked, top_p=0.9) > 0).sum().item()
        n_flat = (expected_probs(flat, top_p=0.9) > 0).sum().item()
        assert n_peaked == 1 and n_flat == 8

    def test_invalid_p(self):
        with pytest.raises(ValueError, match="top-p"):
            top_p_mask(demo_logits(), 0.0)


class TestMultinomial:
    def test_valid_ids(self):
        z = demo_logits(V=20)
        ids = multinomial_sample(z, temperature=1.0, top_k=5, top_p=None)
        assert ids.shape == (4, 8, 1)
        assert (ids >= 0).all() and (ids < 20).all()

    def test_reproducible_with_seed(self):
        z = demo_logits()
        torch.manual_seed(2)
        a = multinomial_sample(z, 1.0, top_k=6)
        torch.manual_seed(2)
        b = multinomial_sample(z, 1.0, top_k=6)
        assert torch.equal(a, b)

    def test_k1_is_deterministic_argmax(self):
        """top_k=1 leaves exactly ONE candidate (the argmax), so the draw
        is deterministic — no stochasticity remains."""
        z = demo_logits()
        ids = multinomial_sample(z, temperature=1.0, top_k=1)
        assert (ids[..., 0] == z.argmax(-1)).all()


class TestGenerationLoop:
    def make_model(self):
        torch.manual_seed(0)
        return GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2,
                             n_head=2, n_embd=32))

    def make_fake_model(self, preferred_id=0, V=50):
        """A toy model whose logits always favour `preferred_id` (greedy
        sampling then deterministically picks it)."""
        class FakeLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block_size = 16
                self.vocab = V

            def forward(self, idx, targets=None):
                z = torch.zeros(idx.shape[0], idx.shape[1], self.vocab,
                                device=idx.device)
                z[..., preferred_id] = 10.0
                return z, None

        return FakeLM()

    def test_max_tokens_respected_no_eos(self):
        model = self.make_model()
        out, meta = generate(model, torch.tensor([[1, 2, 3]]),
                             max_new_tokens=10, eos_id=None)
        assert out.shape == (1, 3 + 10)
        assert meta["n_new"] == 10 and not meta["stopped_eos"]

    def test_eos_stops_early(self):
        model = self.make_fake_model(preferred_id=0, V=5)
        out, meta = generate(model, torch.tensor([[1]]), max_new_tokens=50,
                             temperature=1.0, eos_id=0)
        assert meta["stopped_eos"]
        assert out.shape == (1, 2)                 # prompt + the single EOS
        assert out[0, -1].item() == 0

    def test_no_eos_runs_full_length(self):
        model = self.make_fake_model(preferred_id=0, V=5)
        out, meta = generate(model, torch.tensor([[1]]), max_new_tokens=30,
                             temperature=1.0, eos_id=4)   # never picked
        assert not meta["stopped_eos"]
        assert out.shape == (1, 31)

    def test_block_size_crop(self):
        """Long context must be cropped to block_size, not crash."""
        model = self.make_model()                  # block_size 16
        long_prompt = torch.randint(0, 50, (1, 40))
        out, _ = generate(model, long_prompt, max_new_tokens=5)
        assert out.shape == (1, 45)

    def test_prompt_shape_enforced(self):
        model = self.make_model()
        with pytest.raises(ValueError, match="\\[B, T\\]"):
            generate(model, torch.randint(0, 50, (8,)))      # 1-D

    def test_text_wrapper_round_trip(self):
        torch.manual_seed(0)
        model = GPT(GPTConfig(vocab_size=26, block_size=16, n_layer=1,
                              n_head=2, n_embd=32))     # vocab == 26 letters
        stoi = {chr(65 + i): i for i in range(26)}
        itos = {i: chr(65 + i) for i in range(26)}
        text = generate_text(model, lambda s: [stoi[c] for c in s],
                             lambda ids: "".join(itos[i] for i in ids),
                             "ABC", max_new_tokens=20, temperature=0.7,
                             top_p=0.95)
        # all generated chars are letters (i.e. valid)
        assert all(('A' <= c <= 'Z') for c in text)
        assert text.startswith("ABC")