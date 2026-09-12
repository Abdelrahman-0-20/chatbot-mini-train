"""Tests for Phase 20 — engine core (phase20/test_engine.py).

These run WITHOUT streamlit installed (the UI is a thin layer on this).

Run:  python -m pytest phase20 -q
"""

from __future__ import annotations

import math

import pytest
import torch

from phase20.engine import (
    EngineError,
    count_tokens,
    encode_prompt,
    format_messages,
    load_mygpt,
    measure_generation_speed,
    stream_generate,
    trim_at_markers,
)


class FakeModel(torch.nn.Module):
    """Deterministic toy: always predicts token `pick`."""
    block_size = 8

    def __init__(self, pick=0, V=5):
        super().__init__()
        self.pick = pick
        self.V = V

    def forward(self, idx, targets=None):
        z = torch.zeros(idx.shape[0], idx.shape[1], self.V)
        z[..., self.pick] = 10.0
        return z, None


STOI = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
ITOS = {i: ch for ch, i in STOI.items()}

MARKERS = {
    "system": "SYSTEM:\n",
    "user": "\nUSER:\n",
    "assistant": "\nASSISTANT:\n",
}


class TestTokensAndPrompt:
    def test_count_tokens_counts_only_in_vocab(self):
        assert count_tokens("abc", STOI) == 3
        assert count_tokens("abc!?z", STOI) == 3      # '!' '?' 'z' absent

    def test_encode_prompt(self):
        ids = encode_prompt("abc", STOI, torch.device("cpu"))
        assert ids.shape == (1, 3)
        assert ids.tolist() == [[0, 1, 2]]

    def test_encode_skips_unknown_chars(self):
        ids = encode_prompt("a!b", STOI, torch.device("cpu"))
        assert ids.tolist() == [[0, 1]]

    def test_format_messages_system_first(self):
        text = format_messages([("user", "hi"), ("assistant", "yo")],
                               "you are a bot", MARKERS)
        assert text.startswith("SYSTEM:\nyou are a bot")
        assert text.count("\nUSER:\n") == 1

    def test_trim_at_markers(self):
        assert trim_at_markers("hello\nUSER:\nnext", MARKERS) == "hello"
        assert trim_at_markers("no markers here", MARKERS) == "no markers here"


class TestStreaming:
    def test_yields_one_token_per_new_tokens(self):
        ids = torch.tensor([[1, 2]])  # [B, T] prompt on CPU
        gen = stream_generate(FakeModel(pick=3, V=5), ids, ITOS,
                              max_new_tokens=4, temperature=1.0)
        out = list(gen)
        assert out == ["d", "d", "d", "d"]          # always token d (id 3)
        assert len(out) == 4

    def test_respects_max_new(self):
        ids = torch.tensor([[2]])
        out = list(stream_generate(FakeModel(pick=0), ids, ITOS,
                                   max_new_tokens=7))
        assert len(out) == 7

    def test_blocksize_crop(self):
        ids = torch.tensor([list(range(16))])       # longer than block 8
        out = list(stream_generate(FakeModel(pick=3), ids, ITOS,
                                   max_new_tokens=2))
        assert len(out) == 2

    def test_measure_speed(self):
        gen = stream_generate(FakeModel(pick=1), torch.tensor([[0]]), ITOS,
                              max_new_tokens=50)
        text, n, tps = measure_generation_speed(gen)
        assert text == "b" * 50 and n == 50 and tps > 0 and math.isfinite(tps)


class TestLoader:
    def test_missing_arch_raises_clear_error(self, tmp_path):
        import phase16.checkpoint as ck
        from pathlib import Path
        p = str(tmp_path / "noarch.pt")
        torch.save({"type": "mygpt-checkpoint", "version": 1,
                    "iteration": 0, "config": {}, "rng": {},
                    "model_state": {}, "optimizer_state": {}}, p)
        with pytest.raises(EngineError, match="no architecture"):
            load_mygpt(p, "configs/tiny.yaml")

    def test_missing_checkpoint_file(self):
        with pytest.raises(EngineError, match="checkpoint problem"):
            load_mygpt("/nonexistent/ck.pt", "configs/tiny.yaml")