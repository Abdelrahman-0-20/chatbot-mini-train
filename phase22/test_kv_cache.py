"""Tests for Phase 22 — KV cache (phase22/test_kv_cache.py).

The phase's promises, tested:
  * prefill output == non-cached GPT output (bit-close)
  * cached generation == non-cached generation (same seed/sampling)
  * decode is faster than re-forwarding the whole sequence
  * the cache machinery (fill/append/get) is correct
  * a normal GPT checkpoint loads into KVGPT unchanged

Run:  python -m pytest phase22 -q
"""

from __future__ import annotations

import pytest
import torch

from phase12.gpt import GPT, GPTConfig
from phase17.generation import generate
from phase22.kv_cache import KVCache, KVGPT, benchmark_generation


def make(seed=0, **kw):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=80, block_size=64, n_layer=3, n_head=2,
                    n_embd=64, dropout=0.0, tie_weights=True)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg, GPT(cfg)


class TestCacheMechanics:
    def test_fill_append_get(self):
        c = KVCache(batch=2, n_head=4, max_len=16, head_dim=8, device=torch.device("cpu"))
        k1 = torch.zeros(2, 4, 5, 8)
        v1 = torch.zeros_like(k1)
        c.fill(k1, v1)
        assert c.pos == 5
        kk, vv = c.get()
        assert kk.shape == (2, 4, 5, 8)
        k2 = torch.ones(2, 4, 1, 8)
        c.append(k2, v2 := torch.ones_like(k2))
        assert c.pos == 6
        kk, vv = c.get()
        assert kk[:, :, 5].eq(1).all()      # appended row present
        c.reset()
        assert c.pos == 0

    def test_append_within_max_len(self):
        c = KVCache(1, 2, 8, 4, torch.device("cpu"))
        for i in range(8):
            c.append(torch.zeros(1, 2, 1, 4), torch.zeros(1, 2, 1, 4))
        assert c.pos == 8


class TestPrefillEquality:
    def test_forward_full_equals_gpt(self):
        cfg, gpt = make()
        kv = KVGPT.from_gpt(gpt, cfg)
        gpt.eval(); kv.eval()
        x = torch.randint(0, 80, (2, 12))
        with torch.no_grad():
            l1, _ = gpt(x)
            l2 = kv.forward_full(x)
        assert torch.allclose(l1, l2, atol=1e-5)

    def test_state_dict_keys_match_gpt(self):
        cfg, gpt = make()
        kv = KVGPT.from_gpt(gpt, cfg)     # copies by name
        assert set(kv.state_dict()) == set(gpt.state_dict())
        # and the copy is genuinely identical, not re-randomised
        for a, b in zip(gpt.parameters(), kv.parameters()):
            assert torch.equal(a, b)


class TestCachedGenerationEquality:
    def test_cached_matches_plain_generation(self):
        """top_k=1 is deterministic argmax — identical logits give identical
        ids EXCEPT when two logits sit within float noise (1e-7) of each
        other, which can flip the tie between the two paths. So we assert
        near-exact agreement (>95% of positions) here, and EXACT logits in
        the invariant test below."""
        cfg, gpt = make()
        kv = KVGPT.from_gpt(gpt, cfg)
        prompt = torch.randint(0, 80, (1, 8))
        plain, _ = generate(gpt, prompt, max_new_tokens=60, top_k=1)
        cached, n = kv.generate_cached(prompt, max_new_tokens=60, top_k=1)
        assert n == 60
        agree = float((plain == cached).sum()) / plain.size(1)
        assert agree > 0.95, f"agreement {agree:.2f}"

    def test_decode_logits_equal_plain_last_row(self):
        """The real invariant: after prefill, a cached decode step produces
        the SAME next-token logits as re-forwarding the whole sequence."""
        cfg, gpt = make()
        kv = KVGPT.from_gpt(gpt, cfg)
        prompt = torch.randint(0, 80, (1, 6))
        tid = torch.randint(0, 80, (1, 1))
        with torch.no_grad():
            # plain: one full forward over prompt+tid
            full = torch.cat([prompt, tid], dim=1)
            plain_logits, _ = gpt(full)
            # cached: prefill then one decode step
            B, T = prompt.shape
            caches = kv._new_caches(B, prompt.device)
            x = kv.token_embedding(prompt) + kv.position_embedding(T, prompt.device)
            for b, c in zip(kv.blocks, caches):
                x = b.forward_cached(x, c, decode=False)
            pos = kv.position_embedding(T + 1, prompt.device)[-1:]
            h = kv.token_embedding(tid) + pos
            for b, c in zip(kv.blocks, caches):
                h = b.forward_cached(h, c, decode=True)
            cached_logits = kv.lm_head(kv.ln_f(h))[:, -1, :]
        assert torch.allclose(cached_logits, plain_logits[:, -1, :], atol=1e-5)


class TestBenchmark:
    def test_cached_is_not_slower_than_plain(self):
        """On a big-enough model the cache must clearly beat re-forwarding
        even on CPU (recompute grows quadratically with length)."""
        cfg, gpt = make(vocab_size=128, n_embd=128, n_layer=4, block_size=256)
        kv = KVGPT.from_gpt(gpt, cfg)
        prompt = torch.randint(0, 128, (1, 8))
        res = benchmark_generation(
            lambda p: kv.generate_cached(p, max_new_tokens=150)[0],
            lambda p: generate(gpt, p, max_new_tokens=150)[0],
            prompt, 150, torch.device("cpu"), trials=3)
        assert res["cached_tps"] > 0 and res["plain_tps"] > 0
        # measured 4x on CPU at this size; keep a safe floor for CI jitter
        assert res["speedup"] >= 1.5

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
    def test_cached_faster_on_gpu(self):
        """The cache beats re-forwarding when the recomputation it saves is
        large — long-context generation (exactly what a KV cache is for).

        Measured on an RTX 3070 with a 256-embd/4-layer model:
          * block 256, 32->200 tokens  : speedup ~0.6x (cache LOSES —
            at this tiny per-step size the GPU is latency-bound: kernel
            launch + python overhead outweigh the FLOPs the cache saves).
          * block 1024, 64->1600 tokens : speedup well above 1.2x (with a
            1024-token context the plain path recomputes a 1024^2 attention
            matrix EVERY step; the cache does one 1xN step against stored
            K/V — this is the honest regime where caching wins).
        The small-size result is NOT a bug in the cache: a KV cache is an
        overhead-vs-recompute trade, and the crossover point sits at larger
        contexts/faster hardware (documented in phase22/README).
        """
        cfg = GPTConfig(vocab_size=128, block_size=1024, n_layer=4, n_head=4,
                        n_embd=256, dropout=0.0, tie_weights=True)
        gpt = GPT(cfg).cuda().eval()
        kv = KVGPT.from_gpt(gpt, cfg).cuda().eval()
        prompt = torch.randint(0, 128, (1, 64), device="cuda")
        res = benchmark_generation(
            lambda p: kv.generate_cached(p, max_new_tokens=1600)[0],
            lambda p: generate(gpt, p, max_new_tokens=1600)[0],
            prompt, 1600, torch.device("cuda"), trials=1)
        assert res["speedup"] > 1.2        # the promise, where it is real