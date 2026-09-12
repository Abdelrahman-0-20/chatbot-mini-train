"""Phase 22 — the KV cache, implemented and benchmarked.

Pieces:
  KVCache                 pre-allocated [B, H, max_len, D] K/V buffers
  CausalSelfAttentionKV   phase-7 attention + cache append/attend
  KVBlock / KVGPT         mirrors phase11/12 hierarchy (same param names)
  generate_cached()       prefill -> decode loop
  benchmark_generation()  cached vs non-cached tokens/sec
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from phase5.embeddings import PositionEmbedding, TokenEmbedding
from phase6.attention import scaled_dot_product_attention
from phase8.feed_forward import FeedForward
from phase9.layer_norm import LayerNorm
from phase17.sampling import multinomial_sample


# ---------------------------------------------------------------------------
# 1. The cache
# ---------------------------------------------------------------------------


class KVCache:
    def __init__(self, batch: int, n_head: int, max_len: int, head_dim: int,
                 device: torch.device):
        self.max_len = max_len
        self.k = torch.zeros(batch, n_head, max_len, head_dim,
                             dtype=torch.float32, device=device)
        self.v = torch.zeros_like(self.k)
        self.pos = 0

    def fill(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """PREFILL: store the whole prompt's K/V and move the pointer."""
        t = k.size(2)
        self.k[:, :, :t] = k
        self.v[:, :, :t] = v
        self.pos = t

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """DECODE: store new K/V, WINDOWING to the last max_len rows.

        When the buffer is full the OLDEST rows are dropped first — the
        cache then holds the most recent max_len tokens, exactly like the
        non-cached loop cropping context to block_size.
        """
        t = k.size(2)
        if self.pos + t > self.max_len:
            drop = self.pos + t - self.max_len          # rows to evict
            self.k[:, :, :-drop] = self.k[:, :, drop:]
            self.v[:, :, :-drop] = self.v[:, :, drop:]
            self.pos -= drop
        self.k[:, :, self.pos:self.pos + t] = k
        self.v[:, :, self.pos:self.pos + t] = v
        self.pos += t

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.k[:, :, :self.pos], self.v[:, :, :self.pos]

    def reset(self) -> None:
        self.pos = 0


# ---------------------------------------------------------------------------
# 2. Attention with a cache (same parameter names as phase 7)
# ---------------------------------------------------------------------------


class CausalSelfAttentionKV(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd, self.n_head = n_embd, n_head
        self.head_dim = n_embd // n_head
        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.k = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        return x.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

    def forward_cached(
        self, x: torch.Tensor, cache: Optional[KVCache], decode: bool
    ) -> torch.Tensor:
        """x [B,T,C]; decode=False computes over all T (== phase 6 math),
        decode=True computes ONE new token against the cached past.
        cache=None = plain full forward (no K/V stored)."""
        q = self._heads(self.q(x))                       # [B,H,T,D]
        k = self._heads(self.k(x))
        v = self._heads(self.v(x))

        if decode:
            assert q.size(2) == 1, "decode must feed exactly one token"
            assert cache is not None
            cache.append(k, v)                           # cache now has 0..t
            k_full, v_full = cache.get()                 # [B,H,pos,D]
            # query (the only new token) attends to itself + all past —
            # everything in cache is <= current position, so no mask needed.
            out = scaled_dot_product_attention(q, k_full, v_full, causal=False)
        else:
            if cache is not None:
                cache.fill(k, v)
            out = scaled_dot_product_attention(q, k, v, causal=True)  # [B,H,T,D]

        B, T, C = x.shape
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.proj(out))


# ---------------------------------------------------------------------------
# 3. Block / model (hierarchy mirrors phase 11/12: same state_dict keys)
# ---------------------------------------------------------------------------


class KVBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float,
                 mlp_expansion: float = 4.0, norm_eps: float = 1e-5):
        super().__init__()
        self.ln1 = LayerNorm(n_embd, eps=norm_eps)
        self.attn = CausalSelfAttentionKV(n_embd, n_head, dropout)
        self.ln2 = LayerNorm(n_embd, eps=norm_eps)
        self.ffn = FeedForward(n_embd, mlp_expansion, "gelu", dropout)

    def forward_cached(self, x: torch.Tensor, cache: Optional[KVCache],
                       decode: bool) -> torch.Tensor:
        x = x + self.attn.forward_cached(self.ln1(x), cache, decode)
        x = x + self.ffn(self.ln2(x))
        return x


class KVGPT(nn.Module):
    """Drop-in replacement for phase-12 GPT with identical weights."""

    def __init__(self, config, dropout: float = 0.0):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.token_embedding = TokenEmbedding(config.vocab_size, config.n_embd)
        self.position_embedding = PositionEmbedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.blocks = nn.ModuleList(
            KVBlock(config.n_embd, config.n_head, dropout,
                    config.mlp_expansion, config.norm_eps)
            for _ in range(config.n_layer))
        self.ln_f = LayerNorm(config.n_embd, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def from_gpt(gpt: nn.Module, config) -> "KVGPT":
        """Build a KVGPT and copy GPT's weights by name."""
        kv = KVGPT(config)
        kv.load_state_dict(gpt.state_dict())
        return kv

    def _new_caches(self, batch: int, device: torch.device
                    ) -> List[KVCache]:
        return [
            KVCache(batch, b.attn.n_head, self.block_size, b.attn.head_dim,
                    device)
            for b in self.blocks
        ]

    def forward_full(self, idx: torch.Tensor) -> torch.Tensor:
        """Non-cached full-sequence forward == GPT.forward logits."""
        B, T = idx.shape
        x = self.drop(self.token_embedding(idx) +
                      self.position_embedding(T, idx.device))
        for b in self.blocks:
            x = b.forward_cached(x, None, decode=False)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate_cached(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Prefill the prompt into per-layer caches, then decode.

        Returns (ids, n_new). IDs == the non-cached loop's IDs for the
        same sampling seed (tested).
        """
        self.eval()
        B, T = prompt_ids.shape
        device = prompt_ids.device
        caches = self._new_caches(B, device)
        ids = prompt_ids

        # ---- PREFILL: one full forward, fills every cache ----
        x = self.drop(self.token_embedding(ids) +
                      self.position_embedding(T, device))
        for block, cache in zip(self.blocks, caches):
            x = block.forward_cached(x, cache, decode=False)
        _ = self.ln_f(x)                      # warm (identical to full fwd)

        # ---- DECODE: one token at a time against the caches ----
        # Position embeddings are a LEARNED TABLE [block_size, C], so the
        # decode step only ever needs row `win` — build the table ONCE
        # instead of re-running arange()+index (a per-token GPU kernel cost).
        pos_table = self.position_embedding(self.block_size, device)
        n_new = 0
        for _ in range(int(max_new_tokens)):
            token = ids[:, -1:]               # [B,1]
            # the new token's position WITHIN the retained window: the
            # non-cached loop crops to the last block_size tokens (positions
            # 0..bs-1), so the new token sits at min(L-1, bs-1).
            win = min(ids.size(1), self.block_size - 1)
            pos = pos_table[win].unsqueeze(0)                    # [1, C]
            h = self.drop(self.token_embedding(token) + pos)
            for block, cache in zip(self.blocks, caches):
                h = block.forward_cached(h, cache, decode=True)
            logits = self.lm_head(self.ln_f(h))[:, -1, :]
            nxt = multinomial_sample(logits, temperature, top_k, top_p)
            ids = torch.cat([ids, nxt], dim=1)
            n_new += 1
        return ids, n_new


# ---------------------------------------------------------------------------
# 4. Benchmark
# ---------------------------------------------------------------------------


def benchmark_generation(
    cached_generate, plain_generate, prompt_ids, max_new_tokens, device,
    trials: int = 2,
) -> dict:
    """time both generators; return {cached_tps, plain_tps, speedup}.
    `cached_generate` and `plain_generate` must each take a prompt tensor
    and return a token-id TENSOR (callers add `[0]` if their fn returns
    (ids, meta))."""
    def tps(fn):
        # fn must return a TENSOR of ids (not a (ids, meta) tuple)
        best = float("inf")
        for _ in range(trials):
            t0 = time.time()
            with torch.no_grad():
                ids = fn(prompt_ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            best = min(best, time.time() - t0)
        return (ids.size(1) - prompt_ids.size(1)) / max(best, 1e-9)

    # callers pass callables that return a TOKEN-ID TENSOR (not a tuple)
    ctps = tps(cached_generate)
    ptps = tps(plain_generate)
    return {"cached_tps": ctps, "plain_tps": ptps,
            "speedup": ctps / max(ptps, 1e-9)}