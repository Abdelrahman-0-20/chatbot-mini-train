"""Phase 3 — CharacterGPT: a small GPT-style model built by hand.

Every important component is implemented here with its mathematics visible:

  * TokenEmbedding     — row lookup (a lookup table is just index_select)
  * PositionEmbedding  — learned per-position vector (Phase 5 explains why)
  * scaled_dot_product_attention — Q= XWq, K = XWk, V = XWv,
        scores = QK^T / sqrt(d_k), causal mask, softmax, out = attn @ V
  * MLP                — Linear -> GELU -> Linear   (GELU via erf, by hand)
  * LayerNorm          — (x - mean)/sqrt(var + eps) * gamma + beta, by hand
  * Block              — pre-LN residual block
  * CharacterGPT       — the whole model + manual cross-entropy loss

Tensor-dimension contract throughout (Rule 2):
    B = batch size          T = sequence length   C = n_embd
    H = number of heads     D = C // H (head dim)

    token ids     [B, T]
    embeddings    [B, T, C]
    Q, K, V       [B, H, T, D]   after the per-head split
    scores        [B, H, T, T]   scaled QK^T, causal-masked
    attention     [B, H, T, T]   softmax over the last axis
    context       [B, H, T, D]   attention @ V
    projected     [B, T, C]
    logits        [B, T, vocab_size]
    loss          scalar (cross-entropy over every position)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# GELU by hand (Phase 8 deep-dives activations; here the definition):
#   GELU(x) = x * Phi(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
# ---------------------------------------------------------------------------


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# LayerNorm by hand (Phase 9 compares with PyTorch numerically):
#   y = (x - mean) / sqrt(var + eps) * gamma + beta      (over the last dim)
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    def __init__(self, ndim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Learnable affine: scale gamma, shift beta (both shape [C]).
        self.gamma = nn.Parameter(torch.ones(ndim))
        self.beta = nn.Parameter(torch.zeros(ndim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # mean/variance computed over the LAST dimension, per token.
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return x_hat * self.gamma + self.beta


# ---------------------------------------------------------------------------
# Embeddings (Phase 5 explains why token IDs need an embedding layer)
# ---------------------------------------------------------------------------


class TokenEmbedding(nn.Module):
    """Lookup-table embedding: token id -> dense vector.

    The "table" is just a parameter matrix of shape [vocab_size, C];
    indexing rows is all an embedding does (the same operation as
    nn.Embedding, written out so it's visible).
    """

    def __init__(self, vocab_size: int, n_embd: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.weight = nn.Parameter(torch.empty(vocab_size, n_embd))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Initialised by GPT._init_weights with a normal(0, 0.02) — see below.
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: [B, T]  ->  out: [B, T, C]
        return self.weight[idx]


class PositionEmbedding(nn.Module):
    """Learned positional embedding: position i gets its own vector.

    Why not add absolute values? Phase 5 explains. Here: an [block_size, C]
    parameter table; position vectors are added to token vectors so the model
    can tell WHERE a token appears, not just WHAT it is.
    """

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        self.block_size = block_size
        self.weight = nn.Parameter(torch.empty(block_size, n_embd))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, t: int, device: torch.device) -> torch.Tensor:
        # positions [t] -> [t, C], on the right device
        pos = torch.arange(t, device=device)
        return self.weight[pos]


# ---------------------------------------------------------------------------
# Attention FROM SCRATCH (Phase 6 deep-dives this; here it is, functioning)
# ---------------------------------------------------------------------------


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """The heart of the Transformer — pure tensor maths, no hidden layers.

    Shapes: q, k, v all [..., T, D]. Returns contextualised vectors
    [..., T, D].

    Math:
        1. scores = q @ k^T / sqrt(D)     (attention logits)
        2. causal mask: set future entries to -inf (softmax -> 0)
        3. attention = softmax(scores, dim=-1)   (rows sum to 1)
        4. out = attention @ v

    The 1/sqrt(D) scaling keeps the dot products in a range where softmax
    isn't saturated — the numerical-stability reason (Phase 6 derives it).
    """
    # q @ k^T: [..., T, D] @ [..., D, T] -> [..., T, T]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))

    if causal:
        T = q.size(-2)
        # Upper triangle (strictly above the diagonal) is the FUTURE.
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))

    attention = torch.softmax(scores, dim=-1)  # rows sum to 1
    return attention @ v  # [..., T, D]


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with learned Q/K/V projections.

    One projection produces all H heads at once ([B,T,C] -> [B,T,C]), then
    the C dimension is split into H heads of D = C/H each. This is a purely
    *viewing* operation — heads do not share parameters after the split.
    """

    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # Q = XWq, K = XWk, V = XWv  (bias=False is the GPT-2 convention;
        # bias buys little here and doubles the projection params).
        self.q = nn.Linear(n_embd, n_embd, bias=False)
        self.k = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        # Output projection: concatenated heads -> n_embd.
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # [B, T, C] -> [B, T, C] (one projection, all heads at once)
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        # Split C into H heads: [B, T, C] -> [B, H, T, D]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Attention maths per head (vectorised over the H axis too)
        y = scaled_dot_product_attention(q, k, v, causal=True)  # [B,H,T,D]

        # Flatten heads back: [B, H, T, D] -> [B, T, C], then project.
        y = y.transpose(1, 2).contiguous().view(B, T, C)       # [B, T, C]
        return self.dropout(self.proj(y))


# ---------------------------------------------------------------------------
# Feed-forward MLP (Phase 8 deep-dives): Linear -> GELU -> Linear
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    """Per-token MLP. Expansion ratio `mlp_expansion` (GPT-2: 4x).

    Params: (C * hidden) * 2 + hidden + C  (two Linear layers).
    """

    def __init__(self, n_embd: int, mlp_expansion: float, dropout: float):
        super().__init__()
        hidden = int(n_embd * mlp_expansion)
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden),
            GELU(),
            nn.Linear(hidden, n_embd),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.net(x))


# ---------------------------------------------------------------------------
# Transformer block (Phase 11 deep-dives): pre-LN residual block
# ---------------------------------------------------------------------------


class Block(nn.Module):
    """One Transformer block, GPT-2 (pre-LN) style:

        x = x + attention(layernorm(x))      (residual 1)
        x = x + feedforward(layernorm(x))    (residual 2)

    Residuals (Phase 10 explains) give gradients a clean path through the
    depth; pre-LN normalises the input to each sublayer, which is more stable
    at training time than normalising after (post-LN).
    """

    def __init__(
        self, n_embd: int, n_head: int, dropout: float,
        mlp_expansion: float = 4.0, norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.ln1 = LayerNorm(n_embd, eps=norm_eps)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = LayerNorm(n_embd, eps=norm_eps)
        self.ffn = FeedForward(n_embd, mlp_expansion, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Manual cross-entropy (the Phase 1 loss, written out)
# ---------------------------------------------------------------------------


def cross_entropy_loss(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """CE = -log_softmax(logits)[target]. logits: [*, V], targets: [*]."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    # gather the log-prob of the correct token at every position, average.
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()


# ---------------------------------------------------------------------------
# Config for the Phase 3 model (mirrors mygpt.config.ModelConfig)
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    mlp_expansion: float = 4.0
    norm_eps: float = 1e-5
    tie_weights: bool = True


# ---------------------------------------------------------------------------
# CharacterGPT — the whole model
# ---------------------------------------------------------------------------


class CharacterGPT(nn.Module):
    """The complete model:

        token ids [B, T]
          -> token embeddings [B, T, C] + position embeddings [T, C]
          -> n_layer Transformer blocks (each [B, T, C])
          -> final LayerNorm [B, T, C]
          -> LM head (Linear, optionally tied to the token embeddings)
          -> logits [B, T, vocab_size]
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size

        self.token_embedding = TokenEmbedding(config.vocab_size, config.n_embd)
        self.position_embedding = PositionEmbedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

        self.blocks = nn.ModuleList([
            Block(
                n_embd=config.n_embd, n_head=config.n_head,
                dropout=config.dropout, mlp_expansion=config.mlp_expansion,
                norm_eps=config.norm_eps,
            )
            for _ in range(config.n_layer)
        ])
        self.ln_f = LayerNorm(config.n_embd, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying (GPT-2): the LM head reuses the token embeddings.
        # Fewer parameters, and helps small models a lot.
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialisation: normal(0, 0.02) for Linear/embedding weights,
        zeros for biases. Phase 13 explains WHY (control of the variance
        flowing through attention and residuals at init)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, TokenEmbedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, PositionEmbedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # LayerNorm gamma/beta are left at 1/0 (identity), which is standard.

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """idx: [B, T]. Returns (logits [B, T, vocab], loss or None)."""
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(
                f"input length {T} exceeds model block_size {self.block_size}"
            )

        tok = self.token_embedding(idx)                    # [B, T, C]
        pos = self.position_embedding(T, idx.device)       # [T, C]
        x = self.drop(tok + pos)                           # [B, T, C]

        for block in self.blocks:
            x = block(x)                                   # [B, T, C]

        x = self.ln_f(x)                                   # [B, T, C]
        logits = self.lm_head(x)                           # [B, T, V]

        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match "
                    f"idx shape {tuple(idx.shape)} (shifted by one, Phase 2)"
                )
            # Every position predicts the next token: flatten and compute CE.
            loss = cross_entropy_loss(logits.view(-1, self.vocab_size),
                                      targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressive generation (Phase 17 deep-dives sampling).

        Loop: forward over the (possibly truncated) context -> take the LAST
        position's logits -> softmax -> sample one token -> append -> repeat.
        Temperature t: logits/t before softmax; t=1 leaves them unchanged,
        lower t sharpens (more greedy), higher t flattens (more diverse).
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.eval()
        for _ in range(max_new_tokens):
            # Never feed more context than block_size (crop the oldest).
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits, _ = self(idx_cond)               # [B, T, V]
            logits_last = logits[:, -1, :] / temperature   # [B, V]
            probs = torch.softmax(logits_last, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)