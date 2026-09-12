"""Phase 12 — MYGPT: the complete GPT-style model, assembled from the
components built in phases 5-11.

    token ids [B, T]
        --> TokenEmbedding + PositionEmbedding        (phase5)
        --> n_layer TransformerBlocks                 (phase11)
        --> final LayerNorm                           (phase9)
        --> LM head                                   (tied to embeddings)
        --> logits [B, T, vocab_size]

The LM head maps the final hidden state to a score per vocabulary token.
Tying (GPT-2): the head REUSES the token-embedding matrix — one less big
matrix, strong inductive bias for small models. Untied is one flag away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from phase5.embeddings import PositionEmbedding, TokenEmbedding
from phase9.layer_norm import LayerNorm
from phase11.block import TransformerBlock


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class GPTConfig:
    """All architecture knobs, validated explicitly (Rule 6, Rule 4)."""

    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    mlp_expansion: float = 4.0
    activation: str = "gelu"
    norm_first: str = "pre"
    norm_eps: float = 1e-5
    tie_weights: bool = True

    def __post_init__(self) -> None:
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {self.dropout}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd={self.n_embd} must be divisible by n_head={self.n_head}"
            )
        if self.activation not in {"gelu", "gelu_tanh", "relu"}:
            raise ValueError(f"unknown activation {self.activation!r}")
        if self.norm_first not in {"pre", "post"}:
            raise ValueError(f"norm_first must be 'pre' or 'post'")

    def summary(self) -> str:
        return (f"MYGPT v0.1 | vocab={self.vocab_size} ctx={self.block_size} "
                f"layers={self.n_layer} heads={self.n_head} embd={self.n_embd} "
                f"dropout={self.dropout} act={self.activation} "
                f"norm={self.norm_first} tie={self.tie_weights}")


# ---------------------------------------------------------------------------
# Loss (the Phase 1 cross-entropy, kept in one place)
# ---------------------------------------------------------------------------


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """CE = -log_softmax(logits).gather(1, targets), averaged."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size

        self.token_embedding = TokenEmbedding(config.vocab_size, config.n_embd)
        self.position_embedding = PositionEmbedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

        self.blocks = nn.ModuleList(
            TransformerBlock(
                n_embd=config.n_embd, n_head=config.n_head,
                dropout=config.dropout, mlp_expansion=config.mlp_expansion,
                activation=config.activation, norm_first=config.norm_first,
                norm_eps=config.norm_eps,
            )
            for _ in range(config.n_layer)
        )

        self.ln_f = LayerNorm(config.n_embd, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.tie_weights:
            # Shared parameters: one tensor, two roles (Rule: no magic).
            self.lm_head.weight = self.token_embedding.weight

        # GPT-2-style init so the model is immediately usable (Phase 13
        # explains the reasoning in depth).
        self.apply(self._init_weights)

    # ------------------------------------------------------------------

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (TokenEmbedding, PositionEmbedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # LayerNorm stays at gamma=1/beta=0 (identity).

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """idx: [B, T] longs -> (logits [B, T, V], loss or None)."""
        if idx.dim() != 2:
            raise ValueError(f"idx must be [B, T], got {tuple(idx.shape)}")
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(
                f"input length {T} exceeds block_size {self.block_size}"
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError(
                f"targets {tuple(targets.shape)} must match idx {tuple(idx.shape)}"
            )

        hidden = self.token_embedding(idx) + self.position_embedding(T, idx.device)
        hidden = self.drop(hidden)                 # [B, T, C]
        for block in self.blocks:
            hidden = block(hidden)                 # [B, T, C]
        hidden = self.ln_f(hidden)                 # [B, T, C]
        logits = self.lm_head(hidden)              # [B, T, V]

        loss = None
        if targets is not None:
            loss = cross_entropy_loss(logits.view(-1, self.vocab_size),
                                      targets.reshape(-1))
        return logits, loss

    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressive sampling. Phase 17 turns this into the full
        sampling toolbox (top-k, top-p, EOS handling)."""
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be a positive int")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.eval()
        for _ in range(max_new_tokens):
            ctx = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits, _ = self(ctx)
            probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

    # ------------------------------------------------------------------

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)