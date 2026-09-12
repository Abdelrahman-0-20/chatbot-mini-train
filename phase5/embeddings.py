"""Phase 5 — Embeddings, from first principles.

============================================================
1. WHY A RAW TOKEN ID CANNOT BE FED TO A NETWORK
============================================================

The tokenizer hands us an integer per token, e.g. id=17 for "cat" and
id=83 for "dog". Three fatal problems with feeding 17 / 83 straight in:

  (a) FALSE ORDER. Integers have an order (17 < 83), but the vocabulary
      has none: "cat" is not "less than" "dog". Any model that consumes
      raw ids can learn to exploit that order, and the order carries no
      language information — it is noise.

  (b) FALSE ARITHMETIC. The network computes weighted sums of inputs.
      id 17 and id 18 are numerically close, so "cat+1" looks like
      "dog" — but the tokens are unrelated. Euclidean closeness of ids
      must NOT mean token closeness. (BPE merged ids are even worse:
      id 150 and 151 have arbitrary meaning.)

  (c) NO SIMILARITY. Language needs "cat" and "kitty" to be close in
      some learned space. Raw ids are one scalar each — there is no
      room to express similarity. We need a *vector* per token, with
      learnable coordinates.

The standard fix is the embedding table:

                  id -> vector
                  17 -> [0.3, -1.2, 0.8, ...]   (C floats)
                  83 -> [-0.1, 0.9, -0.4, ...]

2. ONE-HOT -> EMBEDDING (the same operation, two views)
============================================================

One-hot view: turn id 17 into a V-vector with a single 1 at position 17,
then multiply by a weight matrix W of shape [V, C]:

    embedded = one_hot(id) @ W            # [1, V] @ [V, C] -> [1, C]

The embedding table IS that matrix W. Indexing W[id] (a row lookup) is
*mathematically identical* to one-hot @ W, but never materialises the
wasteful [1, V] vector (V can be 50,000+; one-hot would be 99.98% zeros).

    chosen_row = W[id]                    # same result, no one-hot

3. WHAT "LEARNED" MEANS HERE
============================
At init, the rows of W are random. The rows that end up close to each
other (after training) are exactly the tokens the model found similar —
the loss drove them that way. The embedding layer is an ordinary learnable
parameter: it gets gradients from the layer above and updates like any
other weight.

4. POSITION EMBEDDINGS (WHY)
============================
Self-attention (Phase 6) is *permutation invariant*: it treats every
position's vector identically — "the" at position 0 and position 99 are
the same input to the softmax mixing. But "the cat" and "cat the" are
different sentences. So we add one vector per position:

    hidden[t] = token_emb[id_t] + position_emb[t]

Now the model can tell WHERE a token is, not just WHAT it is. Phase 5
uses *learned* position vectors; the production note below lists the
alternatives (and Phase 16 documents the comparison).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Token embeddings
# ---------------------------------------------------------------------------


class TokenEmbedding(nn.Module):
    """The table that maps token ids to dense vectors: [vocab_size, C].

    forward(idx) for idx of shape [B, T] returns [B, T, C]:

        idx = [[17, 83],
               [ 3, 17]]            # B=2, T=2
        out = [[W[17], W[83]],
               [ W[3], W[17]]]      # each row is W[id]

    Equivalently out = F.one_hot(idx, V).float() @ self.weight, but the
    lookup never builds the [B, T, V] one-hot tensor (memory!).
    """

    def __init__(self, vocab_size: int, n_embd: int):
        super().__init__()
        if vocab_size < 1 or n_embd < 1:
            raise ValueError(f"vocab_size={vocab_size}, n_embd={n_embd} must be >= 1")
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        # W: one learnable vector per token.
        self.weight = nn.Parameter(torch.empty(vocab_size, n_embd))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # small normal init keeps activation variance stable (Phase 13).
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.dtype != torch.long:
            raise TypeError(
                f"token ids must be long (int64), got {idx.dtype}; "
                "cast your ids with .long()"
            )
        return self.weight[idx]  # [B, T, C]

    def one_hot_view(self, idx: torch.Tensor) -> torch.Tensor:
        """Pedagogical twin of forward(): the mathematically identical
        one-hot @ W computation (never used in practice — memory)."""
        B, T = idx.shape
        oh = F.one_hot(idx, num_classes=self.vocab_size).float()  # [B,T,V]
        return oh @ self.weight                                  # [B,T,C]


# ---------------------------------------------------------------------------
# Position embeddings
# ---------------------------------------------------------------------------


class PositionEmbedding(nn.Module):
    """Learned vector per absolute position: table [block_size, C].

    forward(T) returns [T, C] with row t = W_pos[t].

    Why learned and not sinusoidal? Both work; learned is a hyper-parameter
    of the model (extra block_size*C parameters), sinusoidal is predefined
    and would extrapolate further. We record the choice so a later phase
    can benchmark them (research comparisons, Phase 16).
    """

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        if block_size < 1 or n_embd < 1:
            raise ValueError(f"block_size={block_size}, n_embd={n_embd} must be >= 1")
        self.block_size = block_size
        self.n_embd = n_embd
        self.weight = nn.Parameter(torch.empty(block_size, n_embd))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, t: int, device: torch.device) -> torch.Tensor:
        if not isinstance(t, int) or t < 0:
            raise ValueError(f"t must be a non-negative int, got {t!r}")
        if t > self.block_size:
            raise ValueError(
                f"asked for {t} positions but block_size is {self.block_size}"
            )
        pos = torch.arange(t, device=device)
        return self.weight[pos]  # [T, C]


# ---------------------------------------------------------------------------
# The hidden representation = token + position
# ---------------------------------------------------------------------------


class CombinedEmbedding(nn.Module):
    """token emb + position emb -> the vector the transformer actually sees.

    hidden[B, T, C] = token_emb[B, T, C] + position_emb[T, C]
    (broadcast: position_emb is added to every batch row).

    Why a SUM, not a concatenation? Concatenation would double C and force
    attention/MLP to learn to recombine {token, position} blocks; the sum
    keeps the representation a single C-vector per position, which is all
    that standard attention needs — and it frees parameters for content.
    The phases on attention explain what happens to this vector next.
    """

    def __init__(self, vocab_size: int, block_size: int, n_embd: int):
        super().__init__()
        self.tok = TokenEmbedding(vocab_size, n_embd)
        self.pos = PositionEmbedding(block_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        hidden = self.tok(idx) + self.pos(T, idx.device)  # [B,T,C]
        return hidden

    def parameter_count(self) -> int:
        return self.tok.weight.numel() + self.pos.weight.numel()


# ---------------------------------------------------------------------------
# Similarity helpers (for the demo script)
# ---------------------------------------------------------------------------


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine between two vectors: a·b / (||a|| ||b||) in [-1, 1]."""
    return F.cosine_similarity(a, b, dim=-1)


def pairwise_similarities(emb: torch.Tensor) -> torch.Tensor:
    """All pairwise cosines for the rows of [N, C] -> [N, N]."""
    emb = F.normalize(emb, dim=-1)          # unit vectors
    return emb @ emb.T                      # cosines