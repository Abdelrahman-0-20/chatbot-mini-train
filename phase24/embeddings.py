"""Phase 24 — embeddings: turn a chunk of text into a vector.

Two methods, both built from OUR OWN machinery (no pretrained models):

1) ``TFIDFEmbedder`` — hand-written word-level TF-IDF (the classic IR
   baseline, zero training):
       tf(t, d) = term frequency of t in chunk d
       idf(t)   = log(N / (1 + df(t))) + 1   (smoothed inverse document freq)
       vec(d)   = L2-normalised  [ tf(t,d) * idf(t) for t in vocab ]
   Exact keyword matching; deterministically built from the index corpus.

2) ``GPTEmbedder`` — semantic vectors from OUR OWN trained model: run the
   chunk through the GPT, take the final hidden states (the LayerNorm-f
   output, BEFORE the LM head), and mean-pool over tokens:
       vec(d) = mean_t  ln_f(blocks(emb(d)))[t]     (L2 normalised)
   This is exactly how real RAG systems use an LLM's representations —
   except the LLM is the one we trained ourselves (Rule 1: no magic).

Both embedders produce dense numpy float32 vectors and share the same
call contract: ``embed_text(text) -> np.ndarray``, so the vector store and
retriever are embedding-agnostic.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mygpt.config import ConfigError

_WORD_RE = re.compile(r"[a-z0-9']+")


def tokenize_words(text: str) -> List[str]:
    """Lowercase word tokens ('-', punctuation, whitespace are separators)."""
    return _WORD_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Cosine similarity (hand-written, tested against the formula)
# ---------------------------------------------------------------------------


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """cos(a, b) = (a.b) / (|a| |b|), as a plain float."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        raise ConfigError("cosine_sim needs non-empty vectors")
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0                       # zero vector: no similarity
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# Lexical (TF-IDF) embedder
# ---------------------------------------------------------------------------


class TFIDFEmbedder:
    """Word-level TF-IDF with smoothed IDF; dense L2-normalised vectors."""

    def __init__(self):
        self.vocab: List[str] = []
        self._idf: Dict[str, float] = {}
        self.dim: int = 0
        self.fitted = False

    def fit(self, texts: List[str]) -> "TFIDFEmbedder":
        """Learn the vocabulary + document frequencies from the corpus."""
        if not texts:
            raise ConfigError("TFIDFEmbedder.fit needs at least one text")
        df: Dict[str, int] = {}
        for t in texts:
            for term in set(tokenize_words(t)):
                df[term] = df.get(term, 0) + 1
        n = len(texts)
        self.vocab = sorted(df)
        self._index = {t: i for i, t in enumerate(self.vocab)}
        self._idf = {term: math.log(n / (1 + df[term])) + 1.0 for term in df}
        self.dim = len(self.vocab)
        self.fitted = True
        return self

    def embed_text(self, text: str) -> np.ndarray:
        """Dense L2-normalised TF-IDF vector (zeros for out-of-vocab text).

        Queries only: a single dense [dim] vector is a few hundred KB even
        for a 60k-term vocab. Index building uses ``embed_sparse`` instead —
        materialising a dense vector PER CHUNK would need gigabytes.
        """
        if not self.fitted:
            raise ConfigError("TFIDFEmbedder.fit() must run before embed_text")
        vec = np.zeros(self.dim, dtype=np.float32)
        for term in tokenize_words(text):
            i = self._index.get(term)
            if i is not None:
                vec[i] += self._idf[term]
        return normalize(vec)

    def embed_sparse(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """(ids, vals) of the non-zero TF-IDF entries, L2-normalised, ids
        ascending — the storage layout the vector store uses for lexical
        embeddings (a chunk of ~512 chars yields ~200 entries, not 60k)."""
        if not self.fitted:
            raise ConfigError("TFIDFEmbedder.fit() must run before embed_sparse")
        weights: Dict[int, float] = {}
        for term in tokenize_words(text):
            i = self._index.get(term)
            if i is not None:
                weights[i] = weights.get(i, 0.0) + self._idf[term]
        ids = np.array(sorted(weights), dtype=np.int32)
        vals = np.array([weights[i] for i in ids], dtype=np.float32)
        return _l2_normalize_sparse(ids, vals)

    def describe(self) -> str:
        return f"tfidf (lexical) vocab={self.dim}"


def normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalise (returns a fresh float32 array)."""
    v = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return v
    return v / norm


def _l2_normalize_sparse(ids: np.ndarray, vals: np.ndarray):
    """L2-normalise a sparse (ids, vals) row in place-safe fashion."""
    norm = float(np.linalg.norm(vals))
    if norm == 0.0:
        return ids, vals
    return ids, vals / norm


# ---------------------------------------------------------------------------
# Semantic (our own GPT) embedder
# ---------------------------------------------------------------------------


@torch.no_grad()
def hidden_states(model, idx: torch.Tensor) -> torch.Tensor:
    """GPT's final hidden states = the forward pass WITHOUT the LM head.

    idx: [B, T] longs (T <= model.block_size). Returns [B, T, C].
    This reuses the model's exact submodules — no new mathematics, just the
    transformer output the LM head would have consumed.
    """
    if idx.dim() != 2 or idx.size(1) > model.block_size:
        raise ConfigError(
            f"hidden_states expects [B, T] with T <= {model.block_size}, "
            f"got {tuple(idx.shape)}"
        )
    hidden = model.token_embedding(idx) + model.position_embedding(
        idx.size(1), idx.device
    )
    hidden = model.drop(hidden)
    for block in model.blocks:
        hidden = block(hidden)
    return model.ln_f(hidden)


class GPTEmbedder:
    """Mean-pooled hidden states of OUR OWN GPT, L2-normalised."""

    def __init__(self, model, stoi: Dict[str, int], device="cpu"):
        self.model = model.eval().to(device)
        self.stoi = stoi
        self.device = device
        self.dim = model.config.n_embd
        self.block_size = model.config.block_size

    def embed_text(self, text: str) -> np.ndarray:
        ids = [self.stoi[c] for c in text if c in self.stoi]
        if not ids:
            return np.zeros(self.dim, dtype=np.float32)
        ids = ids[-self.block_size:]                       # keep the tail
        idx = torch.tensor([ids], dtype=torch.long, device=torch.device(self.device))
        hidden = hidden_states(self.model, idx)            # [1, T, C]
        vec = hidden[0].mean(dim=0).cpu().numpy()          # [C]
        return normalize(vec)

    def describe(self) -> str:
        return (f"model hidden-states (mean-pool, C={self.dim}, "
                f"ctx={self.block_size})")


# ---------------------------------------------------------------------------
# Factory: build the embedder the config asks for
# ---------------------------------------------------------------------------


def build_embedder(
    mode: str,
    *,
    texts: List[str],
    model=None,
    stoi: Optional[Dict[str, int]] = None,
    device: str = "cpu",
):
    """``mode='lexical'`` -> TFIDFEmbedder fit on ``texts``;
    ``mode='model'`` -> GPTEmbedder over the given model/stoi (texts unused
    except for validation)."""
    if mode == "lexical":
        return TFIDFEmbedder().fit(texts)
    if mode == "model":
        if model is None or stoi is None:
            raise ConfigError("embed_mode 'model' needs a checkpoint model "
                              "and corpus vocab")
        return GPTEmbedder(model, stoi, device=device)
    raise ConfigError(f"unknown embed mode {mode!r}")


def embedder_for_store(store, mode: str, *, model=None,
                       stoi: Optional[Dict[str, int]] = None,
                       device: str = "cpu"):
    """Rebuild the embedder that matches a SAVED index.

    lexical: the TF-IDF vocab/idf are refit from the store's own chunk
             texts — the exact corpus build_index used, so the query
             embedding space is identical (deterministic re-fit).
    model:   the GPTEmbedder needs the model + corpus vocab.
    """
    if mode == "lexical":
        return TFIDFEmbedder().fit([c.text for c in store.chunks])
    if mode == "model":
        return GPTEmbedder(model, stoi, device=device)
    raise ConfigError(f"unknown embed mode {mode!r}")