"""Phase 24 — vector store: exact similarity search + disk round-trip.

Design decisions (Rule 1 — no magic, Rule 6 — config):

* FLAT, exact search. For a personal corpus of a few dozen books -> tens of
  thousands of chunks, exact search is fast. Approximate nearest neighbour
  (ANN) indexes exist for millions of vectors; we do not need one yet, and
  we say so instead of adding a dependency for show.
* TWO storage layouts, chosen automatically at add time:
    "dense"   a float32 [N, dim] matrix (model hidden-state embeddings).
              Rows are L2-normalised on add, so cosine == dot product.
    "sparse"  per-row (ids, values) arrays — the natural home for lexical
              (word TF-IDF) vectors over a real corpus: a 22 MB bookshelf
              is ~43k chunks in a ~60k-term vocabulary; a dense matrix
              there would be ~10 GB, the sparse rows are a few MB.
              Query-time scoring is a merge-free dot: score = q[ids] @ vals.
  Vectors are normalised either way; cosine similarity is always the metric.
* Persistence is two files:
      chunks.json   metadata: [{"id", "text", "source"}, ...]
      vectors.npz   either {"dense": ...} or {"offsets", "ids", "vals"}
  plus meta.json written by build_index for reproducibility.
* The store is embedding-agnostic: any embedder that produces dense vectors
  or (ids, vals) rows works (phase24/embeddings.py).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from mygpt.config import ConfigError

VECTORS_FILE = "vectors.npz"
CHUNKS_FILE = "chunks.json"


@dataclass
class Chunk:
    """One indexed passage with its provenance."""

    id: int
    text: str
    source: str = ""


@dataclass
class SearchHit:
    """One retrieval result."""

    score: float
    chunk: Chunk

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SearchHit(score={self.score:.4f}, chunk#{self.chunk.id})"


def _l2_normalize_rows(dense: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(dense, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return dense / norms


def _l2_normalize_sparse(ids, vals) -> Tuple[np.ndarray, np.ndarray]:
    norm = float(np.linalg.norm(vals))
    if norm == 0.0:
        return ids, vals
    return ids, vals / norm


class VectorStore:
    """Exact-search store: dense matrix OR sparse (ids, vals) rows."""

    def __init__(self, dim: int):
        if not isinstance(dim, int) or dim < 1:
            raise ConfigError(f"VectorStore dim must be a positive int, got {dim!r}")
        self.dim = int(dim)
        self.layout = "empty"
        self._dense: Optional[np.ndarray] = None
        self._sparse: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self.chunks: List[Chunk] = []

    # -- building ----------------------------------------------------------

    def add_dense(self, vectors: np.ndarray, chunks: List[Chunk]) -> int:
        """Append L2-normalised dense rows [N, dim]."""
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ConfigError(
                f"vectors must be [N, {self.dim}], got {tuple(vecs.shape)}"
            )
        self._check_counts(vecs.shape[0], chunks)
        rows = _l2_normalize_rows(vecs)
        if self.layout == "dense":
            self._dense = np.concatenate([self._dense, rows], axis=0)
        else:
            if self.layout == "sparse":
                raise ConfigError(
                    "cannot mix dense and sparse vectors in one store"
                )
            self._dense = rows
            self.layout = "dense"
        self._append_chunks(chunks)
        return len(self)

    def add_sparse(
        self, rows: List[Tuple[np.ndarray, np.ndarray]], chunks: List[Chunk]
    ) -> int:
        """Append sparse rows; each row is (ids int32 sorted, vals float32)."""
        self._check_counts(len(rows), chunks)
        normed = [_l2_normalize_sparse(*row) for row in rows]
        if self.layout == "sparse":
            self._sparse = self._sparse + normed
        else:
            if self.layout == "dense":
                raise ConfigError(
                    "cannot mix sparse and dense vectors in one store"
                )
            self._sparse = list(normed)
            self.layout = "sparse"
        self._append_chunks(chunks)
        return len(self)

    def _check_counts(self, n_vecs: int, chunks: List[Chunk]) -> None:
        if len(chunks) != n_vecs:
            raise ConfigError(f"{n_vecs} vectors but {len(chunks)} chunks")

    def _append_chunks(self, chunks: List[Chunk]) -> None:
        base = len(self.chunks)
        for i, c in enumerate(chunks):
            c.id = base + i                              # global ids
            self.chunks.append(c)

    # -- search ------------------------------------------------------------

    def search(self, query_vec: np.ndarray, top_k: int = 3) -> List[SearchHit]:
        """Exact cosine search; query is a dense [dim] vector (normalised)."""
        if not isinstance(top_k, int) or top_k < 1:
            raise ConfigError(f"top_k must be a positive int, got {top_k!r}")
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.size != self.dim:
            raise ConfigError(f"query dim {q.size} != store dim {self.dim}")
        if len(self) == 0:
            return []
        nq = float(np.linalg.norm(q))
        q = q / nq if nq > 0.0 else q
        if self.layout == "dense":
            scores = self._dense @ q
        elif self.layout == "sparse":
            scores = np.array([float(q[ids] @ vals) for ids, vals in self._sparse],
                              dtype=np.float64)
        else:
            return []
        k = min(top_k, len(self))
        order = np.argsort(-scores)[:k]
        return [SearchHit(score=float(scores[i]), chunk=self.chunks[int(i)])
                for i in order]

    # -- persistence -------------------------------------------------------

    def save(self, index_dir: str, *, extra_meta: Optional[dict] = None) -> Path:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.layout == "dense":
            np.savez(out / VECTORS_FILE, dense=self._dense,
                     dim=np.int32(self.dim))
        elif self.layout == "sparse":
            ids = np.concatenate([r[0] for r in self._sparse])
            vals = np.concatenate([r[1] for r in self._sparse])
            offsets = np.zeros(len(self._sparse) + 1, dtype=np.int64)
            for i, (_, v) in enumerate(self._sparse):
                offsets[i + 1] = offsets[i] + len(v)
            np.savez(out / VECTORS_FILE, offsets=offsets, ids=ids, vals=vals,
                     dim=np.int32(self.dim))
        else:
            np.savez(out / VECTORS_FILE,
                     dense=np.zeros((0, self.dim), dtype=np.float32),
                     dim=np.int32(self.dim))
        with open(out / CHUNKS_FILE, "w", encoding="utf-8") as fh:
            json.dump(
                [{"id": c.id, "text": c.text, "source": c.source}
                 for c in self.chunks],
                fh, ensure_ascii=False, indent=1,
            )
        if extra_meta:
            with open(out / "meta.json", "w", encoding="utf-8") as fh:
                json.dump(extra_meta, fh, ensure_ascii=False, indent=1)
        return out

    @classmethod
    def load(cls, index_dir: str) -> "VectorStore":
        """Load a store saved by ``save()`` (validated, loud errors)."""
        root = Path(index_dir)
        vec_path, chunk_path = root / VECTORS_FILE, root / CHUNKS_FILE
        missing = [p.name for p in (vec_path, chunk_path) if not p.is_file()]
        if missing:
            raise ConfigError(
                f"index dir {root} is missing {missing}; build it first with "
                "phase24/build_index.py"
            )
        with np.load(vec_path, allow_pickle=False) as data:
            with open(chunk_path, encoding="utf-8") as fh:
                raw_chunks = json.load(fh)
            if "dense" in data:
                dense = np.asarray(data["dense"], dtype=np.float32)
                if dense.ndim != 2:
                    raise ConfigError(
                        f"index vectors must be [N, D], got {tuple(dense.shape)}"
                    )
                if len(raw_chunks) != dense.shape[0]:
                    raise ConfigError(
                        f"index has {dense.shape[0]} vectors but "
                        f"{len(raw_chunks)} chunks"
                    )
                store = cls(int(data["dim"]) if "dim" in data
                            else dense.shape[1])
                if store.dim != dense.shape[1]:
                    raise ConfigError(
                        f"index dim mismatch: stored {store.dim}, "
                        f"vectors {dense.shape[1]}"
                    )
                store._dense = dense
                store.layout = "dense"
            elif {"offsets", "ids", "vals"} <= set(data.files):
                offsets, ids, vals = (np.asarray(data["offsets"], dtype=np.int64),
                                      np.asarray(data["ids"], dtype=np.int32),
                                      np.asarray(data["vals"], dtype=np.float32))
                if len(raw_chunks) != len(offsets) - 1:
                    raise ConfigError(
                        f"index has {len(offsets) - 1} sparse rows but "
                        f"{len(raw_chunks)} chunks"
                    )
                store = cls(int(data["dim"]) if "dim" in data
                            else (int(ids.max()) + 1 if len(ids) else 1))
                store._sparse = [
                    (ids[offsets[i]:offsets[i + 1]],
                     vals[offsets[i]:offsets[i + 1]])
                    for i in range(len(offsets) - 1)
                ]
                store.layout = "sparse"
            else:
                raise ConfigError(
                    f"index file {vec_path} has unknown layout "
                    f"(keys {sorted(data.files)})"
                )
        store.chunks = [Chunk(id=int(c["id"]), text=c["text"],
                              source=c.get("source", "")) for c in raw_chunks]
        return store

    # -- misc --------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.chunks)

    def __bool__(self) -> bool:
        return len(self) > 0

    def vectors(self) -> Optional[np.ndarray]:
        """Dense view (dense layout only); debug/portability helper."""
        return self._dense

    @staticmethod
    def wipe(index_dir: str) -> None:
        """Remove a saved index (used by build_index to start clean)."""
        root = Path(index_dir)
        if root.is_dir():
            shutil.rmtree(root)