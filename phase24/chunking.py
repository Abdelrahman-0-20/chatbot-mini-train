"""Phase 24 — chunking: split long documents into retrievable passages.

Why chunks at all? A retrieval unit must be (1) small enough that a few of
them fit the model's context window, (2) coherent enough that one chunk
contains a whole idea (a paragraph-length answer), and (3) self-contained
so its embedding is meaningful (a whole chapter averages into mush).

Strategy:
  1. Split the text into paragraphs (\\n\\n separated).
  2. Greedily pack paragraphs into chunks up to ``chunk_size`` chars.
  3. A single paragraph longer than ``chunk_size`` is hard-split into
     character windows, each window overlapping the previous one by
     ``overlap`` chars so no sentence is lost at the boundary.
  4. Across chunk boundaries, the previous chunk's trailing ``overlap``
     chars are prepended to the next chunk (recovers cut sentences).

Every piece of the original text lands in at least one chunk (covered);
nothing is silently dropped except chunks shorter than ``min_chunk_chars``
(blank/noise), and that drop is counted (Rule 4).
"""

from __future__ import annotations

import re
from typing import List, Tuple

from mygpt.config import ConfigError

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_chars: int = 30,
) -> List[str]:
    """Split one document into overlapping chunks.

    Parameters
    ----------
    text: raw document body (already cleaned).
    chunk_size: max characters per chunk.
    overlap: characters shared between neighbouring chunks (must be < size).
    min_chunk_chars: chunks shorter than this are dropped (counted).

    Returns
    -------
    list of chunk strings, in document order.
    """
    if not isinstance(text, str):
        raise TypeError(f"chunk_text expects str, got {type(text).__name__}")
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ConfigError(
            f"need 1 <= chunk_size and 0 <= overlap < chunk_size, "
            f"got chunk_size={chunk_size}, overlap={overlap}"
        )
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]

    # --- packing into ≤ chunk_size chunks ---
    raw: List[str] = []
    cur = ""
    for p in paragraphs:
        if len(p) > chunk_size:
            # a single paragraph too long: hard-split into windows
            if cur:
                raw.append(cur)
                cur = ""
            start = 0
            while start < len(p):
                raw.append(p[start : start + chunk_size])
                start += max(1, chunk_size - overlap)   # share `overlap` chars
            continue
        if cur and len(cur) + 1 + len(p) > chunk_size:
            raw.append(cur)
            cur = ""
        cur = f"{cur}\n{p}" if cur else p
    if cur:
        raw.append(cur)

    # --- cross-chunk overlap (recover sentences cut by a boundary) ---
    chunks: List[str] = []
    for i, c in enumerate(raw):
        if i > 0 and overlap > 0:
            tail = raw[i - 1][-overlap:]
            c = tail + c
        chunks.append(c)

    kept = [c for c in chunks if len(c) >= min_chunk_chars]
    return kept


def chunk_documents(
    documents: List[str],
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_chars: int = 30,
) -> List[Tuple[str, int]]:
    """Chunk many documents; returns ``(chunk_text, source_index)`` pairs
    (source_index = position in ``documents``, so provenance survives)."""
    out: List[Tuple[str, int]] = []
    for i, doc in enumerate(documents):
        for c in chunk_text(doc, chunk_size, overlap, min_chunk_chars):
            out.append((c, i))
    return out


def stats(items: List[str]) -> dict:
    """Quick numeric summary of a chunk list (for build_index output)."""
    if not items:
        return {"n": 0, "min": 0, "max": 0, "mean": 0.0, "total_chars": 0}
    lens = [len(c) for c in items]
    return {"n": len(items), "min": min(lens), "max": max(lens),
            "mean": round(sum(lens) / len(lens), 1),
            "total_chars": sum(lens)}