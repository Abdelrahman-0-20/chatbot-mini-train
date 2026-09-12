#!/usr/bin/env python
"""Phase 5 — embeddings demo: prove the claims with numbers.

Run:  python phase5/demo.py

Shows:
  1. Raw integer ids impose FALSE arithmetic/order (two unrelated ids sit
     next to each other numerically).
  2. The embedding lookup is identical to one-hot @ W but costs a fraction
     of the memory.
  3. Random-init embedding rows are essentially uncorrelated — proof that
     similarity must be LEARNED, not assumed.
  4. Position embeddings are unique per position and change the hidden
     representation for the same token in different places.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from phase5.embeddings import (
    CombinedEmbedding,
    PositionEmbedding,
    TokenEmbedding,
    cosine_similarity,
    pairwise_similarities,
)


def main() -> int:
    torch.manual_seed(0)
    V, T_, C = 16, 8, 8

    print("=" * 62)
    print("1) Raw ids are misleading")
    print("=" * 62)
    ids = torch.tensor([[0, 1, 15]])  # id 0, 1 and 15
    print(f"  ids        : {ids.tolist()}")
    print(f"  |id1-id0|  : {abs(1 - 0)}   (adjacent)  <- but tokens 0 and 1")
    print(f"  |id15-id1| : {abs(15 - 1)}   (far apart) <- but tokens 15 and 1")
    print("  The MODEL would mix these numbers; language meaning has none of")
    print("  this arithmetic. Embeddings break the tie: every id gets its own")
    print("  C-length vector instead of a single number.")

    print()
    print("=" * 62)
    print("2) embedding lookup == one-hot @ W  (same math, less memory)")
    print("=" * 62)
    emb = TokenEmbedding(V, C)
    with torch.no_grad():
        lookup = emb(ids)                       # [1, 3, C]
        onehot = emb.one_hot_view(ids)          # same, one-hot way
    print(f"  lookup == one_hot @ W : {torch.allclose(lookup, onehot)}")
    print(f"  one-hot tensor size   : {V * C:4d} floats stored per token row")
    print(f"  lookup stores        : {C:4d} floats (memory win: {V}x)")

    print()
    print("=" * 62)
    print("3) random init: embeddings are uncorrelated (similarity is LEARNED)")
    print("=" * 62)
    sims = pairwise_similarities(emb.weight)
    off_diag = sims[~torch.eye(V, dtype=torch.bool)]
    print(f"  mean pairwise cosine  : {off_diag.mean():+.4f}  (near 0)")
    print(f"  mean |cosine|         : {off_diag.abs().mean():.4f}  (weak)")
    print("  After TRAINING these numbers change: similar tokens drift")
    print("  together (cosine -> 1) because the loss pushes them there.")

    print()
    print("=" * 62)
    print("4) position embeddings: same token, different place, different vector")
    print("=" * 62)
    pos = PositionEmbedding(T_, C)
    sim_pos = cosine_similarity(pos.weight[0], pos.weight[3])
    print(f"  cos(pos[0], pos[3])  : {sim_pos.item():+.4f}  (positions are distinct)")
    hidden = CombinedEmbedding(V, T_, C)
    with torch.no_grad():
        once = hidden(torch.tensor([[7, 7]]))  # token 7 twice
    print(f"  hidden[0,0] == hidden[0,1] (same token, same place)? "
          f"{torch.equal(once[0,0], once[0,1])}")
    print(f"  hidden for '7 at pos 0' : {once[0, 0].tolist()}")
    print(f"  hidden for '7 at pos 1' : {once[0, 1].tolist()}")
    print("  The token is identical, the hidden vectors differ -> the model")
    print("  can now distinguish 'cat' from 'cat' in a different position.")

    print()
    print("=" * 62)
    print("done. Next: Phase 6 — self-attention acts on these vectors."),
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())