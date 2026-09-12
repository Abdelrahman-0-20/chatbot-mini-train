# Phase 5 — Embeddings

The answer to: *"why can't I feed token ids into the network directly?"*

## 1. What we are building

Three learnable pieces, all implemented by hand in `phase5/embeddings.py`:

```
token id [B, T]
   |  TokenEmbedding      W_tok [V, C]        -> [B, T, C]
   |  PositionEmbedding   W_pos [block, C]    -> [T, C]
   v
hidden = token + position                      -> [B, T, C]
```

## 2. The theory (why)

**Raw ids are wrong for three reasons:**

1. **False order** — vocabulary has no ordering, but integers do; a model
   would learn to exploit noise.
2. **False arithmetic** — id 17 and 18 are "close", so `cat+1` looks like
   `dog`; Euclidean distance between ids is meaningless.
3. **No similarity** — one scalar per token leaves no room to represent
   that "cat" and "kitty" are related. We need a learnable *vector*.

**Embedding = one-hot in disguise.** Feeding id 17 and multiplying by a
`[V, C]` matrix `W` gives `W[17]` — a row lookup. It is *mathematically
identical* to `one_hot(id) @ W` but never builds the wasteful `[B,T,V]`
one-hot tensor (demo: **16× less memory**). The demo proves
`lookup == one_hot @ W` numerically.

**Similarity is learned, not assumed.** At random init, embedding rows are
essentially uncorrelated (demo: mean cosine ≈ −0.001). Training pushes
similar tokens together — that's the "meaning" the model invents.

**Position embeddings exist because attention is permutation-invariant.**
Without position info, "the cat" and "cat the" would be the same input.
Adding one vector per position lets the hidden state encode *where* a token
is. We sum token + position (not concatenate) so the representation stays
one `C`-vector per position.

## 3. Files

| File | Purpose |
|------|---------|
| `embeddings.py` | theory module: `TokenEmbedding` (+ `one_hot_view`), `PositionEmbedding`, `CombinedEmbedding`, cosine helpers |
| `demo.py` | run the four numerical proofs |
| `test_phase5.py` | 18 tests |

## 4. Run it

```bash
python phase5/demo.py      # the proofs, with numbers
python -m pytest phase5 -q # 18 tests
```

## 5. Expected output (demo highlights)

```
1) |id1-id0|=1  but |id15-id1|=14  — the arithmetic is meaningless
2) lookup == one_hot @ W : True     — same math, 16x less memory
3) mean pairwise cosine : -0.0011   — similarity must be LEARNED
4) hidden[0,0] == hidden[0,1] : False — same token, different place
```

## 6. Before Phase 6 (self-attention)

1. Why is one-hot wasteful, and how is the lookup identical to it?
2. Why can't the model just "know" where tokens are — what exactly breaks
   if you remove position embeddings?
3. If `V = 50,000` and `C = 768`, how many floats is the embedding table?

Next: **Phase 6 — self-attention from scratch** (Q, K, V, scores,
`QKᵀ/√dₖ`, causal mask, softmax, `attn@V`) — the heart of the Transformer.