# Phase 6 — Self-Attention from Scratch

The critical stage: the only place in the Transformer where tokens exchange
information, implemented by hand and proven with tests.

## 1. The four-stage mechanism

```
Q = XWq   K = XWk   V = XWv          learnable projections [B,T,d]
scores = QK^T / sqrt(d_k)            relevance matrix      [B,T,T]
causal mask → −inf on the future     no peeking
attention = softmax(scores)          weights, rows sum to 1 [B,T,T]
output   = attention @ V             weighted mix of values [B,T,D]
```

Shapes (Rule 2): `B` batch, `T` sequence length, `C` embedding, `D` head
dim. `Q,K,V: [B,T,D]`; `scores`, `attention: [B,T,T]`; `output: [B,T,D]`.

## 2. What each piece is FOR

| Piece | Purpose |
|---|---|
| `Q` (query) | "what am I looking for?" — each position asks the sequence a question |
| `K` (key) | "what do I offer?" — positions answer queries |
| `V` (value) | "what actual content do I carry?" — what gets pulled in |
| `scores = QKᵀ/√dₖ` | how compatible each query is with every key |
| causal mask | during a causal LM every position only sees ≤ itself |
| `softmax` + `@V` | turn scores into a probability, then average V by those probabilities |

## 3. Why the `1/√dₖ` scaling (numerical stability)

Dot products of d-dimensional unit-variance vectors have variance ≈ d. As
d grows, raw scores spread, softmax saturates to one-hot rows, and
gradients vanish. The demo **proves it numerically**:

| d | score std (unscaled) | attention entropy unscaled | entropy scaled |
|---|---|---|---|
| 8 | 3.00 | 1.54 | 2.96 |
| 64 | 8.13 | 0.57 | 3.01 |
| 128 | 11.88 | 0.29 | 2.94 |
| 512 | 23.05 | 0.22 | 2.99 |

Scaled entropy stays ≈ ln(T) (uniform) for every d; unscaled collapses
toward 0 (one-hot = saturated = no gradients).

## 4. Implementation notes (all visible)

- `stable_softmax` — manual max-subtraction softmax; matches
  `torch.softmax` bit-for-bit on random inputs (tested), survives −inf
  masks and 1e3-scale logits without NaN.
- `attention_scores`, `causal_mask`, `scaled_dot_product_attention` —
  the whole mechanism exposed function-by-function so tests and demos can
  probe each stage.
- `CausalSelfAttention(n_embd, n_head)` — the nn.Module with Q/K/V + out
  projections (Multi-Head split is Phase 7's deep dive).

## 5. Files

`attention.py` · `demo.py` · `test_attention.py` (19 tests) · `README.md`

## 6. The tests (from the brief, ticked off)

- ✅ shapes — `[B,T,D]→[B,T,T]→[B,T,D]`, batch 1, module output `[B,T,C]`
- ✅ causal mask — structure, −inf placement, diagonal visible
- ✅ no future leakage — corrupt future keys/values ⇒ first 3 outputs identical
- ✅ weighted-sum contract — `out[i] = Σⱼ attn[i,j]·v[j]` verified by hand
- ✅ numerical stability — large activations finite; scaling pins score var ≈ 1; entropy diffuses
- ✅ gradients — reach q,k,v and all module projections, finite
- ✅ edge cases — `n_embd % n_head != 0` rejected, −inf handled in softmax

## 7. Before Phase 7

1. Why does saturating softmax kill gradients (think of `∂softmax` behavior)?
2. What would break if the mask were lower-triangular instead of upper?
3. In `out = attention @ V`, why do we mix VALUES and not KEYS?

Next: **Phase 7 — Multi-Head Attention** (why several parallel attention
subspaces, the C→H·D split, concatenation + output projection).