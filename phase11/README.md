# Phase 11 — The Transformer Block

Everything from Phases 5–10, assembled into the unit that stacks.

## 1. The assembly (pre-LN, GPT-2 style)

```
x [B,T,C]
  → LN1 → Causal MHA → + x        (residual 1: attend to context)
  → LN2 → FeedForward → + x       (residual 2: channel mixing)
  → [B,T,C]
```

| Component | Phase |
|---|---|
| `LayerNorm` | 9 |
| `MultiHeadAttention` (causal) | 6 + 7 |
| `FeedForward` (GELU, expansion) | 8 |
| residuals `x + sublayer(·)` | 10 |

`norm_first="pre"` normalises before each sublayer so the residual path is
a *clean* identity (that's the phase-10 stability). `"post"` is offered
for the research comparison (and is less stable to train).

## 2. Key properties (all tested)

- Shape preserved `[B,T,C]`, batch 1 / seq 1 fine
- Causal: no future leakage through the whole block
- Every parameter learns (finite gradients)
- **Block starts near-identity**: at small init, `y ≈ x` — the stack
  begins as a shallow network and deepens as it trains (why deep GPTs
  train at all)
- Parameter-count breakdown matches manual sum
- 8 blocks stack cleanly

## 3. Files & run

`block.py` · `test_block.py` (12 tests)

```bash
python -m pytest phase11 -q
```

## 4. Before Phase 12

1. Why the two different LN placements ("pre" vs "post") and which is
   GPT-2's?
2. What exactly does the FFN see as input (after which sublayer)?
3. Where does the block's only non-linearity come from?

Next: **Phase 12 — MYGPT, the complete model** (token+position embeddings,
n_layer blocks, final LN, tied LM head, logits `[B,T,V]`).