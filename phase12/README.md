# Phase 12 — MYGPT: the complete model

Phases 5–11 built the components; Phase 12 assembles **THE model** that
Phase 14 will train and Phase 17 will use for inference.

## 1. The architecture (everything you built)

```
token ids [B, T]
  → TokenEmbedding [B,T,C] + PositionEmbedding [T,C]      (phase5)
  → n_layer × TransformerBlock  x+attn(ln(x)), x+ffn(ln(x)) (phase11)
  → final LayerNorm                                        (phase9)
  → LM head (Linear, tied to the token embeddings)         
  → logits [B, T, vocab_size]
```

Every knob from the config is wired and validated: `vocab_size`,
`block_size`, `n_layer`, `n_head`, `n_embd`, `dropout`, `mlp_expansion`,
`activation`, `norm_first`, `norm_eps`, `tie_weights`.

## 2. What the demo proves

```
MYGPT v0.1 | vocab=300 ctx=128 layers=4 heads=4 embd=128 act=gelu tie=True
parameters (tied)  : 846,080
parameters (untied): 884,480   (tie saves 38,400)
logits      : (2, 16, 300)     <- [B, T, vocab_size]
loss        : 5.6911           <- starts at ln(300) ≈ 5.704 (uniform)
```

The initial loss sits exactly at `ln(vocab_size)` — the honest signature of
an untrained model (uniform probabilities). Training (Phase 14) moves it
down.

## 3. The tests (21)

- ✅ `[B,T,V]` contract; loss scalar & finite; batch 1 / seq 1
- ✅ block_size enforcement; targets-shape check; 1-D input rejected
- ✅ **weight tying**: head *is* the embedding (shared object); value
  identity `logits == h @ Wᵀ` verified; tied saves exactly `V·C` params
- ✅ full-model causality (no future leakage)
- ✅ generation: length, valid ids, temperature/max-token validation,
  seeded reproducibility
- ✅ parameter count matches a fully hand-derived formula
- ✅ **training sink**: on a periodic toy sequence the model's loss drops
  `4.65 → 0.001` and it *generates the learned cycle* `[1,2,3,4,…]`

## 4. Run

```bash
python phase12/demo.py
python -m pytest phase12 -q
```

## 5. Before Phase 13

1. Why does the initial loss equal `ln(vocab_size)`?
2. What would change if `tie_weights=False` (think parameters AND learning)?
3. Where does the model's information "live" at init (what is random)?

Next: **Phase 13 — Initialisation** (why `normal(0, 0.02)`, variance
propagation, what happens with bad init) + `count_parameters()`.