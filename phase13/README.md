# Phase 13 — Weight Initialization

## 1. The one formula that explains it all

For a Linear layer `y = Wx` with `W ~ N(0, σ²)` and `fan_in` inputs:

```
Var(y) = fan_in · σ² · Var(x)
```

The demo **verifies the law numerically** (measured 0.1615 vs predicted
0.1601). Consequences:

| σ | what happens with depth |
|---|---|
| 0 (zeros) | outputs all zero ⇒ gradients all zero ⇒ **dead on arrival** |
| too small | signals vanish; deepest layers learn nothing |
| too large | activations/logits explode (inf/NaN) |
| σ ≈ 1/√fan_in | variance preserved (Xavier/Kaiming) |
| **σ = 0.02 everywhere** | GPT-2: variance shrinks a touch per layer, residuals + LayerNorm keep everything bounded — simple, stable |

## 2. Measured (the demo)

```
strategy   b1     b2     b3     b4    ln_f   verdict
zeros    0.0000 0.0000 0.0000 0.0000 0.0000  DEAD
gpt2     0.0398 0.0492 0.0591 0.0658 0.9989  ok
scale    4.0568 5.9044 6.8470 7.9742 1.0001  marginal
xavier   0.7281 1.1499 1.3347 1.6996 1.0001  ok

gradient at first layer:  zeros=0.0000 | gpt2=0.0101 | scale=0.0632
```

With σ=2.0 the last-block activation hits 468 vs GPT-2's 0.066 — **7,100×**
wider. (Fun find: pre-LN *caps* the growth to ~2× per 4 blocks, but the
scale damage is already done — that's why init still matters even with
LayerNorm.)

## 3. The utility (the brief's ask)

```python
count_parameters(model)      # 220,288 for the demo model
parameter_breakdown(model)   # per-part, tie-aware
format_parameters(n)         # "220.29K"
```
Verified: breakdown sums to the total exactly, tied head counted once.

## 4. Files & tests (14)

`init.py` (strategies: gpt2/xavier/kaiming/zeros/scale) · `demo.py` ·
`test_init.py`:
- ✅ the variance law measured
- ✅ zeros dead (logits AND gradients zero)
- ✅ GPT-2 init: activation std bounded through depth, gradient healthy
- ✅ large σ blows activation scale up 100×+
- ✅ count/breakdown/format utilities exactly right
- ✅ determinism, invalid strategy rejected

## 5. Run

```bash
python phase13/demo.py
python -m pytest phase13 -q
```

## 6. Before Phase 14

1. Why does zeros init kill gradients even though the loss is `ln(V)` (≠ 0)?
2. What does pre-LN do to the explosion — and why is init still needed?
3. Where does `token_embedding.weight` get read by the optimiser next phase?

**Next: Phase 14 — the professional training loop** (AdamW + warmup/cosine
schedule, grad-clip, validation, checkpoints, metrics — running on GPU).