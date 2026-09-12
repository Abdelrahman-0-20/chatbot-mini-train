# Phase 9 — LayerNorm

## 1. What and why

Deep stacks drift: after attention + MLP the activations at layer *L* have
wild, changing scales, and gradients chase them. LayerNorm re-centres and
re-scales **each token's vector** so every layer gets a well-behaved input.

```
mean  = E[x]                (over C, per position — never the batch)
var   = E[(x − mean)²]      (biased variance, divides by C)
x_hat = (x − mean) / √(var + eps)
y     = x_hat · γ + β       γ,β: [C] learnable, identity init
```

## 2. Every piece explained

| Piece | Why |
|---|---|
| Normalise over `C` (features) | fits autoregressive/online use — no batch statistics, works at batch=1 |
| Biased variance (`unbiased=False`) | the population statistic; matches PyTorch exactly |
| `+eps` (1e-5) | keeps `√var` finite when var = 0 (e.g. repeated tokens) |
| Learnable `γ` (scale), `β` (shift) | without them, scale information would be *deleted* by normalisation; the affine gives the layer back every possible scale/shift — starting from identity |

## 3. The brief's comparison: ours vs PyTorch

`layer_norm.py` implements it by hand; the tests prove equivalence:

```
ndim=   8: max abs diff 4.768e-07
ndim=  64: max abs diff 4.768e-07
ndim= 128: max abs diff 4.768e-07     allclose: True
```

Covered: random inputs, post-training affine, and **gradients** — all
match PyTorch's `nn.LayerNorm` within float precision.

## 4. Neat property discovered (and tested)

`x̂`’s *biased* variance is **exactly 1** — because we divide by the same
sample variance we estimate from `x`: `Σ x̂ᵢ² = S²/S² = 1`. (The unbiased
estimate would give `C/(C−1)`.) Two tests pin this down.

## 5. Files & run

`layer_norm.py` · `demo.py` · `test_layer_norm.py` (15 tests)

```bash
python phase9/demo.py
python -m pytest phase9 -q
```

## 6. Before Phase 10

1. Why does LayerNorm never depend on batch size (unlike BatchNorm)?
2. What happens to a *constant* input vector (var = 0) — and what saves it?
3. Why must `γ, β` exist — what information would plain normalisation destroy?

Next: **Phase 10 — Residual Connections** (why `x + layer(x)` lets deep
Transformers train at all).