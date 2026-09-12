# Phase 10 — Residual Connections

## 1. The trivial code, the deep reason

```python
class ResidualConnection(nn.Module):
    def forward(self, x):
        return x + self.sublayer(x)      # <-- the whole phase in one line
```

Why this one line makes deep Transformers trainable:

```
y = x + f(x)        =>        dy/dx = I + df/dx
```

A plain layer multiplies gradients by `df/dx`. Stack 12 plain layers and
the gradient at depth 0 is the *product of 12 Jacobians* — smaller than
each factor, so it decays (or explodes) geometrically with depth. With
residuals every layer contributes `I + df/dx`: the **identity term `I`**
gives the gradient a path that is never multiplied — it passes 1:1
regardless of depth (at init, when `f` is small, the identity dominates).

## 2. The measured proof (demo)

```
blocks | plain stack | residual stack
     1 |  2.088e-02  |    0.9998
     4 |  1.489e-08  |    1.0016
     8 |  5.370e-16  |    1.0013
    32 |  0.000e+00  |    1.0121
```

Identical architectures and parameter counts — the **only** difference is
the skip. Without it the gradient the first block needs to learn is gone
(vanishing); with it the ratio stays ≈ 1.0 at every depth.

## 3. What this means for MYGPT

Each Transformer block learns a small *correction* on top of its input:
`x + attn(ln(x))`, `x + ffn(ln(x))`. Phase 11 assembles exactly this.

## 4. Files & tests (14)

`residual.py` (component + gradient-flow measurement) · `demo.py` ·
`test_residual.py`:

- ✅ `y == x + f(x)` exactly; sublayer sees `x` untouched; shapes
- ✅ identity path: with `f ≡ 0`, `dL/dx == 1` (the skip carries everything)
- ✅ plain stack gradient decays geometrically with depth
- ✅ residual stack stays in a healthy band (0.1, 10) up to 64 blocks
- ✅ residuals around real attention and MLP modules

## 5. Run

```bash
python phase10/demo.py
python -m pytest phase10 -q
```

## 6. Before Phase 11

1. Where exactly do the two residuals live in the block (order matters)?
2. Why does small init make the identity path *more* dominant at start?
3. What would happen if you removed the `x +` from a trained model?

Next: **Phase 11 — the Transformer Block** (LayerNorm → Attention →
residual → LayerNorm → MLP → residual, assembled and independently
testable).