# Phase 8 — Feed-Forward Network (per-token MLP)

## 1. What and why

After **attention mixes information across positions**, the block needs a
second, position-independent transformation:

```
x [B,T,C] → Linear(C, rC) → activation → Linear(rC, C) → dropout → [B,T,C]
```

| Piece | Purpose |
|---|---|
| Attention output | linear mixing of values (a convex combination) — *linear* |
| The MLP | the block's only real non-linearity; applied identically to every position |
| Expansion ratio `r` | `hidden = C·r` (GPT-2 uses `r=4`) — a pure capacity dial for channel mixing |
| Activation | gates the wider hidden representation (GELU default, ReLU/GELU-tanh optional) |

## 2. The math

```
hidden = act(x · W1ᵀ + b1)          [B,T,C] · [C,rC] → [B,T,rC]
out    = hidden · W2ᵀ + b2          [B,T,rC] · [rC,C] → [B,T,C]
```

**GELU** (exact): `x·Φ(x) = x·0.5·(1 + erf(x/√2))` — smooth, can be
negative. It matches `F.gelu(approximate='none')` **exactly** (tested), and
the demo shows `|GELU - GELU_tanh| ≤ 4e-4`.

**Parameter count** (`bias=True`): `param = 2·C·rC + rC + C`. The demo
verifies the formula against actuals for `r ∈ {1,2,4,8}` (e.g. C=32, r=4
→ **8,352**).

## 3. Configurability (Rule 6)

The activation is a string lookup:
```python
FeedForward(n_embd=32, mlp_expansion=4.0, activation="gelu", dropout=0.1)
```
Valid: `"gelu" | "gelu_tanh" | "relu"` — anything else raises a clear
error (tested).

## 4. Tests (19)

- ✅ shapes `[B,T,C]→[B,T,C]`, hidden `[B,T,C·r]`, batch 1 / seq 1
- ✅ parameter formula exact for several C and r
- ✅ GELU == PyTorch `F.gelu` (values **and gradients**)
- ✅ activation configurable and validated
- ✅ dropout: stochastic in train, deterministic in eval
- ✅ gradients flow to every parameter; determinism

## 5. Run

```bash
python phase8/demo.py
python -m pytest phase8 -q
```

## 6. Before Phase 9

1. Why is the MLP *per position* — what would change if it mixed positions?
2. If you doubled `r`, params roughly do what (from the formula)?
3. Why does GELU's negative tail matter vs ReLU's hard zero?

Next: **Phase 9 — LayerNorm** (mean/variance normalization by hand,
learnable γ/β, and a numerical equivalence test against PyTorch).