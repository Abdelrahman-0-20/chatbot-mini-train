# Phase 7 — Multi-Head Attention

Phase 6 built attention. Phase 7 asks **why run it many times in
parallel** — and implements it two ways.

## 1. Why multiple heads

- An attention head has only `D = C/H` channels to "read" the sequence.
  With H heads the model runs H *different* readers in parallel, so one
  can learn syntax, another coreference, another position — instead of one
  mixing that must explain everything.
- Heads start random → different; gradient pressure then specializes them.
- The model hedges: outputs are **concatenated** `[B,T,C]` and mixed by a
  learnable output projection — later layers choose which head to trust
  per context (not an average, a learned combine).

## 2. The shapes (Rule 2)

```
x [B,T,C]  →  q_h,k_h,v_h [B,T,D]  →  out_h [B,T,D]
      head 0     out_0 [B,T,D]  ─┐
      head 1     out_1 [B,T,D]  ─┤  concat → [B,T,C] → proj → [B,T,C]
      ...                        ─┘
```

## 3. One set of weights, two code paths

The fused `Wq` is `[C,C]`; head h's projection is *rows h·D..(h+1)·D* — a
slice, not a copy. So:
- `forward_fused()` — vectorised production path;
- `forward_loop()` — a plain Python loop slicing `Wq/Wk/Wv` per head with
  `q_h = x @ Wq[h·D:(h+1)·D].T`.

They share parameters and produce **bit-identical** outputs — the demo
prints `max |loop - fused| : 0.000e+00` and a test asserts it.

## 4. The demo shows heads disagreeing (that is the point)

```
head 0: favourite past position at row T-1 -> 1
head 1: favourite past position at row T-1 -> 3
head 2: favourite past position at row T-1 -> 2
head 3: favourite past position at row T-1 -> 2
```
Different heads, different attention patterns — even before training.

## 5. Tests (brief: dimensions, causality, gradients, GPU)

- ✅ dimensions — `[B,T,C]` preserved for H ∈ {1,2,4,8}; head_dim = C/H;
  indivisibility rejected
- ✅ causality — no future leakage per head; `head_attentions` upper
  triangle exactly 0
- ✅ **loop == fused** — outputs AND gradients identical
- ✅ gradients — every parameter receives finite gradients
- ✅ GPU — forward+backward+diagnostics on CUDA (these 2 tests run on your
  RTX 3070 box)
- ✅ head diversity — attention matrices differ across heads
- ✅ determinism

## 6. Run

```bash
python phase7/demo.py
python -m pytest phase7 -q
```

## 7. Before Phase 8

1. Why is concat+proj better than averaging the heads?
2. If you doubled C and kept H fixed, what changes about each head?
3. Where does the model "choose" which head matters at a given position?

Next: **Phase 8 — Feed-Forward Network** (the per-token MLP: expansion
ratio, GELU vs ReLU, parameter count).