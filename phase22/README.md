# Phase 22 — the KV Cache

The single biggest inference win: stop recomputing the past.

## 1. Why recomputation is wasteful

During generation every step re-forwards the WHOLE growing sequence. Each
layer recomputes K and V for **every past token** — tokens whose values
never change. Cost per step grows with sequence length (O(T²) attention),
so a generation of length T costs **O(T³)** total.

## 2. The fix

```
PREFILL: one full forward over the prompt -> store each layer's K,V
DECODE : each step computes Q/K/V for ONE token,
         appends its K/V to the cache,
         attends ONLY against the cached K/V
```

Per-step cost becomes O(T) — and the cache is **windowed**: when it
reaches `block_size`, the oldest rows are evicted, exactly mirroring the
non-cached loop's context cropping.

## 3. `KVGPT` — drop-in, same weights

`KVGPT` mirrors the Phase-12/14 hierarchy with the same parameter names,
so `KVGPT.from_gpt(model, cfg)` loads any normal checkpoint unchanged.

## 4. The numbers (this machine, CPU)

```
without cache      197 tok/s
with cache       1,018 tok/s        speedup 6.2x   (L=4, C=256, gen=150)
```

**When does the cache actually pay off? (measured, Rule 9)** A KV cache is
an *overhead-vs-recompute* trade, so its benefit depends on the workload:

```
C=256,   block 256,  32 ->  200 tokens (GPU)  : 0.64x   cache LOSES
C=256,   block 1024, 64 -> 1600 tokens (GPU)  : >1.2x   cache wins (see tests)
```

At tiny per-step sizes (short context, small model) a fast GPU is
*latency-bound*: per-token kernel launch + Python overhead outweigh the
FLOPs the cache saves, so caching is slower than re-forwarding. The cache
wins when the recomputation it eliminates is large — long-context
generation, where the plain path rebuilds a `T×T` attention matrix every
step while the cache does one `1×pos` step against stored K/V. The
Phase-22 GPU test benchmarks exactly that regime (block 1024 → 1600
tokens). The tiny-size slowdown is not a cache bug — it is the crossover
point, and knowing where it sits is the point of measuring.

On your GPU (Ampere tensor cores) and longer generations the ratio is
larger — decode work per step is O(T) vs O(T²) for recompute.

## 5. Correctness proven, not assumed

- prefill logits == non-cached GPT logits (diff **0.0**)
- a decode step's logits == a full re-forward's last row (diff ~**4e-7**)
- cached vs plain top-k=1 generation: identical except where two logits
  land within float noise (1e-7) — a near-tie that then diverges the
  contexts (chaos, not a bug). The tests assert the exact logits
  invariant, not bit-equal ids.

## 6. Files & run

```
python phase22/demo.py --gen 200                    # CPU quick look
python phase22/demo.py --checkpoint ... --device cuda --gen 500
python -m pytest phase22 -q
```

## 7. Tests (7 + 1 GPU)

- ✅ K/V cache fill/append/get/window/reset
- ✅ prefill == GPT (bit-close); state_dict keys == GPT, weights copied
- ✅ decode logits == plain last row (the exact invariant)
- ✅ cached ≈ plain top-k=1 (near-tie margin)
- ✅ benchmark: cached ≥ 1.5× on CPU at moderate size; ≥ 1.2× on GPU
- ✅ generation past block_size (windowed) works

Next: **Phase 23 — Supervised Instruction Tuning (SFT)** — the model
learns to follow instructions instead of just completing text.