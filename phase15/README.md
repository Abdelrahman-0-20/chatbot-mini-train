# Phase 15 — Mixed Precision

## 1. The three dtypes (and the trap)

| dtype | exponent bits | mantissa bits | range problem? |
|---|---|---|---|
| fp32 | 8 | 24 | no — the reference |
| **bf16** | 8 | 8 | no — SAME range as fp32, you just round off precision |
| fp16 | 5 | 24 | **yes** — range collapses (max ~65504); gradients overflow/underflow |

`bf16` is native on RTX 30-series+ GPUs (yours!): you get half the memory
and usually faster compute with **zero changes to the loss curve** — no
scaler needed. `fp16` buys the same memory win but needs a **GradScaler**:

```
fp16:  scaler.scale(loss).backward(); scaler.unscale_(opt); clip;
       scaler.step(opt)   # skips the update if any grad went inf/nan
       scaler.update()    # adapts the scale S
fp32/bf16:  loss.backward(); clip; opt.step()
```

## 2. Rule from the brief: never enable it blindly

`phase15/demo.py` benchmarks before trusting: `fp32 → bf16 → fp16` final
loss + wall time, and flags `DIFF?!` if any result diverges. On CPU it
prints the fp32 reference and explains the GPU-only nature (mixed precision
*is* a GPU feature — no silent fallback, Rule 4).

## 3. Wired into the phase 14 trainer

```
Trainer(..., dtype="fp32" | "fp16" | "bf16")     # validates + fails loud
python phase14/train.py --config configs/tiny.yaml --device cuda --dtype bf16
```
For fp16 the trainer automatically builds the scaler path; bf16 uses plain
backward; fp32 is bit-identical to before (a test proves `build_step('fp32')
== manual loop`).

## 4. Tests (10)

- ✅ dtype spec table; unknown rejected; fp16↔scaler / bf16↔no-scaler
- ✅ CPU + mixed → clear RuntimeError (no silent disable)
- ✅ scaler mechanics on CPU: loss scaled, grads unscaled back to true
  values, **overflow-skip** (poisoned gradient ⇒ parameter unchanged)
- ✅ `build_step('fp32')` matches a manual loop exactly, and learns
- ✅ bf16-support probe returns a bool

## 5. Run

```bash
python phase15/demo.py                     # CPU: fp32 reference
python phase14/train.py --dtype bf16 --device cuda   # your GPU: measure!
python -m pytest phase15 -q
```

## 6. Before Phase 16

1. Why does bf16 need no scaler but fp16 does?
2. Why multiply loss by S instead of just using bigger gradients?
3. When would you *not* turn mixed precision on?

Next: **Phase 16 — the checkpoint system** (optimizer + scheduler + RNG
state, resume after interruption, tested).