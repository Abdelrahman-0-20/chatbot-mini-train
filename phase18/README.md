# Phase 18 — Evaluation

The honest report card: **cross-entropy, perplexity, throughput, memory** —
and the explicit warning that these measure prediction quality, not
intelligence (Rule 9).

## 1. The math

```
perplexity = e^CE
```
Cross-entropy is the average negative log-probability of the correct token:
`CE = −E[log p(xₜ|context)]`. Then:

```
PPL = e^CE = (Πₜ 1/pₜ)^{1/T}
```
i.e. the geometric mean of `1/pₜ` over all predicted tokens — "how many
equally-likely choices does the model feel it's facing per step?"

| model | PPL |
|---|---|
| perfect | → 1 |
| fair coin | 2 |
| uniform over V tokens | V |
| random init (untrained) | ≈ V |

Implementation guards: PPL clamped to `inf` for huge CE (no overflow); eval
batches are deterministic (fixed seed) so scores are comparable; **evaluation
never uses the training split** (the CLI refuses when there's no val data).

## 2. The CLI report (my run: tiny model, demo corpus)

```
  cross-entropy              : 0.0468 nats/token
  perplexity                 : 1.05
  random baseline (PPL=V)    : 39
  improvement vs random      : 37.2x better
  throughput                 : 44465 tok/s (cpu)
  HONEST LIMITATION: perplexity is NOT intelligence...
```
PPL 1.05 on 689 characters = memorization, not language — the report says so
out loud, because that honesty is the point of the phase.

## 3. Files & run

```
python phase18/evaluate.py --checkpoint checkpoints/<run>_last.pt \
    --config configs/tiny.yaml --device cuda
# tiny corpora need a real val split:
python phase18/evaluate.py --checkpoint checkpoints/<run>_last.pt \
    --config configs/debug.yaml --val-split 0.5
```

## 4. Tests (9)

- ✅ PPL identity/known values (0→1, ln2→2, ln10→10), monotonic, overflow-clamped
- ✅ untrained ≈ random (CE≈ln V, PPL≈V)
- ✅ perfect oracle → PPL ≈ 1
- ✅ **learning reflected**: PPL on the fitted split drops > 2× after training
- ✅ throughput positive & finite; report includes baseline + limitation

*(Two instructive finds: with 3 demo documents, overfitting one train window
GENUINELY made held-out PPL worse — a real ML phenomenon, which is why the
unit test measures on the trained split and leaves held-out behaviour to the
CLI. And an oracle test exposed that eval targets use the real vocab, not an
assumed one.)*

## 5. Before Phase 19

1. Why is PPL = e^CE and not just CE?
2. When is PPL 1.05 *misleading* (what did our tiny model actually learn)?
3. Why must evaluation use a held-out split?

Next: **Phase 19 — Chatbot mode** (conversation history, system/user/assistant
roles, context-window management, generation params — MYGPT starts talking
to you).