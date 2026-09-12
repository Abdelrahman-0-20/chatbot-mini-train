# Phase 14 — The Professional Training Loop

Phases 0–13 built the *model*. Phase 14 builds the *machine* that makes it
learn — with every professional touch the brief lists.

## 1. What the loop does (one iteration)

```
lr = schedule(step)                     warmup → cosine → min_lr
x, y = batch                            (phase2, shifted targets)
loss = model(x, y)                      forward
loss.backward()
clip_grad_norm_(grad_clip)              no exploding mid-training
optimizer.step()                        AdamW with decay groups
every log/eval/save interval:           metrics → validation → checkpoint
```

## 2. Components

| File | Piece |
|---|---|
| `scheduler.py` | linear warmup → cosine decay (GPT-3 style), `lr_at_step(CosineSchedule)` |
| `trainer.py` | `Trainer`: `train_step`, `evaluate` (deterministic batches), `run` loop, early stop, `save/load` |
| `metrics.py` | incremental CSV logger + JSON summary (tracking v0) |
| `train.py` | CLI: phase2 data → phase12 GPT → Trainer → logs/checkpoints |
| `test_training.py` | 15 tests |

## 3. The numbers (CPU run, demo corpus, 250 iters)

```
iter     1 | loss 3.7511 | lr 3.00e-04 | tps  1557
iter   100 | loss 0.8549 | lr 1.31e-03
iter   250 | loss 0.0763 | lr 1.01e-05 | tps 18410     ← cosine floor
final sample: "The ber sister wsiston ... Alice ... the Cheshire Cat smiled..."
```

- **Loss 3.75 → 0.076** — the loop genuinely learns.
- **LR visibly follows the schedule** — the cosine floor at `1e-5` is exact.
- **~18–26k tok/s on CPU** — your GPU will be far faster again.
- Final text *recombines* the tiny corpus — honest memorization for 689
  chars; real data changes that (Phase 2 + tokenizer).

## 4. Metrics (grep-friendly, plot-ready)

```
iteration,train_loss,val_loss,lr,tokens,elapsed_s,tok_per_s,gpu_mem_mb
1,3.751141,n/a,0.0003,2048,1.32,1557.2,n/a
...
250,0.076328,n/a,1.01e-05,512000,27.81,18410.3,n/a
```
`gpu_mem_mb` fills in automatically on CUDA (test `gpu_memory_none_on_cpu`
pins the CPU behavior).

## 5. Tests (15)

- ✅ schedule: linear warmup → max at warmup end → cosine within bounds →
  pinned min_lr past `max_iters`; invalid args rejected
- ✅ metrics: CSV writes/reloads, **schema drift rejected loudly**, summary/json
- ✅ AdamW decay groups (matrices decay, norms/biases don't)
- ✅ trainer: **loss decreases**, every logged row lands in the CSV, best/last
  checkpoints written, early stop halts, checkpoint round-trips
  (weights + iteration), LR follows the schedule

*(Real bugs found by the tests this round: the metrics logger crashed when
appending to an existing file, and the trainer's growing schema violated
its own drift guard — both fixed properly, not patched around.)*

## 6. Run

```bash
python phase14/train.py --config configs/debug.yaml --iters 250        # CPU smoke
python phase14/train.py --config configs/tiny.yaml --device cuda      # your GPU
python -m pytest phase14 -q
```

## 7. Before Phase 15

1. Why does warmup help AdamW specifically (second-moment bias)?
2. What does `val_loss` in the CSV tell you that `train_loss` can't?
3. Why is gradient clipping a *safety*, not a substitute for good init?

Next: **Phase 15 — Mixed Precision** (fp32/fp16/bf16, GradScaler vs bf16's
native stability, configurable and GPU-tested).