# Phase 21 — Profiling & Performance Engineering

Measure first, optimise second (Rule 8).

## 1. What the profiler measures

| metric | what it tells you |
|---|---|
| forward pass | ms/iter + tokens/sec (the training ceiling) |
| generation | tokens/sec of the autoregressive loop |
| data loading | ms/batch — is the dataloader starving the GPU? |
| GPU memory | peak allocated (CUDA) |
| op-level | top self-time operators (torch.profiler) |
| CPU% | process usage when psutil present |

## 2. The two REAL bugs it caught (and their fixes)

1. **Module name collision** — `phase21/profile.py` shadowed Python's
   stdlib `profile`, which broke `torch`'s internal `cProfile` import (any
   `set_seed` crashed). Renamed to `profiler.py`. Classic lesson: avoid
   stdlib module names.
2. **O(N) batch drawing** — `SequenceDataset.get_batch` did
   `rng.choice(list(range(corpus)))`, materialising a 20M-int list *every
   batch*: **5,394 ms/batch**. Fixed to `rng.randrange` (O(1)).

## 3. Before/after (CPU, small model)

```
data loading  5,394 ms/batch  ->  0.13 ms/batch   (41,000x)
forward pass     89 ms/iter   ->     21 ms/iter
generation                    ->  301 tok/s        (17x slower than forward)
```

## 4. Bottleneck → fix table (the deliverable)

The demo prints it automatically; on this run it flagged exactly the right
next move:

```
1. generation is slow -> implement the KV cache (Phase 22)
2. data loading was hot -> fixed here (O(1) sampling)
3. torch.compile(model) for forward speedups
4. mixed precision already active if bf16/fp16 (Phase 15)
```

## 5. Files & run

```
python phase21/demo.py                              # fresh small GPT
python phase21/demo.py --checkpoint checkpoints/cook/cook-books_last.pt \
    --device cuda --iters 100
python -m pytest phase21 -q
```

## 6. Tests (11)

- ✅ forward timing positive/finite; tokens scale with batch
- ✅ generation timing; longer replies take longer
- ✅ data loading speed + no dataset mutation
- ✅ **regression: 5M-token batch draw < 0.5 s** (fails on the old O(N))
- ✅ op-profile returns a table; bottleneck table flags generation/data

Next: **Phase 22 — the KV cache** (stop recomputing every key/value; the
single biggest inference win, benchmarked with and without).