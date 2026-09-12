# Phase 3 — Character-Level Model (the first working GPT)

Your first complete, hand-built GPT: from raw character tokens to learned text.

## 1. What this is

A tiny GPT-style model (`CharacterGPT`) trained **from scratch** on the
Phase 2 pipeline. Every component is implemented visibly in
`phase3/model.py` — no `nn.MultiheadAttention`, no `nn.LayerNorm`, no
pre-trained anything.

```
token ids [B, T]
   -> TokenEmbedding      [B, T, C]      (lookup table, written out)
   +  PositionEmbedding   [T, C]         (learned per-position)
   -> n_layer Blocks      each [B, T, C]
        block = x + attention(layernorm(x))      (pre-LN)
              + feedforward(layernorm(x))
   -> final LayerNorm     [B, T, C]
   -> LM head (tied)      [B, T, vocab]
   -> cross-entropy vs the shifted target (Phase 2's y)
```

## 2. The math, visible in `model.py`

- **Attention:** `Q = XWq`, `K = XWk`, `V = XWv`; `scores = QKᵀ/√D`;
  causal mask (`-inf` on the upper triangle → softmax 0); `softmax`;
  `out = attention @ V`. Multi-head = split C into H heads of
  `D = C/H`, attend in parallel, concatenate, project. Shapes are
  documented in the module docstring (`[B,H,T,D]` etc.).
- **LayerNorm:** `(x − mean)/√(var + ε)·γ + β` over the last axis.
- **GELU:** `x·0.5·(1 + erf(x/√2))`.
- **Cross-entropy:** `−log_softmax(logits)[target]`, averaged over all
  positions and the batch.
- **Causality:** attention is the only interaction between positions, and
  its mask forbids future tokens — verified by the no-leak tests.

## 3. Files

| File | Purpose |
|------|---------|
| `model.py` | all components + `CharacterGPT.generate()` |
| `train.py` | loop: sample batch → loss → backward → grad-clip → AdamW; eval; checkpoint |
| `generate.py` | load a checkpoint and generate |
| `test_phase3.py` | 25 tests (shapes, causality, LayerNorm stats, loss descent, checkpoint round-trip, edges) |

## 4. How to run

```bash
# 1) make sure demo data exists
python phase2/run.py --sample

# 2) train (config-driven; debug = tiny/fast)
python phase3/train.py --config configs/debug.yaml
#    tune: --iters 2000 --batch 32 --lr 3e-3 --device cuda

# 3) generate from the checkpoint
python phase3/generate.py --checkpoint checkpoints/phase3_char.pt --prompt "The "
#    add: --max-tokens 200 --temperature 0.8 --seed 42
```

## 5. Expected output

Training (CPU, ~50 s for 800 iters on the demo corpus):

```
CharacterGPT created: 417,152 parameters (0.42M) on cpu
iter     1 | train loss 3.7511 | tok/s   3690.0
iter   200 | train loss 0.1017 | tok/s  32720.6
iter   800 | train loss 0.0582 | tok/s  31349.5
Checkpoint saved -> checkpoints/phase3_char.pt
Final sample from prompt 'The ':
The book ther sister was reading, but it had no pictures or conversations...
```

## 6. Honest expectations (rule: don't pretend small models are smart)

The demo corpus is **689 characters**. A 0.42M-parameter model sees every
character dozens of times and effectively **memorizes** near-verbatim text
(loss ~0.05 is not "understanding" — it is pattern recall). Real language
modelling needs orders of magnitude more data and a proper tokenizer
(Phase 4). What Phase 3 proves is *correctness*: the machinery learns, the
loss descends, the gradients are finite, the mask is causal, checkpoints
round-trip. That is exactly the point of the proof-of-concept.

## 7. Common errors

| Error | Cause / fix |
|-------|-------------|
| `Evaluation error: ...` | check the corpus stats printed above training |
| `RuntimeError: device type: auto` | fixed upstream — pass `--device cpu|cuda` or let config 'auto' resolve |
| `IndexError: index N out of bounds` | token id outside vocab — prompt contains a char not in the trained vocab (`--prompt` chars must exist in the corpus) |
| Loss not decreasing | lower `--lr` / add more `--iters`; verify data isn't a single repeated line |
| `can't open file ... phase3\...` | the phase3 folder isn't on your machine yet — create the files (see chat) |

## 8. Before Phase 4

1. Why is `block_size` a hard limit on input length (where is it checked)?
2. Why does the 1/√D scaling in attention matter for softmax (numerical
   stability)?
3. What would change if `tie_weights=False`? (Parameter count, and why
   GPT-2 ties.)
4. Why is generation conditioned on the LAST `block_size` tokens only?

Next: **Phase 4 — your own tokenizer** (BPE: vocab, merges, `encode`/
`decode`, special tokens, serialisation).