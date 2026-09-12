# MYGPT — Final Architecture (Phase 0)

This document is the system-level contract. Components in **bold** are
implemented in Phase 0; the rest are stubs with a `__init__.py` and will be
filled by their phase. Every arrow is a data-flow, and every module is a
separate concern (Engineering Rule 7).

## 1. High-level view

```
                    ┌─────────────────────────────┐
                    │         scripts/            │   CLI entry points
                    │  (each a thin main())       │
                    └──────┬──────────┬───────────┘
                           │          │
        ┌──────────────────▼───────┐  │
        │   configs/*.yaml         │  │   one file = one experiment
        │        │                 │  │
        │   mygpt/config.py        │  │   validated dataclasses, defaults,
        │   (Config root)          │  │   dotted overrides, to_dict for
        │        │                 │  │   checkpoints and experiment logs
        └────────┼─────────────────┘  │
                 │                     │
   ┌─────────────▼──────────────┐     │
   │ mygpt/repro.py             │     │   seeds, determinism flags,
   │ mygpt/logging_utils.py     │     │   device selection, param count
   └────────────────────────────┘     │
            │                         │
            ▼                         ▼
   ┌───────────────────────────────────────┐
   │        THE PIPELINE (phases 2–22)     │
   │                                       │
   │  data/raw ─► tokenizer/ ─► model/     │
   │       │         trainer     │          │
   │       │         (training/) │          │
   │       │            ▼        │          │
   │       │      checkpoints/   │          │
   │       │            ▼        │          │
   │       │      inference/     │          │
   │       │      evaluation/    │          │
   │       │      chat/          │          │
   │       └──►    app/          │          │
   └───────────────────────────────────────┘
```

## 2. Module responsibilities

### `mygpt/` — cross-cutting infrastructure (Phase 0) ✅

| Module | Responsibility | Key API |
|--------|----------------|---------|
| `config.py` | validate/merge/serialise every experiment setting | `Config.from_yaml`, `merge_overrides`, `Config.to_dict` |
| `repro.py` | seed + determinism + device + param counting | `set_seed`, `resolve_device`, `device_info`, `count_parameters` |
| `logging_utils.py` | namespaced console+file logging | `configure_logging`, `get_logger` |

Design note: this package deliberately contains **no model logic** — it is
imported by everything and imports nothing domain-specific.

### `tokenizer/` — Phases 3–4
Own tokenizer. Phase 3: character-level (character vocab, simple encoder/
decoder). Phase 4: BPE (merge rules, `encode`/`decode`, special tokens
`<BOS> <EOS> <PAD> <UNK> <USER> <ASSISTANT> <SYSTEM>`, serialisation to
`tokenizer.json` / `vocab.json` / `merges.txt`). Trained by
`scripts/train_tokenizer.py`.

### `model/` — Phases 5–13
Every GPT component, visible and hand-written:
`embeddings.py` (token+position), `attention.py` (scaled dot-product causal
self-attention, then multi-head), `feed_forward.py` (GELU MLP),
`normalization.py` (LayerNorm), `transformer_block.py`,
`gpt.py` (`GPT` with weight init + parameter report).

Contracted shapes (Rule 2): with `B` batch, `T` sequence, `C = n_embd`,
`H = n_head`, `D = C/H` head dim:

```
token ids  [B, T]
  │  token embeddings [B, T, C]  +  position embeddings [T, C]
  ▼
  blocks -> [B, T, C]                         (each block preserves shape)
  ▼
final LayerNorm -> [B, T, C]
  ▼
LM head (tied or untied) -> [B, T, vocab_size] = logits
  ▼
cross-entropy against targets shifted by one -> scalar loss
```

### `training/` — Phases 14–16
`dataset.py` (batching over the token stream), `optimizer.py` (AdamW from
PyTorch, parameter groups with/without weight decay), `scheduler.py`
(linear warmup → cosine decay), `checkpoint.py` (state_dict bundles incl.
config + tokenizer info + RNG states), `trainer.py` (the loop: forward,
loss, backward, grad-clip, step, eval, log, save, resume, early stop).

### `inference/` — Phases 17, 22
`sampling.py` (greedy, temperature, top-k, top-p — all hand-written),
`generation.py` (autoregressive loop, EOS handling), KV cache (Phase 22).

### `evaluation/` — Phase 18
`metrics.py` (cross-entropy, perplexity `exp(CE)`, tokens/sec, memory),
`evaluator.py` (batched, device-aware evaluation harness).

### `chat/` — Phase 19
`conversation.py` (rolling history, context-window truncation),
`prompt_format.py` (the `<SYSTEM>/<USER>/<ASSISTANT>` interleaving).

### `app/` — Phase 20
Single-file Streamlit app speaking only to locally loaded MYGPT weights.

### `scripts/` — CLI (thin, no logic)
`diagnose.py` ✅ · `prepare_data.py` · `train_tokenizer.py` · `train.py` ·
`evaluate.py` · `generate.py` · `chat.py`

### `configs/`, `data/`, `checkpoints/`, `logs/`, `docs/`, `tests/`
Data/config artifacts, experiment outputs and docs. `checkpoints/` and
`data/` are gitignored.

## 3. Data flow during training (target, phases 14+)

```
raw text ──► tokenizer ──► token stream ──► batches [B, seq_len+1]
                                                │
                                input x = ids[:, :-1]   (to predict)
                                target y = ids[:,  1:]  (shifted by one)
                                                ▼
                                          model(x) -> [B, seq_len, V]
                                                ▼
                            CE(logits.flatten(0,1), y.flatten(0,1)) -> loss
                                                ▼
                     backward → clip → AdamW step → schedule step → save
```

Model ↔ data contract: `Config.data.seq_len <= Config.model.block_size`; the
model refuses longer inputs at runtime.

## 4. Hardware contract

- `resolve_device("auto")` picks cuda → mps → cpu; explicit `cuda` never
  silently falls back.
- Mixed precision configurable (`fp32|fp16|bf16`) from Phase 15; bf16 native
  on the RTX 3070.
- VRAM discipline: batch × seq first, then embedding, then depth; effective
  batch via accumulation.