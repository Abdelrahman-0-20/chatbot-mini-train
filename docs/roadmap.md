# MYGPT — Development Roadmap

One phase per milestone. **Each phase stops for your confirmation once it is
functional and tested.** Rules that never change:

- Correctness → understanding → testing → reproducibility → performance →
  features.
- Tests must pass before we move on (`python -m pytest`).
- Every important component implemented visibly (no magic), with tensor
  shapes documented and math explained before code.

---

## Phase 0 — Project Foundation ✅ *current*
Environment, config system, logging, seeds, device selection, diagnostics,
config presets, test harness. Nothing trains yet.

**Deliverables (all done):**
- `mygpt/` (config, repro, logging) · `scripts/diagnose.py` ·
  `configs/{debug,tiny,small}.yaml` · 56 passing tests · README +
  docs/architecture.md + docs/roadmap.md

**Verify:**
```bash
python scripts/diagnose.py
python -m pytest -q
```

## Phase 1 — Understand language modelling *(theory, no code)*
Concepts: token, vocabulary, sequence, context window, next-token
prediction, logits → softmax → probabilities, cross-entropy, autoregressive
generation. What `P(x_t | x_1..x_{t-1})` means. Why training targets are
the input shifted by one. You read the theory, ask questions, then we code.

## Phase 2 — Data pipeline
Read/clean/normalise text, train/validation split, deduplication, corpus
statistics (chars, tokens, vocab, sequences), reproducible preprocessing,
streaming batching. Report every number; never silently modify data.

## Phase 3 — Character-level model
Character vocab + encoder/decoder, embeddings, "mini" GPT (can reuse the
model/ modules as soon as they exist: Phases 5–13 may land before this
completes), training loop, generation. First working POC — output will be
nonsense by design.

## Phase 4 — Own tokenizer
Word/char baseline → BPE: merges, vocab, IDs, `encode`/`decode`, unknown +
special tokens, serialisable artifacts, round-trip tests
(`decode(encode(x)) ≈ x`).

## Phases 5–13 — The model, from scratch
5 embeddings (token + position) · 6 causal self-attention by hand
(Q,K,V, scores, mask, softmax — shapes and stability tested) · 7 multi-head ·
8 feed-forward (GELU, configurable activation) · 9 LayerNorm (numerical test
vs PyTorch) · 10 residual connections · 11 transformer block · 12 complete
`GPT` · 13 init + parameter counts.

**Checkpoint:** a `GPT(config)` forward pass runs, loss decreases on
synthetic data, all model tests green.

## Phase 14 — Professional training loop
Loss, backward, grad-clip, AdamW, warmup→cosine schedule, validation,
checkpoints, resume, early stopping, logging, metrics loop
(loss/lr/tokens/time/VRAM).

## Phase 15 — Mixed precision
Configurable fp32/fp16/bf16 with correctness checks on CPU and GPU; GradScaler
for fp16; never enabled blindly.

## Phase 16 — Checkpoint system
Bundle model/optimizer/scheduler/step/config/tokenizer/RNG/metrics. Save,
load, resume, interruption test.

## Phase 17 — Generation
Greedy, temperature, top-k, top-p, EOS stop. All sampling math hand-written
and explained.

## Phase 18 — Evaluation
Perplexity (`exp(CE)`), throughput, memory. Honest reporting: PPL ≠
intelligence.

## Phase 19 — Chat mode
Conversation history, system/user/assistant roles, special tokens,
context-window management/truncation, generation params.

## Phase 20 — Chat UI
Streamlit only, local weights only. New/clear conversation, temperature/
top-k/top-p/max-tokens, token stats, generation speed.

## Phase 21 — Performance engineering
Profile forward pass, generation, memory, CPU/GPU, dataloader. Optimise only
after measuring.

## Phase 22 — KV cache
Cache K/V per layer per head during generation; benchmark with-vs-without;
report tokens/sec.

## Phase 23 — Instruction tuning (SFT)
Explain pretraining vs SFT vs alignment vs RLHF/DPO. Build a small
instruction dataset (`{instruction, input, output}`) and fine-tune.
No RLHF in this phase.

## Phase 24 — RAG
External capability: chunk, embed, vector store, retrieve, inject context,
generate. Never replaces the model.

## Phase 25 — Tool use / agents
Calculator, Python execution (sandboxed), file analysis, local search.
MODEL and APPLICATION/AGENT SYSTEM stay clearly separated.

---

## Cross-cutting deliverables

| Item | Where |
|------|-------|
| Research diary (comparisons: char vs BPE, pre-/post-LN, activations, lr, sampling, fp32 vs mixed, KV cache) | `docs/research/` + `metrics/` |
| Experiment logs (CSV/JSON) | `logs/` + `metrics/` |
| Model visibility utils (parameter counts, attention weights, grad norms, activations) | `mygpt/` / `model/` (Phase 13) |
| Security (input/config validation, safe checkpoint loading, sandboxed tool exec) | throughout |

## Suggested review points

- After Phase 3 (POC works).
- After Phase 13 (model forward pass + loss descent).
- After Phase 16 (resume verified).
- After Phase 22 (KV cache benchmarked).
- After Phase 23 (SFT works).