# MYGPT

**A GPT-style language model built from scratch with PyTorch — your own
tokenizer, your own weights, local training, local chat. No LLM APIs, no
pretrained weights, no Ollama.**

> **Phase 0 — Project Foundation (current).** Configuration, logging,
> reproducibility, device awareness and the test harness. Nothing trains yet.
> See [docs/roadmap.md](docs/roadmap.md) and the [Roadmap](#development-roadmap)
> section below.

---

## 1. Purpose

MYGPT is an educational-and-engineering project that walks, stage by stage,
from a tiny character-level language model into a complete local GPT-style
system:

```
                 MYGPT
                    |
        +-----------+-----------+
        |                       |
    TRAINING                  CHAT
        |                       |
   My dataset              My tokenizer
        |                       |
   My tokenizer             My weights
        |                       |
   My architecture        My inference
        |                       |
   My checkpoints          Local chatbot
        |                       |
        +-----------+-----------+
                    |
                NO LLM API
                    |
             RUNS LOCALLY
```

Priority order: **correctness → understanding → testing → reproducibility →
performance → features.**

Honest expectation: a small locally trained model will **not** perform like
ChatGPT. Correctness, transparency and engineering quality come first.

## 2. What "from scratch" means here

- No `transformers`, no `keras_nlp`, no OpenAI/Anthropic/Gemini/Ollama, no
  downloaded pretrained weights of any kind.
- Attention, LayerNorm, the GPT stack, the tokenizer (BPE), sampling,
  evaluation — all implemented in this repository so every component is
  visible (Rule 1 — no magic).
- **PyTorch is infrastructure, not the model**: it provides tensors,
  autograd, GPU kernels and optimisers. All model mathematics is ours.

## 3. Current status (Phase 0)

Done:

- Project structure, `requirements.txt`, `pyproject.toml`, `.gitignore`.
- Virtual environment + full dependency install (CPU build here; CUDA wheel
  documented for the GPU machine).
- **Configuration system** (`mygpt/config.py`): YAML-driven, validated,
  unknown keys rejected, defaults merged, dotted CLI overrides,
  serialisable for checkpoints.
- **Reproducibility utilities** (`mygpt/repro.py`): seed management across
  Python/NumPy/PyTorch(+CUDA), deterministic-mode switches, automatic device
  selection (`auto → cuda → mps → cpu`), parameter counting.
- **Logging system** (`mygpt/logging_utils.py`): namespaced loggers, console
  + rotating file output.
- **Hardware diagnostic** (`scripts/diagnose.py`): Python/PyTorch/CUDA/GPU
  report, config validation, tensor smoke test.
- **Experiment presets** `configs/{debug,tiny,small}.yaml` sized for an
  RTX 3070-class GPU (8 GB VRAM).
- **Test suite** (56 tests, all passing; 2 CUDA-only tests skip on CPU).

## 4. Installation

Requires Python 3.11+.

```bash
cd MYGPT

# 1) Create the environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2) Dependencies
#    CPU-only machine (correctness work, no GPU):
pip install -r requirements.txt

#    GPU machine (your RTX 3070) — install the CUDA torch build FIRST:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 5. Verify the foundation

```bash
# 5.1  Hardware / environment report
python scripts/diagnose.py                        # auto device
python scripts/diagnose.py --device cpu
python scripts/diagnose.py --config configs/small.yaml

# 5.2  Test suite
python -m pytest -q
```

Expected diagnostic output on a CPU box (abridged):

```
[1] Software
  Python              : 3.12.3 (x86_64)
  PyTorch             : 2.14.0+cpu
[3] MYGPT device selection
  Requested           : auto
  Resolved            : cpu  <- MYGPT will use this
[4] Configuration validation
  Valid               : yes
Diagnostic PASSED
```

On the RTX 3070 box the same command reports the GPU name, `CUDA available:
True`, resolved device `cuda` and VRAM figures.

## 6. Project structure

```
MYGPT/
  mygpt/             cross-cutting infrastructure (config, logging, seed, device)
  tokenizer/         own tokenizer: char-level first, then BPE      (Phases 3-4)
  model/             embeddings, attention, feed-forward, LayerNorm, GPT
                     (Phases 5-13)
  training/          dataset, optimizer, scheduler, trainer, checkpoint (Phases 14-16)
  inference/         generation + sampling, KV cache                (Phases 17, 22)
  evaluation/        perplexity, tokens/sec, memory                 (Phase 18)
  chat/              conversation, prompt formatting                (Phase 19)
  app/               Streamlit UI                                   (Phase 20)
  scripts/           CLI entry points (diagnose, prepare_data, train, ...)
  configs/           debug.yaml, tiny.yaml, small.yaml
  data/raw|processed dataset staging
  checkpoints/       saved models (gitignored)
  logs/              human-readable run logs
  tests/             pytest suite
  docs/              architecture, roadmap, and per-topic guides
```

## 7. Configuration strategy (hardware aware)

All hyper-parameters live in YAML and are validated on load. The three
presets:

| Config | Layers | Heads | Embd | Context | Params* | Use |
|--------|--------|-------|------|---------|---------|-----|
| debug  | 2      | 2     | 128  | 128     | ~0.4 M  | correctness smoke tests |
| tiny   | 4      | 4     | 128  | 128     | ~0.6 M  | fast pipeline validation |
| small  | 6      | 6     | 384  | 256     | ~11 M   | serious single-GPU experiments |

\* character-level vocab; BPE (Phase 4) changes `vocab_size`.

Key quantities: `effective_batch = batch_size × gradient_accumulation_steps`;
VRAM ≈ weights + 2× optimizer state + activations (`B·T·T·H` dominates in
attention). See [configs/README.md](configs/README.md).

## 8. Development roadmap

| Phase | Deliverable | Docs |
|-------|-------------|------|
| 0 | Foundation: env, config, logging, seeds, diagnostics, tests | this README |
| 1 | Language modelling fundamentals (theory, no code) | docs/architecture.md |
| 2 | Data pipeline: clean, split, dedupe, batch, report stats | — |
| 3 | Character-level model: proof-of-concept LM | — |
| 4 | Own tokenizer: vocab → BPE, encode/decode, serialisation | docs/tokenizer.md |
| 5 | Embeddings (token + position) | — |
| 6 | Scaled dot-product causal self-attention from scratch | docs/attention.md |
| 7 | Multi-head attention | — |
| 8 | Feed-forward network (GELU) | — |
| 9 | LayerNorm (vs PyTorch, numerical test) | — |
| 10 | Residual connections | — |
| 11 | Transformer block | — |
| 12 | MYGPT complete model | docs/architecture.md |
| 13 | Weight initialisation, parameter counting | — |
| 14 | Training loop, LR schedule, early stopping, metrics | docs/training.md |
| 15 | Mixed precision (fp32/fp16/bf16) | — |
| 16 | Checkpoints + resume | — |
| 17 | Generation: greedy, temperature, top-k, top-p | docs/inference.md |
| 18 | Evaluation: perplexity, throughput, memory | docs/evaluation.md |
| 19 | Chat mode: conversation, prompt format | docs/chatbot.md |
| 20 | Streamlit chat UI | — |
| 21 | Profiling & performance engineering | — |
| 22 | KV cache for inference | — |
| 23 | Supervised instruction tuning (SFT, not RLHF) | — |
| 24 | RAG (external capability, separate from model) | — |
| 25 | Tool use / agent layer (separate from model) | — |

Each phase stops for confirmation after it is functional and tested.

## 9. Conventions & rules

- No magic: every important component is implemented visibly.
- No silent failures: invalid configs and devices fail with explicit errors.
- Reproducibility: seeds, recorded configs, checkpoints, dataset versions.
- Configuration driven: no hard-coded hyper-parameters.
- Everything tested (`python -m pytest`).

## 10. Known limitations (Phase 0)

- No data, tokenizer, model or training yet — by design, phases 1+.
- On this dev machine (CPU-only build) GPU tests are skipped; they run on the
  RTX 3070 box.
- Python 3.11+ required (2.14-era torch supports 3.12; all code is
  3.11/3.12-clean).

## 11. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `torch.cuda.is_available()` is False on the GPU box | torch build lacks CUDA: reinstall `pip install torch --index-url https://download.pytorch.org/whl/cu121`; verify with `scripts/diagnose.py` |
| `ConfigError: Unknown key ...` | your YAML has a typo; the message lists known keys |
| Tests fail after a config change | `configs/` files are validated; check `python -m pytest tests/test_config.py -q` |
| `ModuleNotFoundError: mygpt` | activate the venv and run from the repo root |
| OOM during training (later phases) | lower `batch_size` and/or `seq_len`, raise `gradient_accumulation_steps` |

## 12. License

MIT — educational use; built for understanding, not deployment of
misleadingly-capable small models.#   c h a t b o t - m i n i - t r a i n  
 