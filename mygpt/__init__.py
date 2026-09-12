# flake8: noqa
"""MYGPT — a GPT-style language model built from scratch with PyTorch.

Phase 0 provides the project foundation: configuration, logging,
reproducibility utilities and device awareness.

The package layout is intentionally modular — one package per concern:

    mygpt/        cross-cutting infrastructure (config, logging, seed, device)
    tokenizer/    own tokenizer (char-level first, then BPE)
    model/        transformer components and the GPT model itself
    training/     dataset, optimizer, scheduler, trainer, checkpoints
    inference/    autoregressive generation and sampling
    evaluation/   metrics (perplexity, tokens/sec, ...)
    chat/         conversation management and prompt formatting
    app/          Streamlit UI (later phase)
    scripts/      command-line entry points
    tests/        pytest suite
"""

__version__ = "0.1.0"

PROJECT_NAME = "MYGPT"