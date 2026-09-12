#!/usr/bin/env python
"""Phase 24 — build a RAG index from the corpus.

Usage (from the project root):
    python phase24/build_index.py --config configs/rag.yaml                 # lexical
    python phase24/build_index.py --config configs/rag.yaml --mode model ^
        --checkpoint checkpoints/sft/sft-hard49_last.pt --device cuda
    python phase24/build_index.py --config configs/rag.yaml --limit 5       # quick demo

Chunks every .txt under data/raw, embeds each chunk (lexical TF-IDF by
default — no model needed; or our own GPT's hidden states with --mode model),
and writes the index (chunks.json + vectors.npy + meta.json) to
rag.index_dir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import clean_documents, load_documents  # noqa: E402
from phase12.gpt import GPT, GPTConfig, count_parameters  # noqa: E402
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase24.chunking import stats  # noqa: E402
from phase24.retriever import build_index  # noqa: E402
from phase24.vector_store import VectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a RAG index (Phase 24).")
    p.add_argument("--config", default=str(ROOT / "configs" / "rag.yaml"))
    p.add_argument("--mode", default=None, choices=["lexical", "model"],
                   help="embedding method (overrides rag.embed_mode)")
    p.add_argument("--checkpoint", default=None,
                   help="required for --mode model: the model to embed with")
    p.add_argument("--data-path", default=None,
                   help="corpus dir (default: config data.data_path)")
    p.add_argument("--out-dir", default=None,
                   help="index dir (overrides rag.index_dir)")
    p.add_argument("--limit", type=int, default=None,
                   help="use only the first N documents (quick builds)")
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    if args.mode is not None:
        cfg.rag.embed_mode = args.mode
    if args.out_dir is not None:
        cfg.rag.index_dir = args.out_dir
    if args.seed is not None:
        cfg.training.seed = args.seed
    set_seed(cfg.training.seed)
    mode = cfg.rag.embed_mode

    # ---- corpus ----
    data_path = args.data_path or cfg.data.data_path
    try:
        documents = load_documents(data_path)
    except ConfigError as exc:
        print(f"[data] {exc}")
        return 2
    # source names in the SAME sorted order load_documents uses
    files = sorted(p for p in Path(data_path).rglob("*.txt") if p.is_file())
    sources = [f.name for f in files]
    if args.limit:
        documents = documents[: args.limit]
        sources = sources[: args.limit]
    cleaned, creport = clean_documents(documents)
    print(f"[rag] {len(documents)} docs -> {len(cleaned)} cleaned "
          f"({creport.n_docs_empty_dropped} empty dropped), mode={mode}")

    # ---- model mode: load the embedding checkpoint first ----
    model, model_path = None, None
    device = torch.device(resolve_device(args.device or cfg.training.device))
    if mode == "model":
        if not args.checkpoint:
            print(">>> --mode model needs --checkpoint <model.pt>")
            return 2
        try:
            payload = load_checkpoint(args.checkpoint)
        except CheckpointError as exc:
            print(f">>> cannot load checkpoint: {exc}")
            return 2
        arch = payload.get("config", {}).get("arch")
        if arch is None:
            print(">>> checkpoint has no architecture; retrain with the "
                  "current phase14/train.py")
            return 2
        model = GPT(GPTConfig(**arch)).to(device)
        model.load_state_dict(payload["model_state"])
        model_path = str(args.checkpoint)
        print(f"[rag] embedding model: {arch['n_layer']}L {arch['n_embd']}d "
              f"({count_parameters(model):,} params) on {device}")

    # ---- chunk + embed + store ----
    stoi = None
    if mode == "model":
        # the embedding model was trained on the corpus vocab; rebuild it
        # from the SAME cleaned corpus (identical to phase2.build_vocab)
        from phase2.prepare_data import build_vocab
        stoi, _ = build_vocab(cleaned)
    store, embedder, chunk_texts = build_index(
        cleaned, sources,
        chunk_size=cfg.rag.chunk_size,
        chunk_overlap=cfg.rag.chunk_overlap,
        min_chunk_chars=cfg.rag.min_chunk_chars,
        embed_mode=mode,
        model=model,
        stoi=stoi,
        device=str(device),
    )
    s = stats(chunk_texts)
    print(f"[rag] {embedder.describe()} | chunks: {s['n']} "
          f"(min {s['min']} / mean {s['mean']} / max {s['max']} chars) | "
          f"dim {store.dim}")

    # ---- persist ----
    VectorStore.wipe(cfg.rag.index_dir)
    store.save(cfg.rag.index_dir, extra_meta={
        "embed_mode": mode,
        "embedder": embedder.describe(),
        "chunk_size": cfg.rag.chunk_size,
        "chunk_overlap": cfg.rag.chunk_overlap,
        "n_documents": len(cleaned),
        "n_chunks": len(chunk_texts),
        "model_checkpoint": model_path,
        "seed": cfg.training.seed,
    })
    print(f"[rag] index saved to {cfg.rag.index_dir}/  (vectors.npz, "
          f"chunks.json, meta.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())