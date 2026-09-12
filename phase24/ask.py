#!/usr/bin/env python
"""Phase 24 — ask a question against a RAG index + a model checkpoint.

Usage (from the project root):
    python phase24/ask.py --config configs/rag.yaml ^
        --checkpoint checkpoints/sft/sft-hard49_last.pt ^
        --question "What did Scrooge think of Christmas?"
    python phase24/ask.py --config configs/rag.yaml ^
        --checkpoint checkpoints/sft/sft-hard49_last.pt --interactive

Flow: retrieve top-k chunks from the index (rag.index_dir), inject them as
CONTEXT into a Phase-23-shaped prompt, and let the MODEL generate the
answer (Phase 17 sampler). Retrieval only informs the model — every answer
token is generated (RAG never replaces the model).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mygpt.config import Config  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import run_pipeline  # noqa: E402
from phase12.gpt import GPT, GPTConfig  # noqa: E402
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase24.embeddings import embedder_for_store  # noqa: E402
from phase24.retriever import RAGPipeline, RAGRetriever  # noqa: E402
from phase24.vector_store import VectorStore  # noqa: E402

QUIT_WORDS = {"exit", "quit", "q", "bye"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ask MYGPT-RAG a question (Phase 24).")
    p.add_argument("--config", default=str(ROOT / "configs" / "rag.yaml"))
    p.add_argument("--checkpoint", required=True,
                   help="the model used to answer (and, in model mode, to "
                        "embed the query)")
    p.add_argument("--index-dir", default=None,
                   help="the saved index (overrides rag.index_dir)")
    p.add_argument("--question", default=None, help="one-shot question")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k-sampling", type=int, default=40)
    p.add_argument("--repetition-penalty", type=float, default=1.0,
                   help=">1.0 pushes down tokens already generated (kills "
                        "loops). 1.0 = off. Try 1.2-1.5.")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    cfg = Config.from_yaml(args.config)
    device = torch.device(resolve_device(args.device))
    index_dir = args.index_dir or cfg.rag.index_dir

    # vocab from the SAME corpus (phase-19/23 convention)
    try:
        result = run_pipeline(config=cfg)
    except Exception as exc:
        print(f"[data] {exc}\n>>> run  python phase2/run.py --sample")
        return 2
    stoi, itos = result.stoi, result.itos

    # model (validated phase-16 checkpoint)
    try:
        ckpt = load_checkpoint(args.checkpoint)
    except CheckpointError as exc:
        print(f">>> {exc}")
        return 2
    arch = ckpt.get("config", {}).get("arch")
    if arch is None:
        print(">>> checkpoint has no architecture; retrain with the current "
              "phase14/train.py")
        return 2
    if arch.get("vocab_size") != len(stoi):
        print(f">>> checkpoint vocab {arch.get('vocab_size')} != corpus vocab "
              f"{len(stoi)}; use a --config whose data_path matches the "
              "training corpus.")
        return 2
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(ckpt["model_state"])

    # index + matching embedder
    store = VectorStore.load(index_dir)
    meta = {}
    meta_path = Path(index_dir) / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mode = meta.get("embed_mode", "lexical")
    if mode == "model" and meta.get("model_checkpoint") and \
            meta["model_checkpoint"] != args.checkpoint:
        print(f"note: index was embedded with '{meta['model_checkpoint']}', "
              f"you passed '{args.checkpoint}'; vectors may not match well.")
    embedder = embedder_for_store(store, mode, model=model, stoi=stoi,
                                  device=str(device))
    retriever = RAGRetriever(store, embedder)
    pipeline = RAGPipeline(
        retriever, model, stoi, itos, device=device,
        top_k=args.top_k or cfg.rag.top_k,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k_sampling=args.top_k_sampling,
        repetition_penalty=args.repetition_penalty,
    )
    print(f"MYGPT-RAG — index '{index_dir}' ({len(store)} chunks, "
          f"embed={mode}) | model {arch['n_layer']}L {arch['n_embd']}d | "
          f"ctx={arch['block_size']} | device={device}")

    def one(question: str) -> None:
        answer = pipeline.ask(question)
        print(answer.pretty())
        print("-" * 70)

    if args.interactive or args.question is None:
        print("(retrieves from the index; type 'exit' to quit)")
        print("-" * 70)
        while True:
            try:
                q = input("Question > ").strip()
            except EOFError:
                break
            if q.lower() in QUIT_WORDS or not q:
                continue
            one(q)
        return 0

    one(args.question)
    return 0


if __name__ == "__main__":
    sys.exit(main())