#!/usr/bin/env python
"""Phase 19 — chat CLI: talk to MYGPT.

Usage (from the project root):
    python phase19/chat.py --checkpoint checkpoints/gptb18_last.pt
    python phase19/chat.py --checkpoint checkpoints/gptb18_last.pt \
        --system "You are a tiny alice chatbot." --temperature 0.8 --top-p 0.9
    type "exit" (or Ctrl+C) to quit.

The assistant reply is generated with Phase 17's sampler and stopped at the
first next-role marker (context-window management is Phase 19).
"""

from __future__ import annotations

import argparse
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
from phase16.checkpoint import load_checkpoint  # noqa: E402
from phase17.generation import generate  # noqa: E402
from phase19.conversation import Conversation  # noqa: E402
from phase19.prompt_format import ChatFormatter, default_markers  # noqa: E402

QUIT_WORDS = {"exit", "quit", "q", "bye"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with MYGPT.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--system", default="You are MYGPT, a tiny chatbot.")
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-context", type=int, default=None,
                   help="context window in tokens (default: model block_size)")
    p.add_argument("--repetition-penalty", type=float, default=1.0,
                   help=">1.0 pushes down tokens already generated (kills "
                        "'Hill Hill Hill' loops). 1.0 = off. Try 1.2-1.5.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(resolve_device(args.device))
    cfg = Config.from_yaml(args.config)

    # ---- data / vocab / model (validated phase-16 checkpoint) ----
    result = run_pipeline(config=cfg)
    stoi, itos = result.stoi, result.itos
    ckpt = load_checkpoint(args.checkpoint)
    arch = ckpt.get("config", {}).get("arch")
    if arch is None:
        print(">>> checkpoint has no architecture; retrain with the current "
              "phase14/train.py")
        return 2
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(ckpt["model_state"])

    # ---- chat glue: markers tailored to the vocab, context limit ----
    markers = default_markers(stoi)
    formatter = ChatFormatter(markers)
    max_context = args.max_context or model.block_size
    encode_len = lambda s: sum(1 for c in s if c in stoi)

    conv = Conversation(args.system, formatter, encode_len, max_context)

    print(f"MYGPT chat — {arch['n_layer']}L {arch['n_embd']}d, ctx={max_context}, "
          f"device={device}\n(markers: {markers['user'].strip()!r}) type 'exit' to quit")
    print("-" * 70)

    while True:
        try:
            raw = input("You     > ").strip()
        except EOFError:
            break
        if raw.lower() in QUIT_WORDS:
            break
        if not raw:
            continue

        conv.add_user(raw)
        prompt = conv.render()

        ids = torch.tensor([stoi[c] for c in prompt if c in stoi],
                           dtype=torch.long).unsqueeze(0).to(device)
        out, _ = generate(model, ids, max_new_tokens=args.max_new_tokens,
                          temperature=args.temperature, top_k=args.top_k,
                          top_p=args.top_p,
                          repetition_penalty=args.repetition_penalty)
        full = "".join(itos[i] for i in out[0].tolist())
        reply = full[len(prompt):]

        # stop at the next role marker if the model started writing one
        for m in (markers["user"], markers["system"], markers["assistant"]):
            if m and m in reply:
                reply = reply.split(m)[0]
                break
        reply = reply.strip()
        if not reply:
            reply = "(silence — model produced nothing after the prompt)"

        conv.add_assistant(reply)
        print(f"MYGPT   > {reply}")
        print("-" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())