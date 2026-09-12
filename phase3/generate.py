#!/usr/bin/env python
"""Phase 3 — generate text from a trained CharacterGPT checkpoint.

Usage:
    python phase3/generate.py --checkpoint checkpoints/phase3_char.pt \
        --prompt "The " --max-tokens 200 --temperature 1.0

Sampling (Phase 17 goes deep): logits/t -> softmax -> multinomial draw.
Temperature 1.0 = as trained; <1.0 more greedy; >1.0 more random.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from mygpt.repro import set_seed  # noqa: E402
from phase3.model import ModelConfig, CharacterGPT  # noqa: E402


def load_checkpoint(path: str) -> tuple:
    """Load a Phase 3 checkpoint -> (model, stoi, itos). Rebuilds the model
    from the stored architecture dict (config-driven, Rule 6)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    mc = ckpt["model_config"]
    model = CharacterGPT(ModelConfig(**mc))
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt["stoi"], ckpt["itos"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text with Phase 3 CharacterGPT.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default="The ")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0, help="reproducible sampling")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    model, stoi, itos = load_checkpoint(args.checkpoint)
    device = torch.device("cpu" if args.device == "cpu" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)

    # Encode the prompt with the SAME vocabulary it was trained on.
    prompt_ids = torch.tensor(
        [stoi[c] for c in args.prompt if c in stoi], dtype=torch.long
    ).unsqueeze(0).to(device)

    out = model.generate(prompt_ids, max_new_tokens=args.max_tokens,
                         temperature=args.temperature)
    text = "".join(itos[int(t)] for t in out[0].tolist())
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())