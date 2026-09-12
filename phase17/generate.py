#!/usr/bin/env python
"""Phase 17 — CLI: generate text from MYGPT checkpoints (phase14+ format).

Usage (from the project root):
    python phase17/generate.py --checkpoint checkpoints/p17/gpt_last.pt --prompt "The "
    python phase17/generate.py --checkpoint ... --temperature 0.8 --top-k 40
    python phase17/generate.py --checkpoint ... --top-p 0.9 --max-new-tokens 300

The char vocabulary comes from the SAME phase-2 pipeline the model trained
on (deterministic), so the checkpoint doesn't need to carry stoi/itos.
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text with MYGPT.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--prompt", default="The ")
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(resolve_device(args.device))
    cfg = Config.from_yaml(args.config)

    # vocab from the phase-2 pipeline (same corpus -> same char vocab)
    result = run_pipeline(config=cfg)
    stoi, itos = result.stoi, result.itos

    # model ARCHITECTURE from the checkpoint itself (not the CLI config) —
    # the checkpoint knows exactly what it was trained with.
    ckpt = load_checkpoint(args.checkpoint)
    arch = ckpt.get("config", {}).get("arch")
    if arch is None:
        print("[checkpoint] no architecture in checkpoint; retrain with the "
              "current phase14 train.py (arch is stored since Phase 17).")
        return 2
    mcfg = GPTConfig(**arch)
    assert mcfg.vocab_size == len(stoi), (
        f"checkpoint vocab {mcfg.vocab_size} != corpus vocab {len(stoi)}"
    )
    model = GPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"loaded {mcfg.summary()} from {args.checkpoint}")

    prompt_chars = [c for c in args.prompt if c in stoi] or [next(iter(stoi))]
    prompt = torch.tensor([stoi[c] for c in prompt_chars],
                          dtype=torch.long).unsqueeze(0).to(device)

    out, meta = generate(
        model, prompt, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
    )
    text = "".join(itos[int(i)] for i in out[0].tolist())

    filters = (f"top_k={args.top_k}" if args.top_k else "") + (
        (", " if args.top_k and args.top_p else "") +
        (f"top_p={args.top_p}" if args.top_p else ""))
    print(f"settings: T={args.temperature} {filters} max_new={args.max_new_tokens}"
          f" {meta}")
    print("-" * 70)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())