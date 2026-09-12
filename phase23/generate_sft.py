#!/usr/bin/env python
"""Phase 23 — talk to your instruction-tuned (SFT) model.

Usage (from the project root):
    python phase23/generate_sft.py --checkpoint checkpoints/sft-hard49_last.pt \
        --instruction "What is 7 times 6?"
    python phase23/generate_sft.py --checkpoint checkpoints/sft-hard49_last.pt \
        --interactive
    type "exit" (or Ctrl+C) to quit.

The prompt is wrapped in the SAME Phase 23 format the model was fine-tuned on
(INSTRUCTION: / INPUT: / OUTPUT:), so the model sees exactly what it learned.
The reply is the continuation after the OUTPUT: marker, generated with the
Phase 17 sampler.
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
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase17.generation import generate  # noqa: E402
from phase23.data import format_prompt  # noqa: E402

QUIT_WORDS = {"exit", "quit", "q", "bye"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generative inference on an SFT model.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "sft_tiny.yaml"),
                   help="the config whose data_path matches the training corpus")
    p.add_argument("--instruction", default=None, help="one-shot instruction")
    p.add_argument("--input", default="", help="optional INPUT field for the instruction")
    p.add_argument("--interactive", action="store_true", help="chat loop")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.0,
                   help=">1.0 pushes down tokens already generated (kills "
                        "loops). 1.0 = off. Try 1.2-1.5.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def build_model(ckpt_path: str, stoi, cfg: Config, device):
    ckpt = load_checkpoint(ckpt_path)
    arch = ckpt.get("config", {}).get("arch")
    if arch is None:
        print(">>> checkpoint has no architecture; produce it with "
              "phase23/train_sft.py")
        raise SystemExit(2)
    if ckpt.get("config", {}).get("kind") != "sft":
        print(f"note: '{ckpt_path}' is not tagged kind=sft; it may be a "
              "pretrained checkpoint, in which case instruction-following "
              "behaviour is not expected.")
    if arch.get("vocab_size") != len(stoi):
        print(f">>> checkpoint vocab {arch.get('vocab_size')} != corpus vocab "
              f"{len(stoi)}; use a --config whose data_path matches the "
              "training corpus.")
        raise SystemExit(2)
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def reply(model, instruction: str, input_text: str, stoi, itos, device, args) -> str:
    prompt = format_prompt(instruction, input_text)
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        return "(instruction uses only characters outside the vocabulary)"
    prompt_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        out, _ = generate(
            model, prompt_ids, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
    full = "".join(itos[i] for i in out[0].tolist())
    return full[len(prompt):].strip() or "(silence — nothing after the prompt)"


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(resolve_device(args.device))
    cfg = Config.from_yaml(args.config)

    # vocab comes from the SAME corpus the SFT run used (like phase19/chat.py)
    try:
        result = run_pipeline(config=cfg)
    except Exception as exc:
        print(f"[data] {exc}\n>>> run  python phase2/run.py --sample")
        return 2
    stoi, itos = result.stoi, result.itos

    try:
        model, ckpt = build_model(args.checkpoint, stoi, cfg, device)
    except CheckpointError as exc:
        print(f">>> {exc}")
        return 2
    arch = ckpt["config"]["arch"]
    print(f"MYGPT-SFT ({arch['n_layer']}L {arch['n_embd']}d, device={device}) "
          f"— iteration {ckpt.get('iteration')}")

    if args.interactive or args.instruction is None:
        print("(format: INSTRUCTION: ... / INPUT: ... / OUTPUT: ...) "
              "type 'exit' to quit")
        print("-" * 70)
        while True:
            try:
                instruction = input("Instruction > ").strip()
            except EOFError:
                break
            if instruction.lower() in QUIT_WORDS:
                break
            if not instruction:
                continue
            input_text = input("Input       > ").strip()
            print(f"MYGPT-SFT   > {reply(model, instruction, input_text, stoi, itos, device, args)}")
            print("-" * 70)
        return 0

    print(f"IN : {args.instruction}")
    if args.input:
        print(f"IN : {args.input}")
    print(f"OUT: {reply(model, args.instruction, args.input, stoi, itos, device, args)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())