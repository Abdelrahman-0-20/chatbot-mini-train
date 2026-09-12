#!/usr/bin/env python
"""Phase 25 — talk to the tool-using agent.

Loads a Phase-16 checkpoint (SFT or tools fine-tuned) and runs OUR agent
loop with OUR tools, fully local:
    MODEL in the loop  = the mygpt checkpoint (Phase 12 + 17 sampler)
    TOOLS in the loop  = calc / python sandbox / files / search (Phase 25)
    no external APIs anywhere.

Usage:
    python phase25/agent_cli.py --checkpoint checkpoints/tools/tools-hard49_last.pt \
        --config configs/tools_small.yaml --question "What is 17 times 9?"
    python phase25/agent_cli.py --checkpoint ... --config configs/tools_small.yaml \
        --interactive

Notes (honest limits, Rule 9): a model that was NOT trained on tool calls
(transcripts, see train_tools.py) will not emit valid TOOL: lines — the
agent then just answers with plain text. The python sandbox is a soft,
teaching-level jail: AST allow-list + subprocess timeout — NOT an OS
security boundary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import run_pipeline  # noqa: E402
from phase12.gpt import GPT, GPTConfig  # noqa: E402
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase25.agent import Agent, ModelCompleter, make_system_prompt  # noqa: E402
from phase25.tools import build_tools, describe_tools  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with the Phase-25 tool agent.")
    p.add_argument("--checkpoint", required=True,
                   help="phase-16 checkpoint (pretrained, SFT or tools)")
    p.add_argument("--config", default=str(ROOT / "configs" / "tools_small.yaml"))
    p.add_argument("--question", default=None, help="one-shot question")
    p.add_argument("--interactive", action="store_true",
                   help="keep asking until Ctrl-C / empty line")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.0,
                   help=">1.0 pushes down tokens already generated (kills "
                        "loops). 1.0 = off. Try 1.2-1.5.")
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--seed", type=int, default=2025)
    return p.parse_args()


def load_model(cfg: Config, checkpoint: str, vocab_size: int, device):
    try:
        payload = load_checkpoint(checkpoint)
    except CheckpointError as exc:
        raise ConfigError(f"cannot load checkpoint: {exc}") from exc
    arch = payload.get("config", {}).get("arch")
    if arch is None:
        raise ConfigError(
            f"checkpoint {checkpoint} has no architecture; retrain it with "
            "the current phase14/train.py first"
        )
    if arch.get("vocab_size") != vocab_size:
        raise ConfigError(
            f"checkpoint vocab {arch.get('vocab_size')} != corpus vocab "
            f"{vocab_size}: it was trained on a different corpus. Rebuild "
            "with THIS corpus before chatting."
        )
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(payload["model_state"])
    kind = payload.get("extra", {}).get("kind", "pretrain")
    print(f"[agent] checkpoint '{checkpoint}' (kind={kind}, "
          f"iter {payload.get('iteration')}) -> {arch['n_layer']}L "
          f"{arch['n_embd']}d, block {arch['block_size']}")
    return model


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    if args.max_new_tokens is not None:
        cfg.tools.max_new_tokens = args.max_new_tokens
    if args.max_steps is not None:
        cfg.tools.max_steps = args.max_steps

    set_seed(args.seed)
    device = torch.device(resolve_device(args.device or cfg.training.device))

    try:
        result = run_pipeline(config=cfg)
    except ConfigError as exc:
        print(f"[data] {exc}\n>>> run  python phase2/run.py --sample")
        return 2
    stoi, itos = result.stoi, result.itos
    print(f"[agent] corpus vocab: {len(stoi)} chars")

    model = load_model(cfg, args.checkpoint, len(stoi), device)
    tools = build_tools(cfg.tools)
    print(f"[agent] tools: {describe_tools(tools)}")

    completer = ModelCompleter(
        model, stoi, itos, device=str(device),
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        seed=args.seed, repetition_penalty=args.repetition_penalty,
    )
    agent = Agent(completer, tools, cfg.tools,
                  system_prompt=make_system_prompt(tools))

    def ask(question: str) -> None:
        print("-" * 72)
        outcome = agent.run(question)
        for step in outcome.steps:
            status = "ok " if step.ok else "ERR"
            print(f"  [{status}] {step.tool} {step.args!r}\n"
                  f"      RESULT: {step.result[:100]}")
        print(f"  ANSWER: {outcome.final_answer}")
        if not outcome.completed:
            print("  (turn ended: step limit reached)")

    if args.question:
        ask(args.question)
        return 0
    if not args.interactive:
        print(">>> pass --question '...' or --interactive")
        return 2

    print("MYGPT agent chat (Ctrl-C or empty line to exit).")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        ask(question)
    return 0


if __name__ == "__main__":
    sys.exit(main())