#!/usr/bin/env python
"""MYGPT launcher — OPTIONAL external mode.

This is the program you START. On launch it asks:

    do you have an api key in the list? [yes / no / skip]

  yes  -> chat via OpenRouter (a real online LLM; needs your key in
          keys.json, see keys.example.json). Uses ONLY the stdlib.
  no   -> chat with YOUR hand-built MYGPT model (offline, free) —
          delegates to phase19/chat.py.
  skip -> same as no.

Your hand-built model is NEVER touched by external mode. This launcher
just gives you the choice in one command.

Usage:
    python chat_ext.py --checkpoint checkpoints\\hard49_last.pt --device cuda
    python chat_ext.py --checkpoint checkpoints\\hard49_last.pt \\
        --config configs\\small.yaml --external   (force external, no prompt)
    python chat_ext.py --checkpoint checkpoints\\hard49_last.pt \\
        --local                                 (force local, no prompt)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mygpt.external_keys import resolve_key  # noqa: E402
from mygpt.openrouter_client import (  # noqa: E402
    OpenRouterClient,
    OpenRouterError,
    interactive,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MYGPT launcher (external optional).")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default=str(ROOT / "configs" / "small.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--external", action="store_true",
                   help="force external mode (no startup question)")
    p.add_argument("--local", action="store_true",
                   help="force local MYGPT (no startup question)")
    p.add_argument("--model", default=None,
                   help="OpenRouter model id (default: openai/gpt-4o-mini)")
    return p.parse_args()


def run_local(args: argparse.Namespace) -> int:
    """Delegate to the hand-built phase19 chat (status preserved)."""
    if not args.checkpoint:
        print(">>> local mode needs --checkpoint (your trained MYGPT model)")
        return 2
    cmd = [
        sys.executable, str(ROOT / "phase19" / "chat.py"),
        "--checkpoint", args.checkpoint,
        "--config", args.config,
        "--device", args.device,
    ]
    return subprocess.call(cmd)


def run_external(args: argparse.Namespace, key: dict) -> int:
    """Chat via OpenRouter. Pure stdlib HTTP, isolated from the model code."""
    print("-" * 70)
    print("EXTERNAL mode — chatting with OpenRouter (NOT your hand-built "
          f"model).\nkey: {key.get('name', 'openrouter')} | "
          f"model: {args.model or 'openai/gpt-4o-mini'}")
    print("type 'exit' to quit")
    print("-" * 70)
    try:
        client = OpenRouterClient(
            key["key"], model=args.model or "openai/gpt-4o-mini",
            site_name="MYGPT",
        )
    except OpenRouterError as exc:
        print(f"[external] {exc}")
        return 2
    try:
        interactive(client)
    except OpenRouterError as exc:
        print(f"[external] {exc} (check your key / credits / internet)")
        return 2
    except KeyboardInterrupt:
        print()
    return 0


def main() -> int:
    args = parse_args()

    if args.external:
        key = resolve_key(prompt=False)
        if key is None:
            print(">>> external forced but no key found in keys.json")
            return 2
        return run_external(args, key)
    if args.local:
        return run_local(args)

    key = resolve_key(prompt=True)          # <-- the [yes / no / skip] question
    if key is not None:
        return run_external(args, key)
    return run_local(args)


if __name__ == "__main__":
    sys.exit(main())