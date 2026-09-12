"""MYGPT — external API key storage + the [yes/no/skip] startup prompt.

OPTIONAL external mode only. The hand-built model never needs this module;
it exists so YOU can optionally chat via OpenRouter from the same launcher.

The keys live in a JSON LIST (keys.json in the project root) — never in
code, never in chat:

    [
      {"provider": "openrouter", "name": "my main key", "key": "sk-or-v1-..."}
    ]

Public API
----------
load_keys(path=None)          -> list[dict]   ([] if missing/unreadable)
get_openrouter_key(keys)      -> dict|None    (first matching entry)
ask_have_key_prompt()         -> "yes"|"no"|"skip"
choose_key(keys)              -> dict|None    (interactive pick from the list)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEYS_FILE = ROOT / "keys.json"


def load_keys(path=None) -> list:
    """Read the key list from keys.json (missing file -> empty list)."""
    p = Path(path) if path else DEFAULT_KEYS_FILE
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[keys] could not parse {p}: {exc!r} (treating as empty)")
        return []
    if not isinstance(raw, list):
        print(f"[keys] {p} must contain a JSON LIST of keys (ignored)")
        return []
    return [k for k in raw if isinstance(k, dict) and k.get("key")]


def get_openrouter_key(keys: list) -> dict | None:
    """First entry with provider 'openrouter' (or any entry if unset)."""
    for k in keys:
        if k.get("provider") in (None, "", "openrouter"):
            return k
    return None


def ask_have_key_prompt() -> str:
    """The startup question. Returns 'yes' | 'no' | 'skip' (lowercase)."""
    while True:
        try:
            ans = input(
                "do you have an api key in the list? [yes / no / skip] > "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "skip"
        if ans in ("y", "yes"):
            return "yes"
        if ans in ("n", "no"):
            return "no"
        if ans in ("s", "skip", ""):
            return "skip"
        print("please answer: yes / no / skip")


def choose_key(keys: list) -> dict | None:
    """Let the user pick which key to use. None if list is empty/cancelled."""
    valid = [k for k in keys if k.get("key")]
    if not valid:
        print("[keys] your keys.json has no usable key yet.")
        print("       -> copy keys.example.json to keys.json and paste in")
        print("          your OpenRouter key (https://openrouter.ai/keys).")
        return None
    if len(valid) == 1:
        print(f"[keys] using: {valid[0].get('name', 'openrouter')}")
        return valid[0]
    print("[keys] several keys found:")
    for i, k in enumerate(valid, 1):
        print(f"  {i}. {k.get('name', k.get('provider', 'key'))}")
    try:
        choice = input(f"choose [1-{len(valid)}] or Enter to skip > ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not choice or not choice.isdigit():
        return None
    idx = int(choice) - 1
    if 0 <= idx < len(valid):
        return valid[idx]
    return None


def resolve_key(prompt: bool = True) -> dict | None:
    """One call for the launcher: run the startup prompt, and if the user
    says yes, return the chosen key; otherwise None (-> local model)."""
    if prompt:
        answer = ask_have_key_prompt()
    else:
        answer = "yes"
    if answer != "yes":
        return None
    return choose_key(load_keys())


if __name__ == "__main__":
    sys.exit(0)