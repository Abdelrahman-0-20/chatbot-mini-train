#!/usr/bin/env python
"""MYGPT checkpoint migration (REAL fix for "type None" errors).

Your hard49 checkpoint was trained by an OLD phase14 trainer that did not
write the 'type'/'version' format stamp. The NEW loader (phase16) refuses
files without the stamp. The weights inside are real and complete -- this
script ONLY adds the missing format fields and re-saves. It never fabricates
or changes any weight.

Usage (from the project root, venv python):
    .venv\\Scripts\\python.exe migrate_checkpoint.py --in checkpoints\\hard49_last.pt
    # in-place by default; use --out to write a new file instead
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

CHECKPOINT_TYPE = "mygpt-checkpoint"
VERSION = 1
REQUIRED_KEYS = {"version", "type", "iteration", "model_state",
                 "optimizer_state", "config", "rng"}


def main() -> int:
    p = argparse.ArgumentParser(description="Stamp type/version into an old MYGPT checkpoint.")
    p.add_argument("--in", dest="src", required=True)
    p.add_argument("--out", dest="dst", default=None,
                   help="output path (default: overwrite in place)")
    p.add_argument("--backup", action="store_true",
                   help="keep a .bak of the original before overwriting")
    args = p.parse_args()

    src = Path(args.src)
    dst = Path(args.dst) if args.dst else src
    if not src.is_file():
        print(f"ERROR: {src} is not a file")
        return 2

    # Load with the NEW strict loader first: if it already passes, nothing to do.
    try:
        from phase16.checkpoint import load_checkpoint
        load_checkpoint(str(src))
        print(f"OK: {src} is already valid -- nothing to migrate.")
        return 0
    except Exception as exc:
        print(f"info: strict load failed as expected -> {exc}")

    # Load the raw payload (weights_only first; fall back if the old torch
    # format needs it -- the file is your own, produced by your own trainer).
    try:
        payload = torch.load(src, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(src, map_location="cpu")

    if not isinstance(payload, dict):
        print(f"ERROR: {src} does not contain a checkpoint dictionary")
        return 2

    missing = REQUIRED_KEYS - set(payload)
    real = {"iteration", "model_state", "optimizer_state", "config", "rng"}
    truly_missing = missing & real
    if truly_missing:
        print("ERROR: this is NOT an old-format MYGPT checkpoint -- it is "
              f"missing real data keys {sorted(truly_missing)}. Do not stamp; "
              "retrain instead.")
        return 2

    # Only the marker fields are missing -> safe to add them.
    if "type" not in payload:
        payload["type"] = CHECKPOINT_TYPE
    if "version" not in payload:
        payload["version"] = VERSION

    if args.backup and src == dst:
        bak = src.with_suffix(src.suffix + ".bak")
        shutil.copy2(src, bak)
        print(f"backed up original -> {bak}")

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)
    print(f"MIGRATED: type={payload.get('type')!r} version={payload.get('version')!r}")
    print(f"wrote: {dst}")

    # Verify with the strict loader.
    from phase16.checkpoint import load_checkpoint
    ok = load_checkpoint(str(dst))
    print(f"VERIFIED: strict loader accepts {dst} (iteration {ok['iteration']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())