#!/usr/bin/env python
"""MYGPT hardware diagnostic (Phase 0, Stage 0).

Usage:
    python scripts/diagnose.py [--device auto|cuda|cpu] [--config configs/tiny.yaml]

Reports: Python version, PyTorch version, CUDA availability, GPU name and
memory, the device MYGPT would use, and the resolved configuration.

Exit code 0 on success, 1 on any diagnostic failure.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

# Allow running this script directly from the repo root without installation.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.logging_utils import configure_logging, get_logger  # noqa: E402
from mygpt.repro import device_info, resolve_device  # noqa: E402

log = get_logger("diagnose")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MYGPT hardware diagnostic.")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to resolve and report (default: auto).",
    )
    p.add_argument(
        "--config",
        default=str(ROOT / "configs" / "tiny.yaml"),
        help="Config file to validate and report on.",
    )
    return p.parse_args()


def diagnose() -> int:
    args = parse_args()
    configure_logging(level="INFO")

    print("=" * 70)
    print("MYGPT - hardware & environment diagnostic")
    print("=" * 70)

    # --- Python / PyTorch -------------------------------------------------
    info = device_info(requested=args.device)
    print("\n[1] Software")
    print(f"  Python              : {info.python_version} ({platform.machine()})")
    print(f"  PyTorch             : {info.torch_version}")
    print(f"  PyTorch CUDA build  : {'yes (' + info.cuda_version + ')' if info.cuda_compiled else 'NO'}")

    # --- CUDA / GPU -------------------------------------------------------
    print("\n[2] CUDA / GPU")
    print(f"  CUDA available      : {info.cuda_available}")
    if info.cuda_compiled and info.cuda_available:
        print(f"  GPU name            : {info.device_name}")
        print(f"  VRAM total          : {info.gpu_mem_total_gb:.2f} GiB" if info.gpu_mem_total_gb else "  VRAM total          : unknown")
        print(f"  VRAM free           : {info.gpu_mem_free_gb:.2f} GiB" if info.gpu_mem_free_gb else "  VRAM free           : unknown")
        print(f"  cuDNN enabled       : {info.cudnn_enabled}")
    elif info.cuda_compiled:
        print("  (torch has CUDA support, but no CUDA device is reachable)")
    else:
        print("  (torch built WITHOUT CUDA — install the cu121 wheel for GPU training)")

    # --- Resolved device --------------------------------------------------
    print("\n[3] MYGPT device selection")
    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as exc:
        log.error("Could not resolve device: %s", exc)
        return 1
    print(f"  Requested           : {args.device}")
    print(f"  Resolved            : {device}  <- MYGPT will use this")
    if device == "cpu":
        print("  Hint: install the CUDA build of torch on your RTX 3070 box "
              "(see requirements.txt).")

    # --- Configuration ----------------------------------------------------
    print("\n[4] Configuration validation")
    try:
        cfg = Config.from_yaml(args.config)
    except ConfigError as exc:
        log.error("Config invalid: %s", exc)
        return 1
    print(f"  Config file         : {args.config}")
    print(f"  Valid               : yes")
    print()
    print(cfg.summary())

    # --- Quick tensor sanity ---------------------------------------------
    print("\n[5] Tensor sanity check")
    try:
        t = torch.tensor([1.0, 2.0, 3.0], device=device)
        t2 = (t * 2).sum().item()
        assert abs(t2 - 12.0) < 1e-6, f"unexpected result {t2}"
        print(f"  torch tensor on '{device}'      : OK  (sum([1,2,3]*2) = {t2})")
    except RuntimeError as exc:
        log.error("Tensor op on %s failed: %s", device, exc)
        return 1

    print("\n" + "=" * 70)
    print("Diagnostic PASSED")
    print("=" * 70)
    return 0


def main() -> None:
    sys.exit(diagnose())


if __name__ == "__main__":
    main()