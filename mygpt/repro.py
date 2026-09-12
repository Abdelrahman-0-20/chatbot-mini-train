"""Reproducibility utilities (Engineering Rule 5).

Provides:
  * `set_seed()`      — deterministic RNG for Python, NumPy and PyTorch
                        (CPU + CUDA) plus PyTorch determinism hints;
  * `device_info()`   — human-readable description of the active device;
  * `get_device()`    — automatic device selection.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class DeviceInfo:
    """Snapshot of the compute environment for diagnostics."""
    device: str                 # 'cuda' | 'mps' | 'cpu'
    cuda_available: bool
    cuda_compiled: bool         # was torch built with CUDA support?
    device_name: str            # e.g. 'NVIDIA GeForce RTX 3070'
    cuda_version: Optional[str] # torch.version.cuda
    torch_version: str
    python_version: str
    gpu_mem_total_gb: Optional[float]   # VRAM in GiB, None on CPU
    gpu_mem_free_gb: Optional[float]
    cudnn_enabled: bool


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG used by the stack.

    Parameters
    ----------
    seed:
        Master seed (a positive int).
    deterministic:
        When True, also requests deterministic cuDNN behaviour and sets the
        CUBLAS benchmark off. Note: full determinism on GPUs is not always
        achievable (non-deterministic kernels); we enable the supported
        switches and document the residual nondeterminism honestly.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Python hash randomization makes set/dict iteration order non-reproducible
    # across process starts; pin it so tokenizer vocab iteration is stable.
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(mode=True, warn_only=True)


def cuda_available() -> bool:
    """True if torch was built with CUDA and a CUDA device is reachable."""
    return torch.cuda.is_available()


def resolve_device(requested: str = "auto") -> str:
    """Pick the best available device given the user's request.

    * 'auto' -> cuda if available, else mps (Apple), else cpu
    * 'cuda' -> raises RuntimeError if CUDA is unavailable (no silent fallback)
    * 'mps'  -> raises RuntimeError if MPS is unavailable
    * 'cpu'  -> cpu, always valid
    """
    requested = (requested or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable (no driver, or torch built "
                "without CUDA — use `pip install torch --index-url "
                "https://download.pytorch.org/whl/cu121`)."
            )
        return "cuda"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable on this machine.")
        return "mps"
    if requested == "cpu":
        return "cpu"
    raise ValueError(
        f"Unknown device {requested!r}; expected 'auto', 'cuda', 'mps' or 'cpu'."
    )


def get_device(requested: str = "auto") -> torch.device:
    """Return a torch.device for the resolved device."""
    return torch.device(resolve_device(requested))


def _gpu_mem_gb() -> tuple:
    """(total_gb, free_gb) of the current CUDA device, or (None, None)."""
    if not torch.cuda.is_available():
        return None, None
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        return total_b / (1024 ** 3), free_b / (1024 ** 3)
    except (RuntimeError, AssertionError):
        # mem_get_info is unsupported on some platforms (e.g. Mac MPS).
        return None, None


def device_info(requested: str = "auto") -> DeviceInfo:
    """Snapshot the compute environment (used by scripts/diagnose.py)."""
    device = resolve_device(requested)
    total_gb, free_gb = _gpu_mem_gb() if device == "cuda" else (None, None)
    name = (
        torch.cuda.get_device_name(0)
        if device == "cuda"
        else ("Apple Silicon (MPS)" if device == "mps" else "CPU")
    )
    return DeviceInfo(
        device=device,
        cuda_available=torch.cuda.is_available(),
        cuda_compiled=torch.version.cuda is not None,
        device_name=name,
        cuda_version=torch.version.cuda,
        torch_version=torch.__version__,
        python_version=__import__("platform").python_version(),
        gpu_mem_total_gb=total_gb,
        gpu_mem_free_gb=free_gb,
        cudnn_enabled=torch.backends.cudnn.enabled,
    )


def count_parameters(model: torch.nn.Module) -> int:
    """Total number of trainable scalar parameters in `model`.

    This is the definitive "how big is my model" number (Phase 13 goes
    deeper, splitting by module).
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_parameters(n: int) -> str:
    """Render an integer parameter count in a friendly way (1.20K, 3.40M, 7.00B)."""
    if n < 1_000:
        return str(n)
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    return f"{n / 1_000:.2f}K"