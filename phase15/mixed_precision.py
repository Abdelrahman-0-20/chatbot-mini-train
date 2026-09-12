"""Phase 15 — mixed-precision machinery, explained and usable.

dtypes:
    fp32 (default)  standard precision, always available
    bf16            fp32 RANGE + 8 mantissa bits; native on Ampere+ GPUs;
                    no scaler needed
    fp16            half precision with a SMALL EXPONENT range; requires a
                    GradScaler to avoid under/overflow

The step function `build_step(...)` returns a callable `step(loss)` that
runs backward + clip + optimizer.step() correctly for the chosen dtype:

    fp32/bf16:  loss.backward(); clip; step
    fp16:       scaler.scale(loss).backward()
                scaler.unscale_(optimizer)   # true grads for clipping
                clip; scaler.step(optimizer) # skip step if inf/nan
                scaler.update()              # adapt the scale S
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

DTYPES = ("fp32", "fp16", "bf16")


def is_bf16_supported() -> bool:
    """Ampere+ GPUs (e.g. your RTX 3070) and newer torch builds."""
    if not torch.cuda.is_available():
        return False
    return bool(torch.cuda.is_bf16_supported())


def dtype_spec(dtype: str) -> dict:
    """Validate a dtype string and return its spec table."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    return {
        "name": dtype,
        "torch_dtype": {"fp32": torch.float32, "fp16": torch.float16,
                        "bf16": torch.bfloat16}[dtype],
        "needs_scaler": dtype == "fp16",
        "cuda_required": dtype in ("fp16", "bf16"),
    }


def check_supported(dtype: str, device: torch.device) -> None:
    """Fail LOUDLY if the hardware can't do what you asked (Rule 4)."""
    spec = dtype_spec(dtype)
    if device.type != "cuda" and spec["cuda_required"]:
        raise RuntimeError(
            f"dtype={dtype} requires a CUDA GPU; this run is on {device.type}. "
            "Use dtype='fp32' for CPU runs (mixed precision is a GPU feature)."
        )
    if dtype == "bf16" and not is_bf16_supported():
        raise RuntimeError(
            "bf16 requested but this GPU doesn't support it natively; "
            "use fp16 (with its scaler) or fp32."
        )


@dataclass
class Precision:
    """Named config for one training run. Everything is explicit."""

    dtype: str = "fp32"
    initial_scale: float = 2.0 ** 16   # GradScaler start S (fp16 only)

    def __post_init__(self):
        self.spec = dtype_spec(self.dtype)

    def resolve(self, device: torch.device) -> "PrecisionContext":
        check_supported(self.dtype, device)
        return PrecisionContext(self, device)


@dataclass
class PrecisionContext:
    precision: Precision
    device: torch.device
    scaler: Optional["torch.cuda.amp.GradScaler"] = field(default=None)

    def __post_init__(self):
        if self.precision.spec["needs_scaler"]:
            self.scaler = _make_scaler(self.precision.initial_scale)

    @property
    def enabled(self) -> bool:
        return self.precision.dtype != "fp32"

    @property
    def torch_dtype(self) -> torch.dtype:
        return self.precision.spec["torch_dtype"]

    def autocast(self):
        """Context manager: run forward under autocast when mixed."""
        if not self.enabled:
            return _nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.torch_dtype)


def _make_scaler(initial_scale: float) -> "torch.cuda.amp.GradScaler":
    """GradScaler, newest constructor first (torch 2.3+); fall back to the
    deprecated module one on older torch. PUBLIC API only downstream."""
    try:
        return torch.amp.GradScaler("cuda", init_scale=initial_scale)
    except (AttributeError, TypeError, RuntimeError):
        return torch.cuda.amp.GradScaler(init_scale=initial_scale)


def build_step(
    optimizer: torch.optim.Optimizer,
    precision: PrecisionContext,
    params,
    grad_clip: float = 1.0,
) -> Callable[[torch.Tensor], bool]:
    """Return step(loss) -> True if NO overflow was detected this step.

    fp16: scale the loss, backprop, unscale for a TRUE clip, then
    scaler.step (which skips poisoned parameters) and scaler.update.
    Overflow is detected ONLY via the public API: after a found overflow
    the internal scale is multiplied by the backoff factor, so
    `scaler.get_scale()` visibly drops.

    fp32/bf16: plain backward -> clip -> step.
    """
    scaler = precision.scaler
    params = list(params)   # materialise ONCE: generators are single-use

    def step(loss: torch.Tensor) -> bool:
        if scaler is not None:
            scale_before = float(scaler.get_scale())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
            no_overflow = float(scaler.get_scale()) >= scale_before
            return no_overflow
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        return True

    return step


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False