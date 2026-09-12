"""Phase 16 — the checkpoint system: build, atomic save, validated load,
and full resume (weights + optimizer + scheduler step + RNG + config).

Public API:
    build_checkpoint(...)            -> payload dict
    save_checkpoint(payload, path)   -> Path   (atomic)
    load_checkpoint(path)            -> payload (validated, clear errors)
    capture_rng_state() / restore_rng_state(d)
    resume_from(payload, model, optimizer) -> iteration (state restored)
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

CHECKPOINT_TYPE = "mygpt-checkpoint"
VERSION = 1
REQUIRED_KEYS = {"version", "type", "iteration", "model_state",
                 "optimizer_state", "config", "rng"}


class CheckpointError(Exception):
    """Raised for any malformed / corrupt / unsupported checkpoint."""


# ---------------------------------------------------------------------------
# RNG state capture / restore
# ---------------------------------------------------------------------------


def _encode_numpy_state(state: tuple) -> dict:
    """np.random.get_state() -> JSON/torch-safe primitives.

    Raw numpy arrays are NOT allowed by torch.load(weights_only=True) —
    the SAFE loader — so the MT19937 key array is stored as raw bytes
    (plus its dtype) and rebuilt on restore. The dtype matters: MT19937
    keys are uint32, and rebuilding them wider (e.g. uint64) breaks
    set_state with an OverflowError.
    """
    rng_name, keys, pos, has_gauss, gauss = state
    return {
        "rng": rng_name,
        "keys_bytes": keys.tobytes(),
        "keys_dtype": str(keys.dtype),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "gauss": float(gauss),
    }


def _decode_numpy_state(d: dict) -> tuple:
    keys = np.frombuffer(d["keys_bytes"], dtype=np.dtype(d["keys_dtype"])).copy()
    return (d["rng"], keys, d["pos"], bool(d["has_gauss"]), d["gauss"])


def capture_rng_state() -> dict:
    """Snapshots of every RNG the stack uses (Rule 5: reproducibility).

    Every element is weights_only=True-safe: plain tuples/ints/floats/bytes
    or ByteTensors.
    """
    return {
        "python": random.getstate(),                  # tuple of ints: safe
        "numpy": _encode_numpy_state(np.random.get_state()),
        "torch": torch.get_rng_state(),               # ByteTensor: safe
        **({"torch_cuda": torch.cuda.get_rng_state_all()}
           if torch.cuda.is_available() else {}),
    }


def restore_rng_state(state: dict) -> None:
    missing = set(state) - {"python", "numpy", "torch", "torch_cuda"}
    if missing:
        raise CheckpointError(f"unknown RNG entries in checkpoint: {missing}")
    random.setstate(state["python"])
    np.random.set_state(_decode_numpy_state(state["numpy"]))
    torch.set_rng_state(state["torch"])
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise CheckpointError("checkpoint holds CUDA RNG state but this "
                                  "run has no CUDA")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# ---------------------------------------------------------------------------
# Build / save
# ---------------------------------------------------------------------------


def build_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    config: dict,
    tokenizer: Optional[dict] = None,
    metrics: Optional[dict] = None,
    lr: Optional[float] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Everything the trainer needs to resume, in ONE validated dict."""
    return {
        "version": VERSION,
        "type": CHECKPOINT_TYPE,
        "iteration": int(iteration),
        "lr": lr,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "tokenizer": tokenizer or {},
        "metrics": metrics or {},
        "rng": capture_rng_state(),
        "extra": extra or {},
    }


def save_checkpoint(payload: dict, path: str) -> Path:
    """Atomic write: save to a temp file, then atomically replace.

    A crash in the middle of save leaves the OLD checkpoint intact.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(out.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, out)          # atomic on POSIX and Windows
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out


# ---------------------------------------------------------------------------
# Load (validated)
# ---------------------------------------------------------------------------


def load_checkpoint(path: str) -> dict:
    """Load and VALIDATE a checkpoint. Clear errors, never silent."""
    p = Path(path)
    if not p.is_file():
        raise CheckpointError(f"checkpoint file not found: {p}")
    try:
        payload = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupt / truncated / wrong format
        raise CheckpointError(
            f"cannot read checkpoint {p}: {exc!r}. The file may be truncated "
            "or not a checkpoints/<run>_*.pt file."
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointError(f"checkpoint {p} is not a dictionary")
    if payload.get("type") != CHECKPOINT_TYPE:
        raise CheckpointError(
            f"checkpoint {p} has type {payload.get('type')!r}, expected "
            f"{CHECKPOINT_TYPE!r}"
        )
    if payload.get("version") != VERSION:
        raise CheckpointError(
            f"checkpoint {p} has version {payload.get('version')!r}, this "
            f"code requires {VERSION} (retrain or migrate)"
        )
    missing = REQUIRED_KEYS - set(payload)
    if missing:
        raise CheckpointError(f"checkpoint {p} is missing keys {missing}")
    return payload


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def resume_from(
    payload: dict, model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    """Restore model weights, optimizer state and EVERY RNG into the given
    objects. Returns the iteration to resume from (next step index)."""
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    restore_rng_state(payload["rng"])
    return int(payload["iteration"])


# ---------------------------------------------------------------------------
# Convenience: checkpoint + resume in two calls
# ---------------------------------------------------------------------------


def checkpoint_and_resume(
    *, model, optimizer, iteration, path, config, **kwargs
) -> int:
    """save, then immediately treat it as a fresh resume (used in tests)."""
    save_checkpoint(
        build_checkpoint(model=model, optimizer=optimizer, iteration=iteration,
                         config=config, **kwargs),
        path,
    )
    return resume_from(load_checkpoint(path), model, optimizer)