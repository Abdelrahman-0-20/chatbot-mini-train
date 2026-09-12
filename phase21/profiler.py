"""Phase 21 — profiling primitives, all measurable & testable.

Every function returns plain numbers/strings so a report (and the tests)
can consume them. CPU-safe: GPU-only bits return None / skip gracefully.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def sync(device: torch.device) -> None:
    """Block until GPU work is done, so wall-times are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_forward(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    *,
    device: torch.device,
    iters: int = 50,
    warmup: int = 5,
) -> Tuple[float, float, Optional[float]]:
    """(ms/forward, tokens/sec, peak_gpu_mb) for model(x) without targets."""
    x = torch.randint(0, model.vocab_size, (batch_size, seq_len),
                      device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        model(x)
    sync(device)
    t0 = time.time()
    for _ in range(iters):
        model(x)
    sync(device)
    elapsed = max(time.time() - t0, 1e-9)
    ms = 1000.0 * elapsed / iters
    tps = (iters * batch_size * seq_len) / elapsed
    peak = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda" else None)
    return ms, tps, peak


def measure_generation(
    model: nn.Module,
    prompt_len: int,
    n_new: int,
    *,
    device: torch.device,
    temperature: float = 0.8,
) -> Tuple[float, float]:
    """(total_ms, tokens/sec) for generating n_new tokens after a prompt."""
    prompt = torch.randint(0, model.vocab_size, (1, prompt_len), device=device)
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=n_new,
                             temperature=temperature)
    sync(device)
    elapsed = max(time.time() - t0, 1e-9)
    generated = int(out.size(1)) - prompt_len
    return 1000.0 * elapsed, generated / elapsed


def measure_data_loading(
    dataset, batch_size: int, iters: int = 50
) -> Tuple[float, float]:
    """(ms/batch, batches/sec) — is the dataloader the bottleneck?"""
    t0 = time.time()
    for _ in range(iters):
        dataset.get_batch(batch_size)
    elapsed = max(time.time() - t0, 1e-9)
    return 1000.0 * elapsed / iters, iters / elapsed


def profile_ops(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    *,
    device: torch.device,
    iters: int = 10,
    top: int = 8,
) -> str:
    """Top self-time operators (torch.profiler) as a printable table."""
    x = torch.randint(0, model.vocab_size, (batch_size, seq_len), device=device)
    activities = ([torch.profiler.ProfilerActivity.CUDA]
                  if device.type == "cuda" else
                  [torch.profiler.ProfilerActivity.CPU])
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(iters):
            model(x)
        sync(device)
    key = ("self_cuda_time_total" if device.type == "cuda"
           else "self_cpu_time_total")
    rows = prof.key_averages().table(sort_by=key, row_limit=top)
    return str(rows)


def cpu_percent() -> Optional[float]:
    """Process CPU% this instant, if psutil is available."""
    try:
        import psutil
        return float(psutil.Process().cpu_percent(interval=0.1))
    except Exception:
        return None


def gpu_name(device: torch.device) -> Optional[str]:
    return (torch.cuda.get_device_name(device) if device.type == "cuda"
            else None)


def make_bottleneck_table(
    forward_ms: float, fwd_tps: float, gen_tps: float, data_ms: float,
    peak_mb: Optional[float], device: torch.device,
) -> str:
    """A human bottleneck -> fix table (the deliverable of the phase)."""
    if forward_ms is not None and data_ms is not None:
        data_share = data_ms / max(forward_ms, 1e-9)
    else:
        data_share = 0.0
    lines = [
        "=" * 64,
        "PERFORMANCE PROFILE",
        "=" * 64,
        f"  forward pass      : {forward_ms:8.2f} ms/iter "
        f"({fwd_tps:9,.0f} tok/s)",
        f"  generation        : {gen_tps:9,.0f} tok/s "
        f"(recompute attention every step — Phase 22 fixes this)",
        f"  data loading      : {data_ms:8.2f} ms/batch "
        f"({data_share * 100:5.1f}% of a forward pass)",
        f"  peak GPU memory   : "
        f"{(f'{peak_mb:.0f} MB' if peak_mb is not None else 'n/a (CPU)')}",
    ]
    lines.append("-" * 64)
    lines.append("BOTTLENECK -> FIX")
    if gen_tps > 0 and gen_tps < fwd_tps * 0.25:
        lines.append("  1. generation is slow -> implement the KV cache (Phase 22)")
    if data_share > 0.3:
        lines.append("  2. data loading is hot -> pre-tokenize / cache batches "
                     "(Phase 21 data-loading fix)")
    lines.append("  3. try torch.compile(model) for a free forward-pass speedup "
                 "(Phase 21 compiled checkpoint)")
    lines.append("  4. mixed precision already active if bf16/fp16 (Phase 15)")
    return "\n".join(lines)