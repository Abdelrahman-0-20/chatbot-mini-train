"""Phase 20 — engine: the streamlit-FREE core the UI calls.

Everything here is unit-testable without streamlit installed: loading a
checkpoint (phase 16 format), building the prompt (phase 19 formatter),
and a TOKEN-BY-TOKEN streaming generator (phase 17 sampler) so the UI can
typewriter the reply live.
"""

from __future__ import annotations

import time
from typing import Dict, Iterator, List, Optional, Tuple

import torch

from mygpt.config import Config  # noqa: E402
from mygpt.repro import resolve_device  # noqa: E402
from phase2.prepare_data import run_pipeline  # noqa: E402
from phase12.gpt import GPT, GPTConfig  # noqa: E402
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase17.sampling import multinomial_sample  # noqa: E402
from phase19.prompt_format import ChatFormatter, default_markers  # noqa: E402


class EngineError(Exception):
    pass


def load_mygpt(checkpoint_path: str, config_path: str) -> dict:
    """Load checkpoint + corpus vocab + prompt markers into one bundle.

    Raises EngineError with a clear message on any mismatch (Rule 4).
    """
    try:
        ckpt = load_checkpoint(checkpoint_path)
    except CheckpointError as exc:
        raise EngineError(f"checkpoint problem: {exc}") from exc

    arch = ckpt.get("config", {}).get("arch")
    if arch is None:
        raise EngineError(
            "checkpoint has no architecture; retrain with the current "
            "phase14/train.py (arch is stored since Phase 17)."
        )

    cfg = Config.from_yaml(config_path)
    result = run_pipeline(config=cfg)
    stoi, itos = result.stoi, result.itos
    if arch["vocab_size"] != len(stoi):
        raise EngineError(
            f"checkpoint vocab {arch['vocab_size']} != corpus vocab "
            f"{len(stoi)} — train and chat on the SAME data/raw corpus."
        )

    device = torch.device(resolve_device(cfg.training.device))
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return {
        "model": model,
        "stoi": stoi,
        "itos": itos,
        "markers": default_markers(stoi),
        "block_size": int(arch["block_size"]),
        "device": device,
    }


def count_tokens(text: str, stoi: Dict[str, int]) -> int:
    """Char-level token count (chars that are in the vocab)."""
    return sum(1 for c in text if c in stoi)


def encode_prompt(text: str, stoi: Dict[str, int], device: torch.device
                  ) -> torch.Tensor:
    """[1, T] long ids for every in-vocab char of `text`."""
    ids = [stoi[c] for c in text if c in stoi]
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def format_messages(
    messages: List[Tuple[str, str]], system_prompt: str, markers: dict
) -> str:
    """Render system + transcript via the phase-19 formatter."""
    fmt = ChatFormatter(markers)
    return fmt.render([("system", system_prompt)] + list(messages))


def trim_at_markers(text: str, markers: dict) -> str:
    """Cut an assistant reply at the first next-role marker, if any."""
    for m in (markers["user"], markers["system"], markers["assistant"]):
        if m and m in text:
            return text.split(m)[0]
    return text


def stream_generate(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    itos: Dict[int, str],
    *,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: Optional[int] = None,
    top_p: Optional[float] = 0.9,
) -> Iterator[str]:
    """Yield one decoded token at a time (typewriter streaming).

    Autoregressive loop: forward -> sample -> append -> yield. The caller
    may also measure wall time to report tokens/sec.
    """
    block_size = model.block_size
    ids = prompt_ids
    for _ in range(int(max_new_tokens)):
        ctx = ids if ids.size(1) <= block_size else ids[:, -block_size:]
        logits, _ = model(ctx)
        nxt = multinomial_sample(logits[:, -1, :], temperature, top_k, top_p)
        ids = torch.cat([ids, nxt], dim=1)
        yield itos[int(nxt[0, 0])]


def measure_generation_speed(stream: Iterator[str]) -> Tuple[str, int, float]:
    """Consume a token stream; return (full_text, n_tokens, tokens_per_sec)."""
    parts: List[str] = []
    t0 = time.time()
    for tok in stream:
        parts.append(tok)
    elapsed = max(time.time() - t0, 1e-9)
    text = "".join(parts)
    return text, len(parts), len(parts) / elapsed