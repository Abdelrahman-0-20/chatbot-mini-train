"""Phase 17 — the autoregressive generation loop.

Algorithm (the brief):
    prompt --encode--> ids --model--> logits --sample--> next id
    append -> repeat -> stop on <EOS> or max_new_tokens

Returns the full sequence AND a small metadata dict, so the caller knows
whether it stopped on EOS or the cap.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from phase17 import sampling


def generate(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    eos_id: Optional[int] = None,
    repetition_penalty: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """Autoregressive generation.

    Parameters
    ----------
    prompt_ids:  [B, T] longs.
    top_k / top_p:  optional filters (None = off). Passing both applies
        top-k FIRST, then top-p on the survivors (standard order).
    eos_id:      if sampled, generation stops (excluding the EOS token
        itself from the returned text).
    repetition_penalty:  >1.0 pushes down tokens already generated (kills
        "Hill. Hill. Hill." loops). 1.0 = off. Trades a little variety
        for much less cycling.

    Returns
    -------
    (ids [B, T + n], meta) with meta = {"n_new", "stopped_eos"}.
    """
    if prompt_ids.dim() != 2:
        raise ValueError(f"prompt_ids must be [B, T], got {tuple(prompt_ids.shape)}")
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be a positive int")
    block_size = model.block_size

    model.eval()
    ids = prompt_ids
    stopped_eos = False
    n_new = 0
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # never feed more context than block_size (crop the OLDEST)
            ctx = ids if ids.size(1) <= block_size else ids[:, -block_size:]
            logits, _ = model(ctx)                        # [B, T, V]
            next_id = sampling.multinomial_sample(
                logits[:, -1, :], temperature, top_k, top_p,
                repetition_penalty, ids)                 # [B, 1]
            ids = torch.cat([ids, next_id], dim=1)
            n_new += 1
            if eos_id is not None and bool((next_id == eos_id).any()):
                stopped_eos = True
                break
    return ids, {"n_new": n_new, "stopped_eos": stopped_eos,
                 "truncated": ids.size(1) > block_size}


def generate_text(
    model: nn.Module,
    encode, decode,
    prompt: str,
    *,
    max_new_tokens: int = 120,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    eos_id: Optional[int] = None,
    repetition_penalty: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Convenience wrapper: str in, str out.

    encode(s) -> list[int], decode(ids) -> str  (your tokenizer's API).
    """
    ids = torch.tensor(encode(prompt), dtype=torch.long).unsqueeze(0).to(device)
    out, _ = generate(model, ids, max_new_tokens, temperature, top_k, top_p,
                      eos_id, repetition_penalty)
    return decode(out[0].tolist())