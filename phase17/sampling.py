"""Phase 17 — sampling strategies, implemented by hand with the maths.

All functions operate on LOGITS [..., V] (before softmax) and return
probability tensors or token indices. The maths, per method:

GREEDY
    x' = argmax_k logits_k
    Deterministic: always picks the most-likely token. Fast, repetitive,
    and it can loop ("I am I am I am...").

TEMPERATURE
    p_k = softmax(logits_k / T),   T > 0
    - T = 1  : the model's own distribution
    - T -> 0 : p concentrates on the argmax -> greedy-ish
    - T -> inf: p -> uniform -> random letters
    Intuition: dividing logits by T widens/narrows the gaps between them
    BEFORE softmax; T<1 makes the gaps bigger (sharper), T>1 smaller
    (flatter).

TOP-K
    keep the k largest logits, set the rest to -inf (softmax -> 0), then
    renormalise over the survivors:
        p_k = softmax(logits_k) / sum_{j in topK} softmax(logits_j)
    A hard guarantee the sample comes only from k candidates. k=1 is
    greedy; k=V is pure sampling.

TOP-P (NUCLEUS)  (Holtzman et al., 2019)
    Sort probs descending, accumulate; find the SMALLEST prefix whose
    cumulative mass >= p; zero everything outside it; renormalise.
        S* = smallest set with  sum_{k in S*} p_k >= p
    Adapts the candidate count to the distribution: a peaked distribution
    keeps few tokens, a flat one keeps many — unlike fixed top-k.

REPETITION PENALTY (CTRL; see sampling.repetition_penalty_adjust)
    Tokens already present in the generated context get their logits
    pushed DOWN by a constant factor, so the sampler is less likely to
    repeat "Hill. Hill. Hill. Hill..." in a loop. p=1.0 disables it
    (the default); p>1 penalises, p<1 encourages.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Filters (on logits)
# ---------------------------------------------------------------------------


def top_k_mask(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Mask with -inf everywhere below the k-th largest logit."""
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"top-k must be a positive int, got {k!r}")
    if k >= logits.size(-1):
        return torch.zeros_like(logits)          # k >= V: no filtering
    threshold = torch.topk(logits, k, dim=-1).values[..., -1:]   # k-th biggest
    return torch.where(logits >= threshold, logits,
                       torch.full_like(logits, float("-inf")))


def top_p_mask(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus mask: -inf outside the smallest high-probability set that
    accumulates at least p of the probability mass."""
    if not 0.0 < p <= 1.0:
        raise ValueError(f"top-p must be in (0, 1], got {p!r}")
    if p >= 1.0:
        return torch.zeros_like(logits)

    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cumsum = sorted_probs.cumsum(dim=-1)
    # remove the candidate itself so the cumsum is the mass BEFORE it;
    # keep the first one that crosses p (standard nucleus cut).
    cut = cumsum - sorted_probs <= p
    # always keep at least one token: force the first to survive
    cut[..., 0] = True
    keep_idx = torch.full_like(sorted_idx, -1)
    keep_idx.scatter_(-1, sorted_idx, cut.to(sorted_idx.dtype))
    return torch.where(keep_idx == 1, torch.zeros_like(logits),
                       torch.full_like(logits, float("-inf")))


# ---------------------------------------------------------------------------
# Repetition penalty (CTRL-style)
# ---------------------------------------------------------------------------


def repetition_penalty_adjust(
    logits: torch.Tensor,
    past_ids: torch.Tensor,
    penalty: float = 1.0,
) -> torch.Tensor:
    """Push down logits of tokens that already appeared in `past_ids`.

    Standard repeated-token penalty (see the CTRL paper / HuggingFace):
    for every distinct token id in `past_ids`, scale its logit by
    `penalty` (for penalty > 1 this shrinks positive logits toward 0 and
    grows negative ones away from 0, i.e. the token is less likely).
    penalty == 1.0 is a no-op (default, disabled).

    logits [..., V]; past_ids is a 1-D or arbitrary long tensor of ids.
    Returns a NEW tensor; never mutates the input.
    """
    if penalty == 1.0 or past_ids.numel() == 0:
        return logits
    if not isinstance(penalty, float) or penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {penalty!r}")
    # distinct ids seen so far
    seen = torch.unique(past_ids.reshape(-1))
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., seen] = True
    adjusted = torch.where(
        logits < 0,
        logits * penalty,      # make negatives more negative
        logits / penalty,      # shrink positives toward 0
    )
    return torch.where(mask, adjusted, logits)


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    """Deterministic argmax. logits [..., V] -> ids [..., 1]."""
    return logits.argmax(dim=-1, keepdim=True)


def temperature_weights(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    return torch.softmax(logits / temperature, dim=-1)


def multinomial_sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    past_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The full sampler: optional top-k/top-p/repetition-penalty on LOGITS,
    temperature, then one multinomial draw. logits [..., V] -> ids [..., 1].

    Order matters (standard): mask with -inf FIRST (k/p filtering), THEN
    repetition penalty, THEN scale+softmax and draw.
    """
    z = logits
    if top_k is not None:
        z = z + top_k_mask(logits, top_k)
    if top_p is not None:
        z = z + top_p_mask(logits, top_p)
    if repetition_penalty != 1.0:
        if past_ids is None:
            raise ValueError("repetition_penalty != 1.0 requires past_ids")
        z = repetition_penalty_adjust(z, past_ids, repetition_penalty)
    probs = temperature_weights(z, temperature)
    # torch.multinomial supports at most 2 dims, so flatten the batch axes.
    flat = probs.flatten(0, -2)                    # [N, V]
    ids = torch.multinomial(flat, num_samples=1)   # [N, 1]
    return ids.reshape(*probs.shape[:-1], 1)       # [..., 1]


def expected_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> torch.Tensor:
    """The distribution the sampler would draw from (for tests/diagnostics)."""
    z = logits
    if top_k is not None:
        z = z + top_k_mask(logits, top_k)
    if top_p is not None:
        z = z + top_p_mask(logits, top_p)
    return temperature_weights(z, temperature)