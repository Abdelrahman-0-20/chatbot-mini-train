"""Phase 8 — activations for the MLP, implemented and compared.

Pure functions on tensors, exposed through a registry so `ModelConfig.
activation` ("gelu" | "gelu_tanh" | "relu") is just a string lookup.

GELU (exact):   x * Phi(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
GELU (tanh).    the original paper's approximation, within ~1e-3 of exact
ReLU:           max(0, x)          -- phase-3 comparison baseline
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GELU(nn.Module):
    """Exact GELU = x * Phi(x), written out with torch.erf.

    matches torch.nn.functional.gelu(x, approximate='none') exactly —
    the test file proves this numerically.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class GELUTanh(nn.Module):
    """GELU with the tanh approximation (Hendrycks & Gimpel, 2016):

    GELU_tanh(x) = 0.5x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0 + torch.tanh(math.sqrt(2.0 / math.pi)
                             * (x + 0.044715 * x ** 3))
        )


class ReLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


# Registry: the string names accepted by ModelConfig.activation.
ACTIVATIONS = {
    "gelu": GELU,
    "gelu_tanh": GELUTanh,
    "relu": ReLU,
}


def build_activation(name: str) -> nn.Module:
    if not isinstance(name, str):
        raise TypeError(f"activation name must be a string, got {type(name).__name__}")
    if name not in ACTIVATIONS:
        raise ValueError(
            f"unknown activation {name!r}; choose from {sorted(ACTIVATIONS)}"
        )
    return ACTIVATIONS[name]()