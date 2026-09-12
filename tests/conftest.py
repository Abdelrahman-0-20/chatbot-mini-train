"""Shared pytest fixtures for the MYGPT test suite."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """Repository root (parent of this tests/ directory)."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def sample_config_yaml(tmp_path: Path) -> Path:
    """A minimal but complete valid config file on disk."""
    p = tmp_path / "sample.yaml"
    p.write_text(
        """
description: "sample"
model:
  vocab_size: 256
  block_size: 64
  n_layer: 2
  n_head: 2
  n_embd: 64
data:
  seq_len: 64
training:
  batch_size: 4
  max_iters: 10
  eval_interval: 5
  warmup_iters: 2
""",
        encoding="utf-8",
    )
    return p