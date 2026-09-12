"""Environment smoke tests: the Phase 0 stack imports and runs.

These keep the "does my foundation actually work" question answerable in
one pytest command, on CPU or GPU.
"""

from __future__ import annotations

import platform

import numpy as np
import pytest
import torch

from mygpt import __version__, PROJECT_NAME


def test_project_identity():
    assert PROJECT_NAME == "MYGPT"
    assert __version__


def test_python_version_is_supported():
    major, minor = platform.python_version_tuple()[:2]
    assert (int(major), int(minor)) >= (3, 11), "MYGPT requires Python 3.11+"


def test_torch_importable():
    assert torch.__version__


def test_numpy_importable():
    assert np.__version__


def test_torch_tensor_basic_ops_on_any_device():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.arange(6, dtype=torch.float32, device=dev).reshape(2, 3)
    y = x @ x.T
    assert y.shape == (2, 2)
    assert torch.isfinite(y).all()


def test_autograd_available():
    x = torch.tensor([2.0], requires_grad=True)
    y = torch.sigmoid(x).sum()
    y.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_device_string_is_coherent():
    # torch and our resolver must agree about whether CUDA is reachable
    from mygpt.repro import device_info

    info = device_info("auto")
    assert info.cuda_available == torch.cuda.is_available()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only smoke test")
def test_cuda_smoke():
    x = torch.randn(100, 100, device="cuda")
    assert x.device.type == "cuda"
    assert torch.cuda.get_device_name(0)