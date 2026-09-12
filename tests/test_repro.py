"""Tests for reproducibility utilities (mygpt/repro.py)."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from mygpt.repro import (
    count_parameters,
    device_info,
    format_parameters,
    get_device,
    resolve_device,
    set_seed,
)


class TestSetSeed:
    def test_seed_controls_python_random(self):
        set_seed(42)
        a = [random.random() for _ in range(5)]
        set_seed(42)
        b = [random.random() for _ in range(5)]
        assert a == b

    def test_seed_controls_numpy(self):
        set_seed(7)
        a = np.random.rand(3)
        set_seed(7)
        b = np.random.rand(3)
        assert np.array_equal(a, b)

    def test_seed_controls_torch_cpu(self):
        set_seed(11)
        a = torch.rand(4).tolist()
        set_seed(11)
        b = torch.rand(4).tolist()
        assert a == b

    def test_seed_controls_torch_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        set_seed(3)
        a = torch.rand(4, device="cuda").tolist()
        set_seed(3)
        b = torch.rand(4, device="cuda").tolist()
        assert a == b

    def test_rejects_negative_seed(self):
        with pytest.raises(ValueError, match="seed"):
            set_seed(-1)

    def test_rejects_float_seed(self):
        with pytest.raises(ValueError, match="seed"):
            set_seed(1.5)


class TestDeviceResolution:
    def test_cpu_always_resolves(self):
        assert resolve_device("cpu") == "cpu"

    def test_auto_never_raises(self):
        assert resolve_device("auto") in {"cpu", "cuda", "mps"}

    def test_cuda_raises_when_unavailable(self):
        if torch.cuda.is_available():
            pytest.skip("CUDA present; cannot test the failure path")
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")

    def test_unknown_device_raises(self):
        with pytest.raises(ValueError, match="Unknown device"):
            resolve_device("quantum")

    def test_get_device_returns_torch_device(self):
        dev = get_device("cpu")
        assert isinstance(dev, torch.device)
        assert dev.type == "cpu"

    def test_no_silent_cuda_fallback(self):
        """A user that asks for CUDA and doesn't have it must get an error,
        not a silent CPU fallback (Rule 4)."""
        if torch.cuda.is_available():
            pytest.skip("CUDA present; cannot test the failure path")
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


class TestDeviceInfo:
    def test_info_shape(self):
        info = device_info("auto")
        assert info.device in {"cpu", "cuda", "mps"}
        assert info.torch_version  # non-empty
        assert info.cuda_available == torch.cuda.is_available()
        if info.device == "cuda":
            assert info.device_name
            assert info.gpu_mem_total_gb is not None


class TestCountParameters:
    def test_linear_layer_count(self):
        lin = torch.nn.Linear(10, 20)
        # weight 10*20 + bias 20 = 220
        assert count_parameters(lin) == 220

    def test_ignores_frozen(self):
        lin = torch.nn.Linear(10, 20)
        lin.bias.requires_grad_(False)
        assert count_parameters(lin) == 200

    def test_rejects_non_module(self):
        with pytest.raises(TypeError, match="Module"):
            count_parameters([1, 2, 3])


class TestFormatParameters:
    def test_small(self):
        assert format_parameters(500) == "500"

    def test_kilo(self):
        assert format_parameters(1_200) == "1.20K"

    def test_mega(self):
        assert format_parameters(3_400_000) == "3.40M"

    def test_billion_class(self):
        assert format_parameters(7_000_000_000) == "7.00B"