"""Tests for Phase 15 — mixed precision (phase15/test_mixed_precision.py).

Run:  python -m pytest phase15 -q
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from phase15.mixed_precision import (
    Precision,
    PrecisionContext,
    build_step,
    check_supported,
    dtype_spec,
    is_bf16_supported,
)

CPU = torch.device("cpu")


class TestDtypeSpec:
    def test_known_dtypes(self):
        for d in ("fp32", "fp16", "bf16"):
            spec = dtype_spec(d)
            assert spec["torch_dtype"] is not None

    def test_unknown_rejected(self):
        with pytest.raises(ValueError, match="dtype"):
            dtype_spec("fp64")

    def test_fp16_needs_scaler_bf16_does_not(self):
        assert dtype_spec("fp16")["needs_scaler"] is True
        assert dtype_spec("bf16")["needs_scaler"] is False
        assert dtype_spec("bf16")["cuda_required"] is True

    def test_bf16_support_is_a_bool(self):
        assert isinstance(is_bf16_supported(), bool)


class TestHardwareGating:
    def test_mixed_on_cpu_fails_loudly(self):
        with pytest.raises(RuntimeError, match="CUDA"):
            check_supported("fp16", CPU)
        with pytest.raises(RuntimeError, match="CUDA"):
            check_supported("bf16", CPU)

    def test_fp32_always_ok(self):
        check_supported("fp32", CPU)   # no exception

    def test_precision_resolve_on_cpu(self):
        Precision("fp32").resolve(CPU)                 # fine
        with pytest.raises(RuntimeError, match="CUDA"):
            Precision("bf16").resolve(CPU)

    def test_scaler_only_created_for_fp16(self):
        f16 = PrecisionContext(Precision("fp16"), CPU)  # bypass resolve (direct)
        f32 = PrecisionContext(Precision("fp32"), CPU)
        assert f16.scaler is not None
        assert f32.scaler is None


class ScalerMechanics:
    """GradScaler works on CPU tensors: pure scaling math + skip-on-nan."""

    def test_loss_is_scaled_then_gradients_unscaled(self):
        prec = PrecisionContext(Precision("fp16"), CPU)
        scalar = prec.scaler
        scale = float(scalar.get_scale())          # public API
        loss = torch.tensor([4.0])
        scaled = scalar.scale(loss)
        assert scaled.item() == 4.0 * scale
        # real loop: scale -> backward -> unscale restores true grads
        p = nn.Parameter(torch.tensor([1.0]))
        p.grad = None
        opt = torch.optim.SGD([p], lr=0.1)
        scaled2 = scalar.scale(loss)
        scaled2.backward()
        assert p.grad.item() == 4.0 * scale        # scaled grad stored
        scalar.unscale_(opt)
        assert p.grad.item() == 4.0                # true grad restored

    def test_overflow_skips_parameter_update(self):
        prec = PrecisionContext(Precision("fp16"), CPU)
        scalar = prec.scaler
        p = nn.Parameter(torch.tensor([1.0], requires_grad=True))
        opt = torch.optim.SGD([p], lr=1.0)
        before = p.item()
        loss = torch.tensor([float("inf")])             # poisoned gradient
        scalar.scale(loss).backward()
        scalar.step(opt)
        assert p.item() == before                        # update SKIPPED


class TestStepFunction:
    def _make(self, dim=8, seed=0):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        return net, opt

    def test_fp32_step_matches_manual_loop(self):
        """build_step('fp32') must equal the plain backward/clip/step."""
        net1, opt1 = self._make()
        net2, opt2 = self._make()
        prec = PrecisionContext(Precision("fp32"), CPU)
        step = build_step(opt1, prec, list(net1.parameters()), grad_clip=1.0)

        x = torch.randn(4, 8)
        y = torch.randint(0, 2, (4,))
        for _ in range(40):
            loss1 = nn.functional.cross_entropy(net1(x), y)
            opt1.zero_grad()
            ok = step(loss1)
            assert ok

            loss2 = nn.functional.cross_entropy(net2(x), y)
            opt2.zero_grad()
            loss2.backward()
            nn.utils.clip_grad_norm_(net2.parameters(), 1.0)
            opt2.step()

        for a, b in zip(net1.parameters(), net2.parameters()):
            assert torch.allclose(a, b, atol=1e-6)

    def test_fp32_learns(self):
        net, opt = self._make()
        prec = PrecisionContext(Precision("fp32"), CPU)
        step = build_step(opt, prec, list(net.parameters()), grad_clip=1.0)
        x = torch.randn(8, 8)
        y = torch.randint(0, 2, (8,))
        l0 = None
        for _ in range(60):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x), y)
            if l0 is None:
                l0 = loss.item()
            step(loss)
        assert nn.functional.cross_entropy(net(x), y).item() < l0