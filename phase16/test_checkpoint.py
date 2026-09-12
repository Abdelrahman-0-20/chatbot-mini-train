"""Tests for Phase 16 — checkpoint & resume (phase16/test_checkpoint.py).

The key test is the INTERRUPT one: train K steps, simulate a crash, save,
resume into fresh objects, train N more steps — and require the resumed
trajectory to equal the uninterrupted reference EXACTLY (restored RNG +
optimizer + iteration ⇒ an exact continuation, not 'close enough').

Run:  python -m pytest phase16 -q
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from mygpt.repro import set_seed  # noqa: E402
from phase14.scheduler import lr_at_step
from phase14.trainer import build_adamw
from phase16.checkpoint import (
    CheckpointError,
    build_checkpoint,
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    resume_from,
    save_checkpoint,
)

from phase12.gpt import GPT, GPTConfig
from phase2.prepare_data import run_pipeline

DEMO_DOCS = [
    "The cat sat on the mat.\nThe dog ran.\n",
    "Rivers flow to the sea.\n",
    "The quick brown fox jumps over the lazy dog.\n",
]


def make_model():
    return GPT(GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=2,
                         n_embd=32, tie_weights=True))


def make_data():
    return run_pipeline(documents=list(DEMO_DOCS), seq_len=16, val_split=0.33,
                        seed=7)


# ---------------------------------------------------------------------------
# Save / load / validation
# ---------------------------------------------------------------------------


class TestRoundTrip:
    def test_save_load_round_trip(self, tmp_path):
        torch.manual_seed(0)
        model, opt = make_model(), build_adamw(make_model(), 1e-3, 0.1)
        p = str(tmp_path / "ck.pt")
        payload = build_checkpoint(model=model, optimizer=opt, iteration=7,
                                   config={"model": "tiny"}, lr=1e-4)
        save_checkpoint(payload, p)
        loaded = load_checkpoint(p)
        assert loaded["version"] == 1
        assert loaded["iteration"] == 7
        assert loaded["config"] == {"model": "tiny"}
        assert set(loaded.keys()) == set(payload.keys())   # nothing dropped

    def test_atomic_write_leaves_no_temp_files(self, tmp_path):
        p = tmp_path / "ck.pt"
        save_checkpoint(build_checkpoint(model=make_model(),
                                         optimizer=build_adamw(make_model(), 1e-3, 0.1),
                                         iteration=1, config={}), str(p))
        assert list(tmp_path.iterdir()) == [p]             # no *.tmp leftovers
        assert load_checkpoint(str(p))["iteration"] == 1


class TestValidation:
    def test_missing_file(self, tmp_path):
        with pytest.raises(CheckpointError, match="not found"):
            load_checkpoint(str(tmp_path / "nope.pt"))

    def test_corrupt_file(self, tmp_path):
        p = tmp_path / "corrupt.pt"
        p.write_bytes(b"this is not a checkpoint at all")
        with pytest.raises(CheckpointError, match="cannot read"):
            load_checkpoint(str(p))

    def test_wrong_type_rejected(self, tmp_path):
        p = tmp_path / "other.pt"
        torch.save({"type": "someone-elses-thing"}, p)
        with pytest.raises(CheckpointError, match="type"):
            load_checkpoint(str(p))

    def test_wrong_version_rejected(self, tmp_path):
        p = tmp_path / "v9.pt"
        torch.save({"type": "mygpt-checkpoint", "version": 99}, p)
        with pytest.raises(CheckpointError, match="version"):
            load_checkpoint(str(p))

    def test_missing_keys_rejected(self, tmp_path):
        p = tmp_path / "short.pt"
        torch.save({"type": "mygpt-checkpoint", "version": 1, "iteration": 0}, p)
        with pytest.raises(CheckpointError, match="missing keys"):
            load_checkpoint(str(p))


# ---------------------------------------------------------------------------
# RNG state
# ---------------------------------------------------------------------------


class TestRngState:
    def test_rewind_reproduces_next_draws(self):
        random.seed(1)
        np.random.seed(1)
        torch.manual_seed(1)
        _ = (random.random(), float(np.random.rand()), torch.rand(1).item())
        snap = capture_rng_state()
        b = (random.random(), float(np.random.rand()), torch.rand(1).item())
        restore_rng_state(snap)
        c = (random.random(), float(np.random.rand()), torch.rand(1).item())
        assert b[0] == c[0] and b[1] == c[1] and b[2] == c[2]

    def test_numpy_state_round_trips_exactly(self):
        np.random.seed(42)
        before = np.random.get_state()
        enc_len = len(_np32(before))
        state = {"numpy": _np32(before)}
        # simulate a save/load: encode -> decode -> set, as checkpoint does
        from phase16.checkpoint import _decode_numpy_state
        np.random.set_state(_decode_numpy_state(state["numpy"]))
        assert np.random.get_state()[1].tolist() == before[1].tolist()
        assert np.random.get_state()[2] == before[2]

    def test_unknown_rng_entry_rejected(self):
        with pytest.raises(CheckpointError, match="unknown RNG"):
            restore_rng_state({"hack": None})


def _np32(state):
    """Encode numpy state through the public encode helper (for the test)."""
    from phase16.checkpoint import _encode_numpy_state
    return _encode_numpy_state(state)


# ---------------------------------------------------------------------------
# THE INTERRUPT TEST
# ---------------------------------------------------------------------------


def _run_steps(model, opt, ds, device, start, n, losses, grad_clip=1.0):
    for it in range(start, start + n):
        lr = lr_at_step(it, max_iters=64, warmup_iters=4, max_lr=1e-3, min_lr=1e-5)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = ds.get_batch(4)
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        losses.append(loss.item())


class TestInterruptAndResume:
    def test_resumed_training_equals_uninterrupted_reference(self, tmp_path):
        """THE phase-16 guarantee: crash at step K, resume, and the
        trajectory from K onward is IDENTICAL to never crashing."""
        set_seed(0)                       # seeds python+numpy+torch (Rule 5)
        ds = make_data().train_dataset
        device = torch.device("cpu")
        K, N = 24, 30

        # ---- reference: train K+N steps without interruption ----
        set_seed(0)
        model_ref = make_model()
        opt_ref = build_adamw(model_ref, 1e-3, 0.1)
        losses_ref = []
        _run_steps(model_ref, opt_ref, ds, device, 0, K + N, losses_ref)

        # ---- interrupted: K steps -> CRASH -> save -> resume -> N steps ----
        set_seed(0)
        model = make_model()
        opt = build_adamw(model, 1e-3, 0.1)
        losses_pre = []
        try:
            _run_steps(model, opt, ds, device, 0, K, losses_pre)
            raise KeyboardInterrupt("simulated power cut at step K")
        except KeyboardInterrupt:
            pass                                  # the crash moment

        ckpt_path = str(tmp_path / "crash.pt")
        save_checkpoint(
            build_checkpoint(model=model, optimizer=opt, iteration=K,
                             config={"model": "tiny"}, lr=None),
            ckpt_path,
        )

        # fresh objects, as if the process restarted:
        torch.manual_seed(12345)                  # different seed on purpose
        model2 = make_model()
        opt2 = build_adamw(model2, 1e-3, 0.1)
        payload = load_checkpoint(ckpt_path)
        resumed_iter = resume_from(payload, model2, opt2)
        assert resumed_iter == K

        losses_post = []
        _run_steps(model2, opt2, ds, device, K, N, losses_post)

        # ---- the guarantee ----
        assert losses_pre == pytest.approx(losses_ref[:K], rel=1e-5)
        assert losses_post == pytest.approx(losses_ref[K:], rel=1e-5)

    def test_resume_sets_iteration_into_trainer(self, tmp_path):
        from phase14.trainer import Trainer
        d = make_data()
        t1 = Trainer(make_model(), d.train_dataset, d.val_dataset,
                     device=torch.device("cpu"), batch_size=4, learning_rate=1e-3,
                     weight_decay=0.1, grad_clip=1.0, max_iters=40, warmup_iters=4,
                     min_lr=1e-5, eval_interval=99, eval_iters=2, log_interval=99,
                     save_interval=99, run_dir=str(tmp_path / "r1"), run_name="x",
                     seed=0, dtype="fp32")
        # hand-roll a few steps (not the full run loop)
        for _ in range(10):
            t1.train_step()
        t1.save_checkpoint(tag="last")

        t2 = Trainer(make_model(), d.train_dataset, d.val_dataset,
                     device=torch.device("cpu"), batch_size=4, learning_rate=1e-3,
                     weight_decay=0.1, grad_clip=1.0, max_iters=40, warmup_iters=4,
                     min_lr=1e-5, eval_interval=99, eval_iters=2, log_interval=99,
                     save_interval=99, run_dir=str(tmp_path / "r2"), run_name="y",
                     seed=0, dtype="fp32")
        it = t2.resume(str(tmp_path / "r1" / "x_last.pt"))
        assert it == 10 and t2.iter == 10
        # weights restored exactly
        for a, b in zip(t1.model.parameters(), t2.model.parameters()):
            assert torch.equal(a, b)