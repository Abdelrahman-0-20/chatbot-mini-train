# Phase 16 — Checkpoint & Resume

A checkpoint must be more than "some weights": to survive a crash (or to
compare runs) it must restore the COMPLETE training state.

## 1. What every checkpoint contains (build_checkpoint)

| field | meaning |
|---|---|
| `model_state` | weights (`state_dict`) |
| `optimizer_state` | Adam moments — otherwise resumed training behaves like a fresh optimizer |
| `iteration` | next step index (the LR schedule is a pure function of it) |
| `config` | architecture + run summary (Rule 6, Rule 5) |
| `tokenizer` | vocab info when training with one |
| `metrics` | metric-history summary |
| **`rng`** | python + numpy + torch (+cuda) states — THE subtle piece |

Why RNG: batches are drawn from the global random state. Restore it or a
resumed run silently trains on *different batches* than the uninterrupted
run would. The result: resumed ≠ continued; the checkpoints lie.

## 2. Robustness (the security section of the brief)

- **Atomic saves** — write to a temp file, `os.replace` onto the target:
  a crash mid-save can never leave a half-written checkpoint.
- **Validated loads** — version, type and required keys are checked;
  corrupt/malformed files raise a clear `CheckpointError` (tested with
  garbage bytes).
- **Safe loading** — `weights_only=True` is used everywhere. The numpy RNG
  state is *encoded into plain bytes* (the raw array isn't on the safe
  allowlist) instead of weakening the loader.

## 3. The interrupt test (the brief's gold requirement)

```
reference:  train K+N steps            (never interrupted)
interrupted: train K steps → KeyboardInterrupt → save
             → fresh objects → resume → train N steps

assert interrupted[:K]  == reference[:K]    ✓
assert interrupted[K:]  == reference[K:]    ✓   (to ~1e-5, exactly)
```

The resumed trajectory is **bit-continuous** with the reference — restore
of weights + optimizer + RNG makes it an exact continuation, not "close".

## 4. Wired in

```
from phase16.checkpoint import (
    build_checkpoint, save_checkpoint, load_checkpoint,
    capture_rng_state, restore_rng_state, resume_from,
)
Trainer.save_checkpoint / load_checkpoint / resume(path)   # upgraded format
python phase14/train.py --resume checkpoints/run_last.pt   # continue training
```

## 5. Tests (12)

- ✅ save/load round trip; atomic write leaves no temp files
- ✅ corrupt / wrong-type / wrong-version / missing-key → clear errors
- ✅ RNG rewind reproduces exact next draws (python, numpy, torch)
- ✅ **interrupt-and-resume == uninterrupted** (the big one)
- ✅ Trainer-level resume (iteration + weights restored)

*(The tests caught two real bugs: raw numpy arrays break the safe
loader — fixed by byte-encoding; and MT19937 keys are uint32 — rebuilding
them as uint64 overflowed. Both fixed at the root.)*

## 6. Run

```bash
python -m pytest phase16 -q
# resume a real run after Ctrl+C:
python phase14/train.py --config configs/tiny.yaml --device cuda --resume checkpoints/gpt-tiny_last.pt
```

## 7. Before Phase 17

1. Why must optimizer state (Adam moments) be saved too?
2. What silently happens if you resume WITHOUT restoring RNG state?
3. Why is `os.replace` an atomic operation?

Next: **Phase 17 — Generation & Sampling** (greedy, temperature, top-k,
top-p, EOS stopping — all the math by hand).