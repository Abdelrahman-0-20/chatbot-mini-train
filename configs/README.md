# Configurations

Every MYGPT run is defined by one YAML file here. Nothing is hard-coded in
code (Engineering Rule 6).

| File          | Layers | Heads | Embedding | Context | Params (approx) | Use                                              |
|---------------|--------|-------|-----------|---------|------------------|--------------------------------------------------|
| `debug.yaml`  | 2      | 2     | 128       | 128     | ~0.4 M           | Correctness smoke tests, CI                     |
| `tiny.yaml`   | 4      | 4     | 128       | 128     | ~0.6 M           | Fast end-to-end pipeline validation (minutes)   |
| `small.yaml`  | 6      | 6     | 384       | 256     | ~11–12 M         | Serious single-GPU experiments on an RTX 3070    |

## Hardware strategy (RTX 3070, 8 GB VRAM)

Rules of thumb used when sizing configs:

1. **Weights are cheap, activations are not.** Model size ~
   `params × 4 bytes` (fp32). The real VRAM consumer is the activation
   memory of attention score matrices: `B × T × T × H × 4 bytes` per layer.
   The practical knob is `B × T`, not the param count.

2. **Total VRAM ≈ weights + optimizer state + activations + batch.**
   AdamW keeps 2 extra copies of every parameter (moment + variance):
   `weights × 3` in fp32, `weights × 4.5` with mixed precision
   (weights fp32 + fp16 copies). Budget for it up front.

3. **Never assume unlimited VRAM.** Start from `debug.yaml`, verify with
   `mygpt-diagnose`, then scale `T` → `n_embd` → `n_layer` in that order:
   `T` costs quadratically in attention memory, `n_embd` linearly,
   `n_layer` linearly.

4. **Mixed precision (Phase 15).** On the 3070, `bf16` is native and needs
   no loss scaler; `fp16` needs GradScaler. Both roughly halve activation
   memory and often 1.5–2× the throughput — but only *after* the fp32 run
   is verified correct (Rule 8: correct → benchmark → optimise).

5. **Effective batch = batch × accumulation.** On a small GPU, use a small
   `batch_size` with a larger `gradient_accumulation_steps` to reach the
   same effective batch without blowing VRAM.

## What to change per experiment

- Learning-rate schedule tuning: `learning_rate`, `warmup_iters`,
  `min_lr`, `max_iters`.
- Data: `data_path`, `seq_len`, `val_split`.
- Architecture sweeps (Phase 16): `n_layer`, `n_head`, `n_embd`,
  `block_size`, `activation`, `norm_first`, `tie_weights`.
- Optimizer/robustness: `weight_decay`, `beta1/beta2`, `grad_clip`,
  `dropout`, `dtype`, `seed`.

Everything is validated at load time — unknown keys and invalid values are
rejected with an explicit error (Rule 4).