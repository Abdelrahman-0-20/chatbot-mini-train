# Phase 14 — The Professional Training Loop (MYGPT).
#
# Phases 0-13 built the MODEL. Phase 14 builds the MACHINE that makes it
# learn: scheduler + optimizer discipline + validation + checkpoints +
# metrics, wired into a clean Trainer that runs on CPU or GPU.
#
#   scheduler.py   linear warmup -> cosine decay to min_lr (GPT-3 style)
#   trainer.py     Trainer: step/evaluate/run, grad-clip, early stop,
#                  checkpoints (basic round-trip; Phase 16 adds resume/RNG)
#   metrics.py     incremental CSV/JSON logger (experiment tracking v0)
#   train.py       the CLI: phase2 data -> phase12 GPT -> Trainer
#   test_training.py
#
# Phase 15 (mixed precision) and Phase 16 (full checkpoint/resume) build
# directly on this file.