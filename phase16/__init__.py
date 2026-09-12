# Phase 16 — Checkpoint & Resume (MYGPT).
#
# A checkpoint must be more than "some weights". To resume training after
# a crash (or to compare runs), it must restore the COMPLETE state:
#
#   model_state, optimizer_state, scheduler step, iteration,
#   configuration, tokenizer, RNG states (torch/numpy/random), metrics.
#
# The RNG states are the subtle piece: batches are sampled from the global
# random state, so without restoring them a resumed run draws DIFFERENT
# batches than the uninterrupted run would — silently different training.
#
# Robustness (security section of the brief):
#   * writes are ATOMIC (tmp file + os.replace) so a crash mid-save can't
#     leave a half-written checkpoint;
#   * loads validate the payload (version, type, required keys) and raise
#     a clear CheckpointError on anything malformed (no silent failures);
#   * resume restores exactly what was captured, or fails loudly.
#
# Phase 14's Trainer saves a simpler checkpoint; Phase 16 upgrades it to
# this complete format (same file layout: run_dir/<name>_{last|best}.pt).