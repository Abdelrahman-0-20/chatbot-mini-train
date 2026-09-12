# Phase 15 — Mixed Precision (MYGPT).
#
# GPU memory is precious and fp16/bf16 halves the activation/weight memory
# and often speeds up compute (tensor cores). The trap: fp16's *range*.
#
#   fp32 : 8 exponent bits  -> huge range, 24 mantissa bits
#   bf16 : 8 exponent bits  -> SAME range as fp32, only 8 mantissa bits
#          (native on RTX 30-series+; no extra machinery needed)
#   fp16 : 5 exponent bits  -> range collapses (largest ~65504, smallest
#          normal ~6e-5); activations/gradients CAN under/overflow
#
# bf16 keeps fp32's range (loss curve essentially unchanged) but rounds to
# 8 mantissa bits: safe to use with zero changes to the loop. fp16 needs a
# GradScaler: multiply the loss by a big scale S, backprop, then divide the
# true gradients back out BEFORE the optimizer sees them. If a scaled
# gradient overflows to inf, the step is skipped and S is reduced — a
# dynamic radiator that keeps numbers in fp16's tiny range.
#
# Rule from the brief: never enable an optimisation blindly. Phase 15
# provides the capability AND the benchmark so YOU can measure before
# trusting it.