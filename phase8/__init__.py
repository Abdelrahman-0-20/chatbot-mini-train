# Phase 8 — Feed-Forward Network (MYGPT).
#
# After attention mixes information ACROSS positions (Phase 6/7), the block
# needs a second, independent transformation: an MLP applied to EVERY
# position separately.
#
#   x [B, T, C]
#      -> Linear(C, C*r)   expand channels by the expansion ratio r
#      -> activation       non-linearity (GELU by default, ReLU optional)
#      -> Linear(C*r, C)   squeeze back to C
#      -> dropout
#      -> x [B, T, C]
#
# Key files:
#   activations.py  -- GELU (exact), GELU tanh-approx, ReLU + a registry
#   feed_forward.py -- the module, with a parameter-count calculator
#   demo.py         -- numbers: shapes, params formula, activation curves
#   test_feed_forward.py
#
# Later phases: 10 (residuals) and 11 (the full Block) place this MLP
# inside the residual network. 12 assembles everything.