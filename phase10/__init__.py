# Phase 10 — Residual Connections (MYGPT).
#
#   y = x + sublayer(x)
#
# After attention (6-7), MLP (8), LayerNorm (9) we have every sublayer a
# transformer block needs — but NOT the glue that lets them stack 12, 100,
# or 1000 deep: the residual (skip) connection.
#
# Without residuals, a 12-block stack is a 12-fold chain of nonlinear
# functions. Each backward step multiplies gradients by the local
# derivative (df/dx); after L steps the gradient is scaled by a product of
# L terms — vanish (all < 1) or explode (all > 1) with depth. Training a
# deep plain stack is a lottery.
#
# With residuals:  y = x + f(x)  =>  dy/dx = I + df/dx. The identity term I
# means the gradient has a path through the whole stack that NEVER gets
# multiplied — it passes 1:1, no matter how deep (at init, when f is small,
# df/dx is small and the identity dominates). The network still has all its
# expressivity (f adds the learned deviation), but training is numerically
# sane. This phase MEASURES that difference.