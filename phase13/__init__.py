# Phase 13 — Weight Initialization (MYGPT).
#
# Phase 12 used normal(0, 0.02) init without ceremony. Phase 13 is that
# ceremony — because bad init is not just "slow": it is dead on arrival.
#
#   * zeros       -> every output is zero, every gradient is zero: weights
#                    can never learn (symmetric / dead).
#   * too large   -> activations blow up exponentially with depth; logits
#                    hit inf/NaN (exploding).
#   * too small   -> signals vanish; the deepest layers learn ~nothing.
#   * just right  -> activation variance stays bounded through the whole
#                    stack, gradients flow (Phase 10's residual path).
#
# For a Linear layer y = Wx (fan_in inputs), if W ~ N(0, sigma^2):
#
#     Var(y) = fan_in * sigma^2 * Var(x)      (independence argument)
#
# Keeping Var(y) ~ Var(x) needs sigma ~ 1/sqrt(fan_in) -> that's Xavier/
# Kaiming. GPT-2 instead uses one SMALL constant sigma = 0.02 everywhere:
# variance shrinks a bit per layer, but residuals + LayerNorm keep the
# stack bounded and stable — simple and empirically solid.
#
# Everything here is measurable, and the demo measures it.