# Phase 9 — Layer Normalization (MYGPT).
#
# Deep stacks of layers drift: after attention + MLP the activations at
# layer L can have wild scales, and a layer's gradient then depends on the
# scale, which keeps changing — training becomes a chase. Normalisation
# re-centres and re-scales every token's vector so each layer sees a
# well-behaved input.
#
# LayerNorm (Ba et al., 2016), computed over the FEATURE axis (C),
# independently for every position:
#
#     mean    = E[x]                                    over C
#     var     = E[(x - mean)^2]                         over C (biased)
#     x_hat   = (x - mean) / sqrt(var + eps)
#     y       = x_hat * gamma + beta                    learnable affine
#
# If the affine were absent, normalisation would destroy information
# (two inputs differing only by scale become identical). gamma/beta are
# per-channel learnable, so the layer CAN represent any scale/shift the
# training finds useful — it starts as identity (gamma=1, beta=0) and
# learns from there.
#
# PyTorch has nn.LayerNorm. We implement it by hand so it is visible, and
# the test suite proves numerical equivalence (the brief's requirement).