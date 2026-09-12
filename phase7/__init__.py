# Phase 7 — Multi-Head Attention (MYGPT).
#
# Phase 6 gave us ONE attention mechanism — the weighted information
# exchange. Phase 7 asks: why run many of them in parallel?
#
#   * An attention head has head_dim = C/H channels to read the sequence.
#     With H heads the model can dedicate different subspaces to different
#     relationships (syntax, coreference, position, ...) instead of forcing
#     one mixing to explain everything.
#   * At init the heads are random, so they start as DIFFERENT readers;
#     gradient pressure then makes them specialize.
#   * Cost is roughly unchanged: H heads of D channels = C channels total.
#
# This folder implements BOTH the explicit per-head view (a list of heads
# that is trivially readable) and the fused vectorised view used in
# practice, plus a test that they are numerically identical.