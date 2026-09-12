# Phase 6 — Self-Attention, from scratch (MYGPT).
#
# The critical stage. Attention is the ONLY place in a transformer where
# tokens exchange information, so we build it by hand and prove its
# properties with tests:
#
#   Q = XWq,  K = XWk,  V = XWv          (learned projections)
#   scores = QK^T / sqrt(d_k)            (scaled dot-product)
#   causal mask                          (no peeking at the future)
#   attention = softmax(scores)          (weights, rows sum to 1)
#   output = attention @ V               (weighted mix of values)
#
# Everything here is implemented visibly: a manual stable softmax, manual
# masking, manual scaling. PyTorch only provides matmul and autograd.
#
# Later phases refine the module (7: multi-head, 17: inference sampling,
# 22: KV cache). This phase is the mathematical core, dissected.