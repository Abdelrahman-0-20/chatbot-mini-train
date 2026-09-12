# Phase 11 — The Transformer Block (MYGPT).
#
# Every component since Phase 5 has been a piece of ONE puzzle. Phase 11
# puts them together into the block that gets stacked n_layer times:
#
#        x ──► LN ──► MHA ──► (+)──► LN ──► MLP ──► (+)──► out
#             │                     │                    │
#             └───────── identity path (residuals) ───────┘
#
#   x : [B, T, C]
#   LN : LayerNorm from phase9   (pre-LN: normalise BEFORE the sublayer)
#   MHA: multi-head attention from phase7 (causal, phase6 math)
#   MLP: feed-forward from phase8 (GELU, expansion ratio)
#   (+) : residual connections from phase10
#
# Pre-LN vs post-LN: GPT-2 normalises the INPUT to each sublayer (pre-LN).
# We use pre-LN (norm_first="pre" in configs) because it is more stable to
# train; the roadmap's research comparisons can switch to post-LN later.