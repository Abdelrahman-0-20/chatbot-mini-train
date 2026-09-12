# Phase 12 — MYGPT, the complete GPT model (MYGPT).
#
# Phases 5-11 built every component. Phase 12 assembles THE MODEL:
#
#   token ids [B, T]
#     --> TokenEmbedding   +  PositionEmbedding      (phase5)
#     --> n_layer TransformerBlocks                  (phase11)
#     --> final LayerNorm                            (phase9)
#     --> LM head (Linear, optionally TIED to the token embeddings)
#     --> logits [B, T, V], loss vs shifted targets
#
# Complete = every config knob wired: vocab_size, block_size, n_layer,
# n_head, n_embd, dropout, mlp_expansion, activation, norm_first, norm_eps,
# tie_weights. Initialisation (GPT-2-style, normal(0, 0.02)) is in place so
# the model works; Phase 13 deep-dives WHY it is right.
#
# Phase 14 is next: the training loop that turns this architecture into a
# learner on your GPU.