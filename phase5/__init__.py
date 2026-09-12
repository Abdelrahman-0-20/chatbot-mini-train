# Phase 5 — Embeddings (MYGPT).
#
# Chapter folder. Phase 5 answers the question every transformer education
# must answer before touching attention:
#
#     "Why can't I feed the token ids into the network directly?"
#
# Three ideas live here:
#   1. WHY raw integers are wrong as model input (false order, false
#      arithmetic, no similarity).
#   2. TokenEmbedding   — the table [V, C] that maps id -> dense vector.
#   3. PositionEmbedding — the table [block_size, C] that marks WHERE.
#   4. The hidden representation = token + position embedding.
#
# Phase 3 ships working copies; this phase is the deliberate deep-dive with
# theory, math, an experiment script and tests.