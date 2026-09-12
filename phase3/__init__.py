# Phase 3 — Character-Level Model (MYGPT).
#
# Chapter folder. Phase 3 is the first working proof-of-concept: a complete
# GPT-style character model built by hand — embeddings, causal self-attention,
# MLP, LayerNorm, blocks, training loop and generation.
#
# Every important component is implemented visibly with its math documented
# (no nn.MultiheadAttention, no nn.LayerNorm, no hidden magic). PyTorch
# provides only tensors, autograd and basic linear algebra.
#
# Later phases (5-13) deep-dive each component: theory, math, comparisons and
# production notes. This folder is the working whole.