# Phase 18 — Evaluation (MYGPT).
#
# The honest report card. Two quantities answer "how well does it model
# text?":
#
#   cross-entropy CE - the mean log-loss (what training minimises)
#   perplexity  PPL  = exp(CE)
#
# INTUITION FOR PPL (never overclaim):
#   PPL = e^CE is "how many equally-likely choices per step does the model
#   feel like it's facing?". A fair coin has PPL=2; uniform over V tokens
#   has PPL=V; a PERFECT model has PPL -> 1.
#   PPL is NOT intelligence. It is a within-tokenizer, within-corpus
#   measure, and it rewards easy predictable corpora. It tells you "is my
#   training working", not "is my model smart".
#
# The evaluation computes PPL on the HELD-OUT validation split (never the
# training split) and compares against the random-model baseline PPL = V.