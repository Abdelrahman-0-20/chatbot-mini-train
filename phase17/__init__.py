# Phase 17 — Generation & Sampling (MYGPT).
#
# The model is trained; Phase 17 decides HOW it talks. Same loop as
# training's shift-by-one, in reverse:
#
#     prompt -> encode -> model -> logits [1, V]
#        -> sampling strategy -> next token id -> append -> repeat
#        (stop on <EOS> or max_new_tokens)
#
# Every sampling method is implemented here BY HAND (no external sampling
# library — the brief forbids hiding this behind a library):
#
#   greedy:      x = argmax_k logits_k                (deterministic)
#   temperature: p = softmax(logits / T)              T: sharpness dial
#   top-k:       zero out all but the k largest logits, then renormalise
#   top-p:       keep the SMALLEST set whose cumulative mass >= p (nucleus)
#
# Phase 22 (KV cache) makes this loop cheap; Phase 19/20 wrap it in chat.