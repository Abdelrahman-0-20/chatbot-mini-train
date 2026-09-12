# Phase 22 — KV Cache (MYGPT).
#
# WHY: in autoregressive generation every step re-forwards the WHOLE
# growing sequence. Attention re-computes K and V for every token at every
# step — tokens whose values never change (the past is the past). That is
# O(T^2) work per step total O(T^3) over a generation of length T.
#
# FIX: after the first full pass over the prompt (PREFILL), cache each
# layer's K and V. Each later step (DECODE) computes Q/K/V for just ONE new
# token, appends its K/V to the cache, and attends against the cached
# K/V. Cost per step becomes O(T) instead of O(T^2).
#
# The cached model mirrors the GPT hierarchy EXACTLY (same parameter names)
# so a normal Phase-12/14 checkpoint loads straight into it — and the
# prefill outputs are byte-identical to the non-cached model (tested).