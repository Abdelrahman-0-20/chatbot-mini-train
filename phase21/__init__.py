# Phase 21 — Profiling & Performance Engineering (MYGPT).
#
# Rule 8: don't optimise before you MEASURE. This phase builds the
# instrumentation and reports the numbers:
#
#   forward pass     ms/iter, tokens/sec, peak GPU memory
#   generation       tokens/sec at several reply lengths
#   data loading     ms/batch (is the dataloader the bottleneck?)
#   op-level profile top time-consuming operators (torch.profiler)
#   cpu usage        process CPU% when psutil is available
#
# The demo ends with a bottleneck -> fix table. Each suggested fix has a
# phase: mixed precision (15 done), efficient batching/accum (14 done),
# torch.compile (here), efficient loading (here), KV cache (22).