#!/usr/bin/env python
"""Phase 22 — demo: KV cache, benchmarked with and without.

Run:  python phase22/demo.py [--device auto]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase12.gpt import GPT, GPTConfig  # noqa: E402
from phase17.generation import generate  # noqa: E402
from phase22.kv_cache import KVGPT, benchmark_generation  # noqa: E402


def main() -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--embd", type=int, default=256)
    args = ap.parse_args()

    device = torch.device(resolve_device(args.device))
    set_seed(0)

    cfg = GPTConfig(vocab_size=128, block_size=256, n_layer=args.layers,
                    n_head=4, n_embd=args.embd, dropout=0.0, tie_weights=True)
    gpt = GPT(cfg).to(device).eval()
    kv = KVGPT.from_gpt(gpt, cfg).to(device).eval()

    print("=" * 64)
    print("KV CACHE — why it matters")
    print("=" * 64)
    print("  without cache: every generated token re-forwards the WHOLE")
    print("  sequence, recomputing K/V for every past token: O(T^2) per step,")
    print("  O(T^3) for a generation. With the cache: prefill the prompt,")
    print("  then each step computes K/V for ONE token and attends against")
    print("  the cached past: O(T) per step.")

    # 1) equality: cached == non-cached output
    prompt = torch.randint(0, cfg.vocab_size, (1, args.prompt_len), device=device)
    plain_ids, _ = generate(gpt, prompt, max_new_tokens=30, top_k=1)
    cached_ids, _ = kv.generate_cached(prompt, max_new_tokens=30, top_k=1)
    agree = int((plain_ids == cached_ids).sum())
    print(f"\n  cached == plain (top_k=1)      : {agree}/{plain_ids.size(1)} "
          f"positions agree (logits match ~1e-7; a near-tie may flip one)")
    # exact invariant: one decode step's logits == a full re-forward's last row
    tid = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
    with torch.no_grad():
        full = torch.cat([prompt, tid], dim=1)
        lp, _ = gpt(full)
        B, T = prompt.shape
        caches = kv._new_caches(B, device)
        x = kv.token_embedding(prompt) + kv.position_embedding(T, device)
        for b, c in zip(kv.blocks, caches):
            x = b.forward_cached(x, c, decode=False)
        win = min(T, kv.block_size - 1)
        pos = kv.position_embedding(win + 1, device)[-1:]
        h = kv.token_embedding(tid) + pos
        for b, c in zip(kv.blocks, caches):
            h = b.forward_cached(h, c, decode=True)
        lc = kv.lm_head(kv.ln_f(h))[:, -1, :]
    print(f"  decode logits vs full re-forward: max diff "
          f"{(lc - lp[:, -1, :]).abs().max().item():.2e}   (the exact invariant)")

    # 2) benchmark
    res = benchmark_generation(
        lambda p: kv.generate_cached(p, max_new_tokens=args.gen)[0],
        lambda p: generate(gpt, p, max_new_tokens=args.gen)[0],
        prompt, args.gen, device, trials=2)
    print(f"\n  {'':>10} {'tokens/sec':>12}")
    print(f"  {'without':>10} {res['plain_tps']:12,.0f}")
    print(f"  {'with cache':>10} {res['cached_tps']:12,.0f}")
    print(f"  speedup {res['speedup']:.2f}x  "
          f"(L={args.layers}, C={args.embd}, gen={args.gen})")
    print("\n  longer generations / bigger models -> larger speedup "
          "(decode is O(1) per step in length; recompute grows quadratically)")
    return 0


if __name__ == "__main__":
    sys.exit(main())