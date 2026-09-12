# Phase 17 — Generation & Sampling

The trained model now *talks* — this phase decides HOW, with every method
implemented by hand (no external sampling library).

## 1. The loop

```
prompt → encode → model → logits [1, V] → sample → next id → append
        → repeat → stop on <EOS> or max_new_tokens
```
`phase17/generation.py::generate()` returns `(ids, meta)` where meta says
whether it stopped on EOS or the cap, and how many tokens were new.

## 2. The maths (all by hand in `sampling.py`)

| method | formula | when it's useful |
|---|---|---|
| greedy | `x' = argmaxₖ logitsₖ` | deterministic, fast, repetitive |
| temperature | `pₖ = softmax(logitsₖ/T)` — T→0 sharpens to greedy, T=1 is the model, T→∞ flattens to uniform | the "creativity" dial |
| **top-k** | keep the k largest logits (−inf the rest), renormalise | hard guarantee: only k candidates, k=1 ⇒ greedy |
| **top-p** (nucleus) | smallest set whose cumulative mass ≥ p, renormalise | adapts k to the distribution: peaked → few tokens, flat → many |
| EOS stop | sampled id == eos_id → stop (cap is a hard backstop) | ends the text naturally |

Order applied: **top-k, then top-p (on the survivors), then /T, then
softmax, then a multinomial draw**. Filters set −inf *before* the softmax,
which is equivalent to filtering after it — but cheaper.

## 3. Playing with the dials (my demo run)

```
low-T (0.2):  "...the wremshe last rson I ever speak to.'  The Cheshire Cat smiled, and slowly vanished unti"
T=1.3 top-p .9: "...g,' shthaid Alice, 'and of all the people in the world, I wonder which o"
top-k 5:      "...rseniast brerston I e ever speak to.'  The Cheshire Cat smiled, and slowly vanished until only"
```
Same trained checkpoint, three personalities. (Gibberish is expected: the
demo model is 1-3 min of training on 689 chars — Phase 18's evaluation
quantifies that honestly.)

## 4. The CLI (verified end-to-end this phase)

```bash
python phase17/generate.py --checkpoint checkpoints/p17/p17_last.pt \
    --prompt "The " --temperature 0.8 --top-k 40
python phase17/generate.py --checkpoint ... --top-p 0.9 --max-new-tokens 300
```
The checkpoint now **carries its own architecture** (`config["arch"]`), so
generation rebuilds the exact model that trained — no more config
mismatches (a real bug fixed this phase: the old CLI rebuilt with the
wrong config and crashed with a `state_dict` key error).

## 5. Tests (25)

- ✅ greedy == argmax, deterministic
- ✅ temperature: T=1 == softmax; low T concentrates on argmax; high T
  flattens; T=0 rejected; sums to 1
- ✅ top-k: exactly k survivors, survivors are the largest, k=1 ⇒ greedy
- ✅ top-p: mass never < p; smallest-set; *adaptive* (peaked vs flat);
  p=1 unchanged
- ✅ sampler: valid ids, seed-reproducible, top-k=1 deterministic
- ✅ loop: max-token cap, **EOS early-stop**, block-size crop, prompt
  shape enforcement, text wrapper

## 6. Before Phase 18

1. Why is temperature applied to *logits* and not to probabilities?
2. When would top-p give a longer/shorter candidate list than top-k=40?
3. If EOS never appears, what stops generation — and is that a bug or a
   feature?

Next: **Phase 18 — Evaluation** (validation loss, **perplexity = e^CE**,
tokens/sec, memory — the honest report card, not "intelligence").