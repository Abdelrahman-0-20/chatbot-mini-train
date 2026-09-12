# Phase 4 — Your Own BPE Tokenizer

Character-level text is a fine *prototype*; real language models use
**sub-word tokenizers**. This phase builds yours from scratch.

## 1. What BPE is (and the math of merging)

Byte-Pair Encoding is a *compression algorithm* turned into a tokenizer:

1. **Base vocabulary** — every distinct character in the corpus, plus fixed
   special tokens (`<BOS> <EOS> <PAD> <UNK> <USER> <ASSISTANT> <SYSTEM>`).
2. **Learn merges** — repeatedly:
   - count adjacent token pairs across the corpus;
   - merge the most frequent pair into one new token:
     `('r','a') -> "ra"`;
   - stop when `vocab_size` reaches the target (or no pair repeats enough).
3. The ordered merge list **is** the model. Encoding = start from characters,
   then greedily apply the lowest-rank mergeable pair until none remain.
4. **Decoding** = concatenate each id's string — no information is ever lost
   by a merge itself, so `decode(encode(text)) == text` for any text whose
   characters are all in the training vocabulary.

## 2. Design decisions (and why)

| Choice | Reason |
|---|---|
| **Stream-level merges** (may span spaces) | The simplest formulation with an *exact* round-trip. GPT-2's byte-level/word-bounded variant is described in docs/tokenizer.md — same algorithm, different boundaries. |
| **Special tokens atomic** | They are never split or merged, so `<USER>` survives encoding/decoding verbatim. |
| **Unknown chars → `<UNK>`** | Out-of-vocabulary input degrades gracefully (and honestly: the round trip is then lossy, reported by tests). |
| **Deterministic** | Sorted base chars + tie-break on smallest ids → identical vocab/merges every run. |
| **`min_frequency` filter** | Pairs appearing fewer times are ignored — prevents noise merges on small data. |

## 3. Files

| File | Purpose |
|------|---------|
| `bpe.py` | `BPETokenizer`: `train()`, `encode()`, `decode()`, `save()`, `load()`, `n_merges`, `vocab_size` |
| `train_tokenizer.py` | CLI: clean corpus (Phase 2), train, save, demo round-trip |
| `test_phase4.py` | 21 tests: round-trip, specials, UNK, determinism, serialisation, edges |
| `README.md` | this file |

## 4. Run it

```bash
# train from the demo corpus and save artefacts
python phase4/train_tokenizer.py --vocab-size 200 --min-frequency 2

# train from your OWN corpus with a config-like target vocab
python phase4/train_tokenizer.py --data-dir data/raw --vocab-size 512

# tests
python -m pytest phase4 -q
```

Saved artefacts (in `checkpoints/tokenizer_bpe/` by default):
- `vocab.json` — token → id
- `merges.txt` — one compact JSON array `[tok_a, tok_b]` per line, in merge order
- `tokenizer.json` — metadata (type, special tokens, stats)

## 5. Expected output

```
BPE training report:
  base characters : 39     special tokens : 7
  merges learned  : 108    final vocabulary size : 154 (target 200)
  min merge frequency : 2

Demo sentence: 'The quick brown fox jumps over the lazy dog.'
  encoded : [111, 103, 96, 65, 26, 11]
  decoded : 'The quick brown fox jumps over the lazy dog.'
  tokens  : 6   (the same string, 44 chars)
  round-trip: decode(encode(text)) == text -> True
```

**44 characters → 6 tokens.** That compression is what lets a model see
longer histories without blowing up the sequence dimension.

## 6. Common errors

| Error | Cause / fix |
|-------|-------------|
| `target_vocab_size X too small` | must fit `chars + specials` (e.g. ≥ 46 for this corpus) |
| `id X is not in the vocabulary` | you decoded an id from a *different* tokenizer — don't mix tokenizers/models |
| `tokenizer not trained` | call `.train()` (or `.load()` a saved one) before `.encode()` |
| a char shows up as `<UNK>` | it wasn't in the training corpus — retrain on data that covers it (or accept UNK — it's the documented fallback) |

## 7. Before Phase 5 (embeddings)

1. Why does `decode(encode(text))` fail exactly at out-of-vocab chars?
2. What would change if merges were allowed to *touch* special tokens?
3. In what order are merges applied during `encode()` (and why does order matter)?

Next: **Phase 5 — embeddings** (what token ids become before the network sees
them, and why a raw integer can't be fed to a neural net).