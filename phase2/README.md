# Phase 2 — Data Pipeline

Everything you need to *understand and run* this phase. This is a chapter
folder: nothing here gets overwritten by later phases (your rule).

## 1. What we are building

The data layer a language model stands on: raw `.txt` files in, ready-to-use
(token-ID streams + datasets) out — with **every transformation counted and
reported**. Nothing is silently modified (Rule: explicit preprocessing).

## 2. Why it exists

A model is only as good as its data stream, and training loops must be
reproducible. Phase 2 answers: *how does text become batches of
`[B, seq_len]` integer windows, with targets shifted by one?* — the exact
construction from Phase 1, now in code.

## 3. The pipeline (each step visible)

```
data/raw/*.txt
      │  load_documents()          reads *.txt, sorted, utf-8, explicit errors
      ▼
   raw documents
      │  clean_documents()         NFC → CRLF/CR→LF → strip control chars
      │                            (lowercase only if you ask; all counted)
      ▼
   clean documents
      │  deduplicate()             sha256 exact-duplicate removal (counted)
      ▼
   unique documents
      │  train_val_split()         seeded shuffle, deterministic
      ▼
   train docs │ val docs
      │
      ├─ build_vocab()             character vocab over train + val together
      │
      └─ documents_to_tokens()     long token-ID streams
      ▼
   SequenceDataset                 random-window batching
      ▼
   get_batch(B) -> x [B, L], y [B, L]   where y[b,i] == x[b,i+1]
```

## 4. The Phase 1 idea, in code

`SequenceDataset.get_batch` samples a random start `s`, then:

| window      | input `x = t[s : s+L]`   | target `y = t[s+1 : s+1+L]` |
|-------------|--------------------------|-----------------------------|
| tokens `s`  | predicts token `s+1`     | —                           |
| ...         | ...                      | ...                         |
| token `s+L-1` | predicts token `s+L`   | —                           |

So `y[b, i] == x[b, i+1]` for every `i` — the **shift-by-one** is the
whole training signal. The test suite asserts exactly this property.

## 5. How to run

```bash
# from the project root (with the venv active)

# 1) No data yet? Create the demo corpus (public-domain text), then process:
python phase2/run.py --sample

# 2) Or use your own text: drop .txt files into data/raw/ , then:
python phase2/run.py

# 3) Tune it:
python phase2/run.py --seq-len 64 --val-split 0.2 --lowercase

# 4) Drive it from a config (Rule 6):
python phase2/run.py --config configs/debug.yaml
```

Output is written to `data/processed/stats_phase2.json`.

## 6. Tests

```bash
python -m pytest phase2 -q          # this phase only (fast)
python -m pytest -q                 # whole project (Phase 0 + 2)
```

Coverage: reading (missing dir, empty dir, undecodable file), cleaning
(no-silent-change, CRLF/CR, control chars, lowercase counted, NFC, empty
docs dropped), dedup, deterministic split, vocab/tokens, dataset shapes,
**shift-by-one property**, `seq_len ≤ block_size` contract, tiny/empty
corpora, batch size 1, seeded reproducibility.

## 7. Expected output (with the demo corpus)

```
Cleaning report (character-level, explicit):
  documents in           : 1
  empty docs dropped     : 0
  docs NFC-normalised    : 0
  CR line-endings unified: 0
  control chars removed  : 0
  uppercase lowercased   : 0

Corpus statistics (character-level tokens):
  documents raw / after dedupe  : 1 / 1 (duplicates removed: 0)
  characters raw / clean        : 784 / 784
  tokens (chars) total          : 784
  vocabulary size               : 59
  training tokens / sequences   : 706 / 5
  validation tokens / sequences : 78 / 0
  ...

Shift-by-one demo (Phase 1 -> Phase 2):
  x (model input)   : ' alpha bet'
  y (shifted target): 'alpha beta!'
  x shape [1, 8]  y shape [1, 8]   y[i] == x[i+1] for every i: True
```

## 8. Common errors

| Error | Cause / fix |
|-------|-------------|
| `no .txt files found under data/raw'` | put text in `data/raw/` or run `--sample` |
| `configuration error: data.seq_len (N) cannot exceed model.block_size (M)` | make `seq_len ≤ block_size` in your config |
| `corpus too short for seq_len=N` | need at least `seq_len + 1` tokens of text |
| `cannot decode X as utf-8` | file isn't UTF-8; re-save as UTF-8 |

## 9. What to understand before Phase 3

1. Every number in the statistics JSON comes from one explicit line of code —
   find it (`CorpusStats` fields in `prepare_data.py`).
2. Why the vocabulary is built over **train + val combined** (a val token
   missing from the vocab would crash encoding).
3. Why `get_batch` starts are random: training draws a fresh window each
   step, so the model sees exponentially many sub-sequences from one corpus
   — this is how a modest dataset trains a context model.

Next: **Phase 3 — the character-level model** (embeddings + a tiny
Transformer trained on these windows). It will live in `phase3/`.