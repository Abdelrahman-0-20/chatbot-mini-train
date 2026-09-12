#!/usr/bin/env python
"""Phase 4 — train your own BPE tokenizer on the Phase 2 corpus.

Usage (from the project root):
    python phase4/train_tokenizer.py --vocab-size 512 --min-frequency 2
    python phase4/train_tokenizer.py --data-dir data/raw --per-corpus-vocab 256
    python phase4/train_tokenizer.py --out checkpoints/tokenizer_bpe

Saves:  <out>/vocab.json, <out>/merges.txt, <out>/tokenizer.json
Then demonstrates encode/decode and the round-trip property.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mygpt.config import ConfigError  # noqa: E402
from phase2.prepare_data import clean_documents, load_documents  # noqa: E402
from phase4.bpe import BPETokenizer  # noqa: E402

DEMO_SENTENCE = "The quick brown fox jumps over the lazy dog."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Phase 4 BPE tokenizer.")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--vocab-size", type=int, default=512,
                   help="target vocabulary size (specials + chars + merges)")
    p.add_argument("--min-frequency", type=int, default=2,
                   help="ignore pairs occurring fewer times than this")
    p.add_argument("--out", default="checkpoints/tokenizer_bpe",
                   help="output directory for the tokenizer artefacts")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # 1) Clean the corpus exactly like Phase 2 does (explicit, counted).
    try:
        raw = load_documents(args.data_dir, allow_empty=True)
    except ConfigError as exc:
        print(f"[data] {exc}")
        return 2
    if not raw:
        print(">>> No .txt data in data/raw. Run:  python phase2/run.py --sample")
        return 2
    texts, report = clean_documents(raw, lowercase=False)
    print(report.summary())

    # 2) Train BPE (stream-level variant — see README for trade-offs).
    tok = BPETokenizer()
    stats = tok.train(texts, target_vocab_size=args.vocab_size,
                      min_frequency=args.min_frequency)
    print()
    print(stats.summary())

    # 3) Serialise (vocab.json, merges.txt, tokenizer.json).
    out = tok.save(args.out)
    print(f"\nTokeniser artefacts saved -> {out}")

    # 4) Demonstrate: encode -> ids, decode -> back to text.
    ids = tok.encode(DEMO_SENTENCE)
    text_back = tok.decode(ids)
    n_tokens = len(ids)
    print(f"\nDemo sentence: {DEMO_SENTENCE!r}")
    print(f"  encoded     : {ids}")
    print(f"  decoded     : {text_back!r}")
    print(f"  tokens      : {n_tokens}  (the same string, {len(DEMO_SENTENCE)} chars)")
    print(f"  round-trip  : decode(encode(text)) == text -> "
          f"{text_back == DEMO_SENTENCE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())