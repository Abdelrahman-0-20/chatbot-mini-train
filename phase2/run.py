#!/usr/bin/env python
"""Phase 2 — data pipeline entry point.

Usage (from the project root):

    # A) Run on your own text placed in data/raw/*.txt:
    python phase2/run.py

    # B) No data yet? Generate a tiny public-domain demo corpus first:
    python phase2/run.py --sample
    #    (writes data/raw/demo_corpus.txt, then runs the pipeline on it)

    # C) Point elsewhere / tune the pipeline:
    python phase2/run.py --data-dir data/raw --seq-len 64 --val-split 0.2

The script always prints: the cleaning report (what was changed, counted),
the corpus statistics, and one demo batch showing Phase 1's shift-by-one.
It never modifies the data; results are written to
data/processed/stats_phase2.json (explicit output, printed path).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import set_seed  # noqa: E402
from phase2.prepare_data import (  # noqa: E402
    decode_tokens,
    load_documents,
    run_pipeline,
    save_stats_json,
)

SAMPLE_TEXT = """\
The quick brown fox jumps over the lazy dog.
Pack my box with five dozen liquor jugs.
Sphinx of black quartz, judge my vow.

Alice was beginning to get very tired of sitting by her sister on the bank,
and of having nothing to do: once or twice she had peeped into the book her
sister was reading, but it had no pictures or conversations in it, 'and what
is the use of a book,' thought Alice 'without pictures or conversations?'

'So I was thinking,' said Alice, 'and of all the people in the world, I
wonder which one of them will be the last person I ever speak to.'

The Cheshire Cat smiled, and slowly vanished until only its grin remained.
"""

# Written twice as two separate files so the demo shows document-level
# deduplication removing exactly one.
SNIPPET_DUPE = """\
The quick brown fox jumps over the lazy dog.
"""


def write_demo_corpus(data_dir: str) -> Path:
    """Explicitly write the demo corpus (never silently). Prints what it did."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "demo_corpus.txt": SAMPLE_TEXT.lstrip(),
        "demo_snippet.txt": SNIPPET_DUPE,
        "demo_snippet_copy.txt": SNIPPET_DUPE,  # exact duplicate on purpose
    }
    wrote: list = []
    for name, content in files.items():
        out = root / name
        if out.exists():
            print(f"[sample] already exists, untouched: {out}")
            continue
        out.write_text(content, encoding="utf-8")
        wrote.append(str(out))
    if wrote:
        print(f"[sample] wrote {len(wrote)} demo file(s): " + ", ".join(wrote))
    return root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MYGPT Phase 2 — data pipeline.")
    p.add_argument("--config", default=None,
                   help="optional YAML config (configs/debug.yaml) to drive settings")
    p.add_argument("--data-dir", default=None, help="dir of .txt files")
    p.add_argument("--seq-len", type=int, default=None, help="chunk length")
    p.add_argument("--val-split", type=float, default=None, help="validation fraction")
    p.add_argument("--seed", type=int, default=None, help="split seed")
    p.add_argument("--lowercase", action="store_true",
                   help="EXPLICIT choice: lowercase the data (default: off)")
    p.add_argument("--no-dedupe", action="store_true",
                   help="skip duplicate removal (default: dedupe on)")
    p.add_argument("--sample", action="store_true",
                   help="write demo corpus into --data-dir if absent, then run")
    p.add_argument("--out-json", default="data/processed/stats_phase2.json",
                   help="where to write the statistics JSON")
    p.add_argument("--batch", type=int, default=1,
                   help="demo batch size for the shift-by-one illustration")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config) if args.config else None

    data_dir = args.data_dir or (cfg.data.data_path if cfg else "data/raw")
    if args.sample:
        write_demo_corpus(data_dir)

    # Honest about the input sample size.
    if data_dir == "data/raw":
        try:
            docs_on_disk = load_documents(data_dir, allow_empty=True)
        except ConfigError:
            docs_on_disk = []
        if not docs_on_disk:
            print(">>> No .txt data found in data/raw. Use  python phase2/run.py --sample")
            return 2

    # Reproducibility: seed *everything* used by this process.
    set_seed(args.seed if args.seed is not None else (cfg.training.seed if cfg else 1337))

    try:
        result = run_pipeline(
            config=cfg,
            data_path=data_dir,
            seq_len=args.seq_len,
            val_split=args.val_split,
            dedupe=None if args.no_dedupe else True,
            lowercase=args.lowercase,
            seed=args.seed,
            batch_size=args.batch,
        )
    except ConfigError as exc:
        print(f"[pipeline] configuration error: {exc}")
        return 1

    print()
    print(result.cleaning_report.summary())
    print()
    print(result.stats.summary())

    out = save_stats_json(result, args.out_json)
    print(f"\n[written] statistics JSON -> {out}")

    # ---- shift-by-one demo (ties Phase 2 back to Phase 1) ----
    x, y = result.train_dataset.get_batch(batch_size=args.batch, seed=cfg.training.seed if cfg else 1337)
    print("\nShift-by-one demo (Phase 1 -> Phase 2):")
    print(f"  x (model input)  : {decode_tokens(x[0].tolist(), result.itos)!r}")
    print(f"  y (shifted target): {decode_tokens(y[0].tolist(), result.itos)!r}")
    print(f"  x shape {tuple(x.shape)}  y shape {tuple(y.shape)}  "
          f"   y[i] == x[i+1] for every i: {(y[0, :-1] == x[0, 1:]).all().item()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())