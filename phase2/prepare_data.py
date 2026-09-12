"""Phase 2 — the MYGPT data pipeline (character-level).

Objective (from the project brief):
  * read text          - load raw corpus from a directory of .txt files
  * cleaning           - explicit, *counted* normalisation (nothing silent)
  * normalization      - unicode NFC, uniform line endings, control chars
  * train/val split    - deterministic, seeded
  * deduplication      - sha256 exact-duplicate removal, counted
  * statistics         - chars, tokens, vocab size, sequences, split sizes
  * sequence generation- contiguous windows of `seq_len`
  * batching           - random-window batches with the Phase 1 shift-by-one

Token-level note: the tokenizer arrives in Phase 4. Until then "token" ==
character, so `tokens` here are character IDs. Everything below is written
so the tokenizer can swap in later without changing the pipeline shape.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from mygpt.config import Config, ConfigError, default_config

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Control characters that carry no text information (kept: \n, \t, \r).
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

RAW_SUFFIX = ".txt"
UTF8 = "utf-8"


# ---------------------------------------------------------------------------
# 1. Reading
# ---------------------------------------------------------------------------


def load_documents(data_path: str, allow_empty: bool = False) -> List[str]:
    """Load every ``*.txt`` file under ``data_path`` (recursively, sorted
    for determinism). Returns a list of raw document strings.

    Raises a ConfigError (Rule 4 — no silent failures) when the directory is
    missing or contains no .txt files, unless ``allow_empty`` is set.
    """
    root = Path(data_path)
    if not root.is_dir():
        raise ConfigError(
            f"data path is not a directory: {data_path!r} "
            "(create it and drop .txt files in — or use --sample)."
        )
    files = sorted(p for p in root.rglob(f"*{RAW_SUFFIX}") if p.is_file())
    if not files and not allow_empty:
        raise ConfigError(
            f"no {RAW_SUFFIX} files found under {data_path!r}. "
            "Add text data, or pass --sample to generate a tiny demo corpus."
        )
    documents: List[str] = []
    for f in files:
        try:
            documents.append(f.read_text(encoding=UTF8))
        except UnicodeDecodeError as exc:
            raise ConfigError(f"cannot decode {f} as {UTF8}: {exc}") from exc
    return documents


# ---------------------------------------------------------------------------
# 2. Cleaning / normalisation (explicit, counted — nothing silent)
# ---------------------------------------------------------------------------


@dataclass
class CleaningReport:
    """What cleaning did, counted. If a stage changed nothing, it says so."""

    n_docs: int = 0
    n_docs_empty_dropped: int = 0
    n_nfc_changed: int = 0          # docs whose text NFC normalisation altered
    n_crlf_unified: int = 0         # number of \r characters converted to \n
    n_control_removed: int = 0      # number of control chars deleted
    n_lowercased: int = 0           # number of uppercase chars lowercased

    def summary(self) -> str:
        return "\n".join(
            [
                "Cleaning report (character-level, explicit):",
                f"  documents in           : {self.n_docs}",
                f"  empty docs dropped     : {self.n_docs_empty_dropped}",
                f"  docs NFC-normalised    : {self.n_nfc_changed}",
                f"  CR line-endings unified: {self.n_crlf_unified}",
                f"  control chars removed  : {self.n_control_removed}",
                f"  uppercase lowercased   : {self.n_lowercased}",
            ]
        )


def clean_document(text: str, lowercase: bool = False) -> Tuple[str, CleaningReport]:
    """Clean a single document through explicit, counted stages.

    Stages (each counted so nothing happens silently):
      1. Unicode NFC canonical-equivalence normalisation.
      2. Unify line endings: CRLF and CR -> LF.
      3. Remove control characters (keeps \n and \t).
      4. Optionally lowercase (only if explicitly requested).

    Returns ``(cleaned_text, CleaningReport)`` per document.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_document expects str, got {type(text).__name__}")

    report = CleaningReport()

    normalized = unicodedata.normalize("NFC", text)
    report.n_nfc_changed = int(normalized != text)

    unified = normalized.replace("\r\n", "\n").replace("\r", "\n")
    report.n_crlf_unified = normalized.count("\r")

    n_before = len(unified)
    stripped = _CONTROL_RE.sub("", unified)
    report.n_control_removed = n_before - len(stripped)

    if lowercase:
        lowered = stripped.lower()
        report.n_lowercased = sum(
            1 for a, b in zip(stripped, lowered) if a != b and a.isupper()
        )
        return lowered, report
    return stripped, report


def clean_documents(
    documents: List[str], lowercase: bool = False
) -> Tuple[List[str], CleaningReport]:
    """Clean a corpus and drop documents that became empty.

    Returns ``(cleaned_docs, aggregate_report)``.
    """
    cleaned: List[str] = []
    report = CleaningReport(n_docs=len(documents))
    for doc in documents:
        text, one = clean_document(doc, lowercase=lowercase)
        report.n_docs_empty_dropped += one.n_docs_empty_dropped
        report.n_nfc_changed += one.n_nfc_changed
        report.n_crlf_unified += one.n_crlf_unified
        report.n_control_removed += one.n_control_removed
        report.n_lowercased += one.n_lowercased
        if len(text) == 0:
            report.n_docs_empty_dropped += 1
            continue
        cleaned.append(text)
    return cleaned, report


# ---------------------------------------------------------------------------
# 3. Deduplication (exact, counted)
# ---------------------------------------------------------------------------


def deduplicate(documents: List[str]) -> Tuple[List[str], int]:
    """Remove exact duplicates (by sha256 of the cleaned text), preserving
    first-seen order. Returns ``(unique_docs, n_removed)``."""
    seen = set()
    unique: List[str] = []
    n_removed = 0
    for doc in documents:
        digest = hashlib.sha256(doc.encode(UTF8)).hexdigest()
        if digest in seen:
            n_removed += 1
            continue
        seen.add(digest)
        unique.append(doc)
    return unique, n_removed


# ---------------------------------------------------------------------------
# 4. Deterministic train / validation split
# ---------------------------------------------------------------------------


def train_val_split(
    documents: List[str], val_split: float, seed: int
) -> Tuple[List[str], List[str]]:
    """Seeded shuffle then split → (train_docs, val_docs).

    Deterministic for a given (documents, val_split, seed): the Random(seed)
    instance guarantees the same order every run (Rule 5).
    """
    if not 0.0 <= val_split < 1.0:
        raise ConfigError(f"val_split must be in [0, 1), got {val_split!r}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError(f"seed must be a non-negative int, got {seed!r}")

    idx = list(range(len(documents)))
    random.Random(seed).shuffle(idx)
    n_val = int(round(len(idx) * val_split))
    val = [documents[i] for i in idx[:n_val]]
    train = [documents[i] for i in idx[n_val:]]
    return train, val


# ---------------------------------------------------------------------------
# 5. Vocabulary + token stream (character IDs for now)
# ---------------------------------------------------------------------------


def build_vocab(documents: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Character vocabulary over the *whole* corpus (train + validation must
    use the same encoding). Returns ``(stoi, itos)``."""
    chars = sorted({c for doc in documents for c in doc})
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos


def documents_to_tokens(documents: List[str], stoi: Dict[str, int]) -> List[int]:
    """Concatenate all documents into one long token-ID stream."""
    return [stoi[c] for doc in documents for c in doc]


# ---------------------------------------------------------------------------
# 6. Sequence generation + batching (the Phase 1 shift-by-one, in code)
# ---------------------------------------------------------------------------


class SequenceDataset:
    """Random-window batching over a token stream.

    For a corpus token stream ``t`` of length N:
      * ``__len__()``  -> number of valid start positions
      * ``get_batch(B)`` draws B uniformly random windows:

            input  x[b] = t[s : s+L]          (L = seq_len)
            target y[b] = t[s+1 : s+1+L]

        so ``y[b][i] == x[b][i+1]`` — the target is the input shifted left
        by one position. Shape of both: [B, L] (long ints).
    """

    def __init__(
        self,
        tokens: List[int],
        seq_len: int,
        block_size: Optional[int] = None,
        device: str = "cpu",
    ):
        if not isinstance(tokens, (list, tuple)) or not all(
            isinstance(t, int) for t in tokens
        ):
            raise TypeError("tokens must be a sequence of ints (token IDs)")
        if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len < 1:
            raise ConfigError(f"seq_len must be a positive int, got {seq_len!r}")
        if block_size is not None and seq_len > block_size:
            raise ConfigError(
                f"data.seq_len ({seq_len}) cannot exceed model.block_size "
                f"({block_size}): the model can't see longer context than "
                f"block_size (config contract)."
            )
        self.tokens = list(tokens)
        self.seq_len = seq_len
        self.block_size = block_size
        self.device = device

    # Number of start positions that yield a full (input, shifted-target)
    # pair: the last start must leave one token beyond the window for the
    # final target position.
    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_len)

    def __bool__(self) -> bool:
        return len(self) > 0

    def _starts(self) -> range:
        # Every start in [0, N - L - 1] guarantees t[s+L] exists for y[..., -1].
        return range(len(self.tokens) - self.seq_len)

    def n_nonoverlapping_sequences(self) -> int:
        """Full non-overlapping chunks of seq_len (for statistics)."""
        return len(self.tokens) // self.seq_len

    def get_batch(
        self, batch_size: int, seed: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw ``batch_size`` random windows.

        Returns ``(x, y)`` with shapes ``[batch_size, seq_len]``,
        long dtype, on ``self.device``.

        O(1) start sampling (randrange, never materialises the corpus as a
        list) — the Phase 21 data-loading fix. On a 20M-token corpus the
        old ``rng.choice(list(range(...)))`` took ~seconds per batch.
        """
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ConfigError(f"batch_size must be a positive int, got {batch_size!r}")
        if len(self) == 0:
            raise ConfigError(
                f"corpus too short for seq_len={self.seq_len}: need at least "
                f"seq_len+1 tokens, have {len(self.tokens)}."
            )

        start_hi = len(self.tokens) - self.seq_len   # [0, N-L-1]
        rng = random.Random(seed) if seed is not None else random
        starts = [rng.randrange(start_hi) for _ in range(batch_size)]

        xs: List[List[int]] = []
        ys: List[List[int]] = []
        for s in starts:
            xs.append(self.tokens[s : s + self.seq_len])
            ys.append(self.tokens[s + 1 : s + 1 + self.seq_len])
        return (
            torch.tensor(xs, dtype=torch.long, device=self.device),
            torch.tensor(ys, dtype=torch.long, device=self.device),
        )


# ---------------------------------------------------------------------------
# 7. Statistics + pipeline orchestration
# ---------------------------------------------------------------------------


@dataclass
class CorpusStats:
    """Everything the brief asks to report at Phase 2."""

    n_documents_raw: int = 0
    n_documents_after_clean: int = 0
    n_documents_after_dedupe: int = 0
    n_duplicates_removed: int = 0
    n_chars_raw: int = 0              # sum of raw doc lengths
    n_chars_clean: int = 0            # sum of cleaned doc lengths
    n_tokens: int = 0                 # == n_chars_clean at char level
    n_tokens_train: int = 0
    n_tokens_val: int = 0
    vocab_size: int = 0
    seq_len: int = 0
    n_sequences_train: int = 0
    n_sequences_val: int = 0
    lowercase: bool = False
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return "\n".join(
            [
                "Corpus statistics (character-level tokens):",
                f"  documents raw / after dedupe  : {self.n_documents_raw} / {self.n_documents_after_dedupe}"
                f"  (duplicates removed: {self.n_duplicates_removed})",
                f"  characters raw / clean        : {self.n_chars_raw} / {self.n_chars_clean}",
                f"  tokens (chars) total          : {self.n_tokens}",
                f"  vocabulary size               : {self.vocab_size}",
                f"  training tokens / sequences   : {self.n_tokens_train} / {self.n_sequences_train}",
                f"  validation tokens / sequences : {self.n_tokens_val} / {self.n_sequences_val}",
                f"  seq_len (chunk length)        : {self.seq_len}",
                f"  lowercase                     : {self.lowercase}",
                f"  split seed                    : {self.seed}",
            ]
        )


@dataclass
class PipelineResult:
    """Everything run_pipeline produces."""

    stats: CorpusStats
    cleaning_report: CleaningReport
    stoi: Dict[str, int]
    itos: Dict[int, str]
    train_tokens: List[int]
    val_tokens: List[int]
    train_dataset: SequenceDataset
    val_dataset: Optional[SequenceDataset]
    config: Config = field(default_factory=default_config)


def run_pipeline(
    config: Optional[Config] = None,
    *,
    documents: Optional[List[str]] = None,
    data_path: Optional[str] = None,
    seq_len: Optional[int] = None,
    val_split: Optional[float] = None,
    dedupe: Optional[bool] = None,
    lowercase: Optional[bool] = None,
    seed: Optional[int] = None,
    batch_size: int = 1,
    allow_empty: bool = False,
    device: str = "cpu",
) -> PipelineResult:
    """Run the whole Phase 2 pipeline and return every artifact + stats.

    ``documents`` short-circuits disk reading (handy for tests and for the
    Orchestrator later). Every step is explicit and counted.
    """
    cfg = config or default_config()
    data_path = data_path if data_path is not None else cfg.data.data_path
    seq_len = seq_len if seq_len is not None else cfg.data.seq_len
    val_split = val_split if val_split is not None else cfg.data.val_split
    dedupe = dedupe if dedupe is not None else cfg.data.dedupe
    lowercase = lowercase if lowercase is not None else cfg.data.lowercase
    seed = seed if seed is not None else cfg.training.seed

    # ---- read ----
    docs = documents if documents is not None else load_documents(data_path, allow_empty)
    n_raw = len(docs)
    n_chars_raw = sum(len(d) for d in docs)

    # ---- clean ----
    cleaned, creport = clean_documents(docs, lowercase=lowercase)

    # ---- dedupe ----
    if dedupe:
        cleaned, n_dupes = deduplicate(cleaned)
    else:
        n_dupes = 0

    # ---- split ----
    train_docs, val_docs = train_val_split(cleaned, val_split, seed)

    # ---- vocab over train + val combined ----
    stoi, itos = build_vocab(cleaned)

    # ---- token streams ----
    train_tokens = documents_to_tokens(train_docs, stoi)
    val_tokens = documents_to_tokens(val_docs, stoi)

    # ---- datasets ----
    block_size = cfg.model.block_size
    train_ds = SequenceDataset(
        train_tokens, seq_len=seq_len, block_size=block_size, device=device
    )
    val_ds = (
        SequenceDataset(val_tokens, seq_len=seq_len, block_size=block_size, device=device)
        if val_tokens
        else None
    )

    stats = CorpusStats(
        n_documents_raw=n_raw,
        n_documents_after_clean=len(cleaned),
        n_documents_after_dedupe=len(cleaned),
        n_duplicates_removed=n_dupes,
        n_chars_raw=n_chars_raw,
        n_chars_clean=sum(len(d) for d in cleaned),
        n_tokens=len(train_tokens) + len(val_tokens),
        n_tokens_train=len(train_tokens),
        n_tokens_val=len(val_tokens),
        vocab_size=len(stoi),
        seq_len=seq_len,
        n_sequences_train=train_ds.n_nonoverlapping_sequences(),
        n_sequences_val=(val_ds.n_nonoverlapping_sequences() if val_ds else 0),
        lowercase=bool(lowercase),
        seed=seed,
    )

    return PipelineResult(
        stats=stats,
        cleaning_report=creport,
        stoi=stoi,
        itos=itos,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        train_dataset=train_ds,
        val_dataset=val_ds,
        config=cfg,
    )


def save_stats_json(result: PipelineResult, out_path: str) -> Path:
    """Persist the statistics (plus config fingerprint) as JSON."""
    payload = {
        "stats": result.stats.to_dict(),
        "config": result.config.to_dict(),
        "vocab_sample": list(result.itos.items())[: 32],
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding=UTF8)
    return out


def decode_tokens(tokens, itos: Dict[int, str]) -> str:
    """Render a token-ID row back to text (demonstration helper)."""
    return "".join(itos[t] for t in tokens)