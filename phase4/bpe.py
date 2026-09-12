"""Phase 4 — a Byte-Pair-Encoding tokenizer, implemented from scratch.

What BPE does (theory — Phase 1 called it "the tokenizer"):
  1. Start from a base alphabet: every distinct character in the corpus,
     plus fixed special tokens.
  2. Repeatedly find the most frequent adjacent pair of tokens in the
     corpus and *merge* it into one new token ("r","a") -> "ra".
  3. Stop when the vocabulary reaches the target size (or no pair repeats
     enough). The ordered list of merges IS the model.
  4. Encoding = start from characters, then greedily apply the learned
     merges (lowest rank first) until nothing else merges.
  5. Decoding = replace every token id with its string; concatenate.

Design decisions (trade-offs explained in the README):
  * Stream-level BPE (merges may include spaces) — guarantees the exact
    round-trip decode(encode(text)) == text with the simplest code.
  * Special tokens are atomic: never split, never merged.
  * Out-of-vocabulary characters become <UNK> (lossy — documented).
  * Deterministic: sorted characters + explicit tie-breaking by id.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from mygpt.config import ConfigError

DEFAULT_SPECIAL_TOKENS = [
    "<BOS>", "<EOS>", "<PAD>", "<UNK>",
    "<USER>", "<ASSISTANT>", "<SYSTEM>",
]


@dataclass
class TrainStats:
    """What BPE training produced (reported, not silently assumed)."""

    n_texts: int = 0
    n_chars: int = 0
    n_base_chars: int = 0
    n_specials: int = 0
    n_merges: int = 0
    vocab_size: int = 0
    target_vocab_size: int = 0
    min_frequency: int = 1

    def summary(self) -> str:
        return "\n".join(
            [
                "BPE training report:",
                f"  texts trained on         : {self.n_texts}",
                f"  characters in corpus     : {self.n_chars}",
                f"  base characters          : {self.n_base_chars}",
                f"  special tokens           : {self.n_specials}",
                f"  merges learned           : {self.n_merges}",
                f"  final vocabulary size    : {self.vocab_size} "
                f"(target {self.target_vocab_size})",
                f"  min merge frequency      : {self.min_frequency}",
            ]
        )


class BPETokenizer:
    """A complete, serialisable BPE tokenizer.

    Usage:
        tok = BPETokenizer(special_tokens=DEFAULT_SPECIAL_TOKENS)
        tok.train(texts, target_vocab_size=512, min_frequency=2)
        ids = tok.encode("hello world")     # [int, ...]
        text = tok.decode(ids)              # back to str
        tok.save("tokenizer/artifacts")
        tok2 = BPETokenizer.load("tokenizer/artifacts")
    """

    def __init__(
        self,
        special_tokens: Optional[List[str]] = None,
        unknown_token: str = "<UNK>",
    ):
        self.special_tokens = list(special_tokens or DEFAULT_SPECIAL_TOKENS)
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ConfigError("special_tokens must be unique")
        if unknown_token not in self.special_tokens:
            self.special_tokens.append(unknown_token)
        self.unknown_token = unknown_token

        self._stoi: Dict[str, int] = {}
        self._itos: Dict[int, str] = {}
        self._pair_rank: Dict[Tuple[int, int], int] = {}
        self._merge_id: Dict[Tuple[int, int], int] = {}
        self.stats = TrainStats()
        self._trained = False

        # Pre-allocate special tokens first (ids 0..k-1).
        for i, tok in enumerate(self.special_tokens):
            self._stoi[tok] = i
            self._itos[i] = tok

    # ------------------------------------------------------------------
    # Properties / helpers
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self._stoi)

    @property
    def n_merges(self) -> int:
        """How many merge rules were learned (0 until trained)."""
        return len(self._pair_rank)

    @property
    def n_specials(self) -> int:
        return len(self.special_tokens)

    def __len__(self) -> int:
        return self.vocab_size

    def _require_trained(self) -> None:
        if not self._trained:
            raise RuntimeError("tokenizer not trained — call .train() first")

    def _char_id(self, ch: str) -> int:
        """Base id for a char, or the <UNK> id if the char is unknown."""
        return self._stoi.get(ch, self._stoi[self.unknown_token])

    # ------------------------------------------------------------------
    # Training (learning the merge rules)
    # ------------------------------------------------------------------

    def train(
        self,
        texts: List[str],
        target_vocab_size: int,
        min_frequency: int = 2,
    ) -> TrainStats:
        """Learn merge rules from ``texts`` (list of strings).

        Deterministic: characters are sorted; tie-breaking among equally
        frequent pairs uses the pair's ids (smallest first).
        """
        if not isinstance(texts, (list, tuple)) or not all(
            isinstance(t, str) for t in texts
        ):
            raise TypeError("texts must be a sequence of strings")

        base_chars = sorted({c for t in texts for c in t})
        target = int(target_vocab_size)
        if target < len(base_chars) + self.n_specials:
            raise ConfigError(
                f"target_vocab_size {target} too small: need at least "
                f"{len(base_chars)} chars + {self.n_specials} specials "
                f"= {len(base_chars) + self.n_specials}."
            )

        # Reset and assign base chars (deterministic order).
        self._stoi = {}
        self._itos = {}
        for i, tok in enumerate(self.special_tokens):
            self._stoi[tok] = i
            self._itos[i] = tok
        for i, ch in enumerate(base_chars, start=self.n_specials):
            self._stoi[ch] = i
            self._itos[i] = ch

        self._pair_rank = {}
        self._merge_id = {}
        self._trained = True

        # Per-text base-id streams (specials already atomic).
        streams: List[List[int]] = [self._encode_base(t) for t in texts]
        special_ids = {self._stoi[s] for s in self.special_tokens}

        next_id = self.vocab_size
        merges: List[Tuple[int, int]] = []
        n_chars = sum(len(s) for s in streams)

        while self.vocab_size < target:
            counts: Counter = Counter()
            for s in streams:
                for a, b in zip(s, s[1:]):
                    # Never merge a pair that touches a special token.
                    if a in special_ids or b in special_ids:
                        continue
                    counts[(a, b)] += 1

            candidates = [
                (count, a, b)
                for (a, b), count in counts.items()
                if count >= min_frequency
            ]
            if not candidates:
                break
            # Highest frequency; ties broken by smallest ids (deterministic).
            count, a, b = sorted(candidates, key=lambda t: (-t[0], t[1], t[2]))[0]

            new_id = next_id
            next_id += 1
            new_token = self._itos[a] + self._itos[b]
            self._stoi[new_token] = new_id
            self._itos[new_id] = new_token
            self._pair_rank[(a, b)] = len(merges)
            self._merge_id[(a, b)] = new_id
            merges.append((a, b))

            # Replace every (a,b) occurrence in every stream.
            merged_streams: List[List[int]] = []
            for s in streams:
                out: List[int] = []
                i = 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                merged_streams.append(out)
            streams = merged_streams

        self.stats = TrainStats(
            n_texts=len(texts),
            n_chars=n_chars,
            n_base_chars=len(base_chars),
            n_specials=self.n_specials,
            n_merges=len(merges),
            vocab_size=self.vocab_size,
            target_vocab_size=target,
            min_frequency=min_frequency,
        )
        return self.stats

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _encode_base(self, text: str) -> List[int]:
        """Map text to base ids (specials atomic, unknown chars -> <UNK>)."""
        ids: List[int] = []
        # Split on special-token literals so they stay atomic.
        pattern = "|".join(re.escape(s) for s in self.special_tokens)
        for piece in re.split(f"({pattern})", text):
            if not piece:
                continue
            if piece in self._stoi:
                ids.append(self._stoi[piece])   # a whole special token
            else:
                ids.extend(self._char_id(c) for c in piece)
        return ids

    def _apply_merges(self, ids: List[int]) -> List[int]:
        """Greedy merge: repeatedly merge the lowest-rank adjacent pair
        that exists in the learned merges, until none remain."""
        ids = list(ids)
        while len(ids) > 1:
            best: Optional[Tuple[int, int]] = None
            for i in range(len(ids) - 1):
                r = self._pair_rank.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            _, i = best
            ids[i : i + 2] = [self._merge_id[(ids[i], ids[i + 1])]]
        return ids

    def encode(self, text: str) -> List[int]:
        """Text -> list of token ids (BPE applied)."""
        self._require_trained()
        if not isinstance(text, str):
            raise TypeError(f"encode expects str, got {type(text).__name__}")
        return self._apply_merges(self._encode_base(text))

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode(self, ids: List[int]) -> str:
        """Token ids -> text. Raises a clear error on out-of-vocab ids
        (Rule 4 — no silent failures)."""
        if not isinstance(ids, (list, tuple)):
            raise TypeError(f"decode expects a list of ints, got {type(ids).__name__}")
        out: List[str] = []
        for t in ids:
            if not isinstance(t, int):
                raise TypeError(f"decode got a non-int id: {t!r}")
            if t not in self._itos:
                raise ValueError(
                    f"id {t} is not in the vocabulary (size {self.vocab_size})"
                )
            out.append(self._itos[t])
        return "".join(out)

    # ------------------------------------------------------------------
    # Serialisation (Rule 5 — tokenizers must be serialisable)
    # ------------------------------------------------------------------

    def save(self, directory: str) -> Path:
        """Write vocab.json, merges.txt and tokenizer.json into a dir.

        merges.txt stores each merge as two JSON-escaped token strings so
        tokens containing spaces survive the round-trip.
        """
        self._require_trained()
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)

        (out / "vocab.json").write_text(
            json.dumps(self._stoi, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Each line is a compact JSON array [token_a, token_b] with NO spaces
        # (separators=(',', ':')) so tokens that themselves contain a space
        # cannot break the format. Order = merge order (rank).
        merge_lines = []
        for a_id, b_id in self._pair_rank:  # insertion-ordered = merge order
            merge_lines.append(
                json.dumps(
                    [self._itos[a_id], self._itos[b_id]],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        (out / "merges.txt").write_text("\n".join(merge_lines) + ("\n" if merge_lines else ""),
                                        encoding="utf-8")
        (out / "tokenizer.json").write_text(
            json.dumps(
                {
                    "type": "bpe",
                    "version": 1,
                    "special_tokens": self.special_tokens,
                    "unknown_token": self.unknown_token,
                    "vocab_size": self.vocab_size,
                    "stats": self.stats.__dict__,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, directory: str) -> "BPETokenizer":
        """Reconstruct a tokenizer from vocab.json + merges.txt (+ tokenizer.json)."""
        out = Path(directory)
        vocab: Dict[str, int] = json.loads((out / "vocab.json").read_text("utf-8"))

        tok = cls()
        # The full vocab IS the source of truth: string -> id both ways.
        tok._stoi = dict(vocab)
        tok._itos = {tid: t for t, tid in vocab.items()}

        tj = out / "tokenizer.json"
        if tj.exists():
            meta = json.loads(tj.read_text("utf-8"))
            tok.special_tokens = meta["special_tokens"]
            tok.unknown_token = meta["unknown_token"]
        else:
            tok.special_tokens = [t for t in tok._itos.values() if t.startswith("<") and t.endswith(">")]
            tok.unknown_token = "<UNK>" if "<UNK>" in tok._stoi else None

        # Rebuild the rank/merge maps from merges.txt (token strings -> ids).
        tok._pair_rank = {}
        tok._merge_id = {}
        lines = (out / "merges.txt").read_text("utf-8").strip().splitlines()
        for rank, line in enumerate(lines):
            a, b = json.loads(line)          # compact JSON array, no spaces
            a_id, b_id = tok._stoi[a], tok._stoi[b]
            m_id = tok._stoi[a + b]          # the merged token's string
            tok._pair_rank[(a_id, b_id)] = rank
            tok._merge_id[(a_id, b_id)] = m_id

        tok.stats = TrainStats(vocab_size=len(vocab))
        tok._trained = True
        return tok