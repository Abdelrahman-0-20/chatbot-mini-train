"""Phase 23 — instruction data for SFT: prompt format, synthetic generator,
JSONL loading/saving, the packed response-masked dataset, and the masked loss.

WHY A MASKED LOSS?
During SFT the model must NOT be trained to predict the prompt: a pretrained
model already knows how to continue text. We want it to learn the BEHAVIOUR
of answering. So the cross-entropy counts ONLY the answer (response) tokens;
prompt tokens carry no gradient. This is the core idea that separates SFT
from a continuation of pretraining.

FORMAT (fits the character vocabulary; mirrors Phase 19's role markers):

    INSTRUCTION: <instruction>
    INPUT: <input>            (the line is omitted when input is empty)
    OUTPUT: <output>          <- ONLY this span is trained on

PACKING
Examples have variable length, so they are concatenated end-to-end into
fixed `seq_len` windows (like the Phase 2 chunking) to keep batches dense.
Every response span inside a window is flagged in the loss mask; leftover
space at a window's end is padded with `pad_id` (masked out, no gradient).

The loss-mask contract (the only contract the trainer depends on):

    get_batch(B) -> (x [B, seq_len], y [B, seq_len], mask [B, seq_len])
        x[b][i] -> y[b][i] = the next token (Phase 1 shift-by-one)
        mask[b][i] == 1  <=>  y[b][i] is a RESPONSE token (counted in loss)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from mygpt.config import ConfigError

# ---------------------------------------------------------------------------
# Prompt format
# ---------------------------------------------------------------------------

INSTRUCTION_LABEL = "INSTRUCTION: "
INPUT_LABEL = "INPUT: "
OUTPUT_LABEL = "OUTPUT: "


def format_prompt(instruction: str, input_text: str = "") -> str:
    """The part of the example the model SEES (before the answer)."""
    if input_text:
        return f"{INSTRUCTION_LABEL}{instruction}\n{INPUT_LABEL}{input_text}\n{OUTPUT_LABEL}"
    return f"{INSTRUCTION_LABEL}{instruction}\n{OUTPUT_LABEL}"


def format_example(instruction: str, input_text: str, output: str) -> str:
    """The full training text: prompt + answer."""
    return format_prompt(instruction, input_text) + output


def build_vocab_from_examples(examples: List[dict]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """(stoi, itos) over every character used by the given examples.

    Mainly for tests / demos that train SFT from scratch. The real CLI
    reuses the corpus vocabulary from `run_pipeline` so the SFT model shares
    the pretraining vocab (that is what makes weight transfer possible).
    """
    chars = sorted({c for ex in examples for c in format_example(
        ex["instruction"], ex.get("input", ""), ex["output"])})
    stoi = {c: i for i, c in enumerate(chars)}
    return stoi, {i: c for c, i in stoi.items()}


# ---------------------------------------------------------------------------
# Vocabulary adaptation (Rule 4 — counted, never silent)
# ---------------------------------------------------------------------------


def unknown_chars(text: str, stoi: Dict[str, int]) -> List[str]:
    return sorted({c for c in text if c not in stoi})


def adapt_examples_to_vocab(
    examples: List[dict], stoi: Dict[str, int], *, drop: bool = True
) -> Tuple[List[dict], dict]:
    """Drop (or reject) examples whose text uses characters outside `stoi`.

    Returns ``(kept, report)``. The report counts drops per field and lists a
    few offending characters so nothing happens silently (Rule 4). When
    ``drop=False`` any unknown character raises -- the user explicitly asked
    for zero data loss, so we fail loudly instead.
    """
    report = {"total": len(examples), "kept": 0, "dropped": 0,
              "dropped_by": {"instruction": 0, "input": 0, "output": 0},
              "sample_unknown_chars": []}
    kept: List[dict] = []
    for ex in examples:
        bad_ins = unknown_chars(ex["instruction"], stoi)
        bad_in = unknown_chars(ex.get("input", ""), stoi)
        bad_out = unknown_chars(ex["output"], stoi)
        if not (bad_ins or bad_in or bad_out):
            kept.append(ex)
            continue
        if not drop:
            sample = (bad_ins + bad_in + bad_out)[:10]
            raise ConfigError(
                "examples use characters outside the corpus vocabulary "
                f"({sample!r}...) and sft.drop_unknown_chars is False; "
                "either allow counted drops or fix the instruction data."
            )
        report["dropped"] += 1
        if bad_ins:
            report["dropped_by"]["instruction"] += 1
        if bad_in:
            report["dropped_by"]["input"] += 1
        if bad_out:
            report["dropped_by"]["output"] += 1
        for c in bad_ins + bad_in + bad_out:
            if len(report["sample_unknown_chars"]) < 12 and c not in report["sample_unknown_chars"]:
                report["sample_unknown_chars"].append(c)
    report["kept"] = len(kept)
    return kept, report


# ---------------------------------------------------------------------------
# Synthetic instruction generator
# ---------------------------------------------------------------------------

# Words used by the generator: all lowercase ASCII, short (tiny-model friendly).
WORDS = [
    "cat", "dog", "sun", "moon", "star", "tree", "fish", "bird", "rain",
    "snow", "hill", "lake", "cloud", "river", "stone", "green", "blue",
    "red", "gold", "night", "light", "bread", "milk", "apple", "grape",
    "peach", "plum", "swan", "wolf", "lamb",
]

# A tiny fixed fact table: deterministic Q/A pairs a small model can memorise.
TRIVIA = [
    ("What color is the sky?", "the answer is blue."),
    ("What color is grass?", "the answer is green."),
    ("What sound does a cat make?", "the answer is meow."),
    ("What do bees make?", "the answer is honey."),
    ("How many legs does a dog have?", "the answer is four."),
    ("What is the first letter of the alphabet?", "the answer is a."),
    ("Which number comes after nine?", "the answer is ten."),
    ("What is the opposite of up?", "the answer is down."),
    ("What do plants need to grow?", "the answer is sunlight."),
    ("What is the color of a ripe banana?", "the answer is yellow."),
    ("Which star is closest to Earth?", "the answer is the sun."),
    ("What do you use to cut paper?", "the answer is scissors."),
    ("How many days are in a week?", "the answer is seven."),
    ("What do cows drink?", "the answer is water."),
    ("What is the fastest land animal?", "the answer is the cheetah."),
]


def make_synthetic_instructions(n: int, seed: int = 2024) -> List[dict]:
    """Deterministic synthetic instruction set of `n` examples.

    Every task is a pure function (or a fixed lookup), so a tiny model CAN
    genuinely learn it — which is what the Phase 23 tests assert. Tasks:

      0 multiplication  1 addition         2 spell-backwards
      3 uppercase       4 count (word in INPUT)   5 repeat (word in INPUT)
      + the canned TRIVIA table (mixed in first, cycled)

    Every generated character is lowercase ASCII / digits / basic
    punctuation — safe for any corpus vocabulary that contains normal books.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ConfigError(f"n must be a non-negative int, got {n!r}")
    rng = random.Random(seed)
    out: List[dict] = []
    # canned facts first: the model must memorise these exactly
    for q, a in TRIVIA:
        out.append({"instruction": q, "input": "", "output": a})
        if len(out) >= n:
            break
    while len(out) < n:
        kind = rng.randrange(6)
        if kind == 0:
            a, b = rng.randrange(2, 10), rng.randrange(2, 10)
            out.append({"instruction": f"What is {a} times {b}?",
                        "input": "", "output": f"the answer is {a * b}."})
        elif kind == 1:
            a, b = rng.randrange(10, 50), rng.randrange(10, 50)
            out.append({"instruction": f"Add {a} and {b}.",
                        "input": "", "output": f"the answer is {a + b}."})
        elif kind == 2:
            w = rng.choice(WORDS)
            out.append({"instruction": f"Spell the word {w} backwards.",
                        "input": "", "output": f"the answer is {w[::-1]}."})
        elif kind == 3:
            w = rng.choice(WORDS)
            out.append({"instruction": f"Write the word {w} in uppercase.",
                        "input": "", "output": f"the answer is {w.upper()}."})
        elif kind == 4:
            w = rng.choice(WORDS)
            out.append({"instruction": "Count the letters in this word.",
                        "input": w, "output": f"the answer is {len(w)}."})
        else:
            w = rng.choice(WORDS)
            out.append({"instruction": "Repeat the following word twice.",
                        "input": w, "output": f"the answer is {w} {w}."})
    return out[:n]


# ---------------------------------------------------------------------------
# JSONL I/O ({instruction, input, output} rows)
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = ("instruction", "output")


def save_jsonl(examples: List[dict], path: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return out


def load_jsonl(path: str) -> List[dict]:
    """Load and VALIDATE a JSONL instruction file (Rule 4: loud errors)."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"instruction data file not found: {p}")
    examples: List[dict] = []
    with open(p, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{p}:{lineno}: not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ConfigError(f"{p}:{lineno}: row must be a JSON object")
            unknown = set(row) - set(REQUIRED_FIELDS) - {"input"}
            if unknown:
                raise ConfigError(
                    f"{p}:{lineno}: unknown field(s) {sorted(unknown)}; "
                    f"expected instruction/input/output"
                )
            missing = [f for f in REQUIRED_FIELDS if not isinstance(row.get(f), str)]
            if missing:
                raise ConfigError(
                    f"{p}:{lineno}: missing string field(s) {missing}"
                )
            if "input" in row and not isinstance(row["input"], str):
                raise ConfigError(f"{p}:{lineno}: 'input' must be a string")
            examples.append({"instruction": row["instruction"],
                             "input": row.get("input", ""),
                             "output": row["output"]})
    if not examples:
        raise ConfigError(f"instruction data file is empty: {p}")
    return examples


# ---------------------------------------------------------------------------
# Packed, response-masked dataset
# ---------------------------------------------------------------------------


class InstructionDataset:
    """Packed instruction windows with a per-token response mask.

    Examples are tokenised once, shuffled deterministically, and packed
    greedily into chunks of ``seq_len + 1`` tokens (one extra so the final
    target exists, exactly like Phase 2). Every chunk is padded to the full
    length with ``pad_id``; padded positions are masked out of the loss.
    """

    def __init__(
        self,
        examples: List[dict],
        stoi: Dict[str, int],
        seq_len: int,
        block_size: Optional[int] = None,
        pad_id: int = 0,
        pack_seed: int = 0,
        device: str = "cpu",
    ):
        if not examples:
            raise ConfigError("InstructionDataset needs at least one example")
        if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len < 2:
            raise ConfigError(f"seq_len must be an int >= 2, got {seq_len!r}")
        if block_size is not None and seq_len > block_size:
            raise ConfigError(
                f"data.seq_len ({seq_len}) cannot exceed model.block_size "
                f"({block_size}): the model can't see longer context than "
                f"block_size (config contract)."
            )
        self.seq_len = int(seq_len)
        self.chunk_len = self.seq_len + 1
        self.pad_id = int(pad_id)
        self.device = device

        # tokenise once; drop pathological examples shorter than 2 tokens
        dropped_short = 0
        self._pieces: List[Tuple[List[int], int]] = []
        for ex in examples:
            prompt = format_prompt(ex["instruction"], ex.get("input", ""))
            full = prompt + ex["output"]
            ids = [stoi[c] for c in full]           # caller already adapted
            if len(ids) >= 2:
                self._pieces.append((ids, len(prompt)))
            else:
                dropped_short += 1
        if not self._pieces:
            raise ConfigError(
                "no example survived tokenisation (every example is shorter "
                "than 2 tokens)"
            )
        self.dropped_short = dropped_short
        self.windows: List[Tuple[List[int], List[int], List[int]]] = self._pack(pack_seed)

    # -- packing -----------------------------------------------------------------

    def _pack(self, seed: int) -> List[Tuple[List[int], List[int], List[int]]]:
        order = list(range(len(self._pieces)))
        random.Random(seed).shuffle(order)
        windows: List[Tuple[List[int], List[int], List[int]]] = []
        cur: List[int] = []
        cur_mask: List[int] = []

        def flush() -> None:
            while len(cur) < self.chunk_len:
                cur.append(self.pad_id)
                cur_mask.append(0)
            # x = chunk[:-1], y = chunk[1:], mask over the TARGET positions
            windows.append((cur[:-1], cur[1:], cur_mask[1:]))

        for i in order:
            ids, resp_start = self._pieces[i]
            frag = ids if len(ids) <= self.chunk_len else ids[: self.chunk_len]
            # where does this fragment's response start (may be truncated away)?
            frag_rs = resp_start if resp_start < len(frag) else len(frag)
            if cur and len(cur) + len(frag) > self.chunk_len:
                flush()
                cur, cur_mask = [], []
            start = len(cur)
            cur.extend(frag)
            cur_mask.extend([0] * len(frag))
            # response chars occupy [start+frag_rs, start+len(frag))
            for p in range(start + frag_rs, start + len(frag)):
                cur_mask[p] = 1
        if cur:
            flush()
        return windows

    # -- batching ----------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.windows)

    def __bool__(self) -> bool:
        return len(self.windows) > 0

    def get_batch(
        self, batch_size: int, seed: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(x, y, mask), each [batch_size, seq_len]; mask float in {0, 1}."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ConfigError(f"batch_size must be a positive int, got {batch_size!r}")
        rng = random.Random(seed) if seed is not None else random
        picks = [rng.randrange(len(self.windows)) for _ in range(batch_size)]
        xs, ys, ms = [], [], []
        for i in picks:
            x, y, m = self.windows[i]
            xs.append(x)
            ys.append(y)
            ms.append(m)
        return (
            torch.tensor(xs, dtype=torch.long, device=self.device),
            torch.tensor(ys, dtype=torch.long, device=self.device),
            torch.tensor(ms, dtype=torch.float32, device=self.device),
        )


# ---------------------------------------------------------------------------
# Masked loss + response accuracy
# ---------------------------------------------------------------------------


def masked_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean cross-entropy over the RESPONSE positions only.

    logits  [B, T, V]   (pre-softmax)
    targets [B, T]      long ids
    mask    [B, T]      float: 1 -> count this position, 0 -> ignore

    Positions with mask == 0 contribute zero loss AND zero gradient, so the
    prompt and the padding are never trained on (the SFT core idea). A batch
    whose mask sums to zero yields loss 0.0 and no gradient (defensive: the
    packing guarantees response spans in practice).
    """
    log_probs = torch.log_softmax(logits.float(), dim=-1)        # [B, T, V]
    per_pos = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, T]
    masked = per_pos * mask
    denom = mask.sum().clamp(min=1.0)
    return masked.sum() / denom


@torch.no_grad()
def response_accuracy(
    model, dataset: InstructionDataset, batch_size: int, iters: int, device
) -> float:
    """Token-level argmax accuracy over response positions (diagnostic)."""
    model.eval()
    correct = 0
    total = 0
    for _ in range(iters):
        x, y, mask = dataset.get_batch(batch_size, seed=0)
        logits, _ = model(x.to(device))
        preds = logits.argmax(dim=-1)
        keep = mask.bool()
        correct += int((preds[keep] == y[keep]).sum().item())
        total += int(keep.sum().item())
    model.train()
    return correct / max(total, 1)