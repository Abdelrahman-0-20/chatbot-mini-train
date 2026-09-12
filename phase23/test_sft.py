"""Tests for Phase 23 — Supervised Instruction Tuning (phase23/test_sft.py).

Run:  python -m pytest phase23 -q

Covers: the prompt format, the masked cross-entropy, the synthetic/genuine
instruction data, vocabulary adaptation, the packed response-masked dataset,
an end-to-end fine-tune (loss decreases AND generation follows the format),
and the SFT checkpoint round-trip.
"""

from __future__ import annotations

import math
import random

import pytest
import torch

from mygpt.config import ConfigError
from phase2.prepare_data import train_val_split
from phase12.gpt import GPT, GPTConfig
from phase16.checkpoint import load_checkpoint
from phase17.generation import generate
from phase23.data import (
    InstructionDataset,
    adapt_examples_to_vocab,
    build_vocab_from_examples,
    format_example,
    format_prompt,
    load_jsonl,
    make_synthetic_instructions,
    masked_cross_entropy,
    save_jsonl,
)
from phase23.trainer_sft import SFTTrainer

EXAMPLES = [
    {"instruction": "What is 3 times 4?", "input": "", "output": "the answer is 12."},
    {"instruction": "Add 10 and 20.", "input": "", "output": "the answer is 30."},
    {"instruction": "Count the letters in this word.",
     "input": "cat", "output": "the answer is 3."},
    {"instruction": "Write the word sun in uppercase.",
     "input": "", "output": "the answer is SUN."},
]


# ---------------------------------------------------------------------------
# Prompt format
# ---------------------------------------------------------------------------


class TestPromptFormat:
    def test_prompt_with_input(self):
        assert format_prompt("Count the letters in this word.", "cat") == (
            "INSTRUCTION: Count the letters in this word.\n"
            "INPUT: cat\nOUTPUT: "
        )

    def test_prompt_without_input_omits_input_line(self):
        assert format_prompt("What is 3 times 4?") == (
            "INSTRUCTION: What is 3 times 4?\nOUTPUT: "
        )

    def test_example_is_prompt_plus_output(self):
        full = format_example("What is 3 times 4?", "", "the answer is 12.")
        assert full == "INSTRUCTION: What is 3 times 4?\nOUTPUT: the answer is 12."
        assert full.endswith("the answer is 12.")


# ---------------------------------------------------------------------------
# Masked cross-entropy
# ---------------------------------------------------------------------------


class TestMaskedCrossEntropy:
    def test_perfect_prediction_loss_zero(self):
        logits = torch.tensor([[[10.0, 0.0], [0.0, 10.0]]])   # one-hot-ish [1,2,2]
        targets = torch.tensor([[0, 1]])
        mask = torch.tensor([[1.0, 1.0]])
        assert masked_cross_entropy(logits, targets, mask) < 1e-4

    def test_uniform_logits_loss_is_log_vocab(self):
        logits = torch.zeros(1, 2, 5)
        targets = torch.tensor([[0, 1]])
        mask = torch.tensor([[1.0, 1.0]])
        assert abs(masked_cross_entropy(logits, targets, mask) - math.log(5)) < 1e-6

    def test_zero_mask_gives_zero_loss(self):
        logits = torch.randn(2, 3, 7)
        targets = torch.zeros(2, 3, dtype=torch.long)
        mask = torch.zeros(2, 3)
        assert masked_cross_entropy(logits, targets, mask) == 0.0

    def test_mask_selects_which_positions_count(self):
        # two positions; position 0 correct, position 1 wrong
        logits = torch.tensor([[[10.0, 0.0, -10.0, -10.0],
                                [-10.0, -10.0, -10.0, 10.0]]])  # [1,2,4]
        targets = torch.tensor([[0, 1]])
        good = torch.tensor([[1.0, 0.0]])
        bad = torch.tensor([[0.0, 1.0]])
        both = torch.tensor([[1.0, 1.0]])
        l_good = masked_cross_entropy(logits, targets, good)
        l_bad = masked_cross_entropy(logits, targets, bad)
        l_both = masked_cross_entropy(logits, targets, both)
        assert l_good < 1e-4                     # prompt-like position ignored
        assert l_bad > 0.1                        # response position counts
        assert abs(l_both - (l_good + l_bad) / 2) < 1e-3   # mean of the two


# ---------------------------------------------------------------------------
# Synthetic data + vocabulary adaptation
# ---------------------------------------------------------------------------


class TestSyntheticData:
    def test_deterministic(self):
        a = make_synthetic_instructions(50, seed=7)
        b = make_synthetic_instructions(50, seed=7)
        assert a == b

    def test_count_and_fields(self):
        ex = make_synthetic_instructions(123, seed=1)
        assert len(ex) == 123
        for row in ex:
            assert set(row) == {"instruction", "input", "output"}
            assert isinstance(row["instruction"], str)
            assert isinstance(row["output"], str)
            assert row["output"].endswith(".")

    def test_ascii_only_charset(self):
        allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                      "0123456789 .,?'\n:!-")
        for row in make_synthetic_instructions(200, seed=3):
            for text in (row["instruction"], row["input"], row["output"]):
                assert set(text) <= allowed, text

    def test_output_is_the_suffix_of_the_example(self):
        for row in make_synthetic_instructions(30, seed=5):
            full = format_example(row["instruction"], row["input"], row["output"])
            prompt = format_prompt(row["instruction"], row["input"])
            assert full == prompt + row["output"]


class TestVocabAdaptation:
    def test_drop_counts_and_keeps_clean(self):
        # full ascii-ish vocab EXCEPT the digits 0 and 9 (the two offenders)
        base = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                   "12345678 .?,\n:!'-") - {"0", "9"}
        stoi = {c: i for i, c in enumerate(sorted(base))}
        examples = [
            {"instruction": "hi", "input": "", "output": "ok."},       # clean
            {"instruction": "x9", "input": "", "output": "ok."},       # digit 9
            {"instruction": "hi", "input": "", "output": "nope??"},    # clean ('?' ok)
            {"instruction": "hi", "input": "z0b", "output": "ok."},    # digit 0 in input
        ]
        kept, report = adapt_examples_to_vocab(examples, stoi, drop=True)
        assert report["kept"] == 2
        assert report["dropped"] == 2
        assert report["dropped_by"]["instruction"] == 1
        assert report["dropped_by"]["input"] == 1
        assert set(report["sample_unknown_chars"]) == {"0", "9"}

    def test_drop_false_raises_loudly(self):
        stoi = {"a": 0, "b": 1}
        examples = [{"instruction": "a", "input": "", "output": "z"}]
        with pytest.raises(ConfigError, match="outside the corpus vocabulary"):
            adapt_examples_to_vocab(examples, stoi, drop=False)

    def test_jsonl_roundtrip_and_validation(self, tmp_path):
        p = tmp_path / "inst.jsonl"
        save_jsonl(EXAMPLES, str(p))
        loaded = load_jsonl(str(p))
        assert loaded == EXAMPLES
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"instruction": "x", "output": 7}\n', encoding="utf-8")
        with pytest.raises(ConfigError, match="output"):
            load_jsonl(str(bad))


# ---------------------------------------------------------------------------
# Packed response-masked dataset
# ---------------------------------------------------------------------------


class TestInstructionDataset:
    def _ds(self, seq_len=256, examples=None, seed=0):
        examples = examples or EXAMPLES
        stoi, _ = build_vocab_from_examples(examples)
        return InstructionDataset(examples, stoi, seq_len=seq_len,
                                  block_size=256, pack_seed=seed)

    def test_batch_shapes_and_types(self):
        ds = self._ds()
        x, y, mask = ds.get_batch(4, seed=1)
        assert x.shape == (4, 256) and y.shape == (4, 256)
        assert mask.shape == (4, 256)
        assert x.dtype == torch.long and y.dtype == torch.long
        assert mask.dtype == torch.float32
        assert bool(((mask == 0) | (mask == 1)).all())

    def test_shift_by_one(self):
        x, y, _ = self._ds().get_batch(2, seed=1)
        assert bool((y[:, :-1] == x[:, 1:]).all())

    def test_deterministic_batches(self):
        ds = self._ds()
        a = ds.get_batch(3, seed=42)
        b = ds.get_batch(3, seed=42)
        assert all(bool((u == v).all()) for u, v in zip(a, b))

    def test_mask_counts_only_response_chars(self):
        # with a big seq_len nothing is truncated/padded: every response char
        # is a target exactly once across all windows
        ds = self._ds(seq_len=256)
        total = sum(sum(m) for _, _, m in ds.windows)
        expected = sum(len(ex["output"]) for ex in EXAMPLES)
        assert total == expected

    def test_first_mask_position_always_prompt(self):
        # w[1] is always inside a prompt (responses never start at char 0),
        # so mask[0] == 0 in every window
        ds = self._ds(seq_len=64)
        for _, _, m in ds.windows:
            assert m[0] == 0

    def test_truncation_is_silently_safe(self):
        # seq_len 24 -> chunk 25: arithmetic examples (~40+17 chars) get
        # truncated, but batches still come out with correct shapes
        ds = self._ds(seq_len=24)
        x, y, mask = ds.get_batch(4, seed=1)
        assert x.shape == (4, 24)
        assert bool(((mask == 0) | (mask == 1)).all())

    def test_requires_examples(self):
        with pytest.raises(ConfigError, match="at least one"):
            InstructionDataset([], {}, seq_len=16)

    def test_seq_len_must_fit_block_size(self):
        stoi, _ = build_vocab_from_examples(EXAMPLES)
        with pytest.raises(ConfigError, match="block_size"):
            InstructionDataset(EXAMPLES, stoi, seq_len=64, block_size=32)


# ---------------------------------------------------------------------------
# End-to-end: SFT learns AND generation follows the format
# ---------------------------------------------------------------------------


def make_arith_examples(n=40, seed=0):
    """One task family with a uniform answer envelope — a tiny model can
    memorise it strongly, which is what the generation test needs."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randrange(2, 10), rng.randrange(2, 10)
        out.append({"instruction": f"What is {a} times {b}?",
                    "input": "", "output": f"the answer is {a * b}."})
    return out


def make_word_case_examples(n=40, seed=0):
    """uppercase task over 5 words (5 distinct answers, repeated): the whole
    mapping is memorisable to near-zero loss by a tiny model, so greedy
    generation reproduces the exact expected answer deterministically."""
    rng = random.Random(seed)
    words = ["cat", "sun", "moon", "star", "tree"]
    order = [words[i % len(words)] for i in range(n)]
    rng.shuffle(order)
    return [
        {"instruction": f"Write the word {w} in uppercase.",
         "input": "", "output": f"the answer is {w.upper()}."}
        for w in order
    ]


def make_small_sft(tmp_path, iters=150, examples=None, n_examples=48, seed_s=7):
    """Train a tiny GPT on the given examples; return everything needed."""
    examples = examples if examples is not None else \
        make_synthetic_instructions(n_examples, seed=seed_s)
    stoi, itos = build_vocab_from_examples(examples)
    train, val = train_val_split(examples, 0.12, seed=1)
    train_ds = InstructionDataset(train, stoi, seq_len=80, block_size=128, pack_seed=2)
    val_ds = InstructionDataset(val, stoi, seq_len=80, block_size=128, pack_seed=2)
    model = GPT(GPTConfig(vocab_size=len(stoi), block_size=128, n_layer=2,
                          n_head=2, n_embd=64, dropout=0.0))
    trainer = SFTTrainer(
        model, train_ds, val_ds, device=torch.device("cpu"), batch_size=8,
        learning_rate=1e-3, weight_decay=0.1, grad_clip=1.0,
        max_iters=iters, warmup_iters=10, min_lr=1e-5,
        eval_interval=max(10, iters // 3), eval_iters=8,
        log_interval=max(10, iters // 3), save_interval=10 ** 9,
        run_dir=str(tmp_path), run_name="sft-test", dtype="fp32", seed=3,
    )
    return trainer, model, stoi, itos, train, val


class TestSFTEndToEnd:
    def test_loss_decreases_and_accuracy_jumps(self, tmp_path):
        trainer, model, *_ = make_small_sft(tmp_path)
        loss0, acc0 = trainer.evaluate()
        trainer.run()
        loss1, acc1 = trainer.evaluate()
        assert acc0 < 0.2                     # chance before training
        assert loss1 < 0.5 * loss0            # the objective descends
        assert acc1 > 0.5                     # response tokens get predicted

    def test_generation_follows_the_format(self, tmp_path):
        # one task family with 5 distinct answers: strong memorisation ->
        # greedy reproduction of the EXACT expected answer works
        trainer, model, stoi, itos, train, _ = make_small_sft(
            tmp_path, iters=350, examples=make_word_case_examples(40, seed=9))
        trainer.run()
        picked = (train[0], train[7], train[23])
        for ex in picked:
            prompt = format_prompt(ex["instruction"], ex.get("input", ""))
            ids = torch.tensor([stoi[c] for c in prompt], dtype=torch.long)
            model.eval()
            with torch.no_grad():
                out, _ = generate(model, ids.unsqueeze(0), max_new_tokens=25,
                                  temperature=1.0, top_k=1)
            reply = "".join(itos[i] for i in out[0].tolist())[len(prompt):]
            assert ex["output"] in reply[: len(ex["output"]) + 2], (ex, reply)

        # and a NEVER-SEEN instruction still gets the learned envelope
        # ("near" is spelled with letters that DO exist in this vocab)
        unseen = {"instruction": "Write the word near in uppercase.", "input": "",
                  "output": "the answer is NEAR."}
        prompt = format_prompt(unseen["instruction"], "")
        ids = torch.tensor([stoi[c] for c in prompt], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            out, _ = generate(model, ids.unsqueeze(0), max_new_tokens=15,
                              temperature=1.0, top_k=1)
        reply = "".join(itos[i] for i in out[0].tolist())[len(prompt):]
        assert reply.startswith("the answer is"), reply

    def test_sft_checkpoint_roundtrip(self, tmp_path):
        trainer, model, stoi, itos, train, _ = make_small_sft(
            tmp_path, iters=80, examples=make_arith_examples(30, seed=4))
        trainer.run()
        ckpt_path = trainer.save_checkpoint(tag="final")

        payload = load_checkpoint(str(ckpt_path))
        assert payload["config"]["kind"] == "sft"
        assert payload["config"]["arch"]["n_embd"] == 64

        # rebuild a fresh model from the checkpoint and generate identically
        fresh = GPT(GPTConfig(**payload["config"]["arch"]))
        fresh.load_state_dict(payload["model_state"])
        prompt = format_prompt(train[0]["instruction"], train[0].get("input", ""))
        ids = torch.tensor([stoi[c] for c in prompt], dtype=torch.long)

        def gen(m):
            m.eval()
            with torch.no_grad():
                out, _ = generate(m, ids.unsqueeze(0), max_new_tokens=30,
                                  temperature=1.0, top_k=1)
            return out[0].tolist()

        assert gen(model) == gen(fresh)