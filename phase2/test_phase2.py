"""Tests for the Phase 2 data pipeline (tests/test_phase2.py).

Run with:  python -m pytest phase2 -q
or as part of:  python -m pytest -q
"""

from __future__ import annotations

import random

import pytest
import torch

from mygpt.config import Config, ConfigError
from mygpt.config import default_config
from phase2.prepare_data import (
    SequenceDataset,
    build_vocab,
    clean_document,
    clean_documents,
    decode_tokens,
    deduplicate,
    documents_to_tokens,
    load_documents,
    run_pipeline,
    train_val_split,
)

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class TestLoadDocuments:
    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(ConfigError, match="not a directory"):
            load_documents(str(tmp_path / "nope"), allow_empty=True)

    def test_no_files_raises(self, tmp_path):
        with pytest.raises(ConfigError, match="no .txt files"):
            load_documents(str(tmp_path))

    def test_no_files_ok_when_allow_empty(self, tmp_path):
        assert load_documents(str(tmp_path), allow_empty=True) == []

    def test_reads_txt_files_sorted(self, tmp_path):
        (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
        (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
        docs = load_documents(str(tmp_path))
        assert docs == ["alpha", "beta"]

    def test_undecodable_file_raises(self, tmp_path):
        (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\x00not-utf8")
        with pytest.raises(ConfigError, match="cannot decode"):
            load_documents(str(tmp_path))


# ---------------------------------------------------------------------------
# Cleaning / normalisation
# ---------------------------------------------------------------------------


class TestCleaning:
    def test_no_silent_modification(self):
        """A clean document with nothing to fix comes back identical,
        and the report says nothing changed (Rule: never silently modify)."""
        text, rep = clean_document("Hello, world!\n")
        assert text == "Hello, world!\n"
        assert rep.n_crlf_unified == 0
        assert rep.n_control_removed == 0

    def test_unifies_crlf_and_cr(self):
        text, rep = clean_document("a\r\nb\rc")
        assert text == "a\nb\nc"
        assert rep.n_crlf_unified == 2  # one CRLF + one lone CR

    def test_removes_control_chars_but_keeps_nl_tab(self):
        text, rep = clean_document("a\x00b\x1fc\td\n")
        assert text == "abc\td\n"
        assert rep.n_control_removed == 2

    def test_lowercase_is_explicit_and_counted(self):
        text, rep = clean_document("Hi THERE", lowercase=True)
        assert text == "hi there"
        # changed chars: H, T, H, E, R, E  ('i' is already lowercase) = 6
        assert rep.n_lowercased == 6

    def test_nfc_normalisation(self):
        # "é" as e + combining accent (U+0065 U+0301) -> precomposed U+00E9
        decomposed = "e\u0301"  # two code points
        text, rep = clean_document(decomposed)
        assert text == "\u00e9"  # one code point
        assert rep.n_nfc_changed == 1

    def test_rejects_non_string(self):
        with pytest.raises(TypeError, match="expects str"):
            clean_document(123)  # type: ignore[arg-type]

    def test_clean_documents_drops_empty(self):
        # Only truly empty documents are dropped; whitespace-only docs are
        # kept (dropping them would be a silent data modification).
        docs, rep = clean_documents(["hello", "   ", "\x00\x00", "world"])
        assert docs == ["hello", "   ", "world"]
        assert rep.n_docs_empty_dropped == 1
        assert rep.n_docs == 4


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


class TestDeduplicate:
    def test_removes_exact_duplicates_keeps_order(self):
        docs = ["a", "b", "a", "c", "b"]
        unique, n = deduplicate(docs)
        assert unique == ["a", "b", "c"]
        assert n == 2

    def test_no_duplicates(self):
        unique, n = deduplicate(["x", "y"])
        assert unique == ["x", "y"]
        assert n == 0


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


class TestSplit:
    def test_sizes_sum_and_val_fraction(self):
        docs = [f"doc{i}" for i in range(100)]
        train, val = train_val_split(docs, val_split=0.2, seed=42)
        assert len(train) + len(val) == 100
        assert len(val) == 20

    def test_deterministic_given_seed(self):
        docs = [f"doc{i}" for i in range(50)]
        a_train, a_val = train_val_split(docs, 0.2, seed=7)
        b_train, b_val = train_val_split(docs, 0.2, seed=7)
        assert a_train == b_train and a_val == b_val

    def test_different_seeds_differ(self):
        docs = [f"doc{i}" for i in range(50)]
        a, _ = train_val_split(docs, 0.2, seed=1)
        b, _ = train_val_split(docs, 0.2, seed=2)
        assert a != b

    def test_rejects_bad_val_split(self):
        with pytest.raises(ConfigError, match="val_split"):
            train_val_split(["a"], 1.5, seed=0)
        with pytest.raises(ConfigError, match="val_split"):
            train_val_split(["a"], -0.1, seed=0)


# ---------------------------------------------------------------------------
# Vocabulary + tokens
# ---------------------------------------------------------------------------


class TestVocabTokens:
    def test_vocab_covers_corpus(self):
        docs = ["hello", "world!"]
        stoi, itos = build_vocab(docs)
        assert set(stoi) == {"h", "e", "l", "o", "w", "r", "d", "!"}
        assert len(stoi) == 8
        assert all(itos[stoi[c]] == c for c in stoi)

    def test_documents_to_tokens_reversible(self):
        docs = ["ab", "cd"]
        stoi, itos = build_vocab(docs)
        ids = documents_to_tokens(docs, stoi)
        assert ids == [stoi["a"], stoi["b"], stoi["c"], stoi["d"]]
        assert "".join(itos[i] for i in ids) == "abcd"


# ---------------------------------------------------------------------------
# SequenceDataset: shapes + the Phase 1 shift
# ---------------------------------------------------------------------------

SEQ_TOKENS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 10 tokens


class TestSequenceDataset:
    def test_shapes(self):
        ds = SequenceDataset(SEQ_TOKENS, seq_len=4)
        x, y = ds.get_batch(batch_size=3, seed=0)
        assert x.shape == (3, 4) and y.shape == (3, 4)
        assert x.dtype == torch.long

    def test_target_is_input_shifted_by_one(self):
        ds = SequenceDataset(SEQ_TOKENS, seq_len=4)
        x, y = ds.get_batch(batch_size=50, seed=3)  # many draws -> all windows
        # For every (b, i) with i+1 < seq_len: y[b, i] == x[b, i+1]
        assert bool((y[:, :-1] == x[:, 1:]).all())

    def test_len_counts_valid_starts(self):
        assert len(SequenceDataset(SEQ_TOKENS, seq_len=4)) == 6  # 10 - 4

    def test_too_short_corpus_raises_on_batch(self):
        ds = SequenceDataset([0, 1, 2], seq_len=4)
        assert len(ds) == 0
        with pytest.raises(ConfigError, match="too short"):
            ds.get_batch(batch_size=1)

    def test_seq_len_1_minimal_case(self):
        ds = SequenceDataset([7, 9], seq_len=1)
        x, y = ds.get_batch(batch_size=1, seed=0)
        assert x[0, 0] == 7 and y[0, 0] == 9

    def test_batch_size_1(self):
        x, y = SequenceDataset(SEQ_TOKENS, seq_len=4).get_batch(1, seed=1)
        assert x.shape == (1, 4)

    def test_invalid_seq_len_rejected(self):
        with pytest.raises(ConfigError, match="seq_len"):
            SequenceDataset(SEQ_TOKENS, seq_len=0)

    def test_non_sequence_tokens_rejected(self):
        with pytest.raises(TypeError, match="tokens"):
            SequenceDataset("not-a-list", seq_len=4)

    def test_seq_len_above_block_size_rejected(self):
        with pytest.raises(ConfigError, match="block_size"):
            SequenceDataset(SEQ_TOKENS, seq_len=128, block_size=64)

    def test_invalid_batch_rejected(self):
        ds = SequenceDataset(SEQ_TOKENS, seq_len=4)
        with pytest.raises(ConfigError, match="batch_size"):
            ds.get_batch(0)

    def test_reproducible_with_seed(self):
        ds = SequenceDataset(SEQ_TOKENS, seq_len=4)
        a = ds.get_batch(4, seed=99)
        b = ds.get_batch(4, seed=99)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------

DEMO_DOCS = [
    "The cat sat on the mat.\nThe dog ran.\n",
    "The cat sat on the mat.\nThe dog ran.\n",  # exact duplicate
    "Rivers flow to the sea.\n",
]


class TestPipeline:
    def test_full_pipeline_stats_are_exact(self):
        result = run_pipeline(
            documents=list(DEMO_DOCS), seq_len=8, val_split=0.5, seed=1, dedupe=True
        )
        s = result.stats
        assert s.n_documents_raw == 3
        assert s.n_documents_after_dedupe == 2
        assert s.n_duplicates_removed == 1
        assert s.n_tokens == len(result.train_tokens) + len(result.val_tokens)
        assert s.vocab_size == len(result.stoi)

    def test_lowercase_flag_changes_stats(self):
        up = run_pipeline(documents=DEMO_DOCS, seq_len=8, val_split=0.5, seed=1, lowercase=True)
        assert up.stats.lowercase is True
        assert "T" not in up.stoi  # uppercases were folded away

    def test_dedupe_off_keeps_duplicates(self):
        no_dedupe = run_pipeline(documents=DEMO_DOCS, seq_len=8, val_split=0.5, seed=1, dedupe=False)
        assert no_dedupe.stats.n_documents_after_dedupe == 3
        assert no_dedupe.stats.n_duplicates_removed == 0

    def test_crosses_config_data_settings(self, tmp_path):
        """Config-driven (Rule 6): seq_len from YAML is honoured, and the
        model.block_size contract is enforced."""
        yaml_cfg = tmp_path / "cfg.yaml"
        yaml_cfg.write_text(
            "model:\n  block_size: 64\n\ndata:\n  seq_len: 64\n"
            "  data_path: 'unused-in-this-test'\n",
            encoding="utf-8",
        )
        cfg = Config.from_yaml(yaml_cfg)  # seq_len 64, block_size 64
        result = run_pipeline(config=cfg, documents=DEMO_DOCS, val_split=0.5, seed=1)
        assert result.stats.seq_len == 64

    def test_block_size_contract_enforced(self):
        cfg = default_config()
        cfg.data.seq_len = 1000     # > model.block_size (128)
        with pytest.raises(ConfigError, match="block_size"):
            run_pipeline(config=cfg, documents=DEMO_DOCS)

    def test_decode_tokens_round_trip(self):
        result = run_pipeline(documents=DEMO_DOCS, seq_len=8, val_split=0.5, seed=1)
        x, _ = result.train_dataset.get_batch(1, seed=5)
        text = decode_tokens(x[0].tolist(), result.itos)
        # The decoded window is a substring of the token stream text.
        stream = "".join(result.itos[i] for i in result.train_tokens)
        assert text in stream
        assert len(text) == 8

    def test_empty_documents_handled(self):
        result = run_pipeline(documents=["", "   ", "hello"], seq_len=4, val_split=0.5, seed=1)
        # only the truly empty doc is dropped; whitespace-only is kept
        assert result.stats.n_documents_after_clean == 2
        assert result.stats.vocab_size == len(set("   hello"))