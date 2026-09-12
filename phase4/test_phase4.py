"""Tests for the Phase 4 BPE tokenizer (phase4/test_phase4.py).

Run:  python -m pytest phase4 -q
"""

from __future__ import annotations

import json

import pytest

from mygpt.config import ConfigError
from phase4.bpe import BPETokenizer, DEFAULT_SPECIAL_TOKENS

CORPUS = [
    "The quick brown fox jumps over the lazy dog.\n",
    "Pack my box with five dozen liquor jugs.\n",
    "Sphinx of black quartz, judge my vow.\n",
    "Alice was beginning to get very tired of sitting by her sister.\n",
    "The quick brown fox jumps over the lazy dog.\n",   # repeated on purpose
]

SPECIAL_TEXT = "<BOS>hello<USER>how are you<EOS>"   # all chars in CORPUS


def make_tok(vocab_size=96, min_frequency=2, texts=None, seed=None):
    tok = BPETokenizer()
    tok.train(texts or CORPUS, target_vocab_size=vocab_size,
              min_frequency=min_frequency)
    return tok


class TestTraining:
    def test_specials_get_lowest_ids(self):
        tok = make_tok(vocab_size=90)
        for i, s in enumerate(DEFAULT_SPECIAL_TOKENS):
            assert tok._stoi[s] == i
        assert tok.unknown_token in tok.special_tokens

    def test_vocab_size_respected(self):
        tok = make_tok(vocab_size=120)
        assert tok.vocab_size <= 120

    def test_vocab_size_too_small_rejected(self):
        with pytest.raises(ConfigError, match="too small"):
            BPETokenizer().train(CORPUS, target_vocab_size=5)

    def test_training_is_deterministic(self):
        a = make_tok(vocab_size=110)
        b = make_tok(vocab_size=110)
        assert a._stoi == b._stoi
        assert a._pair_rank == b._pair_rank

    def test_min_frequency_filters_rare_pairs(self):
        strict = make_tok(vocab_size=200, min_frequency=3)
        loose = make_tok(vocab_size=200, min_frequency=1)
        assert strict.n_merges <= loose.n_merges

    def test_most_frequent_pair_merged_first(self):
        """'quick' has 'q u i c k'; on a corpus where 'The ' repeats most,
        the first merge should be the most frequent bigram."""
        tok = BPETokenizer()
        tok.train(["The The The The The The The The The xyz\n"], 40, 2)
        # 'T h' is the dominant bigram -> the first merge should be ('T','h')
        first = list(tok._pair_rank.items())[0][0]
        assert tok._itos[first[0]] == "T"
        assert tok._itos[first[1]] == "h"


class TestEncodeDecode:
    def test_round_trip_exact_in_vocab_text(self):
        """Exact round-trip holds for any text whose characters are all in
        the training vocabulary. Out-of-vocab chars become <UNK> (lossy) —
        that is covered by test_unknown_char_becomes_unk."""
        tok = make_tok()
        # Every char here appears in CORPUS (uppercase T/P/S/A, lowercase,
        # spaces, '.', ',', '\n').
        in_vocab_texts = [
            "the lazy dog.",
            "Alice was beginning",
            "Pack my box",
            "jumps over the lazy dog",
            "The\nSphinx",
            "  spaced  out  ",
        ] + CORPUS
        for text in in_vocab_texts:
            assert tok.decode(tok.encode(text)) == text, f"failed on {text!r}"

    def test_round_trip_unicode(self):
        tok = make_tok(texts=["naïve façade, résumé — déjà vu ☕\n"])
        text = "naïve façade"
        assert tok.decode(tok.encode(text)) == text

    def test_special_tokens_stay_atomic(self):
        tok = make_tok()
        ids = tok.encode(SPECIAL_TEXT)
        assert tok._stoi["<BOS>"] in ids
        assert tok._stoi["<EOS>"] in ids
        # decode(encode) recovers them verbatim
        assert tok.decode(ids) == SPECIAL_TEXT

    def test_empty_text(self):
        tok = make_tok()
        assert tok.encode("") == []
        assert tok.decode([]) == ""

    def test_unknown_char_becomes_unk(self):
        tok = make_tok(texts=["abc def"])
        # '☃' never seen in training -> <UNK>
        ids = tok.encode("a☃b")
        assert tok._stoi["<UNK>"] in ids
        # round-trip is now LOSSY at the unknown char (documented)
        assert tok.decode(ids) == "a<UNK>b"

    def test_ids_are_in_range(self):
        tok = make_tok()
        ids = tok.encode(" ".join(CORPUS))
        assert all(0 <= i < tok.vocab_size for i in ids)

    def test_encode_rejects_non_str(self):
        tok = make_tok()
        with pytest.raises(TypeError, match="str"):
            tok.encode(123)  # type: ignore[arg-type]

    def test_decode_rejects_bad_input(self):
        tok = make_tok()
        with pytest.raises(TypeError, match="list of ints"):
            tok.decode("nope")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="not in the vocabulary"):
            tok.decode([tok.vocab_size + 999])

    def test_not_trained_raises(self):
        with pytest.raises(RuntimeError, match="not trained"):
            BPETokenizer().encode("hello")


class TestMergeApplication:
    def test_repeated_bigram_becomes_single_token(self):
        tok = BPETokenizer()
        tok.train(["ababababab abababab abab\n"], 20, 2)
        ids = tok.encode("abababab")
        # 'a b' should merge first -> 'ab' tokens, then 'ab ab' if frequent
        assert tok._itos[ids[0]] == "ab" or tok._itos[ids[0]] in ("ab", "abab")

    def test_merges_cannot_touch_specials(self):
        tok = make_tok()
        for (a, b) in tok._pair_rank:
            assert a not in {tok._stoi[s] for s in tok.special_tokens}
            assert b not in {tok._stoi[s] for s in tok.special_tokens}


class TestSerialization:
    def test_save_load_round_trip(self, tmp_path):
        tok = make_tok(vocab_size=110)
        d = tmp_path / "tok"
        tok.save(str(d))
        # artefacts exist
        assert (d / "vocab.json").exists()
        assert (d / "merges.txt").exists()
        assert (d / "tokenizer.json").exists()

        tok2 = BPETokenizer.load(str(d))
        assert tok2._stoi == tok._stoi
        assert tok2._pair_rank == tok._pair_rank
        assert tok2.special_tokens == tok.special_tokens

        # encoding behaviour is identical after a save/load cycle
        text = "The quick brown fox <USER> jumps over the lazy dog."
        assert tok2.encode(text) == tok.encode(text)
        assert tok2.decode(tok2.encode(text)) == text

    def test_merges_txt_has_json_escaped_tokens(self, tmp_path):
        """Tokens containing spaces must survive the merges.txt format."""
        tok = BPETokenizer()
        tok.train(["the cat the cat the cat the cat the cat the cat\n"], 40, 2)
        d = tmp_path / "tok"
        tok.save(str(d))
        lines = (d / "merges.txt").read_text("utf-8").strip().splitlines()
        assert len(lines) == tok.n_merges
        # every line is a compact JSON array of exactly two strings
        for line in lines:
            pair = json.loads(line)
            assert isinstance(pair, list) and len(pair) == 2
            assert all(isinstance(s, str) for s in pair)
        # and the file survives a save/load cycle with a space-token first
        tok2 = BPETokenizer.load(str(d))
        assert tok2.encode("the cat") == tok.encode("the cat")

    def test_vocab_json_reloads_clean(self, tmp_path):
        tok = make_tok()
        d = tmp_path / "t"
        tok.save(str(d))
        vocab = json.loads((d / "vocab.json").read_text("utf-8"))
        assert len(vocab) == tok.vocab_size


class TestStats:
    def test_report_numbers(self):
        tok = make_tok(vocab_size=130)
        assert tok.stats.vocab_size == tok.vocab_size
        assert tok.stats.n_merges == tok.vocab_size - len(DEFAULT_SPECIAL_TOKENS) - tok.stats.n_base_chars
        assert tok.stats.n_texts == len(CORPUS)
        assert "BPE training report" in tok.stats.summary()