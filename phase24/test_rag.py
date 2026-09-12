"""Tests for Phase 24 — RAG (phase24/test_rag.py).

Run:  python -m pytest phase24 -q

Covers: chunking (sizes/overlap/coverage/min-filter), tokenization,
hand-written cosine similarity, the lexical TF-IDF embedder, our own GPT
hidden-state embedder (determinism + self-retrieval), the vector store
(add/search/persist/load), real retrieval on tiny books, prompt injection,
the end-to-end pipeline plumbing, and the rag config section.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mygpt.config import ConfigError, default_config
from phase2.prepare_data import build_vocab
from phase12.gpt import GPT, GPTConfig
from phase24.chunking import chunk_documents, chunk_text, stats
from phase24.embeddings import (
    GPTEmbedder,
    TFIDFEmbedder,
    cosine_sim,
    embedder_for_store,
    tokenize_words,
)
from phase24.retriever import (
    RAGPipeline,
    RAGRetriever,
    build_index,
    build_rag_prompt,
)
from phase24.vector_store import Chunk, VectorStore

# tiny "books" with clearly distinct vocabularies (also cover the RAG
# prompt-template characters so vocab-based encoding never drops chars)
DOCS = {
    "cats.txt": (
        "Cats are small furry animals that purr. They chase mice and sleep "
        "all day. A cat says meow and drinks milk. Kittens play with yarn.\n"
        "Question: What does a cat say? Answer: meow.\n"
    ),
    "trains.txt": (
        "Trains run on iron rails. Locomotives pull long carriages. A steam "
        "train burns coal and blows a loud whistle. Stations announce the "
        "arrival of every train.\n"
    ),
    "cooking.txt": (
        "Cooking transforms raw food with heat. Chefs chop onions and stir "
        "pots. Recipes list ingredients and steps. A hot pan sizzles with "
        "butter and salt.\n"
    ),
}
DOC_NAMES = ["cats.txt", "trains.txt", "cooking.txt"]
DOC_TEXTS = [DOCS[n] for n in DOC_NAMES]

PROMPT_TEMPLATE_CHARS = "INSTRUCTION: CONTEXT: INPUT: OUTPUT: \n?.,'!-"


def vocab_for(docs):
    pool = set("".join(docs)) | set(PROMPT_TEMPLATE_CHARS)
    stoi = {c: i for i, c in enumerate(sorted(pool))}
    return stoi, {i: c for c, i in stoi.items()}


def tiny_model(vocab_size, block=64, n_embd=32):
    return GPT(GPTConfig(vocab_size=vocab_size, block_size=block, n_layer=2,
                         n_head=2, n_embd=n_embd, dropout=0.0))


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class TestChunking:
    def test_chunks_respect_size_and_overlap_cap(self):
        paras = "\n\n".join(f"paragraph number {i} " + "x" * 180 for i in range(6))
        chunks = chunk_text(paras, chunk_size=250, overlap=64, min_chunk_chars=1)
        assert len(chunks) >= 3
        for c in chunks:
            assert len(c) <= 250 + 64            # overlap may exceed the cap
        # consecutive chunks share the previous tail (overlap contract)
        for a, b in zip(chunks, chunks[1:]):
            assert b.startswith(a[-64:]) or len(a) < 64

    def test_every_character_is_covered(self):
        text = "Alpha text.\n\nBeta paragraph with more words.\n\n" + "Z" * 300
        chunks = chunk_text(text, chunk_size=120, overlap=30, min_chunk_chars=1)
        joined = "".join(chunks)
        for c in set(text.replace("\n\n", "\n")):
            assert c in joined

    def test_overlong_paragraph_hard_split(self):
        para = "Q" * 600
        chunks = chunk_text(para, chunk_size=250, overlap=50, min_chunk_chars=1)
        assert len(chunks) == 3                     # [0:250] [200:450] [400:600]
        # 600 original + 2 hard-window overlaps (50 each) + 2 cross-chunk
        # prepends (50 each) = 800 characters of Q
        assert "".join(chunks).count("Q") == 800
        assert chunks[1].startswith(chunks[0][-50:])
        assert chunks[2].startswith(chunks[1][-50:])

    def test_min_chunk_filter_drops_tiny(self):
        # "xy" cannot join either neighbour (both are already chunk_size),
        # so it becomes its own chunk -> dropped by min_chunk_chars
        text = "A" * 100 + "\n\nxy\n\n" + "B" * 100
        kept = chunk_text(text, chunk_size=100, overlap=0, min_chunk_chars=10)
        assert all(len(c) >= 10 for c in kept)
        assert "xy" not in "".join(kept)
        kept1 = chunk_text(text, chunk_size=100, overlap=0, min_chunk_chars=1)
        assert any("xy" in c for c in kept1)

    def test_chunk_documents_keeps_provenance(self):
        pairs = chunk_documents(DOC_TEXTS, chunk_size=80, overlap=10,
                                min_chunk_chars=1)
        assert pairs
        for text, src in pairs:
            assert 0 <= src < len(DOC_TEXTS)
        assert any(src == 1 and "train" in text.lower() for text, src in pairs)

    def test_stats(self):
        s = stats(["ab", "cdef", "ghi"])
        assert s["n"] == 3 and s["min"] == 2 and s["max"] == 4 and s["mean"] == 3.0
        assert stats([])["n"] == 0


# ---------------------------------------------------------------------------
# Tokenization + cosine
# ---------------------------------------------------------------------------


class TestTokenizeAndCosine:
    def test_tokenize_words(self):
        # contractions + internal apostrophes stay one token
        assert tokenize_words("Hello, WORLD! Don't-stop") == \
            ["hello", "world", "don't", "stop"]

    def test_cosine_exact(self):
        assert abs(cosine_sim([3, 4], [1, 0]) - 0.6) < 1e-12
        assert abs(cosine_sim([1, 0], [0, 1])) < 1e-12          # orthogonal
        assert abs(cosine_sim([2, 2], [2, 2]) - 1.0) < 1e-12
        assert cosine_sim([0, 0], [1, 0]) == 0.0                # zero vector

    def test_cosine_empty_raises(self):
        with pytest.raises(ConfigError, match="non-empty"):
            cosine_sim([], [1])


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------


class TestTFIDF:
    def setup_method(self):
        self.emb = TFIDFEmbedder().fit(["the cat sat on the mat",
                                        "the dog ran to the cat",
                                        "an aardvark walked alone"])

    def test_dim_and_norm(self):
        assert self.emb.dim == len(self.emb.vocab)
        v = self.emb.embed_text("the cat and a dog")
        assert v.shape == (self.emb.dim,)
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-6

    def test_deterministic(self):
        assert np.array_equal(self.emb.embed_text("cat dog"),
                              self.emb.embed_text("cat dog"))

    def test_rare_term_heavy(self):
        # both terms in one text with equal multiplicity: the rarer term
        # gets the higher weight (smoothed idf)
        v = self.emb.embed_text("the aardvark")
        idx_have = self.emb.vocab.index("aardvark")
        idx_common = self.emb.vocab.index("the")
        assert v[idx_have] > v[idx_common]

    def test_embed_sparse_matches_embed_text(self):
        ids, vals = self.emb.embed_sparse("the cat and a dog")
        assert ids.dtype == np.int32 and vals.dtype == np.float32
        assert list(ids) == sorted(ids.tolist())            # ascending
        dense = self.emb.embed_text("the cat and a dog")
        assert np.allclose(dense[ids], vals, atol=1e-6)     # same entries
        zero_rows = np.setdiff1d(np.arange(self.emb.dim), ids)
        assert np.allclose(dense[zero_rows], 0.0, atol=1e-7)
        assert abs(float(np.linalg.norm(vals)) - 1.0) < 1e-6

    def test_embed_sparse_empty_text(self):
        ids, vals = self.emb.embed_sparse("!?")
        assert len(ids) == 0 and vals.shape == (0,)

    def test_oov_text_gives_zero_vector(self):
        v = self.emb.embed_text("zzzzq!")
        assert float(np.linalg.norm(v)) == 0.0

    def test_unfitted_raises(self):
        with pytest.raises(ConfigError, match="fit"):
            TFIDFEmbedder().embed_text("x")


class TestGPTEmbedder:
    def setup_method(self):
        self.stoi, self.itos = vocab_for(DOC_TEXTS)
        torch.manual_seed(0)
        self.model = tiny_model(len(self.stoi))
        self.emb = GPTEmbedder(self.model, self.stoi)

    def test_dim_and_norm(self):
        v = self.emb.embed_text(DOCS["cats.txt"])
        assert v.shape == (32,)
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5

    def test_deterministic(self):
        a = self.emb.embed_text(DOCS["trains.txt"])
        b = self.emb.embed_text(DOCS["trains.txt"])
        assert np.array_equal(a, b)

    def test_same_text_is_self_similar(self):
        a = self.emb.embed_text("trains run on iron rails")
        assert abs(cosine_sim(a, a) - 1.0) < 1e-6

    def test_out_of_vocab_text_is_zero(self):
        v = self.emb.embed_text("\u2603\u2603\u2603")     # snowmen: not in vocab
        assert float(np.linalg.norm(v)) == 0.0

    def test_self_retrieval_finds_the_chunk(self):
        texts = list(DOCS.values())
        store = VectorStore(32)
        store.add_dense(np.stack([self.emb.embed_text(t) for t in texts]),
                        [Chunk(id=i, text=t, source=DOC_NAMES[i])
                         for i, t in enumerate(texts)])
        hits = store.search(self.emb.embed_text(texts[1]), top_k=1)
        assert hits[0].chunk.text == texts[1]
        assert hits[0].score > 0.999


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------


class TestVectorStore:
    def test_dense_add_search_order(self):
        store = VectorStore(3)
        store.add_dense(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),
                        [Chunk(id=i, text=f"c{i}") for i in range(3)])
        hits = store.search(np.array([0.9, 0.1, 0.0]), top_k=2)
        assert [h.chunk.id for h in hits] == [0, 1]
        assert hits[0].score > 0.99
        assert hits[1].score < 0.2

    def test_sparse_add_search_order(self):
        store = VectorStore(4)
        rows = [
            (np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32)),
            (np.array([1], dtype=np.int32), np.array([1.0], dtype=np.float32)),
            (np.array([2, 3], dtype=np.int32), np.array([0.8, 0.6], dtype=np.float32)),
        ]
        store.add_sparse(rows, [Chunk(id=i, text=f"c{i}") for i in range(3)])
        hits = store.search(np.array([1.0, 0.0, 0.0, 0.0]), top_k=1)
        assert hits[0].chunk.id == 0
        assert hits[0].score > 0.999

    def test_sparse_and_dense_agree(self):
        # the same vectors stored sparsely or densely must rank identically
        dense = np.array([[1.0, 0.2, 0.0], [0.0, 0.9, 1.0]])
        s_sparse, s_dense = VectorStore(3), VectorStore(3)
        rows = [(np.nonzero(r)[0].astype(np.int32), r[np.nonzero(r)])
                for r in dense]
        s_sparse.add_sparse(rows, [Chunk(0, "a"), Chunk(0, "b")])
        s_dense.add_dense(dense, [Chunk(0, "a"), Chunk(0, "b")])
        q = np.array([0.5, 0.5, 0.1])
        a, b = s_sparse.search(q, 2), s_dense.search(q, 2)
        assert [h.chunk.id for h in a] == [h.chunk.id for h in b]
        assert abs(a[0].score - b[0].score) < 1e-5

    def test_mixing_layouts_raises(self):
        store = VectorStore(3)
        store.add_dense(np.zeros((1, 3)), [Chunk(0, "a")])
        with pytest.raises(ConfigError, match="mix"):
            store.add_sparse([(np.array([0]), np.array([1.0]))],
                             [Chunk(0, "b")])

    def test_search_empty_returns_empty(self):
        store = VectorStore(4)
        assert store.search(np.zeros(4), top_k=3) == []

    def test_add_validation(self):
        store = VectorStore(3)
        with pytest.raises(ConfigError, match=r"\[N, 3\]"):
            store.add_dense(np.zeros((2, 4)), [Chunk(0, "a"), Chunk(0, "b")])
        with pytest.raises(ConfigError, match="but"):
            store.add_dense(np.zeros((2, 3)), [Chunk(0, "a")])

    def test_dense_persistence_roundtrip(self, tmp_path):
        store = VectorStore(2)
        store.add_dense(np.array([[1.0, 0.0], [0.3, 0.7]]),
                        [Chunk(id=0, text="first", source="a.txt"),
                         Chunk(id=1, text="second", source="b.txt")])
        store.save(str(tmp_path))
        clone = VectorStore.load(str(tmp_path))
        assert clone.dim == 2 and len(clone) == 2
        assert [c.text for c in clone.chunks] == ["first", "second"]
        assert [c.source for c in clone.chunks] == ["a.txt", "b.txt"]
        assert np.allclose(store.vectors(), clone.vectors())
        q = np.array([1.0, 0.0])
        assert clone.search(q, 1)[0].chunk.text == "first"

    def test_sparse_persistence_roundtrip(self, tmp_path):
        store = VectorStore(5000)                 # big vocab, few entries
        store.add_sparse(
            [(np.array([7, 88], dtype=np.int32),
              np.array([0.6, 0.8], dtype=np.float32)),
             (np.array([2024], dtype=np.int32),
              np.array([1.0], dtype=np.float32))],
            [Chunk(0, "alpha", source="a.txt"), Chunk(0, "beta", source="b.txt")],
        )
        store.save(str(tmp_path))
        clone = VectorStore.load(str(tmp_path))
        assert clone.dim == 5000 and clone.layout == "sparse"
        assert len(clone) == 2
        q = np.zeros(5000, dtype=np.float32)
        q[7], q[88] = 1.0, 1.0
        assert clone.search(q, 1)[0].chunk.text == "alpha"
        assert abs(clone.search(q, 1)[0].score -
                   store.search(q, 1)[0].score) < 1e-6

    def test_load_missing_raises(self, tmp_path):
        with pytest.raises(ConfigError, match="missing"):
            VectorStore.load(str(tmp_path))


# ---------------------------------------------------------------------------
# Retrieval (the real behavior)
# ---------------------------------------------------------------------------


class TestRetrieval:
    def build(self, mode="lexical", model=None, stoi=None):
        store, embedder, texts = build_index(
            DOC_TEXTS, DOC_NAMES, chunk_size=60, chunk_overlap=8,
            min_chunk_chars=1, embed_mode=mode, model=model, stoi=stoi)
        return RAGRetriever(store, embedder), texts

    def test_lexical_finds_the_train_chunk(self):
        retriever, _ = self.build(mode="lexical")
        hits = retriever.retrieve("iron rails locomotive whistle coal", top_k=1)
        assert hits[0].chunk.source == "trains.txt"
        assert "rail" in hits[0].chunk.text.lower()

    def test_lexical_finds_cat_milk(self):
        retriever, _ = self.build(mode="lexical")
        hits = retriever.retrieve("cat meow milk", top_k=1)
        assert hits[0].chunk.source == "cats.txt"

    def test_model_mode_self_retrieval(self):
        stoi, _ = vocab_for(DOC_TEXTS)
        torch.manual_seed(0)
        model = tiny_model(len(stoi))
        retriever, texts = self.build(mode="model", model=model, stoi=stoi)
        hits = retriever.retrieve(texts[1], top_k=1)
        assert hits[0].chunk.text == texts[1]

    def test_embedder_for_store_refits_lexical(self):
        # build a real store, save it, then rebuild the embedder from it
        retriever, _ = self.build(mode="lexical")
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            retriever.store.save(d)
            clone = VectorStore.load(d)
        emb = embedder_for_store(clone, "lexical")
        assert isinstance(emb, TFIDFEmbedder)
        # an identical query must reproduce an identical top hit
        hits = RAGRetriever(clone, emb).retrieve("iron rails locomotive", 1)
        assert hits[0].chunk.source == "trains.txt"

    def test_dim_mismatch_raises(self):
        store = VectorStore(7)
        emb = TFIDFEmbedder().fit(["a b c", "d e f"])
        with pytest.raises(ConfigError, match="dim"):
            RAGRetriever(store, emb)


# ---------------------------------------------------------------------------
# Prompt injection + pipeline
# ---------------------------------------------------------------------------


class TestPromptAndPipeline:
    def test_build_rag_prompt_shape(self):
        ctx = "[1] (source: trains.txt)\nTrains run on rails."
        p = build_rag_prompt("How do trains move?", ctx)
        assert p.startswith("INSTRUCTION: Answer the question")
        assert "CONTEXT:\n" in p
        assert "INPUT: How do trains move?" in p
        assert p.endswith("OUTPUT: ")

    def test_ask_full_cycle_plumbing(self):
        stoi, itos = vocab_for(DOC_TEXTS)
        torch.manual_seed(1)
        model = tiny_model(len(stoi))
        store, embedder, _ = build_index(
            DOC_TEXTS, DOC_NAMES, chunk_size=60, chunk_overlap=8,
            min_chunk_chars=1, embed_mode="lexical")
        pipe = RAGPipeline(RAGRetriever(store, embedder), model, stoi, itos,
                           top_k=2, max_new_tokens=25)
        ans = pipe.ask("What do trains run on?")
        assert ans.question == "What do trains run on?"
        assert ans.answer                      # the model DID generate text
        assert len(ans.contexts) == 2
        assert any(c["source"] == "trains.txt" for c in ans.contexts)
        assert "OUTPUT: " in ans.prompt
        assert "trains" in ans.prompt.lower()


# ---------------------------------------------------------------------------
# Config + build_index helper
# ---------------------------------------------------------------------------


class TestRagConfig:
    def test_defaults(self):
        cfg = default_config()
        assert cfg.rag.embed_mode == "lexical"
        assert cfg.rag.chunk_size == 512 and cfg.rag.top_k == 3

    def test_roundtrip_via_dict(self):
        from mygpt.config import Config
        cfg = Config.from_dict({"rag": {"embed_mode": "model", "top_k": 5}})
        assert cfg.rag.embed_mode == "model" and cfg.rag.top_k == 5
        assert Config.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()

    def test_overlap_must_be_smaller(self):
        from mygpt.config import Config
        with pytest.raises(ConfigError, match="overlap"):
            Config.from_dict({"rag": {"chunk_size": 100, "chunk_overlap": 100}})

    def test_bad_embed_mode_rejected(self):
        from mygpt.config import Config
        with pytest.raises(ConfigError, match="lexical"):
            Config.from_dict({"rag": {"embed_mode": "vectors"}})