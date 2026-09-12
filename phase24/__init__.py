"""Phase 24 — Retrieval-Augmented Generation (RAG).

The model can only answer what it memorised. RAG gives it a way to LOOK
THINGS UP at answer time: chunk a corpus, embed the chunks into a vector
store, retrieve the passages most relevant to a question, and inject them
into the prompt as context. The model still generates every token — RAG
never replaces the model, it informs it (roadmap: Phases 24).

Components:
    chunking.py     text -> overlapping chunks
    embeddings.py   chunk -> vector  (hand-written TF-IDF or OUR OWN GPT)
    vector_store.py vectors + metadata, cosine search, persist/load
    retriever.py    chunk + embed + store -> RAGRetriever; prompt injection
    build_index.py  CLI: data/raw -> a saved index
    ask.py          CLI: index + checkpoint -> answer a question
"""