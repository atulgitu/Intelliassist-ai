"""
Chunking + search part.

There are two ways to search:
1. BERT mode  -> sentence-transformers embeddings stored in FAISS (semantic search)
2. TF-IDF mode -> normal keyword search with scikit-learn

BERT is the main one. I kept TF-IDF also because it is fast, works without
downloading any model, and I used it to compare results in the evaluation.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def split_into_chunks(pages, chunk_size=800, overlap=150):
    """
    Breaks every page into smaller pieces.
    I split on paragraphs/sentences first so a chunk doesn't cut a sentence
    in the middle. Overlap is added so the meaning is not lost at the border.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages:
        for piece in splitter.split_text(page["text"]):
            chunks.append({
                "id": len(chunks),
                "text": piece,
                "source": page["source"],
                "page": page["page"],
            })
    return chunks


def load_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    # normalize=True so that FAISS distance works like cosine similarity
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


class BertStore:
    """Semantic search using MiniLM (a small BERT model) + FAISS"""

    name = "BERT + FAISS"

    def __init__(self, embeddings=None):
        # the app passes a cached model so it is not loaded again on every click
        self.embeddings = embeddings or load_embeddings()
        self.db = None

    def build(self, chunks):
        from langchain_community.vectorstores import FAISS
        texts = [c["text"] for c in chunks]
        metas = [{"id": c["id"], "source": c["source"], "page": c["page"]} for c in chunks]
        self.db = FAISS.from_texts(texts, self.embeddings, metadatas=metas)

    def search(self, query, k=4):
        if self.db is None:
            return []
        results = self.db.similarity_search_with_score(query, k=k)
        out = []
        for doc, dist in results:
            # FAISS gives squared L2 distance (d). For normalized vectors
            # d = 2 - 2*cos, so cos = 1 - d/2
            score = 1 - float(dist) / 2
            out.append({
                "text": doc.page_content,
                "source": doc.metadata["source"],
                "page": doc.metadata["page"],
                "id": doc.metadata["id"],
                "score": round(score, 3),
            })
        return out


class TfidfStore:
    """Keyword based search. No model download needed."""

    name = "TF-IDF"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = None
        self.chunks = []

    def build(self, chunks):
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, query, k=4):
        if self.matrix is None:
            return []
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix)[0]
        top = np.argsort(sims)[::-1][:k]
        out = []
        for i in top:
            c = self.chunks[i]
            out.append({**c, "score": round(float(sims[i]), 3)})
        return out


def make_store(mode="bert", embeddings=None):
    if mode == "bert":
        return BertStore(embeddings)
    return TfidfStore()
