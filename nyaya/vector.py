"""Dense retrieval: Sentence-Transformers embeddings stored in pgvector.

Each judgment is split into passages of ~200 words. Only the first few
passages are embedded: in reported judgments they hold the case title,
headnote and the issue for consideration, which is where the gist of a case
is. A judgment's vector score is the cosine similarity of its best passage.
"""

from __future__ import annotations

import os

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_WORDS = 200
CHUNKS_PER_DOC = int(os.getenv("CHUNKS_PER_DOC", "3"))

_model = None


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device=os.getenv("EMBEDDING_DEVICE", "cpu"))
    return _model


def chunks(title: str, text: str, n: int = CHUNKS_PER_DOC, size: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    out = []
    for i in range(0, min(len(words), n * size), size):
        out.append(f"{title}. " + " ".join(words[i:i + size]))
    return out or [title]


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    return model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)


class VectorStore:
    def __init__(self, dsn: str):
        self.conn = psycopg.connect(dsn, autocommit=True)
        register_vector(self.conn)
        # Higher ef_search = better HNSW recall at some latency cost.
        self.ef_search = 200
        self.conn.execute("SET hnsw.ef_search = 200")

    def search(self, query: str, k: int = 100, candidates: int = 300) -> list[tuple[str, float]]:
        """Top-k (judgment_id, cosine similarity of best passage)."""
        candidates = max(candidates, 3 * k)  # several passages per judgment
        # HNSW returns at most ef_search rows, so widen it for deep searches.
        ef = min(1000, max(200, candidates))
        if ef != self.ef_search:
            self.conn.execute(f"SET hnsw.ef_search = {ef}")
            self.ef_search = ef
        q = embed([query])[0]
        rows = self.conn.execute(
            "SELECT judgment_id, 1 - (embedding <=> %s) AS sim FROM judgment_chunks "
            "ORDER BY embedding <=> %s LIMIT %s",
            (q, q, candidates),
        ).fetchall()
        best: dict[str, float] = {}
        for jid, sim in rows:
            if sim > best.get(jid, -1.0):
                best[jid] = float(sim)
        return sorted(best.items(), key=lambda kv: -kv[1])[:k]
