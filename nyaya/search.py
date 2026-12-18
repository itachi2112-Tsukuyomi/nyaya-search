"""Hybrid search: BM25 and vector rankings merged with reciprocal rank fusion.

RRF (Cormack et al., 2009) scores a document by sum(1 / (k + rank)) over the
rankings it appears in. It needs no score normalisation, which matters here
because BM25 scores are unbounded while cosine similarities lie in [-1, 1].
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import psycopg

from .bm25 import BM25Index
from .vector import VectorStore

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class SearchResult:
    ids: list[tuple[str, float]]
    took_ms: float


class Searcher:
    def __init__(self, index_dir: str = "data/index", dsn: str | None = None):
        self.dsn = dsn or os.getenv("DATABASE_URL", "postgresql://postgres@127.0.0.1:5432/nyaya")
        self.bm25 = BM25Index.load(index_dir)
        self.vectors = VectorStore(self.dsn)
        self.meta = psycopg.connect(self.dsn, autocommit=True)

    def search(self, query: str, mode: str = "hybrid", k: int = 10, depth: int = 100) -> SearchResult:
        t0 = time.perf_counter()
        if mode == "bm25":
            ids = self.bm25.search(query, k)
        elif mode == "vector":
            ids = self.vectors.search(query, k)
        elif mode == "hybrid":
            lexical = [d for d, _ in self.bm25.search(query, depth)]
            dense = [d for d, _ in self.vectors.search(query, depth)]
            ids = reciprocal_rank_fusion([lexical, dense])[:k]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return SearchResult(ids, (time.perf_counter() - t0) * 1000)

    def details(self, ids: list[str]) -> dict[str, dict]:
        rows = self.meta.execute(
            "SELECT id, title, citation, case_id, decision_date, judges, year, snippet "
            "FROM judgments WHERE id = ANY(%s)", (ids,)).fetchall()
        cols = ["id", "title", "citation", "case_id", "decision_date", "judges", "year", "snippet"]
        return {r[0]: dict(zip(cols, r)) for r in rows}
