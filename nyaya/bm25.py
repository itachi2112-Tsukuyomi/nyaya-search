"""Inverted index and Okapi BM25 ranking, built from scratch on NumPy.

Layout on disk (``data/index/``):
  vocab.json       term -> term id (ids are positions in the postings arrays)
  postings.npz     offsets[int64, V+1], doc_ids[int32], tfs[int32], doc_len[int32]
  docs.json        doc index -> judgment id

The postings for term t are ``doc_ids[offsets[t]:offsets[t+1]]`` (sorted by
doc index) with matching term frequencies in ``tfs``. Scoring a query adds a
vectorised BM25 contribution per query term into one float32 array of size N.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .text import tokenize


def _term_counts(text: str) -> tuple[Counter, int]:
    tokens = tokenize(text)
    return Counter(tokens), len(tokens)


class BM25Index:
    def __init__(self, vocab: dict[str, int], offsets: np.ndarray, doc_ids: np.ndarray,
                 tfs: np.ndarray, doc_len: np.ndarray, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.vocab, self.offsets, self.doc_ids, self.tfs = vocab, offsets, doc_ids, tfs
        self.doc_len, self.docs = doc_len, docs
        self.k1, self.b = k1, b
        self.n_docs = len(docs)
        avgdl = float(doc_len.mean()) if len(doc_len) else 1.0
        # Per-document part of the BM25 denominator, precomputed once.
        self.norm = (k1 * (1 - b + b * doc_len / avgdl)).astype(np.float32)

    # ---- building ----------------------------------------------------------

    @classmethod
    def build(cls, docs: Iterable[tuple[str, str]], workers: int = 4) -> "BM25Index":
        """Build from (judgment_id, text) pairs, tokenising in parallel."""
        ids, texts = [], []
        for doc_id, text in docs:
            ids.append(doc_id)
            texts.append(text)
        postings: dict[str, list[tuple[int, int]]] = {}
        doc_len = np.zeros(len(ids), dtype=np.int32)
        with Pool(workers) as pool:
            for i, (counts, length) in enumerate(pool.imap(_term_counts, texts, chunksize=64)):
                doc_len[i] = length
                for term, tf in counts.items():
                    postings.setdefault(term, []).append((i, tf))
        vocab_terms = sorted(postings)
        vocab = {t: i for i, t in enumerate(vocab_terms)}
        offsets = np.zeros(len(vocab_terms) + 1, dtype=np.int64)
        for i, t in enumerate(vocab_terms):
            offsets[i + 1] = offsets[i] + len(postings[t])
        doc_ids = np.empty(offsets[-1], dtype=np.int32)
        tfs = np.empty(offsets[-1], dtype=np.int32)
        for i, t in enumerate(vocab_terms):
            plist = postings.pop(t)  # free memory as we go
            arr = np.asarray(plist, dtype=np.int32)
            doc_ids[offsets[i]:offsets[i + 1]] = arr[:, 0]
            tfs[offsets[i]:offsets[i + 1]] = arr[:, 1]
        return cls(vocab, offsets, doc_ids, tfs, doc_len, ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "vocab.json").write_text(json.dumps(self.vocab))
        (path / "docs.json").write_text(json.dumps(self.docs))
        np.savez(path / "postings.npz", offsets=self.offsets, doc_ids=self.doc_ids, tfs=self.tfs,
                 doc_len=self.doc_len)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        path = Path(path)
        arr = np.load(path / "postings.npz")
        return cls(json.loads((path / "vocab.json").read_text()), arr["offsets"], arr["doc_ids"],
                   arr["tfs"], arr["doc_len"], json.loads((path / "docs.json").read_text()))

    # ---- querying ----------------------------------------------------------

    def idf(self, df: int) -> float:
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (judgment_id, score) pairs."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        matched = False
        for term, qtf in Counter(tokenize(query)).items():
            tid = self.vocab.get(term)
            if tid is None:
                continue
            matched = True
            start, end = self.offsets[tid], self.offsets[tid + 1]
            docs = self.doc_ids[start:end]
            tf = self.tfs[start:end].astype(np.float32)
            weight = self.idf(end - start) * qtf
            scores[docs] += weight * tf * (self.k1 + 1) / (tf + self.norm[docs])
        if not matched:
            return []
        k = min(k, self.n_docs)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.docs[i], float(scores[i])) for i in top if scores[i] > 0]
