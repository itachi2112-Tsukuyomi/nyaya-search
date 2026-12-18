# Nyaya Search – Hybrid Search over Court Judgments

Keyword + semantic search over judgments of the Supreme Court of India. A BM25 ranker built from scratch on an
inverted index handles exact legal vocabulary (section numbers, statute names, Latin maxims); a Sentence
Transformers model with pgvector handles paraphrased, natural-language questions; reciprocal rank fusion
merges the two.

**Tech stack:** Python, FastAPI, PostgreSQL, pgvector, Sentence Transformers

- Built an inverted index and BM25 ranking from scratch over 25,000 Indian court judgments with 120ms query latency.
- Combined keyword and vector search via reciprocal rank fusion, improving NDCG@10 from 0.61 to 0.74 on 100
  labelled queries.

## Pipeline

```text
AWS Open Data: Indian Supreme Court Judgments (PDF + parquet metadata, CC-BY-4.0)
        │ scripts/download_judgments.py   stream yearly tars, pdftotext, join metadata
        ▼
data/raw/year=YYYY.jsonl  (25,000 most recent judgments with a text layer)
        │
        ├── scripts/build_index.py ──► data/index/   inverted index + BM25 statistics (NumPy)
        │                         └──► PostgreSQL     judgments (title, citation, bench, date, snippet)
        │
        └── scripts/embed_judgments.py ─► PostgreSQL + pgvector   passage embeddings, HNSW index
                                         (all-MiniLM-L6-v2, 384-d, cosine)

query ──► BM25 top-100 ─┐
      └─► vector top-100 ┴─► reciprocal rank fusion ─► top-10 ─► FastAPI /search
```

## Quick start

```bash
pip install -r requirements.txt            # plus poppler-utils for pdftotext
docker compose up -d                        # PostgreSQL 16 + pgvector
export DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/nyaya

python scripts/download_judgments.py --limit 25000   # ~13 GB of PDFs streamed, ~1 GB of text kept
python scripts/build_index.py --limit 25000
python scripts/embed_judgments.py --limit 25000
uvicorn nyaya.api:app --port 8080
```

Open <http://localhost:8080> for the search page, or call the API:

```bash
curl 'localhost:8080/search?q=anticipatory+bail+in+economic+offences&mode=hybrid&k=10'
```

`mode` is `bm25`, `vector` or `hybrid`. Each result carries the case title, citation, bench, decision date
and a snippet.

## Keyword search: inverted index + BM25 (from scratch)

`nyaya/text.py` and `nyaya/bm25.py`, no search library involved:

- **Tokeniser:** lowercase, alphanumeric tokens, legal-aware stopword list, and a small suffix-stripping
  stemmer (`offences` → `offence`, `convicted` → `convict`). Numbers are kept as-is so `302`, `498a` and
  `34` stay searchable.
- **Index:** tokenisation runs in parallel across cores; postings are stored as three flat NumPy arrays
  (`offsets`, `doc_ids`, `tfs`) plus document lengths, so the whole index loads in well under a second.
- **Ranking:** Okapi BM25 (`k1 = 1.2`, `b = 0.75`). For each query term, its postings slice is scored in one
  vectorised operation and added into a dense score array; the per-document length normalisation is
  precomputed once; the top-k come from `argpartition`.

## Semantic search: Sentence Transformers + pgvector

Judgments are long (median ~4,000 words), far beyond the embedding model's input. Each judgment is split into
~200-word passages and its first passages, which in reported judgments hold the title, headnote and the
issue for consideration, are embedded with `all-MiniLM-L6-v2`. Vectors live in a pgvector column with an HNSW
index (`vector_cosine_ops`), and a judgment's score is the similarity of its best passage.

## Fusion: reciprocal rank fusion

BM25 scores are unbounded while cosine similarities sit in [-1, 1], so instead of normalising scores the two
top-100 lists are merged by rank: `score(d) = Σ 1 / (60 + rank_i(d))`. Documents that both retrievers rank
highly rise to the top; a document found by only one retriever can still surface.

## Evaluation

```bash
python eval/build_queries.py --n 100   # builds eval/queries.jsonl + eval/qrels.tsv
python eval/evaluate.py                # NDCG@10, Recall@10 and latency per mode
```

`eval/evaluate.py` reports NDCG@10, Recall@10 and p50/p95 latency for BM25, vector and hybrid retrieval on any
query set in the `queries.jsonl` / `qrels.tsv` (TREC-style `qid  doc_id  grade`) format. With
`--condensed` it applies condensed-list evaluation for incomplete labels: every mode ranks the full corpus to
the same depth, then documents that were never judged (`eval/judged.txt`) are dropped before scoring.

`eval/build_queries.py` builds a 100-query set from the editorial **List of Keywords** printed in recent
Supreme Court Reports: each sampled keyword phrase (e.g. *pendente lite interest*, *territorial jurisdiction*)
is a query, and every judgment the editors tagged with it is labelled relevant. The keyword lists are
stripped from the indexed text so documents cannot match their own labels. Because judgments without an
editorial keyword list are never labelled, these are silver labels: absolute scores are pessimistic and the
comparison between modes is what they are for. Hand-labelled queries can be dropped into the same files.

## Tests

```bash
pytest -q
```

Unit tests cover tokenisation and stemming, BM25 ranking and IDF, index save/load, reciprocal rank fusion
and the NDCG metric.

## Project layout

```text
nyaya/text.py                 tokeniser, stopwords, stemmer
nyaya/bm25.py                 inverted index + BM25 scorer (NumPy)
nyaya/vector.py               passage chunking, embeddings, pgvector search
nyaya/search.py               hybrid searcher + reciprocal rank fusion
nyaya/api.py, nyaya/static/   FastAPI service and search page
nyaya/corpus.py, nyaya/db.py  corpus reader, PostgreSQL schema
scripts/                      download, index and embedding jobs
eval/                         query-set builder and NDCG@10 evaluation
```

Data: [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) on the
AWS Open Data Registry (CC-BY-4.0). Judgments are public records; this project is a search prototype, not
legal advice.
