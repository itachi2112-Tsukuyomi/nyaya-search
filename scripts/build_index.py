"""Build the BM25 index and load judgment metadata into PostgreSQL.

    python scripts/build_index.py --limit 25000
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg  # noqa: E402

from nyaya.bm25 import BM25Index  # noqa: E402
from nyaya.corpus import iter_judgments, searchable_text, snippet  # noqa: E402
from nyaya.db import SCHEMA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=25_000)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/index")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    docs = list(iter_judgments(args.raw, args.limit))
    print(f"{len(docs)} judgments")
    t0 = time.time()
    index = BM25Index.build(((d["id"], searchable_text(d)) for d in docs), workers=args.workers)
    index.save(args.out)
    print(f"BM25 index: {len(index.vocab):,} terms, {len(index.doc_ids):,} postings, "
          f"avg doc length {index.doc_len.mean():.0f} tokens, built in {time.time() - t0:.0f}s")

    with psycopg.connect(os.getenv("DATABASE_URL", "postgresql://postgres@127.0.0.1:5432/nyaya")) as conn:
        conn.execute(SCHEMA)
        # Upsert instead of TRUNCATE: re-running this script must not cascade
        # into (and wipe) the embeddings stored in judgment_chunks.
        conn.execute("CREATE TEMP TABLE staging (LIKE judgments) ON COMMIT DROP")
        with conn.cursor().copy(
            "COPY staging (id, title, citation, case_id, decision_date, judges, disposal, year, snippet) FROM STDIN"
        ) as copy:
            for d in docs:
                copy.write_row((d["id"], d.get("title"), d.get("citation"), d.get("case_id"),
                                d.get("decision_date"), d.get("judge"), d.get("disposal_nature"), d["year"],
                                snippet(d["text"], 80)))
        conn.execute("""
            INSERT INTO judgments SELECT * FROM staging
            ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, citation = EXCLUDED.citation,
                case_id = EXCLUDED.case_id, decision_date = EXCLUDED.decision_date, judges = EXCLUDED.judges,
                disposal = EXCLUDED.disposal, year = EXCLUDED.year, snippet = EXCLUDED.snippet""")
        conn.execute("DELETE FROM judgments WHERE id NOT IN (SELECT id FROM staging)")
    print("metadata loaded into PostgreSQL")


if __name__ == "__main__":
    main()
