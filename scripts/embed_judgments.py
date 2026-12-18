"""Embed judgment passages into pgvector and build the HNSW index.

    python scripts/embed_judgments.py --limit 25000
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import psycopg  # noqa: E402
from pgvector.psycopg import register_vector  # noqa: E402

from nyaya.corpus import iter_judgments, searchable_text  # noqa: E402
from nyaya.db import HNSW_INDEX, SCHEMA  # noqa: E402
from nyaya.vector import chunks, embed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=25_000)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--batch", type=int, default=2000, help="passages per embedding/COPY batch")
    args = ap.parse_args()

    dsn = os.getenv("DATABASE_URL", "postgresql://postgres@127.0.0.1:5432/nyaya")
    with psycopg.connect(dsn) as conn:
        conn.execute(SCHEMA)
        register_vector(conn)
        conn.execute("DROP INDEX IF EXISTS judgment_chunks_hnsw")
        conn.execute("TRUNCATE judgment_chunks")
        pending: list[tuple[str, int, str]] = []
        done, t0 = 0, time.time()

        def flush():
            nonlocal done
            vecs = embed([p[2] for p in pending])
            with conn.cursor().copy(
                "COPY judgment_chunks (judgment_id, chunk_no, embedding) FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                copy.set_types(["text", "int4", "vector"])
                for (jid, no, _), v in zip(pending, vecs):
                    copy.write_row((jid, no, np.asarray(v, dtype=np.float32)))
            conn.commit()
            done += len(pending)
            pending.clear()
            print(f"  {done:,} passages embedded ({done / (time.time() - t0):.0f}/s)", flush=True)

        for doc in iter_judgments(args.raw, args.limit):
            for no, text in enumerate(chunks(doc.get("title") or "", searchable_text(doc))):
                pending.append((doc["id"], no, text))
            if len(pending) >= args.batch:
                flush()
        if pending:
            flush()
        print("building HNSW index...", flush=True)
        t1 = time.time()
        conn.execute("SET maintenance_work_mem = '1GB'")
        conn.execute(HNSW_INDEX)
        conn.commit()
        print(f"HNSW index built in {time.time() - t1:.0f}s; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
