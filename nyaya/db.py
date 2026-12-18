SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS judgments (
    id            TEXT PRIMARY KEY,
    title         TEXT,
    citation      TEXT,
    case_id       TEXT,
    decision_date TEXT,
    judges        TEXT,
    disposal      TEXT,
    year          INT,
    snippet       TEXT
);

CREATE TABLE IF NOT EXISTS judgment_chunks (
    id         BIGSERIAL PRIMARY KEY,
    judgment_id TEXT NOT NULL REFERENCES judgments(id) ON DELETE CASCADE,
    chunk_no   INT  NOT NULL,
    embedding  vector(384) NOT NULL
);
"""

HNSW_INDEX = """
CREATE INDEX IF NOT EXISTS judgment_chunks_hnsw
    ON judgment_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
"""
