"""Stage 2 — partitioned embedding + rank-local pgvector upserts.

Same Ollama endpoint/model/prefixes and the same batching as the baseline
`data_embedder.py`; the document slices from stage 1 are embedded by their
owning rank and upserted concurrently (pgvector handles concurrent inserts,
no single-writer bottleneck at rank 0). Rank 0 performs the DDL
(drop/create/index, byte-identical SQL to the baseline) before the workers
insert, and verifies `SELECT count(*)` equals N afterwards.

Optional `fastembed` backend (ONNX on CPU, one instance per rank) is the
plan's "CPU vs GPU embedding backend" sweep variant.
"""

import json
import time
import urllib.request

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DDL_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS patient_summaries;

CREATE TABLE IF NOT EXISTS patient_summaries (
    patient_id UUID PRIMARY KEY,
    gender TEXT,
    birth_date TEXT,
    death_date TEXT,
    ssn TEXT,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding vector(768)
);

CREATE INDEX ON patient_summaries USING hnsw (embedding vector_cosine_ops);
"""

UPSERT_SQL = """
INSERT INTO patient_summaries (patient_id, gender, birth_date, death_date, ssn, content, metadata, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
ON CONFLICT (patient_id) DO UPDATE SET
    content = EXCLUDED.content,
    metadata = EXCLUDED.metadata,
    embedding = EXCLUDED.embedding;
"""

_fastembed_model = None


def embed_texts_ollama(texts: list[str], batch_size: int,
                       url: str, model: str,
                       max_attempts: int = 5, backoff_s: float = 2.0) -> list[list[float]]:
    """Embed `texts` via Ollama's /api/embed, preserving order (baseline logic).

    Retries each batch with exponential backoff: on Windows, Ollama's internal
    llama-server runner intermittently dies/restarts under concurrent requests
    (its proxy returns HTTP 400 "... actively refused ..." or drops the
    connection). Embedding is idempotent, so retrying is safe.
    """
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            f"{url}/api/embed", data=payload,
            headers={"Content-Type": "application/json"},
        )
        last_err = "unknown"
        for attempt in range(1, max_attempts + 1):
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                embeddings.extend(data["embeddings"])
                break
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:200]}"
            except TimeoutError:
                last_err = "timeout"
            except urllib.error.URLError as e:
                last_err = f"{type(e.reason).__name__}: {e.reason}"
            if attempt < max_attempts:
                time.sleep(backoff_s * attempt)
        else:
            raise ConnectionError(
                f"Ollama embed failed after {max_attempts} attempts "
                f"(last error: {last_err}) — server busy/runner restarting?"
            )
    return embeddings


def embed_texts_fastembed(texts: list[str], batch_size: int) -> list[list[float]]:
    """Optional CPU variant: fastembed ONNX model, one instance per rank."""
    global _fastembed_model
    if _fastembed_model is None:
        from fastembed import TextEmbedding

        _fastembed_model = TextEmbedding(
            model_name="nomic-ai/nomic-embed-text-v1.5", threads=1
        )
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for vec in _fastembed_model.embed(batch):
            out.append(np.asarray(vec, dtype=np.float64).tolist())
    return out


def embed_texts(texts: list[str], batch_size: int, backend: str,
                url: str, model: str) -> list[list[float]]:
    if backend == "fastembed":
        return embed_texts_fastembed(texts, batch_size)
    return embed_texts_ollama(texts, batch_size, url, model)


def recreate_table(conn_info: str) -> None:
    """Rank 0 only: baseline-identical DDL for the pgvector table + HNSW index."""
    with psycopg.connect(conn_info) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(DDL_SQL)
        conn.commit()


def upsert_rows(conn_info: str, rows: list[tuple]) -> None:
    """Rank-local upsert of one document partition."""
    with psycopg.connect(conn_info) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, rows)
        conn.commit()


def count_rows(conn_info: str, table: str) -> int:
    with psycopg.connect(conn_info) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {table}")
            return cur.fetchone()[0]


def make_rows(local_df, embeddings: list[list[float]]) -> list[tuple]:
    """Baseline-identical row payloads for one rank's document slice."""
    return [
        (
            row["Id"],
            row["GENDER"],
            row["BIRTHDATE"],
            row["DEATHDATE"],
            row["SSN"],
            row["content"],
            json.dumps({"city": row["CITY"], "state": row["STATE"],
                        "deceased": row["DEATHDATE"] is not None}),
            emb,
        )
        for row, emb in zip(local_df.iter_rows(named=True), embeddings)
    ]
