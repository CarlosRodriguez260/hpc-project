import json
import time
import urllib.request
import psycopg
from pgvector.psycopg import register_vector
import timing

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text:v1.5" 
CONN_INFO = "postgresql://hpc_user:hpc_password@localhost:5432/hpc_db"

def embed_texts(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Embed texts via Ollama's /api/embed, preserving order."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = json.dumps({"model": EMBED_MODEL, "input": batch}).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ConnectionError("Could not reach Ollama — is it running? (ollama serve)") from e
        embeddings.extend(data["embeddings"])
    return embeddings


def dataEmbedder(documents):
    """Embed the corpus and upsert into pgvector.

    Returns sub-stage timings {'embedding_http', 'db_write'} (seconds) so the
    offline reference can be compared against the parallel implementation.
    """
    texts = ["search_document: " + doc for doc in documents["content"].to_list()]
    embeddings, t_embed = timing.measure("embedding_http", embed_texts, texts)

    t_db0 = time.perf_counter()
    with psycopg.connect(CONN_INFO) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            # Made like this for timing purposes later on
            cur.execute("""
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
            """)

            rows = [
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
                for row, emb in zip(documents.iter_rows(named=True), embeddings)
            ]

            cur.executemany(
                """
                INSERT INTO patient_summaries (patient_id, gender, birth_date, death_date, ssn, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (patient_id) DO UPDATE SET
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding;
                """,
                rows,
            )
        conn.commit()
        conn.close()

    return {"embedding_http": t_embed["embedding_http"],
            "db_write": time.perf_counter() - t_db0}