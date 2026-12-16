"""Stage 3 — distributed brute-force retrieval (MPI + numpy, MPI + numba CUDA).

Load phase (timed as `matrix_load`): rank r loads rows
`[r·N/P, (r+1)·N/P)` from pgvector into a local numpy matrix and computes
row norms once.

Query phase (timed as `retrieval`, split `embed_query` / `local_search` /
`allreduce`):
1. rank 0 embeds the query via Ollama (`search_query: ` prefix) and
   broadcasts the 768-vector;
2. every rank scores its rows (`local_search`):
   - CPU: `scores = (A @ q) / (|A|_rows * |q|)` — the same cosine-similarity
     math the baseline computes with scipy, but as one distributed GEMV;
   - GPU: grid-stride numba CUDA GEMV against the resident device partition;
3. each rank selects its local top-k (argpartition) and sends only
   `P × k` (id, doc, score) triples to rank 0 (`allreduce`);
4. rank 0 merges, applies `SIM_THRESHOLD` and returns the baseline's
   `[[id, doc], ...]` format.

`pgSearch` mode is the baseline pgvector-HNSW query kept as-is for the
"ANN vs distributed-exact" recall table.
"""

import json
import time
import urllib.error
import urllib.request

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from mpi_util import partition_bounds


def embed_query(text: str, url: str, model: str, prefix: str) -> np.ndarray:
    """One query embedding via Ollama (same call shape as the baseline)."""
    payload = json.dumps(
        {"model": model, "input": prefix + text}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/api/embed", data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise ConnectionError(
            "Could not reach Ollama — is it running? (ollama serve)"
        ) from e
    return np.asarray(data["embeddings"][0])


def load_partition(conn_info: str, table: str, rank_id: int, n_ranks: int):
    """Load this rank's contiguous `ORDER BY patient_id` slice of the matrix."""
    with psycopg.connect(conn_info) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {table}")
            total = cur.fetchone()[0]

    start, end = partition_bounds(total, rank_id, n_ranks)
    with psycopg.connect(conn_info) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT patient_id, content, embedding FROM {table} "
                f"ORDER BY patient_id LIMIT %s OFFSET %s",
                (end - start, start),
            )
            rows = cur.fetchall()

    ids = [str(r[0]) for r in rows]
    docs = [r[1] for r in rows]
    if rows:
        matrix = np.vstack([r[2].to_numpy() for r in rows])
    else:
        matrix = np.empty((0, 768), dtype=np.float32)
    return ids, docs, matrix, total, start


def cpu_scores(matrix: np.ndarray, row_norms: np.ndarray,
               q: np.ndarray) -> np.ndarray:
    """Baseline-equivalent cosine scores as one distributed GEMV.

    Baseline scipy math is `1 - dot(q, row) / (|q| * |row|)`; doing the dot
    products with a single matrix-vector product keeps every row's arithmetic
    identical to the baseline's per-row `np.dot` while exposing the matvec as
    the timed HPC kernel.
    """
    q_norm = np.linalg.norm(q)
    dots = matrix @ q  # float32 @ float64 -> float64 GEMV
    # Baseline: `1 - cosine(q,row)` where scipy's cosine is a *distance*,
    # so the score is plain cosine similarity = dot / (|q| |row|).
    return dots / (row_norms * q_norm)


def local_topk(scores: np.ndarray, k: int, ids: list[str], docs: list[str],
               offset: int) -> list[tuple[int, float, str, str]]:
    """Local top-k payloads: (global_row, score, id, doc)."""
    n = scores.size
    if n == 0:
        return []
    take = min(k, n)
    idx = np.argpartition(scores, n - take)[n - take:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return [(int(offset + i), float(scores[i]), ids[int(i)], docs[int(i)])
            for i in idx]


def merge_topk(candidates: list[tuple[int, float, str, str]],
               k: int, sim_threshold: float) -> list[list[str]]:
    """Rank 0 merge: baseline-equivalent threshold + descending top-k."""
    if not candidates:
        return []
    scores = np.asarray([c[1] for c in candidates], dtype=np.float64)
    order = np.argsort(scores)[::-1][: min(k, scores.size)]
    top = [candidates[i] for i in order]
    return [[c[2], c[3]] for c in top if c[1] >= sim_threshold]


def pg_search(conn_info: str, table: str, user_input: str, url: str,
              model: str, prefix: str, k: int,
              sim_threshold: float) -> list[list]:
    """Baseline pgvector-HNSW query, kept as-is for the ANN comparison."""
    q = embed_query(user_input, url, model, prefix)
    with psycopg.connect(conn_info) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT patient_id, content, embedding <=> %s AS distance
                FROM {table}
                WHERE (embedding <=> %s) <= %s
                ORDER BY distance ASC
                LIMIT %s
                """,
                (q, q, 1 - sim_threshold, k),
            )
            rows = cur.fetchall()
    return [[str(row[0]), row[1]] for row in rows]


def corpus_size(conn_info: str, table: str) -> int:
    with psycopg.connect(conn_info) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {table}")
            return cur.fetchone()[0]
