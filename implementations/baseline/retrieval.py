import psycopg
import numpy as np
import urllib.request
from pgvector.psycopg import register_vector
import json
from scipy.spatial.distance import cosine

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text:v1.5" 
CONN_INFO = "postgresql://hpc_user:hpc_password@localhost:5432/hpc_db"
SIM_THRESHOLD = 0.55

def topK(scores, k, ids, docs):
    keep = np.flatnonzero(scores > 0) 
    if keep.size == 0:
        return []               
    top = keep[np.argsort(scores[keep])[::-1][:k]]
    return [[ids[i], docs[i]] for i in top]

def corpusSize() -> int:
    """Number of embedded rows in patient_summaries (for benchmark metadata)."""
    with psycopg.connect(CONN_INFO) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM patient_summaries")
            return cur.fetchone()[0]


def bruteForce(user_input, k=5):
    with psycopg.connect(CONN_INFO) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT patient_id, content, embedding FROM patient_summaries")
            rows = cur.fetchall()
            conn.close()

    ids = [r[0] for r in rows]
    docs = [r[1] for r in rows]
    matrix = np.vstack([r[2].to_numpy() for r in rows])

    payload = json.dumps({"model": EMBED_MODEL, "input": "search_query: " + user_input}).encode("utf-8")
    req = urllib.request.Request(
                OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
            )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise ConnectionError("Could not reach Ollama — is it running? (ollama serve)") from e

    q = np.asarray(data["embeddings"][0])

    scores = [s if(s := 1 - cosine(q,row)) >= SIM_THRESHOLD else 0.0 for row in matrix]
    
    top = topK(np.asarray(scores), k, ids, docs)
    return top

def pgSearch(user_input, k=5):
    payload = json.dumps({"model": EMBED_MODEL, "input": "search_query: " + user_input}).encode("utf-8")
    req = urllib.request.Request(
                OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
            )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
            raise ConnectionError("Could not reach Ollama — is it running? (ollama serve)") from e

    q = np.asarray(data["embeddings"][0])

    with psycopg.connect(CONN_INFO) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT patient_id, content, embedding <=> %s AS distance
                FROM patient_summaries
                WHERE (embedding <=> %s) <= %s
                ORDER BY distance ASC
                LIMIT %s
                """,
                (q, q, 1-SIM_THRESHOLD, k)
            )
            rows = cur.fetchall()
            conn.close()

    top = [[row[0], row[1]] for row in rows]
    return top