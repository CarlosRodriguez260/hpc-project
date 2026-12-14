"""Retrieval quality evaluation: recall@k of pgvector HNSW vs brute-force ground truth.

Usage (from implementations/baseline):
    python evaluate_retrieval.py [path_to_benchmark_queries.json] [k]

Defaults to ../test_cases/benchmark_queries.json and k=5.
Ground truth = exact brute-force top-k; candidate = pgSearch top-k.
Writes results/retrieval_eval_<timestamp>.json and prints a summary.

Requires: postgres-pgvector running with patient_summaries populated, and Ollama
running (query embeddings use the nomic-embed-text model).
"""

import json
import os
import statistics
import sys
import time

import retrieval

RESULTS_DIR = "results"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "../test_cases/benchmark_queries.json"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    with open(path, encoding="utf-8") as f:
        query_set = json.load(f)

    per_query = []
    recalls = []
    for q in query_set["queries"]:
        bf = retrieval.bruteForce(q["text"], k=k)
        pg = retrieval.pgSearch(q["text"], k=k)

        bf_ids = [d[0] for d in bf]
        pg_ids = [d[0] for d in pg]
        gt_size = max(1, len(bf_ids))  # ground-truth set size (capped by k)
        hits = len(set(pg_ids) & set(bf_ids))
        recall = hits / gt_size
        recalls.append(recall)

        per_query.append({
            "id": q["id"],
            "query": q["text"],
            "k": k,
            "ground_truth_ids": [str(i) for i in bf_ids],
            "pg_ids": [str(i) for i in pg_ids],
            "hits": hits,
            "recall_at_k": recall,
        })
        print(f"[{q['id']}] recall@{k} = {recall:.2f}  ({hits}/{len(bf_ids)})")

    mean_recall = statistics.mean(recalls) if recalls else 0.0
    print(f"\nMean recall@{k} across {len(recalls)} queries: {mean_recall:.4f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"retrieval_eval_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"queries_file": path, "k": k,
                            "corpus_size": retrieval.corpusSize(),
                            "mean_recall_at_k": mean_recall,
                            "timestamp": ts},
                   "per_query": per_query},
                  f, indent=2, default=str)
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
