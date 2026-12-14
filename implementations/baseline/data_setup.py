import data_extractor
import document_builder
import data_embedder
import timing
import json
import os
import time

PRINT_DFS = False
RESULTS_DIR = "results"

# Run all the functions in sequence here
def main():
    """Offline corpus build with per-stage timing.

    Stages recorded: extraction, document_building, embedding (with
    embedding_http / db_write sub-stages), offline_total.
    Results are written to results/offline_setup_<corpus>p_<timestamp>.json.
    """
    t0 = time.perf_counter()
    print("0: Starting Synthea Data Ingestion...")

    (tables, table_names), t_ext = timing.measure("extraction", data_extractor.dataExtractor, PRINT_DFS)
    print(f"1: Synthea Extraction Done ({len(tables)} tables loaded) [{t_ext['extraction']:.3f}s]")

    documents, t_doc = timing.measure("document_building", document_builder.documentBuilder, tables)
    print(f"2: Document Creation Done [{t_doc['document_building']:.3f}s]")

    sub_stages, t_emb = timing.measure("embedding", data_embedder.dataEmbedder, documents)
    print(f"3: Embedding Injection Done [{t_emb['embedding']:.3f}s]")

    stages = {**t_ext, **t_doc, **t_emb}
    if isinstance(sub_stages, dict):
        stages.update(sub_stages)
    stages["offline_total"] = time.perf_counter() - t0

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    corpus = documents.height
    out_path = os.path.join(RESULTS_DIR, f"offline_setup_{corpus}p_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"corpus_size": corpus,
                            "tables": table_names,
                            "timestamp": ts},
                   "stages": stages},
                  f, indent=2, default=str)

    print("\n=== Offline stage summary (seconds) ===")
    for stage, secs in stages.items():
        print(f"{stage:20s} {secs:10.3f}")
    print(f"\nResults written to: {out_path}")

if __name__ == "__main__":
    main()
