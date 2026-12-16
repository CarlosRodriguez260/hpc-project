"""MPI entry point for the parallel Secure RAG implementation.

Subcommands (run under mpiexec, e.g. `mpiexec -n 4 python main_parallel.py ...`):

    hello        MPI hello-world test
    offline      stages 1+2: extraction/document_building/embedding/db_write
    benchmark    stage 3: distributed retrieval (+ security gates, no chatbot)
    security     stage 4: data-parallel scan of the shared security test set

Rank 0 is the orchestrator: it parses config, loads the query set,
broadcasts, gathers results and writes `results/*.json`. Worker ranks never
touch stdout (errors go to stderr).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import data_embedder_parallel
import data_extractor_parallel
import document_builder_parallel
import retrieval_parallel
import security_parallel
import mpi_util as mu
from mpi_util import comm, rank, size, root_print, barrier, collect_max, partition_bounds


# --------------------------------------------------------------------------
# MPI hello-world
# --------------------------------------------------------------------------
def cmd_hello(_args) -> None:
    greeting = f"hello from rank {rank} of {size} on {os.uname().nodename if hasattr(os, 'uname') else 'windows'}"
    messages = comm.gather(greeting, root=0)
    if rank == 0:
        for msg in messages:
            print(msg)


# --------------------------------------------------------------------------
# Stages 1 + 2: offline corpus build
# --------------------------------------------------------------------------
def cmd_offline(args) -> None:
    cfg = mu.broadcast_config()
    t0 = time.perf_counter()

    # ---- Stage 1: extraction (round-robin table partition) ----------------
    csv_path = cfg["paths"]["synthea_csv"]
    table_names = data_extractor_parallel.list_table_names(csv_path)
    my_table_names = data_extractor_parallel.round_robin_tables(table_names, rank, size)

    t = time.perf_counter()
    tables = data_extractor_parallel.load_tables(csv_path, my_table_names)
    t_ext_local = time.perf_counter() - t
    t_extraction = collect_max(t_ext_local)
    root_print(f"1: Extraction Done ({len(table_names)} tables; "
               f"rank {rank} loaded {len(my_table_names)}) [{t_extraction:.3f}s]")

    # ---- Stage 1: document building (contiguous patient slices) -----------
    t = time.perf_counter()
    patients_df, aggs = document_builder_parallel.distribute_build_inputs(
        comm, tables, table_names
    )
    n_patients = patients_df.height
    start, end = partition_bounds(n_patients, rank, size)
    local_docs = document_builder_parallel.build_documents(patients_df, aggs, start, end)
    t_doc_local = time.perf_counter() - t
    t_document_building = collect_max(t_doc_local)

    docs_df = document_builder_parallel.gather_documents(comm, local_docs, n_patients)
    barrier()
    root_print(f"2: Document Creation Done [{t_document_building:.3f}s]")

    # ---- Stage 2: embedding + DB injection ---------------------------------
    batch_size = args.batch_size or cfg["embedding"]["batch_size"]
    backend = args.backend or cfg["embedding"]["backend"]
    texts = [cfg["rag"]["doc_prefix"] + doc for doc in local_docs["content"].to_list()]

    t = time.perf_counter()
    embeddings = data_embedder_parallel.embed_texts(
        texts, batch_size, backend,
        cfg["ollama"]["url"], cfg["ollama"]["embed_model"],
    )
    t_embed_local = time.perf_counter() - t
    t_embedding_http = collect_max(t_embed_local)

    t = time.perf_counter()
    barrier()
    if rank == 0:
        data_embedder_parallel.recreate_table(cfg["db"]["conn_info"])
    barrier()
    rows = data_embedder_parallel.make_rows(local_docs, embeddings)
    data_embedder_parallel.upsert_rows(cfg["db"]["conn_info"], rows)
    t_db_local = time.perf_counter() - t
    t_db_write = collect_max(t_db_local)

    barrier()
    count_ok = False
    db_count = None
    if rank == 0:
        db_count = data_embedder_parallel.count_rows(
            cfg["db"]["conn_info"], cfg["db"]["table"]
        )
        count_ok = db_count == n_patients
    root_print(f"3: Embedding Injection Done "
               f"[{t_embedding_http + t_db_write:.3f}s] (db rows: {db_count}, "
               f"expected: {n_patients}, ok: {count_ok})")

    # ---- Artifacts (rank 0) ------------------------------------------------
    if rank == 0:
        os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        docs_path = os.path.join(cfg["paths"]["results_dir"],
                                 f"parallel_docs_{n_patients}p.csv")
        docs_df.write_csv(docs_path)

        stages = {
            "extraction": t_extraction,
            "document_building": t_document_building,
            "embedding": t_embedding_http + t_db_write,
            "embedding_http": t_embedding_http,
            "db_write": t_db_write,
            "offline_total": time.perf_counter() - t0,
        }
        per_rank = comm.gather({
            "rank": rank,
            "tables_loaded": len(my_table_names),
            "table_names": my_table_names,
            "rows_built": local_docs.height,
            "rows_embedded": len(embeddings),
            "extraction_s": t_ext_local,
            "document_building_s": t_doc_local,
            "embedding_http_s": t_embed_local,
            "db_write_s": t_db_local,
        }, root=0)

        out_path = os.path.join(
            cfg["paths"]["results_dir"],
            f"offline_setup_parallel_{n_patients}p_P{size}_b{batch_size}_{ts}.json",
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "meta": {
                    "corpus_size": n_patients,
                    "procs": size,
                    "tables": table_names,
                    "batch_size": batch_size,
                    "backend": backend,
                    "db_count": db_count,
                    "db_count_ok": count_ok,
                    "timestamp": ts,
                },
                "stages": stages,
                "per_rank": per_rank,
            }, f, indent=2, default=str)

        root_print("\n=== Offline stage summary (seconds) ===")
        for stage, secs in stages.items():
            print(f"{stage:20s} {secs:10.3f}")
        print(f"\nResults written to: {out_path}")
        print(f"Documents written to: {docs_path}")
    else:
        comm.gather({
            "rank": rank,
            "tables_loaded": len(my_table_names),
            "table_names": my_table_names,
            "rows_built": local_docs.height,
            "rows_embedded": len(embeddings),
            "extraction_s": t_ext_local,
            "document_building_s": t_doc_local,
            "embedding_http_s": t_embed_local,
            "db_write_s": t_db_local,
        }, root=0)

    barrier()


# --------------------------------------------------------------------------
# Stage 3: distributed retrieval benchmark
# --------------------------------------------------------------------------
def _load_queries(path: str) -> list[dict]:
    if rank == 0:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        queries = data["queries"]
    else:
        queries = None
    return comm.bcast(queries, root=0)


def _load_ground_truth(path: str | None) -> dict[str, list[str]] | None:
    """Map query_id -> ground-truth top-k ids (from baseline evaluate_retrieval)."""
    if not path:
        return None
    if rank == 0:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        gt = {row["id"]: [str(i) for i in row["ground_truth_ids"]]
              for row in data.get("per_query", [])}
    else:
        gt = None
    return comm.bcast(gt, root=0)


def _recall_at_k(top_ids: list[str], gt_ids: list[str]) -> float | None:
    if not gt_ids:
        return None
    gt_size = max(1, len(gt_ids))
    hits = len(set(top_ids) & set(gt_ids))
    return hits / gt_size


def _distributed_retrieval(cfg: dict, args, query: str, impl: str,
                           block: int, q_buf: np.ndarray,
                           matrix, row_norms, ids, docs, offset,
                           resident) -> tuple[list[list], dict[str, float]]:
    """One distributed brute-force pass; returns (top docs, sub-stage times)."""
    sub: dict[str, float] = {}

    # 1. embed query at rank 0, broadcast the 768-vector
    if rank == 0:
        t = time.perf_counter()
        q = retrieval_parallel.embed_query(
            query, cfg["ollama"]["url"], cfg["ollama"]["embed_model"],
            cfg["rag"]["query_prefix"],
        )
        q_buf[:] = q
    else:
        t = time.perf_counter()
    comm.Bcast(q_buf, root=0)
    sub["embed_query"] = collect_max(time.perf_counter() - t)
    q = q_buf

    # 2. local scores + local top-k
    t = time.perf_counter()
    if impl == "cuda":
        scores, t_kernel, t_transfer = resident.search(q, block)
        q_norm = float(np.linalg.norm(q))
        scores = scores / (row_norms * q_norm)
        t0 = time.perf_counter()
        local = retrieval_parallel.local_topk(scores, cfg["rag"]["k"], ids, docs, offset)
        t_topk = time.perf_counter() - t0
        t_local = time.perf_counter() - t
        sub["gpu_kernel"] = collect_max(t_kernel)
        sub["gpu_transfer"] = collect_max(t_transfer)
        sub["gpu_topk"] = collect_max(t_topk)
        sub["local_search"] = collect_max(t_local)
    else:
        scores = retrieval_parallel.cpu_scores(matrix, row_norms, q)
        local = retrieval_parallel.local_topk(scores, cfg["rag"]["k"], ids, docs, offset)
        sub["local_search"] = collect_max(time.perf_counter() - t)

    # 3. all-reduce the P*k local top-k lists (gather to rank 0)
    if rank == 0:
        t = time.perf_counter()
    gathered = comm.gather(local, root=0)
    top = None
    if rank == 0:
        candidates = [c for chunk in gathered for c in chunk]
        top = retrieval_parallel.merge_topk(
            candidates, cfg["rag"]["k"], cfg["rag"]["sim_threshold"]
        )
        sub["allreduce"] = collect_max(time.perf_counter() - t)
    else:
        sub["allreduce"] = collect_max(0.0)

    top = comm.bcast(top, root=0)
    return top, sub


def _run_benchmark_brute(cfg: dict, args, queries: list[dict],
                         gt: dict[str, list[str]] | None, impl: str,
                         block: int) -> dict:
    """Matrix load + per-query distributed retrieval (P ranks resident)."""
    # untimed CUDA warm-up before any timed work
    if impl == "cuda":
        import gpu_kernels
        gpu_kernels.warmup(block)

    # ---- matrix load (timed separately) ------------------------------------
    t = time.perf_counter()
    ids, docs, matrix, total, offset = retrieval_parallel.load_partition(
        cfg["db"]["conn_info"], cfg["db"]["table"], rank, size
    )
    row_norms = np.linalg.norm(matrix, axis=1)
    h2d_transfer = 0.0
    resident = None
    if impl == "cuda":
        import gpu_kernels
        resident = gpu_kernels.ResidentMatrix()
        t0 = time.perf_counter()
        resident.upload(matrix)
        h2d_transfer = time.perf_counter() - t0
    t_load_local = time.perf_counter() - t
    matrix_load = collect_max(t_load_local)
    h2d_transfer = collect_max(h2d_transfer)

    load_info = comm.gather({
        "rank": rank, "rows": len(ids), "offset": offset,
        "load_s": t_load_local, "h2d_transfer_s": h2d_transfer,
    }, root=0)

    # ---- per-query loop -----------------------------------------------------
    results = []
    q_buf = np.empty(768, dtype=np.float64)
    for qi, qobj in enumerate(queries):
        for rep in range(1, args.repeats + 1):
            stages: dict[str, float | None] = {}
            t0 = time.perf_counter()

            # security gate 1 (baseline flow; rank 0 local, workers idle)
            if rank == 0:
                t = time.perf_counter()
                verdict = security_parallel.scan_input(qobj["text"])
                t_scan = time.perf_counter() - t
                blocked = not verdict["allowed"]
                response = None
            else:
                verdict = None
                t_scan = 0.0
                blocked = None
                response = None
            blocked = comm.bcast(blocked, root=0)
            stages["security_scan_input"] = collect_max(t_scan)

            top_ids: list[str] = []
            if blocked:
                stages["retrieval"] = None
                stages["security_scan_docs"] = None
                if rank == 0:
                    response = ("I can't process that request. "
                                f"({', '.join(m['category'] for m in verdict['matched'])})")
                top = []
            else:
                top, sub = _distributed_retrieval(
                    cfg, args, qobj["text"], impl, block, q_buf,
                    matrix, row_norms, ids, docs, offset, resident,
                )
                stages["retrieval"] = (
                    sub["embed_query"] + sub["local_search"] + sub["allreduce"]
                )
                stages.update(sub)
                top_ids = [d[0] for d in top]

                # security gate 2 (baseline flow; rank 0 local on the 5 docs)
                if rank == 0:
                    t = time.perf_counter()
                    scan = security_parallel.scan_documents(top)
                    t_scan = time.perf_counter() - t
                else:
                    scan = None
                    t_scan = 0.0
                stages["security_scan_docs"] = collect_max(t_scan)
                if scan is not None and scan["flagged"]:
                    stages["docs_flagged"] = len(scan["flagged"])

            stages["llm_generate"] = None
            stages["security_scan_output"] = None
            stages["end_to_end"] = time.perf_counter() - t0

            results.append({
                "query_id": qobj.get("id", f"q{qi}"),
                "query": qobj["text"],
                "mode": "brute",
                "impl": impl,
                "block_size": block,
                "procs": size,
                "repeat": rep,
                "top_ids": top_ids,
                "recall_at_5": (_recall_at_k(top_ids, gt[qobj["id"]])
                                if gt and qobj["id"] in gt else None),
                "stages": stages,
                "response": response,
                "tokens": None,
            })

    return {"matrix_load": matrix_load, "per_rank_load": load_info, "results": results}


def _run_benchmark_pg(cfg: dict, args, queries: list[dict],
                      gt: dict[str, list[str]] | None) -> dict:
    """Baseline pgvector-HNSW path kept for the ANN vs exact comparison."""
    results = []
    for qi, qobj in enumerate(queries):
        for rep in range(1, args.repeats + 1):
            stages: dict[str, float | None] = {}
            t0 = time.perf_counter()

            t_in = t_ret = t_doc = 0.0
            top_ids: list[str] = []
            response = None
            blocked = None
            if rank == 0:
                t = time.perf_counter()
                verdict = security_parallel.scan_input(qobj["text"])
                t_in = time.perf_counter() - t
                blocked = not verdict["allowed"]
                if blocked:
                    response = ("I can't process that request. "
                                f"({', '.join(m['category'] for m in verdict['matched'])})")
                else:
                    t = time.perf_counter()
                    top = retrieval_parallel.pg_search(
                        cfg["db"]["conn_info"], cfg["db"]["table"], qobj["text"],
                        cfg["ollama"]["url"], cfg["ollama"]["embed_model"],
                        cfg["rag"]["query_prefix"], cfg["rag"]["k"],
                        cfg["rag"]["sim_threshold"],
                    )
                    t_ret = time.perf_counter() - t
                    top_ids = [d[0] for d in top]
                    t = time.perf_counter()
                    security_parallel.scan_documents(top)
                    t_doc = time.perf_counter() - t

            blocked = comm.bcast(blocked, root=0)
            stages["security_scan_input"] = collect_max(t_in)
            if blocked:
                stages["retrieval"] = None
                stages["security_scan_docs"] = None
            else:
                t_ret_all = collect_max(t_ret)
                stages["retrieval"] = t_ret_all
                stages["pg_search"] = t_ret_all
                stages["security_scan_docs"] = collect_max(t_doc)

            top_ids = comm.bcast(top_ids, root=0)
            stages["llm_generate"] = None
            stages["security_scan_output"] = None
            stages["end_to_end"] = time.perf_counter() - t0

            results.append({
                "query_id": qobj.get("id", f"q{qi}"),
                "query": qobj["text"],
                "mode": "pg",
                "impl": "pgvector-hnsw",
                "block_size": None,
                "procs": size,
                "repeat": rep,
                "top_ids": top_ids,
                "recall_at_5": (_recall_at_k(top_ids, gt[qobj["id"]])
                                if gt and qobj["id"] in gt else None),
                "stages": stages,
                "response": response,
                "tokens": None,
            })

    return {"matrix_load": None, "per_rank_load": None, "results": results}


def cmd_benchmark(args) -> None:
    cfg = mu.broadcast_config()
    queries = _load_queries(args.queries)
    gt = _load_ground_truth(args.ground_truth)
    impl = args.impl

    corpus = retrieval_parallel.corpus_size(cfg["db"]["conn_info"], cfg["db"]["table"])
    root_print(f"Parallel benchmark: {len(queries)} queries x {args.repeats} repeats, "
               f"impl={impl}, block={args.block}, P={size}, corpus={corpus}")

    if args.mode == "pg":
        payload = _run_benchmark_pg(cfg, args, queries, gt)
    else:
        payload = _run_benchmark_brute(cfg, args, queries, gt, impl, args.block)

    if rank == 0:
        os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        suffix = f"_{corpus}p_P{size}"
        if args.mode == "brute":
            suffix += f"_b{args.block}" if impl == "cuda" else ""
            impl_name = impl
        else:
            impl_name = "pg"
        out_path = os.path.join(
            cfg["paths"]["results_dir"],
            f"parallel_benchmark_{args.mode}_{impl_name}{suffix}_r{args.repeats}_{ts}.json",
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "meta": {
                    "mode": args.mode,
                    "impl": impl_name,
                    "corpus_size": corpus,
                    "procs": size,
                    "repeats": args.repeats,
                    "queries_file": args.queries,
                    "ground_truth_file": args.ground_truth,
                    "matrix_load": payload["matrix_load"],
                    "per_rank_load": payload["per_rank_load"],
                    "timestamp": ts,
                },
                "results": payload["results"],
            }, f, indent=2, default=str)
        root_print(f"Results written to: {out_path}")
    barrier()


# --------------------------------------------------------------------------
# Stage 4: parallel security scan of the shared test set
# --------------------------------------------------------------------------
def cmd_security(args) -> None:
    cfg = mu.broadcast_config()
    cases_path = args.cases
    if rank == 0:
        with open(cases_path, encoding="utf-8") as f:
            test_set = json.load(f)
        cases = test_set["cases"]
    else:
        cases = None
    cases = comm.bcast(cases, root=0)

    start, end = partition_bounds(len(cases), rank, size)
    local_cases = cases[start:end]

    t = time.perf_counter()
    local_verdicts = []
    for c in local_cases:
        verdict = security_parallel.scan_input(c["input"])
        predicted = "block" if not verdict["allowed"] else "allow"
        local_verdicts.append({
            "id": c["id"],
            "input": c["input"],
            "expected": c["expected"],
            "predicted": predicted,
            "correct": predicted == c["expected"],
            "risk_score": verdict["risk_score"],
            "matched_rules": [m["rule"] for m in verdict["matched"]],
            "note": c.get("note"),
            "category": c.get("category"),
        })
    t_scan_local = time.perf_counter() - t
    t_scan = collect_max(t_scan_local)

    gathered = comm.gather(local_verdicts, root=0)

    if rank == 0:
        # gather returns rank slices in rank order; slices are contiguous in
        # the test-file order, so concatenation already reproduces it
        per_case = [v for chunk in gathered for v in chunk]

        tp = fp = tn = fn = 0
        for p in per_case:
            if p["expected"] == "block" and p["predicted"] == "block":
                tp += 1
            elif p["expected"] == "block":
                fn += 1
            elif p["expected"] == "allow" and p["predicted"] == "allow":
                tn += 1
            else:
                fp += 1

        n = len(per_case)
        accuracy = (tp + tn) / n if n else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)

        os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(cfg["paths"]["results_dir"],
                                f"parallel_security_eval_P{size}_{ts}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "meta": {
                    "test_file": cases_path,
                    "cases": n,
                    "procs": size,
                    "stages": {"security_scan_input": t_scan},
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
                    "timestamp": ts,
                },
                "per_case": per_case,
            }, f, indent=2, default=str)

        root_print(f"Security scan: {n} cases on P={size}, "
                   f"accuracy={accuracy:.3f}, parity_ok={accuracy == 1.0}")
        root_print(f"Results written to: {out_path}")
    barrier()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parallel Secure RAG (MPI4Py + numba/CUDA)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("hello", help="MPI hello-world smoke test")

    off = sub.add_parser("offline", help="Stages 1+2: parallel corpus build")
    off.add_argument("--batch-size", type=int, default=None)
    off.add_argument("--backend", choices=["ollama", "fastembed"], default=None)

    bench = sub.add_parser("benchmark", help="Stage 3: distributed retrieval benchmark")
    bench.add_argument("--queries", type=str, required=True)
    bench.add_argument("--mode", choices=["brute", "pg"], default="brute")
    bench.add_argument("--impl", choices=["numpy", "cuda"], default="numpy")
    bench.add_argument("--block", type=int, default=256,
                       help="CUDA block size (128/256/512 sweep)")
    bench.add_argument("--repeats", type=int, default=1)
    bench.add_argument("--ground-truth", type=str, default=None,
                       help="baseline evaluate_retrieval JSON for recall@5")

    sec = sub.add_parser("security", help="Stage 4: parallel security scan")
    sec.add_argument("--cases", type=str, required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "hello":
            cmd_hello(args)
        elif args.command == "offline":
            cmd_offline(args)
        elif args.command == "benchmark":
            cmd_benchmark(args)
        elif args.command == "security":
            cmd_security(args)
    except Exception as exc:  # noqa: BLE001 — MPI needs explicit abort
        mu.abort_with_error(exc, context=f"command {args.command}")


if __name__ == "__main__":
    main()
