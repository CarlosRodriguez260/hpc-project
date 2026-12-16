# Baseline — Sequential Secure RAG Pipeline

Reference (zero-parallelization) implementation of project #14: a secure RAG/LLM
pipeline over a synthetic healthcare corpus, using Synthea data, pgvector,
Ollama (nomic-embed-text embeddings + qwen3.5:9b chat), and a deterministic
rule-based security layer.

## Prerequisites

- Docker (postgres-pgvector container, see `../../infra/docker-compose.yml`)
- Ollama running with models pulled:
  ```bash
  ollama pull nomic-embed-text:v1.5
  ollama pull qwen3.5:9b
  ```
- uv (Python 3.14, pinned in `.python-version`)
- Synthea output at `../../synthea/output/csv` (generated with `-p <patients>`)

## Setup

```bash
cd implementations/baseline
uv sync
```

## Usage

All commands run from `implementations/baseline`.

Interactive chatbot (dev mode skips re-embedding; assumes DB already populated):

```bash
uv run python main.py brute true   # brute-force retrieval
uv run python main.py pg true      # pgvector HNSW retrieval
```

Full pipeline (extract -> build docs -> embed -> store), then chat:

```bash
uv run python main.py brute        # runs data_setup first
```

## Benchmarking

Offline corpus build (extract -> build docs -> embed -> store) records its own
stage timings (`extraction`, `document_building`, `embedding` with
`embedding_http`/`db_write` sub-stages, `offline_total`) to
`results/offline_setup_<corpus>p_<timestamp>.json` whenever `data_setup` runs.

Benchmarking takes direct inputs from test cases, so no interactive chatbot here.

```bash
uv run python main.py benchmark \
    --queries ../test_cases/benchmark_queries.json \
    --mode brute --repeats 3
```

`--mode` is `brute` or `pg`; results are written to `results/benchmark_<mode>_<corpus>p_r<repeats>_<timestamp>.json`
plus a printed per-stage mean/stdev summary.

Timed stages: `security_scan_input`, `retrieval`, `security_scan_docs`,
`llm_generate`, `security_scan_output`, `end_to_end`. Each result row also records
Ollama's reported token counts and durations.

For honest sequential numbers, run benchmarks with:
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (numpy/BLAS otherwise multithreads silently).

## Evaluation

Attack-detection accuracy (labeled prompt-injection test set):

```bash
uv run python evaluate_security.py ../test_cases/security_test_cases.json
```

Retrieval quality — recall@k of HNSW vs brute-force ground truth:

```bash
uv run python evaluate_retrieval.py ../test_cases/benchmark_queries.json 5
```

Both write `results/*_eval_<timestamp>.json`. Test sets live in `../test_cases/`
and are shared with the parallel implementation; cases marked `tension` in the
security JSON intentionally probe rule blind spots / over-blocking.

## Layout

| File | Role |
|---|---|
| `main.py` | Chatbot CLI + benchmark harness (`benchmark` subcommand) |
| `data_extractor.py` | Loads Synthea CSVs with polars |
| `document_builder.py` | Joins child tables into one profile per patient |
| `data_embedder.py` | Embeds documents via Ollama, upserts into pgvector |
| `retrieval.py` | Brute-force cosine (ground truth) + pgvector HNSW search |
| `security.py` | 3-gate rule-based scanner (input / documents / output) |
| `timing.py` | Per-stage timing helper |
| `evaluate_security.py` | Attack-detection accuracy/precision/recall/F1 |
| `evaluate_retrieval.py` | Recall@k (HNSW vs brute force) |
