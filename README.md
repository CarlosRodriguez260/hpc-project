# hpc-project

Secure RAG/LLM Final Project (#14) for High Performance Computing Course (CIIC5019)

## Description

Retrieval-augmented generation systems must search large document collections and
simultaneously detect security issues such as prompt injection, malicious retrieved content,
and unsafe instructions. Retrieval, embedding similarity, reranking, and security scanning can
create significant computational cost.

For this project, we are constructing a small RAG prototype using a synthetic healthcare corpus called `synthea`. 
With pre-generated data, we implement concurrent or parallel document chunking/embedding, approximate or brute-force similarity search, and security classification. 

The goal is to compare a CPU (baseline) implementation with a GPU (parallelized) with distributed retrieval strategies implementation by measuring metrics such as retrieval latency, throughput, attack-detection accuracy, and end-to-end latency.

## Implementation

Two implementations of the same pipeline share the same corpora, database
schema, and test sets:

- `implementations/baseline` — sequential Python reference: Synthea CSV
  extraction, one text profile per patient, Ollama embeddings into pgvector,
  brute-force cosine (ground truth) + HNSW retrieval, and the rule-based
  security gates. This is the correctness and speedup denominator.
- `implementations/parallel` — MPI4Py + numba/CUDA implementation, run under
  `mpiexec`: round-robin table extraction, per-rank document/embedding
  partitions, distributed exact search (CUDA GEMV kernel) with an MPI top-k
  merge, and data-parallel security scanning.

Repository layout:

```text
hpc-project/
├── implementations/
│   ├── baseline/        # sequential reference (uv project)
│   ├── parallel/        # MPI4Py + numba/CUDA (uv project)
│   └── test_cases/      # shared benchmark queries + security test set
├── infra/               # docker-compose + init.sql (pgvector/pg18)
├── synthea/             # Synthea jar + properties (corpus generation)
├── deliverables/        # final report
└── README.md
```

Each implementation has its own README with the exact commands and flags;
this README covers the shared setup only.

NOTE: All of this was built and tested on windows. I cannot honestly state that this will run on Linux or POSIX systems as-is. It should work with every requirement in place, except for Microsoft MPI since MPI already exists in Linux, but I still cannot guarantee it.

## General Requirements

- `Synthea` Jar Binary
- `Java 17+ JDK`
- `Ollama`
    + Chatbot Model: `qwen3.5:9b` pulled
    + Embed Model: `nomic-embed-text:v1.5` pulled
- `Docker`
    + `pgvector:18` image
- `Python` (3.14+ preferably)
- `uv` (0.13.14 preferably)
    + Per-project python dependencies are handled by `uv`
    + Check the `pyproject.toml` per project to see their dependencies.
- If on Windows: `Microsoft-MPI`

Some system requirements you may need to run this locally:
- STORAGE: **Atleast** 10GB of storage for all dependencies
- GPU: **Requires** an NVIDIA GPU for CUDA as a minimum
- RAM: `Minimum` of 16GB of system memory for large in-memory variables, docker containers, etc.
- CPU: Should be fine with most, as long as its not too old

## Run Instructions

### Database Creation

From the repo root:

```bash
cd infra
docker compose up -d
```

This starts a `pgvector/pgvector:pg18` container on `localhost:5432` with
database `hpc_db`, user `hpc_user`, password `hpc_password`. On first boot
`init.sql` runs automatically and creates the `vector` extension, the
`patient_summaries` table (`embedding vector(768)`), and an HNSW cosine
index. Wait for the container healthcheck to pass before injecting data.

### Data Injection -> DB

1. Start Ollama and pull both models:
   ```bash
   ollama pull nomic-embed-text:v1.5
   ollama pull qwen3.5:9b
   ```
2. Generate a corpus with Synthea (see *Extra Commands*). The CSVs appear in
   `synthea/output/csv`.
3. Build and inject the corpus (extract → build documents → embed → DB write):
   - Sequential, from `implementations/baseline`:
     ```bash
     uv sync
     uv run python data_setup.py
     ```
   - Parallel (4 ranks), from `implementations/parallel`:
     ```bash
     uv sync
     mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py offline --batch-size 64
     ```
   Both write per-stage timing JSONs under their own `results/` directories.

### Running Benchmarks

- Sequential baseline benchmark (brute force, from `implementations/baseline`):
  ```bash
  uv run python main.py benchmark \
      --queries ../test_cases/benchmark_queries.json --mode brute --repeats 3
  ```
- Parallel benchmark (CUDA kernel, 4 ranks, from `implementations/parallel`):
  ```bash
  mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py benchmark \
      --queries ../test_cases/benchmark_queries.json --impl cuda --block 256 \
      --repeats 3 --ground-truth ../baseline/results/retrieval_eval_<timestamp>.json
  ```
- Full experiment sweep (corpora × ranks × batch sizes × CUDA blocks, from
  `implementations/parallel`):
  ```bash
  uv run python run_sweep.py --corpora 100,1000,5000 --procs 1,2,4 \
      --batch-sizes 256 --impls cuda --blocks 256 --repeats 3 --p1-repeats 5
  ```
- Quality/security evaluations (recall@5 and attack-detection accuracy) are
  documented in each project README.

Run MPI and benchmark jobs with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` so MPI
is the only CPU parallelism. See the per-project READMEs for every flag,
including the sweep `--no-regen`/`--resume` options and the `verify.py`
correctness gates.

## Extra Commands

Synthea Jar Binary Download Link
```bash
https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
```
After download, place it in `./synthea`. Make sure to have Java 17+ installed in your machine already.

Data Generation Example [100 Patients] (Run in `./synthea`)
```bash
java -jar .\synthea-with-dependencies.jar -c .\synthea.properties -p 100 -s 42
```

Use `-s` to fix the random seed for reproducibility (the sweeps use `-s 42`).
Note that the actual patient count comes out slightly higher than requested
(e.g. `-p 100` can yield 108 patients).