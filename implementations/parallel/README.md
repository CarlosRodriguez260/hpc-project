# Parallel Secure RAG — MPI4Py + numba/CUDA

Parallel implementation of the Secure RAG pipeline (project #14). 
It consumes the same Synthea CSVs, builds the same patient documents,
uses the same `nomic-embed-text:v1.5` prefixes, the same `k=5`/`SIM_THRESHOLD=0.55`, 
and the same shared test cases as the baseline. It then parallelizes:

| Stage | Baseline | Parallel |
|---|---|---|
| extraction | one process, 18 CSVs | round-robin table partition across P ranks |
| document_building | one process | per-rank patient slices (chunking), gathered in corpus order |
| embedding | sequential Ollama batches | contiguous doc partitions, one embedder per rank, rank-local pgvector upserts |
| retrieval | sequential scipy brute force / HNSW | distributed GEMV over row partitions: MPI-numpy or numba-CUDA kernel, top-k all-reduce |
| security | sequential rule scan | data-parallel batch scan across ranks |

The interactive chatbot loop is intentionally omitted (this implementation is
for performance measurements), and the online benchmark keeps the baseline's
per-query flow shape (`security_scan_input → retrieval → security_scan_docs`).

## Prerequisites

- Windows + [Microsoft MPI](https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi)
  ```bash
  winget install --id Microsoft.msmpi -e --source winget --accept-source-agreements --accept-package-agreements
  ```
  Verify with `mpiexec -n 2 hostname` (open a new terminal after install).
- Docker: `docker compose -f ../../infra/docker-compose.yml up -d` (pgvector:pg18)
- Ollama running with `nomic-embed-text:v1.5` pulled (`ollama serve`)
- Synthea output at `../../synthea/output/csv`
- uv + Python 3.14

### Windows notes

- **Smart App Control**: if importing psycopg fails with
  `An Application Control policy has blocked this file`, Smart App Control is
  blocking unsigned dev binaries (psycopg's bundled libpq). Open
  *Windows Security → App & browser control → Smart App Control settings* and
  turn it **off** (you can turn it back on there afterwards). This affected
  the baseline environment too, not just the parallel one.
- **mpiexec PATH**: MS-MPI installs to `C:\Program Files\Microsoft MPI\Bin`;
  the scripts fall back to that path if `mpiexec` is not on `PATH`.
- **Ollama is a shared service**: concurrent embedding requests from P ranks
  may not scale P×. Tune `OLLAMA_NUM_PARALLEL` and batch size, and see the
  optional `fastembed` CPU variant below for an honest CPU-parallel data point.

## Setup

```bash
cd implementations/parallel
uv sync
uv run python setup_nvvm.py        # one-time: fetch NVVM + cudart for numba CUDA
uv sync --extra plot               # only if you want the plots
```

`setup_nvvm.py` matters because numba ≥ 0.65 Windows wheels no longer bundle
`nvvm.dll`/`libdevice.*.bc` (and `cudart`). The script downloads the matching
conda-forge `cuda-nvvm-tools` + `cuda-cudart` packages and installs them under
`.venv/` in the conda-style layout numba auto-discovers. No CUDA toolkit
install required. `cuda.is_available()` may still report `False` on this
driver even though the device works — the harness selects device 0 directly.

## Usage (everything runs under mpiexec)

```bash
# skeleton smoke test
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py hello

# stages 1+2: parallel corpus build (writes results/offline_setup_parallel_*.json
# and results/parallel_docs_<N>p.csv)
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py offline --batch-size 64
# fastembed CPU variant (optional extra: uv sync --extra fastembed)
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py offline --backend fastembed

# stage 3: distributed retrieval benchmark (12 shared queries)
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py benchmark \
    --queries ../test_cases/benchmark_queries.json --impl numpy --repeats 3 \
    --ground-truth ../baseline/results/retrieval_eval_<ts>.json
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py benchmark \
    --queries ../test_cases/benchmark_queries.json --impl cuda --block 256 --repeats 3 \
    --ground-truth ../baseline/results/retrieval_eval_<ts>.json

# baseline pgvector-HNSW kept for the ANN-vs-exact recall comparison
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py benchmark \
    --queries ../test_cases/benchmark_queries.json --mode pg --repeats 1 \
    --ground-truth ../baseline/results/retrieval_eval_<ts>.json

# stage 4: parallel security scan of the shared test set
mpiexec -n 4 .venv/Scripts/python.exe main_parallel.py security \
    --cases ../test_cases/security_test_cases.json
```

Run MPI jobs with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` so MPI is the only
CPU parallelism (the sweep driver sets this for you).

## Correctness gates

```bash
uv run python verify.py --procs 4
```

Add `--gates docs,embeddings --skip-offline` to re-check only a subset
without rebuilding the corpus (`--impls numpy,cuda` and `--blocks
128,256,512` select the retrieval cells; see `verify.py --help`).

`verify.py` writes
`results/verify_report_<timestamp>.json`:

| Gate | Method | Requirement | 114 patient dev result |
|---|---|---|---|
| documents | baseline `document_builder` DataFrame vs `parallel_docs_<N>p.csv` | bit-identical (order, values, dtypes) | PASS (`equals=True`) |
| embeddings | DB embeddings vs baseline snapshot (pre-capture) | cosine ≥ 0.9999 per row, count = N | PASS (cosine = 1.0) |
| retrieval | top-5 IDs vs baseline brute force on all 12 queries | exact match | PASS (12/12, numpy & cuda, P=1/2/4) |
| security | verdicts vs `security_test_cases.json` | accuracy 1.0 | PASS (50/50, P=1/2/4) |

## Sweeps

```bash
uv run python run_sweep.py \
    --corpora 100,1000,5000 --procs 1,2,4 \
    --batch-sizes 256 --impls cuda --blocks 256 \
    --repeats 3 --p1-repeats 5
```

The driver regenerates each Synthea corpus (`-s 42`), reruns the **existing**
baseline harness (`data_setup.py`, `evaluate_retrieval.py`,
`main.py benchmark`) as the speedup denominators, then runs every parallel
cell under mpiexec. Progress goes to `results/sweep_log_<ts>.txt` and an
aggregated `results/sweep_summary_<ts>.json`.

Useful flags: `--no-regen` (reuse current corpus),
`--skip-baseline-benchmark` (skip the LLM-generate part of the baseline
denominator — it is ~40 s/query and is not parallelized),
`--stages offline,online,security`, `--resume` (skip cells whose result JSON
already exists), `--dry-run` (skips the parallel cells but still regenerates
corpora and runs the baseline denominators).

Plots (`results/plots/*.png`): stage speedups vs P, retrieval
latency/throughput vs P, allreduce communication share, GPU block-size effect,
kernel-vs-transfer time, recall@5 (HNSW vs distributed exact) vs N, and
security scan scaling.

```bash
uv run --extra plot python plot_results.py --summary results/sweep_summary_<ts>.json
```

## Stage vocabulary (unchanged from baseline)

Offline: `extraction`, `document_building`, `embedding`
(`embedding_http` + `db_write`), `offline_total`.
Online: `security_scan_input`, `retrieval` (parallel split:
`embed_query` / `local_search` / `allreduce`; GPU adds `gpu_kernel`,
`gpu_transfer`, `gpu_topk`), `security_scan_docs`, `llm_generate` (null —
no chatbot), `security_scan_output` (null), `end_to_end`. `matrix_load` is
recorded in the benchmark meta together with per-rank load times/row counts.

## Design Notes

1. **Deterministic document order** — The parallel gather concatenates per-rank
   contiguous slices in rank order, reproducing `patients.csv` order exactly;
   that is what makes the bit-identical gate pass. Table enumeration is
   sorted (deterministic) and matches the baseline's alphabetical list.
2. **Cosine math** — The baseline computes `1 - scipy cosine(row, q)`, i.e.
   plain cosine similarity. The distributed kernel is one float64 GEMV
   `A @ q` followed by `dots / (|A|_rows * |q|)`; per-row arithmetic matches
   the baseline's `np.dot` form (row norms computed once at load, as the
   plan's "normalize once" intends).
3. **Top-k merge** — Each rank sends only its local top-k
   `(id, doc, score)` triples (`P × k` rows travel); rank 0 merges with the
   baseline's descending-order semantics, then applies `SIM_THRESHOLD`.
4. **Embedding timings are collective max** — `embedding_http`/`db_write` are
   the wall time of the slowest rank; per-rank times/row counts are logged in
   the result meta (rank-skew documentation).
5. **fastembed** is an optional variant for the CPU-vs-GPU embedding data
   point. Its ONNX build can differ slightly from Ollama's ggml build, so the
   ≥0.9999 embedding gate is defined for the Ollama backend; for fastembed use
   the retrieval recall gate (the practical check).
6. **numba/NVVM** — See `setup_nvvm.py`; the system's RTX 5070 Ti (sm_120) works with
   numba 0.68.1 + CUDA 13.5 NVVM/cudart fetched from conda-forge.

## Layout

| File | Role |
|---|---|
| `main_parallel.py` | MPI entry point (`hello`/`offline`/`benchmark`/`security`) |
| `data_extractor_parallel.py` | round-robin table extraction |
| `document_builder_parallel.py` | per-rank document slices + gather |
| `data_embedder_parallel.py` | partitioned embedding + rank-local upserts |
| `retrieval_parallel.py` | distributed brute force + pgSearch (ANN reference) |
| `gpu_kernels.py` | numba CUDA GEMV kernel + resident partition |
| `security_parallel.py` | baseline-identical rules, batch-parallel scan |
| `mpi_util.py` / `timing.py` / `config.py` | MPI plumbing, timing, config |
| `verify.py` | correctness gates |
| `run_sweep.py` / `plot_results.py` | experiment matrix + plots |
| `setup_nvvm.py` | one-time NVVM/cudart fetch for numba CUDA |
| `config.json` | paths, models, k, threshold, sweep parameters |
