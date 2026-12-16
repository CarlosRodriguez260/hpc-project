# Parallel Implementation Plan — Secure RAG (Project #14)

**Context:** Baseline is complete and timed (stages: `extraction`, `document_building`, `embedding` + `embedding_http`/`db_write`, `retrieval`, `security_scan_*`, `llm_generate`). Shared test cases live in `implementations/test_cases/`. Target: MPI4Py + numba/CUDA only (no OpenMP). Sequential baseline numbers must be (re)measured at each corpus size as the speedup denominator.

## 0. Constraints and design rules

1. **Same interface, same data:** the parallel implementation consumes the same Synthea CSVs, produces the same document format, same embedding model (`nomic-embed-text:v1.5` with `search_document:` / `search_query:` prefixes), same `k=5`, same `SIM_THRESHOLD`, same queries file.
2. **Stage vocabulary unchanged** — every timed stage keeps the baseline name so one plotting script consumes both implementations' `results/*.json`.
3. **Warm-up before timing** — numba CUDA kernels JIT-compile on first call; run one untimed warm-up per kernel before measurement.
4. **Rank 0 is the orchestrator**: parses config, loads query set, broadcasts, gathers results, writes `results/*.json`. Worker ranks never touch stdout except errors.
5. **Determinism:** fixed orderings, fixed seeds, same prefixes; correctness is checked against the baseline, not just internally.

## 1. Target architecture

```
                    ┌──────────────────────────────────────────────┐
                    │  rank 0 (orchestrator)                        │
                    │  config, query set, timers, results JSON      │
                    └──────┬───────────────────┬───────────────────┘
             broadcast     │                   │         gather/allreduce
      ┌────────────────────▼───┐   ┌────────────▼────────┐   ┌──────────────▼─────┐
      │ rank 1                 │   │ rank 2               │ … │ rank P               │
      │ doc partition 1        │   │ doc partition 2      │   │ doc partition P      │
      │ embed slice (Ollama)   │   │ embed slice (Ollama) │   │ embed slice (Ollama) │
      │ matrix rows [i0:i1]    │   │ matrix rows [i1:i2]  │   │ matrix rows [iP-1:iP] │
      │ local top-k (CPU/GPU)  │   │ local top-k (CPU/GPU)│   │ local top-k (CPU/GPU) │
      └───────────────────────┘   └──────────────────────┘   └──────────────────────┘
```

- **Offline stages (1–2):** ranks partition *work*, then converge on the pgvector table.
- **Online stage (3):** ranks partition the *embedding matrix*, stay resident across queries (load once, amortize).

## 2. Stage-by-stage design

### Stage 1 — Corpus extraction + document building (MPI4Py)

The baseline's `extraction` (0.18s @114p) + `document_building` (0.05s) is the smallest stage, but it's also the easiest clean win and covers the rubric's "parallel chunking" requirement.

- Rank 0 enumerates the CSV files (`synthea/output/csv/*.csv`), assigns tables round-robin across ranks (`table_list[i::P]`).
- Each rank runs `data_extractor`-equivalent polars loads for its tables only; **each rank also builds the patient document rows for its share** (fold `document_builder` in here — this is the "chunking/document-construction" parallelization the rubric names).
- **Patient-level parallelism option (better at 10k):** instead of tables, partition the *patients* CSV row ranges; every rank needs all tables anyway for joins, so this only pays off if extraction is I/O bound. Implement table-partition first, measure, then decide.
- Gather document rows at rank 0 via `comm.gather`; rank 0 orders them deterministically (sort by patient `Id`) so the corpus matches the baseline exactly.
- **Correctness gate:** write the assembled DataFrame to `results/parallel_docs_<N>p.csv`; compare against baseline `data_setup` output (DataFrame equality / row hash) — must be bit-identical.

### Stage 2 — Embedding + DB injection (MPI4Py, GPU stays inside Ollama)

Baseline reality check: `embedding_http` is **94.6% of the offline build** (7.28s for 114 docs, ~64 ms/doc, ≈11 min projected at 10k). This is the stage with the most wall-time to recover.

- Documents are partitioned across ranks (contiguous row ranges by patient Id, same ordering as stage 1).
- Each rank embeds its slice with **the same Ollama endpoint and model** (fairness), batching like the baseline (`batch_size=64`, tune to 128/256 in the sweep).
- DB writes: each rank upserts its own partition rows into `patient_summaries` after embedding (pgvector handles concurrent inserts; avoid a single-writer bottleneck at rank 0). Rank 0 then verifies `SELECT count(*)` equals N.
- **Documented risk:** Ollama's llama-server is a shared GPU service; P ranks issuing HTTP requests concurrently may not give P× speedup. Mitigations to include in the sweep: (a) `OLLAMA_NUM_PARALLEL` env, (b) larger batches per request, (c) **variant experiment:** `fastembed` ONNX on CPU per-rank (no shared service; measures CPU-parallel embedding speedup, nice "CPU vs GPU backend" data point for the report).
- **Correctness gate:** rank 0 compares each rank's embeddings against baseline embeddings (cosine similarity ≥ 0.9999 per row; retrieval ID equality is the practical check).

### Stage 3 — Retrieval: distributed brute-force search (MPI + numpy CPU, then numba CUDA)

This is the headline HPC kernel and the rubric's "distributed retrieval strategies."

**Load phase (timed separately as `matrix_load`):** rank r loads rows `[r·N/P, (r+1)·N/P)` from pgvector into a local numpy matrix, normalizes rows once.

**Query phase (per query):**
1. Rank 0 embeds the query via Ollama (`search_query: ` prefix), broadcasts the 768-vector.
2. Each rank computes local scores for its rows:
   - **CPU variant:** `local_scores = matrix_part @ q` (numpy, `OMP_NUM_THREADS=1` per rank so MPI is the only parallelism — otherwise BLAS threads pollute the scaling story).
   - **GPU variant:** numba CUDA kernel — keep the partition resident in device memory across queries (amortizes H2D transfer; measure transfer cost separately as the rubric's "memory-transfer cost" item). Kernel: tiled matvec/gemv with grid-stride; block sizes swept {128, 256, 512}.
3. Local top-k selection (`argpartition` on local scores), then **all-reduce the top-k lists** (only `P×k` rows travel — this is the communication-overhead metric; compare against an all-gather of full scores as a baseline for the report).
4. Rank 0 applies `SIM_THRESHOLD`, returns `[[id, doc], …]` in the baseline's exact format.

- **Correctness gate:** for every query in `../test_cases/benchmark_queries.json`, top-5 IDs must equal baseline brute-force IDs exactly (recall@5 = 1.0 vs baseline, not just internal agreement).
- **Optional pgvector-HNSW comparison:** keep `pgSearch` as-is in the parallel harness for the "ANN vs distributed-exact" recall@k table at 100/1k/5k (recall should now dip below 1.0 at scale — that's the interesting finding).

### Stage 4 (cheap win, rubric explicitly names it) — parallel security classification

The rubric lists "security classification" among the parallelized components. It's trivially data-parallel: for a batch of queries (or documents), partition across ranks, each rank runs `security.scan_input`/`scan_documents`, gather verdicts. Expected result: identical verdicts to baseline (deterministic rules → exact match), with latency scaling shown on the shared security test set. Implement only after stages 1–3 pass, time-boxed.

## 3. Correctness protocol (run after every stage)

| Check | Method | Must hold |
|---|---|---|
| Documents identical | DataFrame equality vs baseline artifact | exact |
| Embeddings identical | cosine sim vs baseline per row | ≥ 0.9999 |
| Retrieval identical | top-5 IDs vs baseline `bruteForce` on shared queries | exact match, all queries |
| Security identical | verdicts vs baseline on `security_test_cases.json` | exact match (accuracy 1.0) |
| No rank skew | per-rank row counts and timings logged | documented |

## 4. Experiment sweep matrix (trimmed for reproducibility)

**Corpus sizes:** N ∈ {100, 1,000, 5,000} patients (regenerate Synthea: `java -jar synthea-with-dependencies.jar -c synthea.properties -p N`). Total sweep ≈ 1h 15m unattended (including generation); sized so a reviewer can rerun it.

**Stage 1+2 (offline):** P ∈ {1, 2, 4} × N ∈ {100, 1k, 5k}, single embed batch size 256 (chosen via a 100p pilot: batch 64 vs 256, keep the winner). Record: `extraction`, `document_building`, `embedding`, `embedding_http`, `db_write`, `offline_total`. Optional one-cell variant: fastembed CPU per-rank @5k (~10 min).

**Stage 3 (online):** P ∈ {1, 2, 4} × N ∈ {100, 1k, 5k} × impl = CUDA (numba). Fixed query set = `benchmark_queries.json` (12 queries). Record: `matrix_load`, `retrieval` split into `embed_query` / `local_search` / `allreduce`, latency per query, throughput (queries/s), recall@5 vs baseline. numpy-CPU scoring is implemented but swept only once (5k, P=4) as the CPU-vs-GPU anecdote; README notes the full CPU sweep exists but wasn't run.

**GPU block sweep:** {128, 512} at N=5k, P ∈ {1, 4} only; all other cells use 256 threads/block.

**Scaling studies:**
- **Strong scaling:** N=5k fixed, vary P. Speedup S(P)=T(1)/T(P), efficiency E=S/P.
- **Weak scaling:** patients-per-rank fixed (e.g., ~1.7k), P ∈ {1,2,4} → N grows with P.
- **GPU specifics:** block sweep above; H2D transfer time vs kernel time (transfer once per matrix, amortized across 12 queries).

**Repeats (tiered):** R=3 per cell; **P=1 cells R=5** (they are the T(1) speedup denominators); **offline 5k cells R=2** (expensive; reported as "mean of 2"). One untimed warm-up run per cell/kernel before timed repeats. All runs with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` on the baseline side.

**Baseline denominators:** P=1 runs from this harness ARE the T(1) denominators (verified once at 114p against the baseline harness). No separate baseline sweeps needed; the baseline remains the correctness oracle.

**CLI / config:**

```bash
uv run python run_sweep.py                # full trimmed sweep per config.json
uv run python run_sweep.py --quick        # demo/CI: 100p, P in {1,2}, R=1 (~3 min)
uv run python run_sweep.py --corpora 1000 --procs 1,2 --repeats 2   # ad-hoc override
```

Sweep parameters live in `config.json`:

```json
{
  "corpora": [100, 1000, 5000],
  "procs": [1, 2, 4],
  "impls": ["cuda"],
  "embed_batch_size": 256,
  "cuda_blocks": 256,
  "block_sweep": {"enabled": true, "corpora": [5000], "procs": [1, 4], "blocks": [128, 512]},
  "repeats": 3,
  "single_rank_repeats": 5,
  "offline_5k_repeats": 2,
  "quick": {"corpora": [100], "procs": [1, 2], "repeats": 1}
}
```

Semantics of the confusing names: `cuda_blocks` = threads per block in the numba CUDA kernel (a GPU launch configuration, unrelated to k). `repeats` = timed executions of each cell, used for mean ± stdev. `single_rank_repeats` = repeats for P=1 cells only (P=1 = one MPI rank, the T(1) denominator — NOT "stage 1"). `embed_batch_size` = documents per Ollama `/api/embed` request (single value chosen by pilot, not swept). `block_sweep` = separate mini-sweep over GPU block sizes at 5k only.

## 5. Metrics → report deliverables

- Tables: runtime/speedup/efficiency per stage and corpus size.
- Plots: speedup vs P (strong), throughput vs P (weak), recall@5 vs N (distributed-exact vs HNSW), GPU block-size effect, communication overhead share (allreduce time / total retrieval time).
- Quality metrics: recall@k (vs baseline exact), attack-detection accuracy (unchanged, verify parity).
- Narrative hook: "embedding_http = 94.6% of sequential offline build → MPI partitioned embedding recovers X×; distributed retrieval keeps recall@5 = 1.0 where HNSW drops to Y at 5k."

## 6. Reproducibility

- `implementations/parallel/` gets: `pyproject.toml` (mpi4py, numba, numpy, polars, psycopg[binary], pgvector; fastembed optional extra), `config.json` (paths, models, k, threshold, batch sizes, sweep parameters), `run_sweep.py` (drives the whole matrix and writes `results/`), `README.md` (setup + commands), plotting script.
- **Windows MPI note:** mpi4py needs a working MPI runtime — install Microsoft MPI (`msmpi`) or use conda-forge's mpi4py; document exact commands. `mpiexec -n 4 python main_parallel.py …`.
- numba CUDA needs the NVIDIA driver's CUDA support (fine on the 5070 Ti); pin a numba version that supports it.

## 7. Implementation order with acceptance criteria

1. **Skeleton:** parallel uv project, `config.json`, MPI hello-world via `mpiexec -n 4`, timing/result plumbing copied from baseline. ✔ runs on P ranks.
2. **Stage 1:** table/doc partitioning + gather. ✔ documents bit-identical to baseline.
3. **Stage 2:** partitioned embedding + rank-local DB upserts. ✔ embeddings ≥ 0.9999 sim, row count N.
4. **Stage 3 CPU:** MPI-numpy retrieval. ✔ top-5 IDs exactly match baseline on all 12 queries; scaling data for P ∈ {1,2,4}.
5. **Stage 3 GPU:** numba CUDA kernel + resident partitions + block sweep. ✔ same correctness; GPU vs CPU table.
6. **Stage 4:** parallel security scan (time-boxed). ✔ verdict parity.
7. **Sweep:** run trimmed matrix (100/1k/5k, P ∈ {1,2,4}, CUDA scoring, tiered repeats) via `run_sweep.py`, collect `results/`, generate plots.
8. **Report pack:** README, config, scripts, numbers, plots.

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Shared Ollama service caps embedding speedup | batch tuning, `OLLAMA_NUM_PARALLEL`, fastembed-CPU variant as honest alternative measurement |
| mpi4py/Windows friction | msmpi + conda-forge fallback; document; test `mpiexec` on day 1 |
| numba JIT warms up inside timed region | untimed warm-up pass before every measurement |
| Multiple ranks share one GPU (WDDM) | keep partitions small; report contention honestly; single-rank GPU row included |
| Retrieval is only ms at 5k | report absolute ms + throughput honestly; lean on offline embedding for the big speedup story; optionally extend corpus with finer chunks (split patient profiles into multiple docs) if retrieval needs more weight |
| Baseline wasn't re-measured at scale | P=1 harness runs are the T(1) denominators; verify once at 114p against the baseline harness |

## 9. Handoff checklist

- [ ] This plan
- [ ] Repo path + note that baseline is complete, timed, and committed
- [ ] Shared assets: `implementations/test_cases/{benchmark_queries,security_test_cases}.json`, stage vocabulary from baseline `main.py`/`data_setup.py`
- [ ] Environment facts: Windows, uv + Python 3.14, postgres-pgvector via Docker, Ollama (`nomic-embed-text:v1.5`, `qwen3.5:9b`, thinking must stay disabled), RTX 5070 Ti 12GB, no OpenMP wanted
- [ ] First working session goal: skeleton + Stage 1 passing its correctness gate
