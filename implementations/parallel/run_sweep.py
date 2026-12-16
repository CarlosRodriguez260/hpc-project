"""Sweep driver for the full experiment matrix (PLAN.md §4).

Regenerates Synthea corpora, reruns the *existing* baseline harness
(`data_setup.py`, `main.py benchmark`, `evaluate_retrieval.py`) as the
denominators, then runs the parallel harness under mpiexec for every
(P, N, batch, impl, block) cell. All results land in
`implementations/{baseline,parallel}/results/*.json` and a
`sweep_summary_<timestamp>.json` aggregates the cells for plotting.

Examples:
    # quick dev smoke on the current corpus, no regeneration
    uv run python run_sweep.py --corpora 114 --procs 1,2,4 --repeats 1 \
        --p1-repeats 1 --no-regen --skip-baseline-benchmark

    # the real matrix (hours)
    uv run python run_sweep.py --corpora 100,1000,5000 --procs 1,2,4 \
        --batch-sizes 256 --impls cuda --blocks 256 \
        --repeats 3 --p1-repeats 5 --skip-baseline-benchmark
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASELINE_DIR = HERE.parent / "baseline"
TEST_CASES = HERE.parent / "test_cases"
SYNTHEA_DIR = REPO / "synthea"
SYNTHEA_JAR = SYNTHEA_DIR / "synthea-with-dependencies.jar"
SYNTHEA_PROPS = SYNTHEA_DIR / "synthea.properties"
QUERIES = TEST_CASES / "benchmark_queries.json"
SECURITY_CASES = TEST_CASES / "security_test_cases.json"
MPIEXEC = shutil.which("mpiexec") or r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"

BASELINE_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None,
            log_file=None) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    log(f"$ {' '.join(str(c) for c in cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, env=full_env,
                          capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n$ {' '.join(str(c) for c in cmd)}\n{out}\n")
    if proc.returncode != 0:
        log(out[-4000:])
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def run_cmd_retry(cmd: list[str], attempts: int = 3, delay: float = 5.0,
                  cwd: Path | None = None, env: dict | None = None,
                  log_file=None) -> subprocess.CompletedProcess:
    """run_cmd with retries — mpiexec cells die intermittently when Ollama's
    runner churns; retrying the whole cell is safe (all stages are idempotent)."""
    for a in range(1, attempts + 1):
        try:
            return run_cmd(cmd, cwd=cwd, env=env, log_file=log_file)
        except SystemExit:
            if a < attempts:
                log(f"  [retry {a}/{attempts - 1}] {' '.join(str(c) for c in cmd)}")
                time.sleep(delay)
            else:
                raise
    raise SystemExit("unreachable")


def latest_json(directory: Path, prefix: str) -> Path | None:
    files = sorted(directory.glob(f"{prefix}*.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def find_existing(directory: Path, pattern: str) -> Path | None:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def regenerate_synthea(n_patients: int, seed: int) -> None:
    if not SYNTHEA_JAR.exists():
        raise SystemExit(f"{SYNTHEA_JAR} missing — download the Synthea jar first")
    log(f"Regenerating Synthea corpus: -p {n_patients} -s {seed}")
    run_cmd(["java", "-jar", str(SYNTHEA_JAR), "-c", str(SYNTHEA_PROPS),
             "-p", str(n_patients), "-s", str(seed)], cwd=SYNTHEA_DIR)


def baseline_offline(repeats_log: Path, resume: bool = False) -> Path:
    if resume:
        existing = find_existing(BASELINE_DIR / "results", "offline_setup_*.json")
        if existing:
            log(f"  resume: skipping baseline offline ({existing.name})")
            return existing
    run_cmd(["uv", "run", "python", "data_setup.py"], cwd=BASELINE_DIR,
            env=BASELINE_ENV, log_file=repeats_log)
    path = latest_json(BASELINE_DIR / "results", "offline_setup_")
    log(f"  baseline offline -> {path}")
    return path


def baseline_retrieval_eval(log_path: Path, resume: bool = False) -> Path:
    if resume:
        existing = find_existing(BASELINE_DIR / "results", "retrieval_eval_*.json")
        if existing:
            log(f"  resume: skipping baseline retrieval eval ({existing.name})")
            return existing
    run_cmd(["uv", "run", "python", "evaluate_retrieval.py",
             os.path.relpath(QUERIES, BASELINE_DIR), "5"],
            cwd=BASELINE_DIR, env=BASELINE_ENV, log_file=log_path)
    path = latest_json(BASELINE_DIR / "results", "retrieval_eval")
    log(f"  baseline ground truth -> {path}")
    return path


def baseline_benchmark(repeats: int, log_path: Path, resume: bool = False) -> Path:
    if resume:
        existing = find_existing(BASELINE_DIR / "results", f"benchmark_brute_*_r{repeats}_*.json")
        if existing:
            log(f"  resume: skipping baseline benchmark ({existing.name})")
            return existing
    run_cmd(["uv", "run", "python", "main.py", "benchmark",
             "--queries", os.path.relpath(QUERIES, BASELINE_DIR),
             "--mode", "brute", "--repeats", str(repeats)],
            cwd=BASELINE_DIR, env=BASELINE_ENV, log_file=log_path)
    path = latest_json(BASELINE_DIR / "results", "benchmark_brute_")
    log(f"  baseline online benchmark -> {path}")
    return path


def parallel_offline(procs: int, batch: int, backend: str, log_path: Path,
                     resume: bool = False) -> Path:
    if resume:
        existing = find_existing(
            HERE / "results", f"offline_setup_parallel_*_P{procs}_b{batch}_*.json")
        if existing:
            log(f"  resume: skipping parallel offline P={procs} b={batch} ({existing.name})")
            return existing
    run_cmd_retry([MPIEXEC, "-n", str(procs), sys.executable, "main_parallel.py",
                   "offline", "--batch-size", str(batch), "--backend", backend],
                  cwd=HERE, env=BASELINE_ENV, log_file=log_path)
    path = latest_json(HERE / "results", "offline_setup_parallel_")
    log(f"  parallel offline P={procs} b={batch} {backend} -> {path}")
    return path


def parallel_benchmark(procs: int, impl: str, block: int | None, repeats: int,
                       gt_path: Path, log_path: Path,
                       resume: bool = False) -> Path:
    if resume:
        block_part = f"_b{block}" if block is not None else ""
        existing = find_existing(
            HERE / "results",
            f"parallel_benchmark_brute_{impl}_*_P{procs}{block_part}_r{repeats}_*.json")
        if existing:
            log(f"  resume: skipping parallel online P={procs} impl={impl} "
                f"block={block} ({existing.name})")
            return existing
    args = ["benchmark", "--queries", str(QUERIES), "--impl", impl,
            "--repeats", str(repeats), "--ground-truth", str(gt_path)]
    if block is not None:
        args += ["--block", str(block)]
    run_cmd_retry([MPIEXEC, "-n", str(procs), sys.executable, "main_parallel.py", *args],
                  cwd=HERE, env=BASELINE_ENV, log_file=log_path)
    path = latest_json(HERE / "results", "parallel_benchmark_brute_")
    log(f"  parallel online P={procs} impl={impl} block={block} -> {path}")
    return path


def parallel_security(procs: int, log_path: Path, resume: bool = False) -> Path:
    if resume:
        existing = find_existing(HERE / "results", f"parallel_security_eval_P{procs}_*.json")
        if existing:
            log(f"  resume: skipping parallel security P={procs} ({existing.name})")
            return existing
    run_cmd_retry([MPIEXEC, "-n", str(procs), sys.executable, "main_parallel.py",
                   "security", "--cases", str(SECURITY_CASES)],
                  cwd=HERE, env=BASELINE_ENV, log_file=log_path)
    path = latest_json(HERE / "results", "parallel_security_eval_")
    log(f"  parallel security P={procs} -> {path}")
    return path


def summarize_offline(path: Path, impl: str, corpus: int, procs: int,
                      batch: int | None, backend: str | None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"file": str(path), "impl": impl, "corpus": corpus, "procs": procs,
            "batch_size": batch, "backend": backend, "stages": data["stages"]}


def summarize_benchmark(path: Path, impl: str, corpus: int, procs: int,
                        block: int | None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data["results"]
    means = {}
    for stage in ("security_scan_input", "retrieval", "local_search",
                  "embed_query", "allreduce", "security_scan_docs",
                  "gpu_kernel", "gpu_transfer", "gpu_topk", "end_to_end"):
        vals = [r["stages"].get(stage) for r in results
                if r["stages"].get(stage) is not None]
        if vals:
            means[f"mean_{stage}_s"] = statistics.mean(vals)
    recalls = [r["recall_at_5"] for r in results if r.get("recall_at_5") is not None]
    return {"file": str(path), "impl": impl, "corpus": corpus, "procs": procs,
            "block": block, "repeats": data["meta"].get("repeats"),
            "matrix_load_s": data["meta"].get("matrix_load"),
            "mean_recall_at_5": statistics.mean(recalls) if recalls else None,
            "means": means}


def summarize_security(path: Path, corpus: int | None, procs: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data["meta"]
    return {"file": str(path), "impl": "parallel", "corpus": corpus, "procs": procs,
            "cases": meta["cases"], "accuracy": meta["accuracy"],
            "scan_s": meta.get("stages", {}).get("security_scan_input")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora", default="1000,5000,10000")
    parser.add_argument("--procs", default="1,2,4")
    parser.add_argument("--batch-sizes", default="64,256")
    parser.add_argument("--backends", default="ollama")
    parser.add_argument("--impls", default="numpy,cuda")
    parser.add_argument("--blocks", default="128,256,512")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--p1-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-regen", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-baseline-benchmark", action="store_true")
    parser.add_argument("--stages", default="offline,online,security")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="skip cells whose result JSON already exists")
    args = parser.parse_args()

    corpora = [int(x) for x in args.corpora.split(",") if x.strip()]
    procs_list = [int(x) for x in args.procs.split(",") if x.strip()]
    batches = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    backends = [x.strip() for x in args.backends.split(",") if x.strip()]
    impls = [x.strip() for x in args.impls.split(",") if x.strip()]
    blocks = [int(x) for x in args.blocks.split(",") if x.strip()]
    stages = {x.strip() for x in args.stages.split(",") if x.strip()}

    ts = time.strftime("%Y%m%d_%H%M%S")
    (HERE / "results").mkdir(exist_ok=True)
    log_path = HERE / "results" / f"sweep_log_{ts}.txt"
    summary_path = HERE / "results" / f"sweep_summary_{ts}.json"
    cells: list[dict] = []

    log(f"Sweep start: corpora={corpora} procs={procs_list} batches={batches} "
        f"backends={backends} impls={impls} blocks={blocks} repeats={args.repeats} "
        f"p1_repeats={args.p1_repeats}")

    for corpus in corpora:
        log(f"\n=== corpus N={corpus} ===")
        if not args.no_regen and corpus != _current_corpus_size():
            regenerate_synthea(corpus, args.seed)
        elif corpus != _current_corpus_size():
            log(f"  --no-regen: reusing existing corpus "
                f"(actual patients={_current_corpus_size()}, requested={corpus})")
            corpus = _current_corpus_size()

        gt_path: Path | None = None
        if not args.skip_baseline:
            if "offline" in stages:
                p = baseline_offline(log_path, resume=args.resume)
                cells.append(summarize_offline(p, "baseline", corpus, 1, None, None))
            gt_path = baseline_retrieval_eval(log_path, resume=args.resume)
            if "online" in stages and not args.skip_baseline_benchmark:
                p = baseline_benchmark(args.p1_repeats, log_path, resume=args.resume)
                cells.append(summarize_benchmark(p, "baseline", corpus, 1, None))

        if args.dry_run:
            log("  dry-run: skipping parallel cells")
            continue

        if "offline" in stages:
            for backend in backends:
                for batch in batches:
                    for procs in procs_list:
                        p = parallel_offline(procs, batch, backend, log_path,
                                             resume=args.resume)
                        cells.append(summarize_offline(p, "parallel", corpus, procs,
                                                       batch, backend))

        if "online" in stages:
            if gt_path is None:
                raise SystemExit(
                    "online stage needs baseline ground truth "
                    "(remove --skip-baseline)"
                )
            repeats = {1: args.p1_repeats}
            for procs in procs_list:
                r = repeats.get(procs, args.repeats)
                for impl in impls:
                    if impl == "cuda":
                        for block in blocks:
                            p = parallel_benchmark(procs, impl, block, r, gt_path,
                                                   log_path, resume=args.resume)
                            cells.append(summarize_benchmark(p, impl, corpus, procs, block))
                    else:
                        p = parallel_benchmark(procs, impl, None, r, gt_path,
                                               log_path, resume=args.resume)
                        cells.append(summarize_benchmark(p, impl, corpus, procs, None))

        if "security" in stages:
            for procs in procs_list:
                p = parallel_security(procs, log_path, resume=args.resume)
                cells.append(summarize_security(p, corpus, procs))

    meta = {"timestamp": ts, "corpora": corpora, "procs": procs_list,
            "batches": batches, "backends": backends, "impls": impls,
            "blocks": blocks, "repeats": args.repeats, "p1_repeats": args.p1_repeats,
            "log": str(log_path)}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "cells": cells}, f, indent=2, default=str)

    log(f"\nSweep summary written to: {summary_path}")
    log(f"Sweep log written to: {log_path}")
    log(f"Run `uv run --extra plot python plot_results.py --summary {summary_path}` "
        f"for plots.")


def _current_corpus_size() -> int:
    import polars as plrs

    patients = SYNTHEA_DIR / "output" / "csv" / "patients.csv"
    return plrs.scan_csv(patients).select(plrs.len()).collect().item()


if __name__ == "__main__":
    main()
