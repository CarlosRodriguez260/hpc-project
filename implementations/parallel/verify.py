"""Correctness-gate runner for the parallel implementation.

Runs the four gates at the current corpus size and writes
`results/verify_report_<timestamp>.json`:

    docs        parallel docs CSV == baseline DataFrame (bit-identical)
    embeddings  parallel DB embeddings vs baseline snapshot (cosine >= 0.9999)
    retrieval   parallel top-5 IDs == baseline brute-force IDs (all queries)
    security    parallel verdicts == expected verdicts (accuracy 1.0)

Baseline artifacts are produced by the *existing* baseline harness/modules
(`evaluate_retrieval.py` for ground truth, `document_builder.py` +
`data_extractor.py` for the reference DataFrame); no baseline code is
hand-rolled here.

Usage:
    uv run python verify.py --procs 4
    uv run python verify.py --procs 2 --gates docs,embeddings --skip-offline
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
BASELINE_DIR = HERE.parent / "baseline"
TEST_CASES = HERE.parent / "test_cases"
RESULTS_DIR = HERE / "results"
MPIEXEC = shutil.which("mpiexec") or r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
QUERIES = TEST_CASES / "benchmark_queries.json"
SECURITY_CASES = TEST_CASES / "security_test_cases.json"


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    full_env.setdefault("OMP_NUM_THREADS", "1")
    full_env.setdefault("MKL_NUM_THREADS", "1")
    if env:
        full_env.update(env)
    print(f"$ {' '.join(str(c) for c in cmd)}")
    proc = subprocess.run(cmd, cwd=cwd, env=full_env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def mpi_run(procs: int, args: list[str]) -> subprocess.CompletedProcess:
    return run([MPIEXEC, "-n", str(procs), sys.executable, "main_parallel.py", *args],
               cwd=HERE)


def latest_json(directory: Path, prefix: str) -> Path:
    files = sorted(directory.glob(f"{prefix}*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no {prefix}*.json in {directory}")
    return files[-1]


def baseline_documents() -> Path:
    """Build the reference DataFrame with the baseline modules and save it."""
    sys.path.insert(0, str(BASELINE_DIR))
    import data_extractor
    import document_builder

    tables, _ = data_extractor.dataExtractor(False)
    df = document_builder.documentBuilder(tables)
    n = df.height
    out = RESULTS_DIR / f"baseline_docs_{n}p.csv"
    RESULTS_DIR.mkdir(exist_ok=True)
    df.write_csv(out)
    print(f"Baseline reference docs written: {out}")
    return out


def baseline_ground_truth() -> tuple[Path, dict]:
    """Run the existing baseline evaluator and parse its ground-truth IDs."""
    proc = run(["uv", "run", "python", "evaluate_retrieval.py",
                os.path.relpath(QUERIES, BASELINE_DIR), "5"], cwd=BASELINE_DIR)
    print(proc.stdout.strip().splitlines()[-1])
    path = latest_json(BASELINE_DIR / "results", "retrieval_eval")
    data = json.loads(path.read_text(encoding="utf-8"))
    gt = {row["id"]: [str(i) for i in row["ground_truth_ids"]]
          for row in data["per_query"]}
    return path, gt


def baseline_embedding_snapshot() -> Path:
    """Snapshot the DB embeddings (must run while the baseline corpus is loaded)."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn_info = json.loads((HERE / "config.json").read_text())["db"]["conn_info"]
    with psycopg.connect(conn_info) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT patient_id, embedding FROM patient_summaries ORDER BY patient_id")
            rows = cur.fetchall()
    snap = {str(pid): vec.to_numpy().astype(float).tolist() for pid, vec in rows}
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "baseline_embeddings_snapshot.json"
    path.write_text(json.dumps({"count": len(snap), "embeddings": snap}), encoding="utf-8")
    print(f"Baseline embedding snapshot written: {path} ({len(snap)} rows)")
    return path


def gate_docs() -> bool:
    import polars as plrs

    baseline_path = baseline_documents()
    parallel_paths = sorted(RESULTS_DIR.glob("parallel_docs_*p.csv"),
                            key=lambda p: p.stat().st_mtime)
    if not parallel_paths:
        print("no parallel_docs_*.csv found — run `mpiexec ... main_parallel.py offline` first")
        return False
    parallel_path = parallel_paths[-1]
    base = plrs.read_csv(baseline_path)
    par = plrs.read_csv(parallel_path)
    ok = (base.height == par.height and base.columns == par.columns
          and base.schema == par.schema and base.equals(par))
    print(f"docs gate: baseline={baseline_path.name} parallel={parallel_path.name}")
    print(f"  shapes {base.shape} vs {par.shape}, columns equal={base.columns == par.columns}, "
          f"equals={base.equals(par)}")
    return ok


def gate_embeddings(snapshot_path: Path | None) -> bool:
    import numpy as np
    import psycopg
    from pgvector.psycopg import register_vector

    snap_path = snapshot_path or (RESULTS_DIR / "baseline_embeddings_snapshot.json")
    if not snap_path.exists():
        print(f"missing baseline snapshot {snap_path} — run verify without --skip-offline "
              f"or provide one taken while the baseline DB was loaded")
        return False
    snap = json.loads(snap_path.read_text(encoding="utf-8"))["embeddings"]
    conn_info = json.loads((HERE / "config.json").read_text())["db"]["conn_info"]
    with psycopg.connect(conn_info) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT patient_id, embedding FROM patient_summaries ORDER BY patient_id")
            rows = cur.fetchall()

    sims = []
    missing = 0
    for pid, vec in rows:
        base = snap.get(str(pid))
        if base is None:
            missing += 1
            continue
        a = vec.to_numpy().astype(float)
        sims.append(float(np.dot(a, base) / (np.linalg.norm(a) * np.linalg.norm(base))))
    worst = min(sims) if sims else 0.0
    ok = (len(rows) == len(snap) and missing == 0 and worst >= 0.9999)
    print(f"embeddings gate: rows={len(rows)} snapshot={len(snap)} missing={missing} "
          f"min_cosine={worst:.10f}")
    return ok


def gate_retrieval(procs: int, gt_path: Path, gt: dict,
                   impls: list[str], blocks: list[int]) -> bool:
    all_ok = True
    rows = []
    for impl in impls:
        for block in (blocks if impl == "cuda" else [None]):
            args = ["benchmark", "--queries", str(QUERIES),
                    "--impl", impl, "--repeats", "1",
                    "--ground-truth", str(gt_path)]
            if block is not None:
                args += ["--block", str(block)]
            mpi_run(procs, args)
            path = latest_json(RESULTS_DIR, "parallel_benchmark_brute_")
            data = json.loads(path.read_text(encoding="utf-8"))
            ok = all(row["top_ids"] == gt[row["query_id"]] for row in data["results"])
            all_ok &= ok
            rets = [row["stages"]["retrieval"] for row in data["results"]
                    if row["stages"].get("retrieval")]
            rows.append({"file": path.name, "impl": impl, "block": block,
                         "exact_match": ok,
                         "mean_retrieval_s": statistics.mean(rets) if rets else None})
            print(f"retrieval gate: {path.name} exact={ok}")
    return all_ok, rows


def gate_security(procs: int) -> bool:
    mpi_run(procs, ["security", "--cases", str(SECURITY_CASES)])
    path = latest_json(RESULTS_DIR, "parallel_security_eval_")
    data = json.loads(path.read_text(encoding="utf-8"))
    accuracy = data["meta"]["accuracy"]
    ok = accuracy == 1.0
    print(f"security gate: {path.name} accuracy={accuracy:.3f} parity_ok={ok}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--gates", default="docs,embeddings,retrieval,security")
    parser.add_argument("--impls", default="numpy,cuda")
    parser.add_argument("--blocks", default="128,256,512")
    parser.add_argument("--skip-offline", action="store_true",
                        help="don't rebuild the corpus (assumes parallel DB already loaded)")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="reuse existing baseline artifacts")
    args = parser.parse_args()

    gates = [g.strip() for g in args.gates.split(",") if g.strip()]
    impls = [i.strip() for i in args.impls.split(",") if i.strip()]
    blocks = [int(b) for b in args.blocks.split(",") if b.strip()]

    report: dict = {"timestamp": time.strftime("%Y%m%d_%H%M%S"),
                    "procs": args.procs, "gates": {}}

    # 1. baseline artifacts (existing harness/modules only)
    gt_path, gt = baseline_ground_truth()
    snapshot = None
    if "embeddings" in gates and not args.skip_baseline:
        snapshot = baseline_embedding_snapshot()

    # 2. parallel offline rebuild (stages 1+2 under mpiexec)
    if not args.skip_offline and ("docs" in gates or "embeddings" in gates):
        mpi_run(args.procs, ["offline", "--batch-size", "64"])

    # 3. gates
    if "docs" in gates:
        report["gates"]["docs"] = {"pass": gate_docs()}
    if "embeddings" in gates:
        report["gates"]["embeddings"] = {"pass": gate_embeddings(snapshot)}
    if "retrieval" in gates:
        ok, rows = gate_retrieval(args.procs, gt_path, gt, impls, blocks)
        report["gates"]["retrieval"] = {"pass": ok, "runs": rows}
    if "security" in gates:
        report["gates"]["security"] = {"pass": gate_security(args.procs)}

    all_ok = all(g["pass"] for g in report["gates"].values())
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"verify_report_{report['timestamp']}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("\n=== Verify report ===")
    for gate, res in report["gates"].items():
        print(f"  {gate:12s} {'PASS' if res['pass'] else 'FAIL'}")
    print(f"Report written to: {out}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
