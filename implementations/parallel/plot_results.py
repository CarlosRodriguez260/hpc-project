"""Plot the sweep results (PLAN.md §5 deliverables).

Consumes `results/sweep_summary_*.json` (plus the baseline
`retrieval_eval_*.json` files for the HNSW recall curve) and writes PNGs to
`results/plots/`.

Usage:
    uv run --extra plot python plot_results.py [--summary results/sweep_summary_<ts>.json]
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE_RESULTS = HERE.parent / "baseline" / "results"
RESULTS = HERE / "results"


def load_summary(path: Path | None) -> dict:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    files = sorted(RESULTS.glob("sweep_summary_*.json"),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit("no sweep_summary_*.json found — run run_sweep.py first")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def _mean_stage(cell: dict, stage: str) -> float | None:
    stages = cell.get("stages") or {}
    if stage in stages:
        return stages[stage]
    means = cell.get("means") or {}
    key = f"mean_{stage}_s"
    return means.get(key)


def _plot(plt, title: str, xlabel: str, ylabel: str, out: Path) -> None:
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"wrote {out}")


def plot_offline(plt, cells: list[dict], out_dir: Path) -> None:
    baseline = {}
    parallel = defaultdict(list)
    for c in cells:
        if c.get("impl") == "baseline" and c.get("stages"):
            baseline.setdefault(c["corpus"], c)
        elif c.get("impl") == "parallel" and c.get("stages"):
            parallel[(c["corpus"], c["procs"], c.get("batch_size"))].append(c)

    stages = ["extraction", "document_building", "embedding_http", "db_write",
              "offline_total"]
    for stage in stages:
        for corpus in sorted({k[0] for k in parallel}):
            base = baseline.get(corpus)
            if not base:
                continue
            t1 = _mean_stage(base, stage)
            if not t1:
                continue
            for batch in sorted({k[2] for k in parallel if k[0] == corpus}):
                procs, speedups = [], []
                for (c_, p_, b_), cs in sorted(parallel.items()):
                    if c_ != corpus or b_ != batch:
                        continue
                    t = statistics.mean(
                        [_mean_stage(c, stage) for c in cs if _mean_stage(c, stage)])
                    procs.append(p_)
                    speedups.append(t1 / t if t else float("nan"))
                plt.plot(procs, speedups, marker="o",
                         label=f"batch={batch}")
            plt.title(f"{stage} speedup vs P (N={corpus})")
            plt.xlabel("ranks P")
            plt.ylabel(f"speedup T(baseline)/T(parallel)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            out = out_dir / f"offline_{stage}_speedup_N{corpus}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(out, dpi=150)
            plt.close()
            print(f"wrote {out}")


def plot_online(plt, cells: list[dict], out_dir: Path) -> None:
    online = [c for c in cells if c.get("means")]
    if not online:
        return

    # latency + throughput vs P, per corpus and impl
    for corpus in sorted({c["corpus"] for c in online}):
        for impl in ["numpy", "cuda"]:
            sub = [c for c in online
                   if c["corpus"] == corpus and c.get("impl") == impl]
            if not sub:
                continue
            sub.sort(key=lambda c: c["procs"])
            procs = [c["procs"] for c in sub]
            lat = [_mean_stage(c, "retrieval") for c in sub]
            thr = [1.0 / t if t else float("nan") for t in lat]
            plt.figure()
            plt.plot(procs, lat, marker="o")
            _plot(plt, f"retrieval latency vs P (N={corpus}, {impl})",
                  "ranks P", "mean retrieval (s)",
                  out_dir / f"online_latency_N{corpus}_{impl}.png")
            plt.figure()
            plt.plot(procs, thr, marker="o")
            _plot(plt, f"retrieval throughput vs P (N={corpus}, {impl})",
                  "ranks P", "queries/s",
                  out_dir / f"online_throughput_N{corpus}_{impl}.png")

    # communication share for the distributed cells
    plt.figure()
    for corpus in sorted({c["corpus"] for c in online}):
        sub = [c for c in online if c["corpus"] == corpus and c.get("impl") == "numpy"]
        sub.sort(key=lambda c: c["procs"])
        if not sub:
            continue
        share = []
        for c in sub:
            ar = _mean_stage(c, "allreduce") or 0.0
            ret = _mean_stage(c, "retrieval") or 1.0
            share.append(100.0 * ar / ret)
        plt.plot([c["procs"] for c in sub], share, marker="o", label=f"N={corpus}")
    _plot(plt, "communication share (allreduce / retrieval)",
          "ranks P", "share (%)", out_dir / "online_allreduce_share.png")

    # GPU block-size effect
    gpu = [c for c in online if c.get("impl") == "cuda"]
    if gpu:
        plt.figure()
        for key in sorted({(c["corpus"], c["procs"]) for c in gpu}):
            sub = [c for c in gpu
                   if (c["corpus"], c["procs"]) == key and c.get("block")]
            sub.sort(key=lambda c: c["block"])
            if not sub:
                continue
            plt.plot([c["block"] for c in sub],
                     [_mean_stage(c, "gpu_kernel") * 1000 for c in sub],
                     marker="o", label=f"N={key[0]}, P={key[1]}")
        _plot(plt, "GPU kernel time vs block size", "block size", "mean kernel (ms)",
              out_dir / "online_gpu_block_size.png")

    # H2D vs kernel (memory-transfer cost)
    if gpu:
        plt.figure()
        for key in sorted({(c["corpus"], c["procs"]) for c in gpu}):
            sub = [c for c in gpu if (c["corpus"], c["procs"]) == key]
            if not sub:
                continue
            h2d = statistics.mean([_mean_stage(c, "gpu_transfer") or 0 for c in sub])
            ker = statistics.mean([_mean_stage(c, "gpu_kernel") or 0 for c in sub])
            plt.bar(f"N={key[0]} P={key[1]}", ker * 1000, label="kernel" if key == min(
                {(c["corpus"], c["procs"]) for c in gpu}) else None, color="tab:blue")
            plt.bar(f"N={key[0]} P={key[1]}", h2d * 1000, bottom=ker * 1000,
                    label="transfer" if key == min({(c["corpus"], c["procs"]) for c in gpu})
                    else None, color="tab:orange")
        _plot(plt, "GPU kernel vs per-query transfer time", "cell", "mean (ms)",
              out_dir / "online_gpu_transfer_share.png")


def plot_recall(plt, out_dir: Path) -> None:
    """HNSW (baseline) vs distributed-exact recall@5 across corpus sizes."""
    points = []
    for path in sorted(BASELINE_RESULTS.glob("retrieval_eval_*.json"),
                       key=lambda p: p.stat().st_mtime):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("meta", {})
        n = meta.get("corpus_size")
        rec = meta.get("mean_recall_at_k")
        if n and rec is not None:
            points.append((n, rec))
    if not points:
        return
    points.sort()
    plt.figure()
    plt.plot([p[0] for p in points], [p[1] for p in points], marker="o",
             label="baseline HNSW (pgSearch)")
    if points:
        plt.plot([points[0][0], points[-1][0]], [1.0, 1.0], "--",
                 label="distributed exact (brute force)")
    _plot(plt, "recall@5 vs corpus size (HNSW vs distributed exact)",
          "corpus size N", "mean recall@5", out_dir / "recall_vs_N.png")


def plot_security(plt, cells: list[dict], out_dir: Path) -> None:
    sec = [c for c in cells if "accuracy" in c]
    if not sec:
        return
    plt.figure()
    sec.sort(key=lambda c: (c.get("corpus") or 0, c["procs"]))
    for corpus in sorted({c.get("corpus") for c in sec}):
        sub = [c for c in sec if c.get("corpus") == corpus]
        plt.plot([c["procs"] for c in sub], [c["scan_s"] or 0 for c in sub],
                 marker="o", label=f"N={corpus}")
    _plot(plt, "parallel security scan time vs P", "ranks P", "scan time (s)",
          out_dir / "security_scan_vs_P.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "plots")
    args = parser.parse_args()

    data = load_summary(args.summary)
    cells = data["cells"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib not installed — run `uv sync --extra plot` first"
        ) from exc

    plot_offline(plt, cells, out_dir)
    plot_online(plt, cells, out_dir)
    plot_recall(plt, out_dir)
    plot_security(plt, cells, out_dir)
    print(f"Plots written to {out_dir}")


if __name__ == "__main__":
    main()
