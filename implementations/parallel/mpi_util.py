"""MPI plumbing shared by every stage of the parallel implementation.

Design rules from PLAN.md section 0:
- rank 0 is the orchestrator (config, query set, timers, result files),
- worker ranks never touch stdout (errors go to stderr),
- per-rank wall times are reduced with MPI.MAX so every rank records the same
  collective stage time (the wall clock of the slowest rank).
"""

import sys

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Rank 0 only console output (workers may still print errors to stderr).
stdout = sys.stdout
stderr = sys.stderr


def root_print(*args, **kwargs) -> None:
    if rank == 0:
        print(*args, **kwargs)


def warn(*args, **kwargs) -> None:
    print(f"[rank {rank}] ", *args, file=stderr, **kwargs)


def broadcast_config(cfg: dict | None = None) -> dict:
    """Rank 0 loads and broadcasts the config dict; every rank gets a copy."""
    if rank == 0:
        from config import load_config

        cfg = cfg if cfg is not None else load_config()
    return comm.bcast(cfg, root=0)


def collect_max(local_seconds: float) -> float:
    """Reduce a per-rank wall time with MPI.MAX (slowest rank = stage time)."""
    return float(comm.allreduce(local_seconds, op=MPI.MAX))


def collect_min(local_seconds: float) -> float:
    return float(comm.allreduce(local_seconds, op=MPI.MIN))


def barrier() -> None:
    comm.Barrier()


def partition_bounds(n_items: int, rank_id: int, n_ranks: int) -> tuple[int, int]:
    """Contiguous [start, end) partition of n_items for rank_id of n_ranks."""
    base, extra = divmod(n_items, n_ranks)
    start = rank_id * base + min(rank_id, extra)
    end = start + base + (1 if rank_id < extra else 0)
    return start, end


def abort_with_error(exc: Exception, context: str = "") -> None:
    """Workers report exceptions to stderr and abort the whole MPI job."""
    print(
        f"[rank {rank}] FATAL {context}: {type(exc).__name__}: {exc}",
        file=stderr,
        flush=True,
    )
    try:
        comm.Abort(1)
    except Exception:
        sys.exit(1)
