"""Stage 3 GPU — numba CUDA kernels for distributed brute-force scoring.

One grid-stride GEMV kernel: thread `tid` walks rows `tid, tid+stride, ...`
and computes `out[r] = sum_j A[r, j] * q[j]` with float64 accumulation.
The partition matrix stays resident in device memory across queries; only
the 768-float query vector travels to the device per query (the plan's
"memory-transfer cost" item is measured by the caller).

JIT: numba compiles on first call, so `warmup` must run (untimed) before any
measurement.
"""

import time

import numpy as np
from numba import cuda


@cuda.jit
def gemv_kernel(A, q, out):
    """out[r] = dot(A[r, :], q) with grid-stride loop over rows."""
    start = cuda.grid(1)
    stride = cuda.gridDim.x * cuda.blockDim.x
    rows = A.shape[0]
    dim = A.shape[1]
    for r in range(start, rows, stride):
        s = 0.0  # float64 accumulator (products promoted from float32/float64)
        for j in range(dim):
            s += A[r, j] * q[j]
        out[r] = s


def warmup(block_size: int = 256, rows: int = 64, dim: int = 768) -> None:
    """Untimed JIT warm-up: compiles the kernel and initializes the CUDA context."""
    a = np.ones((rows, dim), dtype=np.float64)
    q = np.ones(dim, dtype=np.float64)
    d_a = cuda.to_device(a)
    d_q = cuda.to_device(q)
    d_out = cuda.device_array(rows, dtype=np.float64)
    blocks = max(1, (rows + block_size - 1) // block_size)
    gemv_kernel[blocks, block_size](d_a, d_q, d_out)
    cuda.synchronize()
    d_out.copy_to_host()  # force the D2H path to compile/initialize too


class ResidentMatrix:
    """A rank's partition kept in device memory across benchmark queries."""

    def __init__(self):
        self.d_A = None
        self.rows = 0
        self.dim = 0

    @property
    def resident(self) -> bool:
        return self.d_A is not None

    def upload(self, matrix: np.ndarray) -> None:
        """H2D transfer of the full partition (timed once by the caller)."""
        self.rows, self.dim = matrix.shape
        self.d_A = cuda.to_device(np.ascontiguousarray(matrix, dtype=np.float64))

    def search(self, q: np.ndarray, block_size: int) -> tuple[np.ndarray, float, float]:
        """Scores for one query.

        Returns (scores, kernel_s, transfer_s): kernel time comes from CUDA
        events, transfer time covers the query-vector H2D upload plus the
        scores D2H copy (the plan's per-query "memory-transfer cost").
        """
        if self.rows == 0:
            return np.empty(0, dtype=np.float64), 0.0, 0.0

        t0 = time.perf_counter()
        d_q = cuda.to_device(np.ascontiguousarray(q, dtype=np.float64))
        t1 = time.perf_counter()

        out = np.empty(self.rows, dtype=np.float64)
        d_out = cuda.device_array(self.rows, dtype=np.float64)
        blocks = (self.rows + block_size - 1) // block_size
        start_evt = cuda.event()
        end_evt = cuda.event()
        start_evt.record()
        gemv_kernel[blocks, block_size](self.d_A, d_q, d_out)
        end_evt.record()
        end_evt.synchronize()
        kernel_s = cuda.event_elapsed_time(start_evt, end_evt) / 1000.0

        d_out.copy_to_host(out)
        transfer_s = (time.perf_counter() - t1) + (t1 - t0)
        return out, kernel_s, transfer_s
