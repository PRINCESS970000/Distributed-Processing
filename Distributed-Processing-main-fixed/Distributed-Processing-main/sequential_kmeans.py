import os
import time
import threading
import warnings
from contextlib import nullcontext

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

from kmeans_core import (  # noqa: E402
    partial_sums,
    update_centers,
    scaled_tol,
    center_shift,
)

try:
    import psutil
except ImportError:
    psutil = None
    warnings.warn("psutil is not installed: peak_ram_mb will be reported as 0.0")

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


def _get_current_ram_mb() -> float:
    if psutil is not None:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    return 0.0


def _single_thread():
    """Force BLAS to one thread so the baseline is truly single-core."""
    if threadpool_limits is not None:
        return threadpool_limits(limits=1)
    return nullcontext()


def run_sequential_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-6,
    stop_event: threading.Event | None = None,
    progress_callback=None,
    relative_tol: bool = True,
) -> dict:
    """
    Sequential K-Means (Lloyd) from scratch using NumPy, built on the shared
    kernel in kmeans_core.py (the whole dataset is processed as ONE chunk).

    tol: if relative_tol=True (default) it is multiplied by the mean feature
         variance, exactly like scikit-learn. Use tol=0 to stop only when the
         centers no longer move at all.
    Returns the standardized result dictionary shared across all execution modes.
    """
    t_start = time.perf_counter()
    cpu_start = time.process_time()
    peak_ram = _get_current_ram_mb()

    centers = np.array(initial_centers, dtype=np.float64, copy=True)
    task_logs = []
    iterations_done = 0
    converged = False
    stopped = False

    tol_abs = scaled_tol(data, tol) if relative_tol else tol

    with _single_thread():
        for iteration in range(1, max_iter + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            iter_start = time.perf_counter() - t_start

            # Steps 3-5: distances, assignment, partial sums (shared kernel)
            sums, counts, _ = partial_sums(data, centers)
            new_centers = update_centers(sums, counts, centers)

            iter_end = time.perf_counter() - t_start
            iterations_done = iteration

            task_logs.append(
                {
                    "worker_id": "Worker-0 (Main)",
                    "task_id": f"iter_{iteration}",
                    "start": iter_start,
                    "end": iter_end,
                }
            )

            peak_ram = max(peak_ram, _get_current_ram_mb())

            if progress_callback is not None:
                progress_callback(iteration, max_iter)

            # Step 6: convergence check
            shift = center_shift(new_centers, centers)
            centers = new_centers
            if shift <= tol_abs:
                converged = True
                break

        # Final inertia computed with the converged centers (skip if stopped early)
        inertia = 0.0
        if not stopped:
            _, _, inertia = partial_sums(data, centers)

    total_time = time.perf_counter() - t_start
    cpu_time = time.process_time() - cpu_start
    peak_ram = max(peak_ram, _get_current_ram_mb())

    return {
        "mode": "Sequential",
        "centers": centers,
        "inertia": float(inertia),
        "iterations": iterations_done,
        "converged": converged,
        "stopped": stopped,
        "total_time": total_time,
        # average CPU use of this process, in "% of one core" (100 = one full core)
        "cpu_percent": round(100.0 * cpu_time / total_time, 1) if total_time > 0 else 0.0,
        "peak_ram_mb": round(peak_ram, 2),
        "n_workers": 1,
        "chunk_size": len(data),
        "n_samples": len(data),
        "k": len(centers),
        "completed_tasks": iterations_done,
        "failed_tasks": 0,
        "task_logs": task_logs,
    }
