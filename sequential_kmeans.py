import os
import time
import threading
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None


def _get_current_ram_mb() -> float:
    if psutil is not None:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    return 0.0


def run_sequential_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-6,
    stop_event: threading.Event | None = None,
    progress_callback=None,
) -> dict:
    """
    Runs sequential K-Means clustering from scratch using NumPy.
    Returns the standardized result dictionary shared across all execution modes.
    """
    t_start = time.perf_counter()
    peak_ram = _get_current_ram_mb()

    centers = initial_centers.copy()
    k = len(centers)
    task_logs = []

    # Precompute squared norms of data points once for fast distance calculation
    data_sq = np.sum(data ** 2, axis=1, keepdims=True)
    iterations_done = 0

    for iteration in range(1, max_iter + 1):
        if stop_event is not None and stop_event.is_set():
            break

        iter_start = time.perf_counter() - t_start

        # 1. Compute squared Euclidean distances between points and centers
        centers_sq = np.sum(centers ** 2, axis=1)
        dists_sq = np.maximum(data_sq + centers_sq - 2.0 * (data @ centers.T), 0.0)

        # 2. Assign each point to its nearest center
        labels = np.argmin(dists_sq, axis=1)

        # 3. Compute new cluster centers
        new_centers = np.zeros_like(centers)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                new_centers[c] = data[mask].mean(axis=0)
            else:
                new_centers[c] = centers[c]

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

        # 4. Check convergence
        center_shift = np.sum((new_centers - centers) ** 2)
        centers = new_centers
        if center_shift <= tol:
            break

    # Final inertia computation using converged centers
    final_centers_sq = np.sum(centers ** 2, axis=1)
    final_dists_sq = np.maximum(data_sq + final_centers_sq - 2.0 * (data @ centers.T), 0.0)
    inertia = float(np.sum(np.min(final_dists_sq, axis=1)))

    total_time = time.perf_counter() - t_start
    peak_ram = max(peak_ram, _get_current_ram_mb())

    return {
        "mode": "Sequential",
        "centers": centers,
        "inertia": inertia,
        "iterations": iterations_done,
        "total_time": total_time,
        "peak_ram_mb": round(peak_ram, 2),
        "completed_tasks": iterations_done,
        "failed_tasks": 0,
        "task_logs": task_logs,
    }