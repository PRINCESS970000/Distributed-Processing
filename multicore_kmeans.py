
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import queue as queue_mod  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import multiprocessing as mp  # noqa: E402
from multiprocessing import shared_memory  # noqa: E402

import numpy as np  # noqa: E402

from kmeans_core import (  # noqa: E402
    partial_sums, update_centers, combine_partials, scaled_tol, center_shift,
)
from scheduler import make_scheduler, compute_load_metrics  # noqa: E402

try:
    import psutil
except ImportError:
    psutil = None
    warnings.warn("psutil is not installed: peak_ram_mb will be reported as 0.0")

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


# ----------------------------------------------------------------------------
# Worker process
# ----------------------------------------------------------------------------
def _attach_shm(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python 3.13+
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def _worker_main(worker_id, shm_name, shape, bounds, multipliers, task_q, result_q):
    """Loop: receive (round_id, chunk_ids, centers) -> send one result per chunk."""
    shm = None
    data = None
    try:
        if threadpool_limits is not None:
            threadpool_limits(limits=1)  # one BLAS thread per worker
        shm = _attach_shm(shm_name)
        data = np.ndarray(shape, dtype=np.float64, buffer=shm.buf)

        while True:
            msg = task_q.get()
            if msg is None:  # shutdown signal
                break
            round_id, chunk_ids, centers = msg
            for cid in chunk_ids:
                start, end = bounds[cid]
                t0 = time.perf_counter()
                # multiplier > 1 only simulates a more expensive task
                for _ in range(int(multipliers[cid])):
                    sums, counts, inertia = partial_sums(data[start:end], centers)
                t1 = time.perf_counter()
                result_q.put(("ok", round_id, cid, worker_id, t0, t1, sums, counts, inertia))
    except Exception:
        result_q.put(("error", worker_id, traceback.format_exc()))
    finally:
        if shm is not None:
            data = None  # release the buffer export before closing
            shm.close()


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _ram_mb(procs) -> float:
    """RSS of the main process + all worker processes (MB)."""
    if psutil is None:
        return 0.0
    total = psutil.Process(os.getpid()).memory_info().rss
    for p in procs:
        try:
            total += psutil.Process(p.pid).memory_info().rss
        except Exception:
            pass
    return total / (1024 * 1024)


def _chunk_bounds(n_rows: int, chunk_size: int) -> list:
    """Same chunking as data_manager.split_into_chunks, as (start, end) pairs."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return [(i, min(i + chunk_size, n_rows)) for i in range(0, n_rows, chunk_size)]


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def run_multicore_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    n_workers: int = 4,
    chunk_size: int = 10_000,
    max_iter: int = 300,
    tol: float = 1e-6,
    scheduler="dynamic",
    stop_event: threading.Event | None = None,
    progress_callback=None,
    relative_tol: bool = True,
    cost_multipliers=None,
    task_timeout: float = 600.0,
) -> dict:
    """Multi-core K-Means. Returns the same standardized result dictionary as
    run_sequential_kmeans (plus 'scheduler' and 'load_metrics').

    scheduler: 'static' | 'static_round_robin' | 'dynamic' | 'balanced' | Scheduler
    cost_multipliers: optional per-chunk ints (>=1) to simulate uneven task costs.
    """
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")
    data = np.ascontiguousarray(data, dtype=np.float64)
    centers = np.array(initial_centers, dtype=np.float64, copy=True)
    k = len(centers)

    sched = make_scheduler(scheduler)
    bounds = _chunk_bounds(len(data), chunk_size)
    n_chunks = len(bounds)
    n_workers = min(n_workers, n_chunks)  # never more workers than tasks
    chunk_sizes = np.array([e - s for s, e in bounds], dtype=np.float64)

    if cost_multipliers is None:
        mult = np.ones(n_chunks, dtype=np.int64)
    else:
        mult = np.asarray(cost_multipliers, dtype=np.int64)
        if mult.shape != (n_chunks,) or (mult < 1).any():
            raise ValueError(f"cost_multipliers must have {n_chunks} ints >= 1")

    t_start = time.perf_counter()
    cpu_start = time.process_time()
    tol_abs = scaled_tol(data, tol) if relative_tol else tol

    shm = shared_memory.SharedMemory(create=True, size=max(data.nbytes, 1))
    shared_view = np.ndarray(data.shape, dtype=np.float64, buffer=shm.buf)
    shared_view[:] = data

    ctx = mp.get_context()
    result_q = ctx.Queue()
    shared_task_q = ctx.Queue() if sched.uses_shared_queue else None
    own_task_qs = None if sched.uses_shared_queue else [ctx.Queue() for _ in range(n_workers)]
    procs = []

    task_logs, round_stats = [], []
    iterations_done, converged, stopped = 0, False, False
    last_costs = None
    inertia = 0.0
    peak_ram = _ram_mb([])

    def run_round(round_id, ctr):
        """Executes ALL chunks once. Returns (ordered partials, per-chunk records, wall)."""
        t_round = time.perf_counter()
        plan = sched.plan(n_chunks, n_workers, chunk_sizes, last_costs)
        if sched.uses_shared_queue:
            for cid in range(n_chunks):
                shared_task_q.put((round_id, [cid], ctr))
        else:
            for w, ids in enumerate(plan):
                if ids:
                    own_task_qs[w].put((round_id, ids, ctr))

        partials = [None] * n_chunks
        records = []
        got = 0
        deadline = time.perf_counter() + task_timeout
        while got < n_chunks:
            try:
                msg = result_q.get(timeout=1.0)
            except queue_mod.Empty:
                if any(not p.is_alive() for p in procs):
                    raise RuntimeError("A worker process died unexpectedly")
                if time.perf_counter() > deadline:
                    raise TimeoutError("Timed out waiting for worker results")
                continue
            if msg[0] == "error":
                raise RuntimeError(f"Worker {msg[1]} failed:\n{msg[2]}")
            _, rid, cid, wid, t0, t1, sums, counts, inert = msg
            if rid != round_id:
                continue  # stale message (should not happen)
            partials[cid] = (sums, counts, inert)
            records.append((cid, wid, t0, t1))
            got += 1
        wall = time.perf_counter() - t_round
        return partials, records, wall

    try:
        for w in range(n_workers):
            q = shared_task_q if sched.uses_shared_queue else own_task_qs[w]
            p = ctx.Process(
                target=_worker_main,
                args=(w, shm.name, data.shape, bounds, mult, q, result_q),
                daemon=True,
            )
            p.start()
            procs.append(p)

        # NOTE: timestamps t0/t1 come from time.perf_counter(), a system-wide clock,
        # so they are comparable between processes. We make them relative to t_start.
        for iteration in range(1, max_iter + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            partials, records, wall = run_round(iteration, centers)

            # aggregate IN CHUNK ORDER (deterministic floating-point result)
            sums, counts, inertia_iter = combine_partials(partials)
            new_centers = update_centers(sums, counts, centers)

            busy = [0.0] * n_workers
            costs = np.zeros(n_chunks)
            for cid, wid, t0, t1 in records:
                busy[wid] += t1 - t0
                costs[cid] = t1 - t0
                task_logs.append({
                    "worker_id": f"Worker-{wid}",
                    "task_id": f"iter_{iteration}_chunk_{cid}",
                    "start": t0 - t_start,
                    "end": t1 - t_start,
                })
            round_stats.append({"wall": wall, "busy": busy})
            last_costs = costs  # used by the adaptive balanced scheduler

            iterations_done = iteration
            peak_ram = max(peak_ram, _ram_mb(procs))
            if progress_callback is not None:
                progress_callback(iteration, max_iter)

            shift = center_shift(new_centers, centers)
            centers = new_centers
            if shift <= tol_abs:
                converged = True
                break

        # final inertia with the converged centers (same as Sequential)
        if iterations_done > 0 or not stopped:
            partials, _, _ = run_round(-1, centers)
            _, _, inertia = combine_partials(partials)

        peak_ram = max(peak_ram, _ram_mb(procs))
    finally:
        # shutdown workers, then free shared memory (always, even on errors)
        for w, p in enumerate(procs):
            try:
                q = shared_task_q if sched.uses_shared_queue else own_task_qs[w]
                q.put(None)
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        del shared_view
        shm.close()
        try:
            shm.unlink()
        except FileNotFoundError:
            pass

    total_time = time.perf_counter() - t_start
    main_cpu = time.process_time() - cpu_start
    metrics = compute_load_metrics(round_stats, n_workers)
    worker_cpu = sum(metrics.get("worker_busy_time", [0.0]))

    return {
        "mode": "Multi-core",
        "scheduler": sched.label,
        "centers": centers,
        "inertia": float(inertia),
        "iterations": iterations_done,
        "converged": converged,
        "stopped": stopped,
        "total_time": total_time,
        # approx. average CPU use in "% of one core" (main + sum of worker compute time);
        # with 4 fully busy workers this approaches 400
        "cpu_percent": round(100.0 * (main_cpu + worker_cpu) / total_time, 1) if total_time > 0 else 0.0,
        "peak_ram_mb": round(peak_ram, 2),
        "n_workers": n_workers,
        "chunk_size": chunk_size,
        "n_chunks": n_chunks,
        "n_samples": len(data),
        "k": k,
        "completed_tasks": iterations_done * n_chunks,
        "failed_tasks": 0,
        "task_logs": task_logs,
        "load_metrics": metrics,
    }


if __name__ == "__main__":
    from data_manager import generate_synthetic_data, initialize_centers

    X = generate_synthetic_data(200_000, n_features=2, n_clusters=5)
    C0 = initialize_centers(X, 5)
    r = run_multicore_kmeans(X, C0, n_workers=4, chunk_size=10_000, scheduler="dynamic")
    print(r["scheduler"], r["iterations"], r["converged"], round(r["total_time"], 3), "s")
