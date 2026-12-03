"""
Dask Distributed K-Means execution engine.

Sets up and manages a Dask LocalCluster and Client, distributes dataset chunks
across Dask workers, executes partial cluster sums remotely using the shared
Kmeans_core kernel, and aggregates results centrally in deterministic chunk order
per iteration.
"""
import logging
import os
import threading
import time
import warnings

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import dask.config  # noqa: E402
import numpy as np  # noqa: E402
from dask.distributed import Client, LocalCluster, as_completed, get_worker  # noqa: E402

try:  # noqa: E402
    from kmeans_core import (
        partial_sums,
        update_centers,
        combine_partials,
        scaled_tol,
        center_shift,
    )
except ImportError:  # noqa: E402
    from Kmeans_core import (
        partial_sums,
        update_centers,
        combine_partials,
        scaled_tol,
        center_shift,
    )

try:  # noqa: E402
    from scheduler import compute_load_metrics
except ImportError:  # noqa: E402
    compute_load_metrics = None

try:  # noqa: E402
    import psutil
except ImportError:
    psutil = None
    warnings.warn("psutil is not installed: peak_ram_mb will be reported as 0.0")

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Remote worker task
# ----------------------------------------------------------------------------
def _dask_chunk_worker(chunk: np.ndarray, centers: np.ndarray, delay_s: float = 0.0):
    """Execute partial_sums for one chunk on a Dask worker."""
    if delay_s > 0.0:
        time.sleep(delay_s)

    t0 = time.perf_counter()
    sums, counts, inertia = partial_sums(chunk, centers)
    t1 = time.perf_counter()

    try:
        worker = get_worker()
        worker_addr = worker.address
        worker_name = str(worker.name)
    except ValueError:
        worker_addr = "local"
        worker_name = "local"

    return sums, counts, inertia, worker_name, worker_addr, t0, t1


def _worker_rss_mb() -> float:
    """Helper executed on each Dask worker to measure its RSS in MB."""
    if psutil is None:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _measure_cluster_ram_mb(client: Client) -> float:
    """Total RSS (MB) of the main process plus all active Dask worker processes."""
    total = 0.0
    if psutil is not None:
        total += psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    try:
        worker_mem = client.run(_worker_rss_mb)
        total += sum(float(v) for v in worker_mem.values())
    except Exception:
        pass
    return total


# ----------------------------------------------------------------------------
# Cluster & Client lifecycle helpers
# ----------------------------------------------------------------------------
def create_dask_cluster(
    n_workers: int = 4,
    threads_per_worker: int = 1,
    memory_limit: str | None = "auto",
    dashboard_address: str | None = None,
) -> tuple[LocalCluster, Client]:
    """Create and return a configured (LocalCluster, Client) pair."""
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")

    # Disable Dask Active Memory Manager (AMM) so its ReduceReplicas policy does
    # not delete replicated chunk backups every 2 seconds.
    dask.config.set({"distributed.scheduler.active-memory-manager.start": False})

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        processes=True,
        memory_limit=memory_limit,
        dashboard_address=dashboard_address,
    )
    client = Client(cluster)
    client.wait_for_workers(n_workers=n_workers, timeout=30)
    return cluster, client


def _emit_monitoring_event(monitoring_engine, fault_events: list, event: dict) -> None:
    """Record a structured event locally and forward it to any Monitoring Engine."""
    fault_events.append(event)
    if monitoring_engine is None:
        return
    if hasattr(monitoring_engine, "log_event"):
        monitoring_engine.log_event(event)
    elif callable(monitoring_engine):
        monitoring_engine(event)


def _detect_worker_changes(
    client: Client,
    known_workers: set[str],
    iteration: int,
    monitoring_engine,
    fault_events: list,
) -> set[str]:
    """Compare current Dask scheduler workers against `known_workers` and log losses."""
    try:
        current_workers = set(client.scheduler_info().get("workers", {}).keys())
    except Exception:
        return known_workers

    lost = sorted(known_workers - current_workers)
    for addr in lost:
        event = {
            "timestamp": time.time(),
            "event_type": "WORKER_FAILURE_DETECTED",
            "worker_address": addr,
            "iteration": iteration,
            "remaining_workers": sorted(current_workers),
            "details": f"Dask worker {addr} left cluster during iteration {iteration}.",
        }
        logger.warning(event["details"])
        _emit_monitoring_event(monitoring_engine, fault_events, event)

    return current_workers


# ----------------------------------------------------------------------------
# Main Dask K-Means entry point
# ----------------------------------------------------------------------------
def run_dask_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    n_workers: int = 4,
    chunk_size: int = 10_000,
    max_iter: int = 300,
    tol: float = 1e-6,
    stop_event: threading.Event | None = None,
    progress_callback=None,
    relative_tol: bool = True,
    client: Client | None = None,
    threads_per_worker: int = 1,
    memory_limit: str | None = "auto",
    dashboard_address: str | None = None,
    replication: int = 2,
    task_delay_s: float = 0.0,
    on_round_submitted=None,
    monitoring_engine=None,
) -> dict:
    """Distributed K-Means (Lloyd) using Dask LocalCluster and Client.

    Returns the standardized result dictionary shared across all execution modes,
    plus Dask metadata (`scheduler_address`, `fault_events`, `initial_workers`,
    `final_workers`).
    """
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    data = np.ascontiguousarray(data, dtype=np.float64)
    centers = np.array(initial_centers, dtype=np.float64, copy=True)
    k = len(centers)

    chunks = [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
    n_chunks = len(chunks)
    effective_workers = min(n_workers, n_chunks)

    t_start = time.perf_counter()
    cpu_start = time.process_time()
    tol_abs = scaled_tol(data, tol) if relative_tol else tol

    owns_client = client is None
    cluster = None
    if owns_client:
        cluster, client = create_dask_cluster(
            n_workers=effective_workers,
            threads_per_worker=threads_per_worker,
            memory_limit=memory_limit,
            dashboard_address=dashboard_address,
        )

    task_logs = []
    round_stats = []
    fault_events = []
    iterations_done = 0
    converged = False
    stopped = False
    inertia = 0.0
    failed_tasks = 0
    peak_ram = _measure_cluster_ram_mb(client)
    initial_workers = sorted(client.scheduler_info().get("workers", {}).keys())
    known_workers = set(initial_workers)
    worker_slot_map = {addr: idx for idx, addr in enumerate(initial_workers)}
    n_worker_slots = len(initial_workers) or effective_workers

    def _submit_chunk_task(round_id: int, cid: int, c_fut, ctr: np.ndarray, attempt: int = 0):
        return client.submit(
            _dask_chunk_worker,
            c_fut,
            ctr,
            task_delay_s,
            pure=False,
            key=f"round_{round_id}_chunk_{cid}_a{attempt}_{time.monotonic_ns()}",
        )

    def _run_round(round_id: int, ctr: np.ndarray, chunk_futures: list, max_retries: int = 5) -> list:
        nonlocal known_workers, failed_tasks
        t_round = time.perf_counter()
        futures = []
        future_to_cid = {}
        retries = [0] * n_chunks
        busy = [0.0] * n_worker_slots
        for cid, c_fut in enumerate(chunk_futures):
            fut = _submit_chunk_task(round_id, cid, c_fut, ctr, attempt=0)
            futures.append(fut)
            future_to_cid[fut] = cid

        if on_round_submitted is not None and round_id > 0:
            on_round_submitted(round_id, futures, client)

        partials = [None] * n_chunks
        ac = as_completed(futures, with_results=True)
        for fut, res in ac:
            cid = future_to_cid[fut]
            known_workers = _detect_worker_changes(
                client, known_workers, round_id, monitoring_engine, fault_events
            )

            if fut.status != "finished" or isinstance(res, BaseException):
                if len(known_workers) == 0:
                    raise RuntimeError("All Dask workers died; cannot recover")

                failed_tasks += 1
                retries[cid] += 1
                if retries[cid] > max_retries:
                    raise RuntimeError(
                        f"Chunk {cid} in round {round_id} failed after {max_retries} retries: {res!r}"
                    )

                # Re-scatter the local chunk if its remote future was lost/cancelled
                # (e.g. external client with AMM active or multiple worker losses).
                c_fut = chunk_futures[cid]
                if getattr(c_fut, "status", None) != "finished" or c_fut.cancelled():
                    c_fut = client.scatter(chunks[cid], broadcast=False)
                    chunk_futures[cid] = c_fut
                    if replication > 1 and len(known_workers) >= 2:
                        try:
                            client.replicate([c_fut], n=min(replication, len(known_workers)))
                        except Exception:
                            pass

                _emit_monitoring_event(
                    monitoring_engine,
                    fault_events,
                    {
                        "timestamp": time.time(),
                        "event_type": "TASK_RESCHEDULED",
                        "iteration": round_id,
                        "chunk_id": cid,
                        "attempt": retries[cid],
                        "details": (
                            f"Rescheduling chunk {cid} in round {round_id} "
                            f"(attempt {retries[cid]}/{max_retries}) after {type(res).__name__}."
                        ),
                    },
                )
                new_fut = _submit_chunk_task(round_id, cid, c_fut, ctr, attempt=retries[cid])
                future_to_cid[new_fut] = cid
                ac.add(new_fut)
                continue

            sums, counts, inert, w_name, w_addr, t0, t1 = res
            partials[cid] = (sums, counts, inert)

            if round_id > 0:
                slot = worker_slot_map.get(w_addr)
                if slot is not None and slot < n_worker_slots:
                    busy[slot] += t1 - t0
                task_logs.append(
                    {
                        "worker_id": f"Worker-{w_name}",
                        "worker_address": w_addr,
                        "task_id": f"iter_{round_id}_chunk_{cid}",
                        "chunk_id": cid,
                        "iteration": round_id,
                        "start": t0 - t_start,
                        "end": t1 - t_start,
                    }
                )

        if round_id > 0:
            round_stats.append({"wall": time.perf_counter() - t_round, "busy": busy})

        return partials

    try:
        # Distribute chunks across Dask workers and replicate for fault tolerance.
        chunk_futures = client.scatter(chunks, broadcast=False)
        if replication > 1 and len(known_workers) >= 2:
            client.replicate(chunk_futures, n=min(replication, len(known_workers)))

        for iteration in range(1, max_iter + 1):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            partials = _run_round(iteration, centers, chunk_futures)

            # Aggregate centrally in deterministic chunk order.
            sums, counts, _ = combine_partials(partials)
            new_centers = update_centers(sums, counts, centers)

            iterations_done = iteration
            peak_ram = max(peak_ram, _measure_cluster_ram_mb(client))

            if progress_callback is not None:
                progress_callback(iteration, max_iter)

            shift = center_shift(new_centers, centers)
            centers = new_centers
            if shift <= tol_abs:
                converged = True
                break

        if iterations_done > 0 or not stopped:
            final_partials = _run_round(-1, centers, chunk_futures)
            _, _, inertia = combine_partials(final_partials)

        known_workers = _detect_worker_changes(
            client, known_workers, iterations_done, monitoring_engine, fault_events
        )
        peak_ram = max(peak_ram, _measure_cluster_ram_mb(client))
        final_workers = sorted(client.scheduler_info().get("workers", {}).keys())
        scheduler_addr = getattr(client.scheduler, "address", None)
    finally:
        if owns_client:
            try:
                client.close()
            finally:
                if cluster is not None:
                    cluster.close()

    total_time = time.perf_counter() - t_start
    cpu_time = time.process_time() - cpu_start
    worker_busy_total = sum(entry["end"] - entry["start"] for entry in task_logs)
    load_metrics = (
        compute_load_metrics(round_stats, n_worker_slots)
        if compute_load_metrics is not None and round_stats
        else {}
    )

    return {
        "mode": "Dask",
        "centers": centers,
        "inertia": float(inertia),
        "iterations": iterations_done,
        "converged": converged,
        "stopped": stopped,
        "total_time": total_time,
        "cpu_percent": round(100.0 * (cpu_time + worker_busy_total) / total_time, 1)
        if total_time > 0
        else 0.0,
        "peak_ram_mb": round(peak_ram, 2),
        "n_workers": len(initial_workers) or effective_workers,
        "final_n_workers": len(final_workers),
        "chunk_size": chunk_size,
        "n_chunks": n_chunks,
        "n_samples": len(data),
        "k": k,
        "completed_tasks": iterations_done * n_chunks,
        "failed_tasks": failed_tasks,
        "task_logs": task_logs,
        "load_metrics": load_metrics,
        "scheduler_address": scheduler_addr,
        "initial_workers": initial_workers,
        "final_workers": final_workers,
        "fault_events": fault_events,
    }


if __name__ == "__main__":
    try:
        from data_manager import generate_synthetic_data, initialize_centers
    except ImportError:
        from Data_manager import generate_synthetic_data, initialize_centers

    X = generate_synthetic_data(100_000, n_features=2, n_clusters=5, seed=42)
    C0 = initialize_centers(X, 5, seed=42)
    res = run_dask_kmeans(X, C0, n_workers=4, chunk_size=10_000)
    print(
        f"Mode={res['mode']} | iters={res['iterations']} | converged={res['converged']} | "
        f"inertia={res['inertia']:.4f} | time={res['total_time']:.3f}s | workers={res['n_workers']}"
    )
