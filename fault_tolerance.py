"""
Fault Tolerance Simulation & Verification for Dask Distributed K-Means.

Provides:
1. MonitoringEngine: structured event logger for worker failures, terminations,
   and task rescheduling verification.
2. terminate_dask_worker: mechanism to forcibly terminate ("kill") or retire
   ("retire") an active Dask worker mid-computation.
3. run_fault_tolerance_simulation: end-to-end simulation that injects a worker
   failure mid-iteration, verifies detection + logging + automatic task
   rescheduling onto healthy workers, and checks post-recovery clustering accuracy.
"""
import logging
import os
import signal
import threading
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from dask.distributed import Client  # noqa: E402

try:  # noqa: E402
    import psutil
except ImportError:
    psutil = None

from dask_kmeans import create_dask_cluster, run_dask_kmeans  # noqa: E402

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

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Monitoring Engine
# ----------------------------------------------------------------------------
class MonitoringEngine:
    """Collects and exposes structured fault-tolerance and execution events."""

    def __init__(self, external_sink=None):
        self._lock = threading.Lock()
        self._start_time = time.perf_counter()
        self.events: list[dict] = []
        self._external_sink = external_sink

    def log_event(self, event: dict) -> dict:
        entry = {
            "elapsed_s": round(time.perf_counter() - self._start_time, 4),
            "timestamp": event.get("timestamp", time.time()),
            **event,
        }
        with self._lock:
            self.events.append(entry)

        level = logging.WARNING if "FAILURE" in str(entry.get("event_type", "")) else logging.INFO
        logger.log(level, "[MonitoringEngine] %s: %s", entry.get("event_type"), entry.get("details", ""))

        if self._external_sink is not None:
            if hasattr(self._external_sink, "log_event"):
                self._external_sink.log_event(entry)
            elif callable(self._external_sink):
                self._external_sink(entry)
        return entry

    def get_events(self, event_type: str | None = None) -> list[dict]:
        with self._lock:
            if event_type is None:
                return list(self.events)
            return [e for e in self.events if e.get("event_type") == event_type]

    def has_event(self, event_type: str) -> bool:
        return len(self.get_events(event_type)) > 0

    def format_report(self) -> str:
        lines = ["MONITORING ENGINE EVENT LOG", "-" * 72]
        for idx, ev in enumerate(self.get_events(), start=1):
            lines.append(
                f"{idx:02d}. [+{ev['elapsed_s']:.3f}s] {ev.get('event_type')} | "
                f"iter={ev.get('iteration')} | worker={ev.get('worker_address', '-')} | "
                f"{ev.get('details', '')}"
            )
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Reference baseline (independent of Sequential_kmeans import casing)
# ----------------------------------------------------------------------------
def _compute_reference_kmeans(
    data: np.ndarray,
    initial_centers: np.ndarray,
    chunk_size: int,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> dict:
    """Deterministic single-process reference using the exact shared Kmeans_core kernel."""
    chunks = [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
    tol_abs = scaled_tol(data, tol)
    centers = np.array(initial_centers, dtype=np.float64, copy=True)
    iterations = 0
    converged = False

    for it in range(1, max_iter + 1):
        partials = [partial_sums(c, centers) for c in chunks]
        sums, counts, _ = combine_partials(partials)
        new_centers = update_centers(sums, counts, centers)
        iterations = it
        if center_shift(new_centers, centers) <= tol_abs:
            centers = new_centers
            converged = True
            break
        centers = new_centers

    _, _, inertia = combine_partials([partial_sums(c, centers) for c in chunks])
    return {
        "centers": centers,
        "inertia": float(inertia),
        "iterations": iterations,
        "converged": converged,
    }


# ----------------------------------------------------------------------------
# Worker termination / retirement mechanism
# ----------------------------------------------------------------------------
def terminate_dask_worker(
    client: Client,
    worker_address: str | None = None,
    method: str = "kill",
    cluster=None,
) -> dict:
    """Forcibly terminate or retire an active Dask worker.

    Parameters
    ----------
    client : dask.distributed.Client
        Active Dask client connected to the cluster.
    worker_address : str | None
        Specific worker address to target. If None, selects the first active worker.
    method : {"kill", "retire"}
        - "kill": Forcibly kills the worker process (and its Nanny if present on a
          LocalCluster so Dask must reschedule unfinished tasks onto the other
          healthy workers rather than respawning the same slot).
        - "retire": Calls `client.retire_workers(..., close_workers=True, remove=True)`.
    cluster : LocalCluster | None
        Optional LocalCluster reference for direct Nanny/Worker process termination.
    """
    info = client.scheduler_info()
    workers = info.get("workers", {})
    if len(workers) < 2:
        raise RuntimeError(
            f"Need at least 2 active workers to survive worker termination, found {len(workers)}"
        )

    if worker_address is None:
        worker_address = sorted(workers.keys())[0]
    if worker_address not in workers:
        raise ValueError(f"Worker {worker_address} is not active in cluster")

    w_meta = workers[worker_address]
    w_name = w_meta.get("name")
    w_pid = w_meta.get("pid") or w_meta.get("metrics", {}).get("pid")

    nanny = None
    if cluster is not None and hasattr(cluster, "workers"):
        nanny = cluster.workers.get(w_name) or cluster.workers.get(str(w_name))
        if nanny is None:
            for candidate in cluster.workers.values():
                if getattr(candidate, "worker_address", None) == worker_address:
                    nanny = candidate
                    break
        if w_pid is None and nanny is not None:
            nanny_proc = getattr(nanny, "process", None)
            w_pid = getattr(nanny_proc, "pid", None)

    if method == "retire":
        client.retire_workers([worker_address], close_workers=True, remove=True)
    elif method == "kill":
        # Forcibly kill the worker OS process first, then close its Nanny slot
        # so Dask does not respawn a replacement and must reschedule onto the
        # remaining healthy workers.
        _kill_pid(w_pid)
        if nanny is not None:
            try:
                cluster.sync(nanny.close)
            except Exception:
                try:
                    nanny.status = "closed"
                except Exception:
                    pass
    else:
        raise ValueError(f"Unknown termination method '{method}'. Use 'kill' or 'retire'.")

    return {
        "worker_address": worker_address,
        "worker_name": str(w_name),
        "pid": w_pid,
        "method": method,
        "terminated_at": time.time(),
    }


def _kill_pid(pid: int | None) -> None:
    """Forcibly terminate an OS process by PID."""
    if pid is None:
        return
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            proc.kill()
            proc.wait(timeout=5)
            return
        except psutil.NoSuchProcess:
            return
        except Exception:
            pass
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError:
        pass


# ----------------------------------------------------------------------------
# End-to-end Fault Tolerance Simulation & Verification
# ----------------------------------------------------------------------------
def run_fault_tolerance_simulation(
    data: np.ndarray | None = None,
    initial_centers: np.ndarray | None = None,
    n_workers: int = 4,
    chunk_size: int = 5_000,
    max_iter: int = 30,
    tol: float = 1e-6,
    fail_at_iteration: int = 2,
    method: str = "kill",
    task_delay_s: float = 0.03,
    monitoring_engine: MonitoringEngine | None = None,
    verbose: bool = True,
) -> dict:
    """Simulate mid-computation Dask worker failure and verify recovery + accuracy."""
    if n_workers < 2:
        raise ValueError("Fault tolerance simulation requires at least 2 workers")

    if data is None:
        rng = np.random.default_rng(42)
        k = 5
        true_centers = rng.uniform(-15.0, 15.0, size=(k, 2))
        labels = rng.integers(0, k, size=60_000)
        data = np.ascontiguousarray(
            true_centers[labels] + rng.normal(0.0, 1.2, size=(60_000, 2)),
            dtype=np.float64,
        )
    if initial_centers is None:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(data), size=5, replace=False)
        initial_centers = np.ascontiguousarray(data[idx].copy(), dtype=np.float64)

    monitoring = monitoring_engine or MonitoringEngine()
    reference = _compute_reference_kmeans(
        data, initial_centers, chunk_size=chunk_size, max_iter=max_iter, tol=tol
    )

    cluster, client = create_dask_cluster(
        n_workers=n_workers,
        threads_per_worker=1,
        dashboard_address=None,
    )

    termination_info = {}
    injected = threading.Event()

    def _inject_failure_hook(iteration: int, futures: list, active_client: Client) -> None:
        if iteration != fail_at_iteration or injected.is_set():
            return
        injected.set()

        def _killer():
            # Allow tasks to start executing on workers before terminating one.
            time.sleep(max(task_delay_s * 0.5, 0.02))
            try:
                info = terminate_dask_worker(
                    active_client, method=method, cluster=cluster
                )
                termination_info.update(info)
                monitoring.log_event(
                    {
                        "event_type": "WORKER_TERMINATION_INJECTED",
                        "worker_address": info["worker_address"],
                        "worker_name": info["worker_name"],
                        "pid": info["pid"],
                        "method": method,
                        "iteration": iteration,
                        "details": (
                            f"Forcibly terminated worker {info['worker_name']} "
                            f"({info['worker_address']}, pid={info['pid']}) via '{method}' "
                            f"mid-iteration {iteration}."
                        ),
                    }
                )
            except Exception as exc:
                monitoring.log_event(
                    {
                        "event_type": "WORKER_TERMINATION_ERROR",
                        "iteration": iteration,
                        "details": f"Failed to terminate worker: {exc}",
                    }
                )

        t = threading.Thread(target=_killer, daemon=True)
        t.start()

    try:
        result = run_dask_kmeans(
            data=data,
            initial_centers=initial_centers,
            n_workers=n_workers,
            chunk_size=chunk_size,
            max_iter=max_iter,
            tol=tol,
            client=client,
            replication=2,
            task_delay_s=task_delay_s,
            on_round_submitted=_inject_failure_hook,
            monitoring_engine=monitoring,
        )
    finally:
        try:
            client.close()
        finally:
            cluster.close()

    killed_addr = termination_info.get("worker_address")
    healthy_workers = set(result.get("final_workers", []))
    tasks_after_failure = [
        t for t in result["task_logs"] if t["iteration"] > fail_at_iteration
    ]
    tasks_in_failure_iter = [
        t for t in result["task_logs"] if t["iteration"] == fail_at_iteration
    ]

    # Verification checks
    failure_detected = monitoring.has_event("WORKER_FAILURE_DETECTED")
    worker_removed = (
        killed_addr is not None
        and killed_addr not in healthy_workers
        and result["final_n_workers"] < result["n_workers"]
    )
    all_tasks_completed = (
        result["completed_tasks"] == result["iterations"] * result["n_chunks"]
    )
    rescheduled_to_healthy = (
        len(tasks_in_failure_iter) == result["n_chunks"]
        and all(t["worker_address"] in healthy_workers for t in tasks_after_failure)
    )

    centers_match = bool(np.allclose(result["centers"], reference["centers"], atol=1e-8))
    inertia_match = bool(np.isclose(result["inertia"], reference["inertia"], rtol=1e-9))
    iterations_match = result["iterations"] == reference["iterations"]
    accuracy_verified = centers_match and inertia_match and iterations_match

    monitoring.log_event(
        {
            "event_type": "RECOVERY_VERIFIED",
            "iteration": result["iterations"],
            "details": (
                f"Post-recovery checks: failure_detected={failure_detected}, "
                f"all_tasks_completed={all_tasks_completed}, "
                f"rescheduled_to_healthy={rescheduled_to_healthy}, "
                f"accuracy_verified={accuracy_verified}."
            ),
        }
    )

    summary = {
        "passed": bool(
            failure_detected
            and worker_removed
            and all_tasks_completed
            and rescheduled_to_healthy
            and accuracy_verified
        ),
        "method": method,
        "fail_at_iteration": fail_at_iteration,
        "terminated_worker": termination_info,
        "initial_n_workers": result["n_workers"],
        "final_n_workers": result["final_n_workers"],
        "failure_detected_and_logged": failure_detected,
        "worker_removed": worker_removed,
        "all_tasks_completed": all_tasks_completed,
        "rescheduled_to_healthy": rescheduled_to_healthy,
        "accuracy_verified": accuracy_verified,
        "centers_max_abs_diff": float(np.max(np.abs(result["centers"] - reference["centers"]))),
        "inertia_rel_diff": float(
            abs(result["inertia"] - reference["inertia"]) / max(abs(reference["inertia"]), 1e-12)
        ),
        "dask_result": result,
        "reference_result": reference,
        "monitoring_events": monitoring.get_events(),
    }

    if verbose:
        print("\n" + "=" * 72)
        print("DASK FAULT TOLERANCE SIMULATION REPORT")
        print("=" * 72)
        print(f"Dataset size          : {len(data):,} | Chunks: {result['n_chunks']}")
        print(f"Workers (before->after): {summary['initial_n_workers']} -> {summary['final_n_workers']}")
        print(f"Terminated worker     : {termination_info.get('worker_name')} ({killed_addr}) via {method}")
        print(f"Failure detected      : {failure_detected}")
        print(f"All tasks completed   : {all_tasks_completed} ({result['completed_tasks']})")
        print(f"Rescheduled healthy   : {rescheduled_to_healthy}")
        print(f"Accuracy verified     : {accuracy_verified} (max center diff={summary['centers_max_abs_diff']:.2e})")
        print(f"Overall status        : {'PASS' if summary['passed'] else 'FAIL'}")
        print("\n" + monitoring.format_report())
        print("=" * 72)

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    report = run_fault_tolerance_simulation(method="kill", verbose=True)
    raise SystemExit(0 if report["passed"] else 1)
