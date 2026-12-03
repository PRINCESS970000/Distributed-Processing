# `fault_tolerance.py` — Dask Fault Tolerance Simulation & Verification

## Overview
`fault_tolerance.py` validates the fault-tolerance behavior of `dask_kmeans.py` by forcibly terminating or retiring an active Dask worker mid-computation, logging all lifecycle events to a `MonitoringEngine`, verifying automatic task rescheduling onto healthy workers, and confirming that final clustering outputs remain exact post-recovery.

---

## Components

### 1. `MonitoringEngine`
Thread-safe structured event logger (`threading.Lock`) that records fault-tolerance events with `timestamp` and `elapsed_s` and optionally forwards them to an external callback or logger (`external_sink`):
- `log_event(event)` — appends event and logs via Python `logging` (`WARNING` for failures, `INFO` otherwise).
- `get_events(event_type=None)` — returns recorded events (optionally filtered by `event_type`).
- `has_event(event_type)` — checks whether a specific event type was recorded.
- `format_report()` — formats a readable timeline of all recorded events.

### 2. `terminate_dask_worker(client, worker_address=None, method="kill", cluster=None)`
Forcibly removes an active Dask worker (requires at least 2 active workers):
- `method="kill"`: resolves the worker OS `PID` (via `scheduler_info` or `cluster.workers[w_name].process.pid`), kills the worker process via `_kill_pid` (`psutil.Process(pid).kill()` / `SIGTERM`), and closes its `Nanny` (`cluster.sync(nanny.close)`) so Dask does not respawn the worker slot and must reschedule unfinished tasks onto the remaining healthy workers.
- `method="retire"`: gracefully/explicitly retires the worker via `client.retire_workers([worker_address], close_workers=True, remove=True)`.

### 3. `run_fault_tolerance_simulation(...)`
End-to-end simulation and verification pipeline:
1. Computes a deterministic single-process reference (`_compute_reference_kmeans`) using the shared `kmeans_core.py` kernel.
2. Starts a `LocalCluster` (`n_workers=4` by default) and `Client`, then runs `run_dask_kmeans(..., replication=2)` with an `on_round_submitted` hook.
3. Mid-iteration (`fail_at_iteration=2`), injects worker termination via `terminate_dask_worker` and logs `WORKER_TERMINATION_INJECTED`.
4. `run_dask_kmeans` detects the worker loss and logs `WORKER_FAILURE_DETECTED`, while Dask automatically reschedules unfinished tasks onto healthy workers.
5. Verifies five post-recovery assertions and logs `RECOVERY_VERIFIED`:
   - `failure_detected_and_logged`: `WORKER_FAILURE_DETECTED` recorded in `MonitoringEngine`.
   - `worker_removed`: terminated worker absent from `final_workers` and `final_n_workers < initial_n_workers`.
   - `all_tasks_completed`: `completed_tasks == iterations * n_chunks`.
   - `rescheduled_to_healthy`: all tasks in `fail_at_iteration` finished and all subsequent iterations ran exclusively on healthy workers.
   - `accuracy_verified`: `centers` (`atol=1e-8`), `inertia` (`rtol=1e-9`), and `iterations` match the fault-free reference.

---

## Running the Simulation & Tests

```bash
python fault_tolerance.py
pytest test_dask_fault_tolerance.py -v
```

### Verified Test Coverage
- `test_dask_matches_reference_and_schema` — verifies exact parity (`centers`, `inertia`, `iterations`) and `load_metrics` schema.
- `test_fault_tolerance_kill_mode` — kills an active worker mid-iteration (`4 -> 3` workers, `max center diff = 0.00e+00`, `PASS`).
- `test_fault_tolerance_retire_mode` — retires an active worker mid-iteration (`centers_max_abs_diff = 0.0`, `PASS`).
- `test_fault_tolerance_final_inertia_round` — kills a worker during the final inertia round (`round_id == -1`) and verifies recovery.
- `test_fast_fail_when_all_workers_die` — verifies fast-fail `RuntimeError` when all workers are lost.
