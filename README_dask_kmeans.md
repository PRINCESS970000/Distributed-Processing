# `dask_kmeans.py` — Dask Distributed K-Means Engine

## Overview
`dask_kmeans.py` implements the distributed execution mode for K-Means (Lloyd's algorithm) using **Dask (`LocalCluster` and `Client`)**. It builds on the shared numerical kernel in `Kmeans_core.py` (`partial_sums`, `update_centers`, `combine_partials`, `scaled_tol`, `center_shift`) so that results match the Sequential and Multi-core modes deterministically.

---

## Key Features
1. **LocalCluster & Client Management (`create_dask_cluster`)**
   - Spins up a process-based `LocalCluster` (`processes=True`) with configurable `n_workers`, `threads_per_worker`, `memory_limit`, and `dashboard_address`.
   - Connects a `Client`, waits for all requested workers to come online (`wait_for_workers`), and automatically closes both `Client` and `LocalCluster` in a `finally` block when owned by the run.
   - Also accepts an external `client` instance for custom cluster setups or fault-tolerance testing.

2. **Chunk Distribution & Replication**
   - Splits the `float64` C-contiguous dataset into consecutive chunks of size `chunk_size`.
   - Scatters chunks across Dask workers (`client.scatter(chunks, broadcast=False)`) and replicates them (`client.replicate(..., n=min(replication, len(known_workers)))`) when `n_workers >= 2` so chunk data survives worker loss.

3. **Remote Computation & Deterministic Central Aggregation**
   - Broadcasts current `centers` once per iteration (`client.scatter(ctr, broadcast=True)`).
   - Submits `_dask_chunk_worker` tasks for every chunk (`pure=False` with unique per-round keys).
   - Collects results via `as_completed(futures, with_results=True)`, stores them in `partials[cid]` by **chunk index** (not completion order), and aggregates centrally via `combine_partials` and `update_centers`.

4. **Worker Failure Detection & Monitoring Hooks**
   - `_detect_worker_changes` compares `client.scheduler_info()["workers"]` against `known_workers` during execution, emitting `WORKER_FAILURE_DETECTED` events to `fault_events` and any attached `monitoring_engine`.
   - Supports `stop_event`, `progress_callback`, `task_delay_s`, and `on_round_submitted` hooks.

---

## API Reference

### `create_dask_cluster(n_workers=4, threads_per_worker=1, memory_limit="auto", dashboard_address=None)`
Creates and returns `(cluster, client)` after verifying all workers are ready.

### `run_dask_kmeans(data, initial_centers, n_workers=4, chunk_size=10_000, max_iter=300, tol=1e-6, ...)`
Returns the standardized project result dictionary:
- `mode`: `"Dask"`
- `centers`, `inertia`, `iterations`, `converged`, `stopped`
- `total_time`, `cpu_percent`, `peak_ram_mb`
- `n_workers`, `final_n_workers`, `chunk_size`, `n_chunks`, `n_samples`, `k`
- `completed_tasks`, `failed_tasks`, `task_logs`
- `scheduler_address`, `initial_workers`, `final_workers`, `fault_events`

---

## Requirements & Usage
Requires `numpy`, `dask[distributed]`, and optionally `psutil` (for RAM tracking):

```bash
pip install "dask[distributed]" numpy psutil
```

Example usage:
```python
import numpy as np
from dask_kmeans import run_dask_kmeans

rng = np.random.default_rng(42)
data = rng.normal(0, 5, size=(40_000, 3))
initial_centers = data[:4].copy()

result = run_dask_kmeans(
    data,
    initial_centers,
    n_workers=3,
    chunk_size=5_000,
    max_iter=30,
)
print(result["mode"], result["iterations"], result["completed_tasks"], result["inertia"])
```
