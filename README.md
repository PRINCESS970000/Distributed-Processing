# Distributed-Processing — K-Means Clustering

Parallel and distributed **K-Means (Lloyd's algorithm)** built from scratch in NumPy around a single shared numerical kernel (`kmeans_core.py`) so that all three execution modes (**Sequential**, **Multi-core**, and **Dask Distributed**) produce deterministic, matching centroids and inertia.

## Repository Structure

| File | Description |
| :--- | :--- |
| `kmeans_core.py` | Shared K-Means numerical kernel (`partial_sums`, `combine_partials`, `update_centers`, `scaled_tol`, `center_shift`). |
| `data_manager.py` | Synthetic dataset generator, `.csv` / `.npy` dataset loader (with `NaN`/`Inf` filtering), center initialization/persistence, and deterministic chunk splitting. |
| `sequential_kmeans.py` | Single-core baseline (`run_sequential_kmeans`) with single-thread BLAS enforcement and resource tracking. |
| `multicore_kmeans.py` | Multi-core execution engine (`run_multicore_kmeans`) using `multiprocessing.shared_memory` for zero-copy chunk processing across worker processes. |
| `scheduler.py` | Task scheduling strategies (`static_contiguous`, `static_round_robin`, `dynamic`, and adaptive LPT `balanced`) plus load-balancing metrics and comparison reporting. |
| `multicore_experiments.py` | Benchmark runner across dataset sizes (`10K`, `100K`, `1M`), `K` values, and worker counts; exports speedup & efficiency results to CSV. |
| `dask_kmeans.py` | Distributed K-Means engine (`run_dask_kmeans`) using Dask `LocalCluster` and `Client`, chunk replication, failure recovery, and load metrics (see `README_dask_kmeans.md`). |
| `fault_tolerance.py` | Dask worker failure simulation (`kill` / `retire`), `MonitoringEngine` event logger, and post-recovery accuracy verification (see `README_fault_tolerance.md`). |
| `test_kmeans.py` | `pytest` suite verifying numerical parity with `scikit-learn`, chunking invariants, edge cases, and all registered execution modes (`sequential`, `multicore`, `dask`). |
| `gui_app.py` | Desktop GUI (CustomTkinter): Configure & Run, Live Monitor and Results screens. All computation runs in a background thread so the UI never freezes (see below). |
| `test_all.py` | Verification suite for scheduler assignments, multi-core determinism across schedulers/chunk sizes, and edge cases. |

## Setup

```bash
pip install -r requirements.txt
```

> Linux: Tkinter comes from the system package manager (`sudo apt install python3-tk`).

## Desktop Application (GUI)

```bash
python gui_app.py
```

| Screen | Contents |
| :--- | :--- |
| **1. Configure & Run** | K, max iterations, tolerance; synthetic data (N, features) or `.csv`/`.npy` upload; execution mode (Sequential / Multi-core / Dask / All three); workers and chunk size (a comma list such as `1,2,4` runs a sweep); scheduling (dynamic, static contiguous, static round-robin, balanced LPT); repetitions (min 3); random seed; Start / Stop; **Simulate Worker Failure** (plus optional auto-kill at iteration *n* and a per-task delay to make the failure visible). |
| **2. Live Monitor** | Overall and per-run progress bars, active mode badge, active workers, completed / failed / rescheduled task counters, live CPU % and RAM (app + worker processes) with a rolling chart, elapsed timer, cluster health, colour-coded event log showing worker failure, detection, rescheduling and the verified recovery. |
| **3. Results** | The four charts (execution time, speedup & efficiency, chunk size impact, worker timeline), the experiment history table (click a header to sort, double-click a row for details), CSV export (logs/metrics) and PDF report. History is kept in `results/gui_history.json`. |

**Responsiveness:** `ExperimentRunner` (a `threading.Thread`) runs every engine; it never touches a widget. It writes counters to `monitor.SystemMonitor` / a lock-protected `LiveState` and posts messages on a `queue.Queue`, which the Tk main loop polls every 200 ms with `after()`. Stop sets a `threading.Event` checked by every engine between iterations. On Linux, multi-core workers are started with the `forkserver` method so they are not forked from the multi-threaded GUI process.

**Fault-tolerance demo:** choose *Dask* or *All three* with ≥ 2 workers, press Start, then press *Simulate Worker Failure* (or enable auto-kill). The busiest Dask worker is killed while its tasks are in flight; the Live Monitor shows the failure, the detection, which chunks were re-executed on which surviving worker, and finally that the recovered centers match a fault-free reference run.

Every run of an experiment starts from the same initial centers, and at the end the GUI checks that all modes produced the same centers and iteration count, then prints the mean time, speedup and efficiency per configuration.

## Running Engines, Benchmarks & Fault Tolerance

```bash
# Compare static, round-robin, dynamic, and adaptive LPT scheduling on a skewed workload
python scheduler.py

# Run multi-core speedup & efficiency experiments (saves multicore_experiment_results.csv)
python multicore_experiments.py

# Run standalone Dask distributed K-Means demo
python dask_kmeans.py

# Run Dask mid-computation worker failure & recovery simulation
python fault_tolerance.py
```

## Running Tests

```bash
python test_all.py
pytest test_kmeans.py -v
```