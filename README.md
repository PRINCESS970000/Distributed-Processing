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
| `test_all.py` | Verification suite for scheduler assignments, multi-core determinism across schedulers/chunk sizes, and edge cases. |

## Setup

```bash
pip install numpy "dask[distributed]" psutil threadpoolctl scikit-learn pytest
```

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