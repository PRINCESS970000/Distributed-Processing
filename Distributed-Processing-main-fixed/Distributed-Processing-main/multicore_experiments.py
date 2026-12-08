"""Benchmark the existing multi-core K-Means engine across required configurations.

Place this file beside multicore_kmeans.py, kmeans_core.py, scheduler.py, and
 data_manager.py, then run: python multicore_experiments.py
"""
import csv
import time
from pathlib import Path

from data_manager import generate_synthetic_data, initialize_centers
from multicore_kmeans import run_multicore_kmeans


# Experiment configuration (edit these values if you want a different grid).
DATASET_SIZES = [10_000, 100_000, 1_000_000]
K_VALUES = [3, 5, 8]
WORKER_COUNTS = [1, 2, 4]
CHUNK_SIZE = 10_000
SCHEDULER = "dynamic"
MAX_ITER = 300
TOL = 1e-6
OUTPUT_CSV = "multicore_experiment_results.csv"


def run_experiments():
    rows = []
    total_runs = len(DATASET_SIZES) * len(K_VALUES) * len(WORKER_COUNTS)
    run_no = 0

    print("MULTI-CORE K-MEANS EXPERIMENTS")
    print(f"Dataset sizes: {DATASET_SIZES}")
    print(f"K values: {K_VALUES}")
    print(f"Worker counts: {WORKER_COUNTS}")
    print(f"Chunk size: {CHUNK_SIZE} | Scheduler: {SCHEDULER}")
    print(f"Total runs: {total_runs}\n")

    for n_samples in DATASET_SIZES:
        for k in K_VALUES:
            print(f"\nPreparing dataset: n={n_samples:,}, K={k}")
            data = generate_synthetic_data(n_samples, n_features=2, n_clusters=k)
            # Create initial centers once; reuse them for every worker-count run
            # in this dataset/K group to ensure a fair comparison.
            initial_centers = initialize_centers(data, k)
            group_results = []

            for workers in WORKER_COUNTS:
                run_no += 1
                print(f"[{run_no}/{total_runs}] workers={workers} ...", flush=True)
                start = time.perf_counter()
                result = run_multicore_kmeans(
                    data,
                    initial_centers,
                    n_workers=workers,
                    chunk_size=CHUNK_SIZE,
                    max_iter=MAX_ITER,
                    tol=TOL,
                    scheduler=SCHEDULER,
                )
                elapsed = time.perf_counter() - start
                record = {
                    "dataset_size": n_samples,
                    "k": k,
                    "workers_requested": workers,
                    "workers_used": result.get("n_workers", workers),
                    "chunk_size": CHUNK_SIZE,
                    "scheduler": result.get("scheduler", SCHEDULER),
                    "execution_time_seconds": round(result.get("total_time", elapsed), 6),
                    "inertia": result.get("inertia"),
                    "iterations": result.get("iterations"),
                    "converged": result.get("converged"),
                    "speedup_vs_1_worker": None,
                    "efficiency_percent": None,
                }
                group_results.append(record)
                rows.append(record)
                print(
                    f"  time={record['execution_time_seconds']:.3f}s | "
                    f"inertia={record['inertia']:.6f} | "
                    f"iterations={record['iterations']} | "
                    f"converged={record['converged']}"
                )

            # Calculate speedup and efficiency within the same dataset/K group.
            baseline = next(
                (r for r in group_results if r["workers_used"] == 1), None
            )
            if baseline and baseline["execution_time_seconds"] > 0:
                baseline_time = baseline["execution_time_seconds"]
                for record in group_results:
                    used = record["workers_used"]
                    speedup = baseline_time / record["execution_time_seconds"]
                    record["speedup_vs_1_worker"] = round(speedup, 4)
                    record["efficiency_percent"] = round(100.0 * speedup / used, 2)

    output_path = Path(__file__).resolve().parent / OUTPUT_CSV
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nEXPERIMENT SUMMARY")
    print(
        f"{'Dataset':>10} {'K':>3} {'Workers':>8} {'Time(s)':>10} "
        f"{'Inertia':>14} {'Iters':>7} {'Speedup':>9} {'Efficiency%':>12}"
    )
    print("-" * 82)
    for r in rows:
        print(
            f"{r['dataset_size']:>10,} {r['k']:>3} {r['workers_used']:>8} "
            f"{r['execution_time_seconds']:>10.3f} {r['inertia']:>14.4f} "
            f"{r['iterations']:>7} {str(r['speedup_vs_1_worker']):>9} "
            f"{str(r['efficiency_percent']):>12}"
        )
    print(f"\nCSV saved to: {output_path}")
    return rows


if __name__ == "__main__":
    run_experiments()
