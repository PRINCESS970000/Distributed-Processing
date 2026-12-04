"""
Full benchmark suite runner for Distributed K-Means Clustering (Person 6).

Executes:
  1. Core matrix:
       - Input sizes: [10_000, 100_000, 1_000_000]
       - K values:    [3, 5, 8] (matching multicore_experiments.py)
       - Repetitions: 3 per configuration
       - Modes:       Sequential (1w), Multi-core ([1, 2, 4] workers),
                      Dask Distributed ([1, 2, 4] workers)
  2. Chunk size impact sweep (K=5, n_workers=4, 3 repetitions):
       - N=100_000:   chunk_size in [1_000, 5_000, 10_000, 25_000, 50_000, 100_000]
       - N=1_000_000: chunk_size in [10_000, 25_000, 50_000, 100_000, 250_000]
  3. Communication overhead decomposition probe (N=1_000_000, K=5, 4 workers):
       - Measures cold LocalCluster startup + scatter + per-iteration sync vs warm client.
  4. Scheduling strategy comparison (static_contiguous, static_round_robin, dynamic, balanced)
     and Dask fault-tolerance simulations (kill & retire).

Saves raw benchmark artifacts under ``benchmarks/`` for reproducibility,
GUI inspection, and the final technical report.
"""
from __future__ import annotations

import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from charts import normalize_benchmark_records
from dask_kmeans import create_dask_cluster, run_dask_kmeans
from data_manager import generate_synthetic_data, initialize_centers, split_into_chunks
from exporter import (
    collect_system_specs,
    export_benchmark_metrics_csv,
    export_experiment_logs_csv,
)
from fault_tolerance import run_fault_tolerance_simulation
from multicore_kmeans import run_multicore_kmeans
from scheduler import compare_scheduling_strategies
from sequential_kmeans import run_sequential_kmeans

DATASET_SIZES = [10_000, 100_000, 1_000_000]
K_VALUES = [3, 5, 8]
WORKER_COUNTS = [1, 2, 4]
REPETITIONS = 3
DEFAULT_CHUNK_SIZE = 10_000
DEFAULT_SCHEDULER = "dynamic"
MAX_ITER = 300
TOL = 1e-6

CHUNK_SWEEP_100K = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000]
CHUNK_SWEEP_1M = [10_000, 25_000, 50_000, 100_000, 250_000]


def _serialize_run(
    res: dict[str, Any],
    exp_id: str,
    suite: str,
    repetition: int,
    workers_requested: int,
    keep_task_logs: bool = False,
) -> dict[str, Any]:
    """Convert raw engine dict into JSON-serializable record (dropping large centers arrays)."""
    logs = res.get("task_logs", [])
    task_durations = [float(t["end"] - t["start"]) for t in logs if "start" in t and "end" in t]
    first_task_start = min((float(t["start"]) for t in logs), default=None)
    last_task_end = max((float(t["end"]) for t in logs), default=None)

    return {
        "experiment_id": exp_id,
        "suite": suite,
        "mode": res.get("mode"),
        "n_samples": int(res.get("n_samples", 0)),
        "k": int(res.get("k", 0)),
        "n_workers": int(res.get("n_workers", workers_requested)),
        "workers_requested": int(workers_requested),
        "final_n_workers": int(res.get("final_n_workers", res.get("n_workers", workers_requested))),
        "chunk_size": int(res.get("chunk_size", 0)),
        "n_chunks": int(res.get("n_chunks", 1)),
        "repetition": int(repetition),
        "scheduler": res.get("scheduler"),
        "total_time": float(res.get("total_time", 0.0)),
        "inertia": float(res.get("inertia", 0.0)),
        "iterations": int(res.get("iterations", 0)),
        "converged": bool(res.get("converged", False)),
        "stopped": bool(res.get("stopped", False)),
        "cpu_percent": float(res.get("cpu_percent", 0.0)),
        "peak_ram_mb": float(res.get("peak_ram_mb", 0.0)),
        "completed_tasks": int(res.get("completed_tasks", 0)),
        "failed_tasks": int(res.get("failed_tasks", 0)),
        "load_metrics": res.get("load_metrics", {}),
        "first_task_start_s": first_task_start,
        "last_task_end_s": last_task_end,
        "mean_task_duration_s": float(np.mean(task_durations)) if task_durations else 0.0,
        "sum_task_duration_s": float(np.sum(task_durations)) if task_durations else 0.0,
        "task_logs": logs if keep_task_logs else [],
        "fault_events": res.get("fault_events", []),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": "completed",
        "error": "",
    }


def _failed_record(
    exp_id: str,
    suite: str,
    mode: str,
    n_samples: int,
    k: int,
    workers_requested: int,
    chunk_size: int,
    repetition: int,
    exc: BaseException,
) -> dict[str, Any]:
    return {
        "experiment_id": exp_id,
        "suite": suite,
        "mode": mode,
        "n_samples": n_samples,
        "k": k,
        "n_workers": workers_requested,
        "workers_requested": workers_requested,
        "chunk_size": chunk_size,
        "repetition": repetition,
        "total_time": None,
        "status": "failed",
        "error": f"{type(exc).__name__}: {exc}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task_logs": [],
    }


def run_all_benchmarks(output_dir: str | Path = "benchmarks") -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = collect_system_specs()
    (out_dir / "system_specs.json").write_text(
        json.dumps(specs, indent=2), encoding="utf-8"
    )

    all_runs: list[dict[str, Any]] = []
    chunk_runs: list[dict[str, Any]] = []
    timeline_runs: list[dict[str, Any]] = []

    print("=== STARTING FULL BENCHMARK SUITE ===", flush=True)
    suite_t0 = time.perf_counter()

    # 1. Core Matrix: 3 sizes x 3 K x 3 reps x (Seq + 3 MC worker counts + 3 Dask worker counts)
    for n_samples in DATASET_SIZES:
        for k in K_VALUES:
            print(f"\n[Core] Generating N={n_samples:,}, K={k} ...", flush=True)
            data = generate_synthetic_data(n_samples, n_features=2, n_clusters=k, seed=42)
            c0 = initialize_centers(data, k, seed=42)

            for rep in range(1, REPETITIONS + 1):
                keep_logs = (rep == 1 and k == 5)

                # Sequential
                exp_id = f"seq_n{n_samples}_k{k}_r{rep}"
                try:
                    r_seq = run_sequential_kmeans(data, c0, max_iter=MAX_ITER, tol=TOL)
                    rec = _serialize_run(r_seq, exp_id, "core", rep, 1, keep_task_logs=keep_logs)
                except Exception as exc:
                    traceback.print_exc()
                    rec = _failed_record(exp_id, "core", "Sequential", n_samples, k, 1, n_samples, rep, exc)
                all_runs.append(rec)
                if keep_logs and rec["status"] == "completed":
                    timeline_runs.append(rec)

                # Multi-core across [1, 2, 4] workers
                for w in WORKER_COUNTS:
                    exp_id = f"mc_n{n_samples}_k{k}_w{w}_r{rep}"
                    try:
                        r_mc = run_multicore_kmeans(
                            data,
                            c0,
                            n_workers=w,
                            chunk_size=DEFAULT_CHUNK_SIZE,
                            max_iter=MAX_ITER,
                            tol=TOL,
                            scheduler=DEFAULT_SCHEDULER,
                        )
                        rec = _serialize_run(r_mc, exp_id, "core", rep, w, keep_task_logs=keep_logs)
                    except Exception as exc:
                        traceback.print_exc()
                        rec = _failed_record(exp_id, "core", "Multi-core", n_samples, k, w, DEFAULT_CHUNK_SIZE, rep, exc)
                    all_runs.append(rec)
                    if keep_logs and w == 4 and rec["status"] == "completed":
                        timeline_runs.append(rec)

                # Dask Distributed across [1, 2, 4] workers
                for w in WORKER_COUNTS:
                    exp_id = f"dask_n{n_samples}_k{k}_w{w}_r{rep}"
                    try:
                        r_dk = run_dask_kmeans(
                            data,
                            c0,
                            n_workers=w,
                            chunk_size=DEFAULT_CHUNK_SIZE,
                            max_iter=MAX_ITER,
                            tol=TOL,
                        )
                        rec = _serialize_run(r_dk, exp_id, "core", rep, w, keep_task_logs=keep_logs)
                    except Exception as exc:
                        traceback.print_exc()
                        rec = _failed_record(exp_id, "core", "Dask", n_samples, k, w, DEFAULT_CHUNK_SIZE, rep, exc)
                    all_runs.append(rec)
                    if keep_logs and w == 4 and rec["status"] == "completed":
                        timeline_runs.append(rec)

                print(
                    f"  rep {rep}/{REPETITIONS} done | seq={all_runs[-7]['total_time']:.3f}s "
                    f"| mc4={all_runs[-4]['total_time']:.3f}s | dask4={all_runs[-1]['total_time']:.3f}s",
                    flush=True,
                )

    # 2. Chunk Size Impact Sweep (K=5, W=4, 3 reps)
    for n_samples, chunk_list in ((100_000, CHUNK_SWEEP_100K), (1_000_000, CHUNK_SWEEP_1M)):
        print(f"\n[Chunk Sweep] N={n_samples:,}, K=5, W=4, chunks={chunk_list}", flush=True)
        data = generate_synthetic_data(n_samples, n_features=2, n_clusters=5, seed=42)
        c0 = initialize_centers(data, 5, seed=42)

        # Sequential reference for this exact dataset
        for rep in range(1, REPETITIONS + 1):
            exp_id = f"chunk_seq_n{n_samples}_k5_r{rep}"
            r_seq = run_sequential_kmeans(data, c0, max_iter=MAX_ITER, tol=TOL)
            chunk_runs.append(_serialize_run(r_seq, exp_id, "chunk_sweep", rep, 1, keep_task_logs=False))

        for cs in chunk_list:
            for rep in range(1, REPETITIONS + 1):
                keep_logs = (rep == 1 and cs == 50_000)
                for mode_name, fn in (("Multi-core", run_multicore_kmeans), ("Dask", run_dask_kmeans)):
                    prefix = "mc" if mode_name == "Multi-core" else "dask"
                    exp_id = f"chunk_{prefix}_n{n_samples}_cs{cs}_r{rep}"
                    try:
                        res = fn(
                            data,
                            c0,
                            n_workers=4,
                            chunk_size=cs,
                            max_iter=MAX_ITER,
                            tol=TOL,
                        )
                        rec = _serialize_run(res, exp_id, "chunk_sweep", rep, 4, keep_task_logs=keep_logs)
                    except Exception as exc:
                        traceback.print_exc()
                        rec = _failed_record(exp_id, "chunk_sweep", mode_name, n_samples, 5, 4, cs, rep, exc)
                    chunk_runs.append(rec)
            print(f"  chunk_size={cs:,} complete", flush=True)

    # 3. Communication Overhead Decomposition Probe (N=1_000_000, K=5, W=4, cs=50_000)
    print("\n[Overhead Probe] Measuring cold vs warm Dask LocalCluster overhead...", flush=True)
    data_1m = generate_synthetic_data(1_000_000, n_features=2, n_clusters=5, seed=42)
    c0_1m = initialize_centers(data_1m, 5, seed=42)
    r_seq_1m = run_sequential_kmeans(data_1m, c0_1m, max_iter=MAX_ITER, tol=TOL)
    r_mc_1m = run_multicore_kmeans(data_1m, c0_1m, n_workers=4, chunk_size=50_000, max_iter=MAX_ITER, tol=TOL)

    t_cl0 = time.perf_counter()
    cluster, client = create_dask_cluster(n_workers=4, threads_per_worker=1, dashboard_address=None)
    cluster_boot_s = time.perf_counter() - t_cl0
    try:
        chunks_1m = split_into_chunks(data_1m, 50_000)
        t_sc0 = time.perf_counter()
        futs = client.scatter(chunks_1m, broadcast=False)
        client.replicate(futs, n=2)
        scatter_rep_s = time.perf_counter() - t_sc0
        r_dask_warm = run_dask_kmeans(
            data_1m, c0_1m, n_workers=4, chunk_size=50_000, max_iter=MAX_ITER, tol=TOL, client=client
        )
    finally:
        client.close()
        cluster.close()
    r_dask_cold = run_dask_kmeans(
        data_1m, c0_1m, n_workers=4, chunk_size=50_000, max_iter=MAX_ITER, tol=TOL
    )
    overhead_probe = {
        "n_samples": 1_000_000,
        "k": 5,
        "n_workers": 4,
        "chunk_size": 50_000,
        "n_chunks": 20,
        "iterations": r_dask_warm["iterations"],
        "seq_total_time_s": r_seq_1m["total_time"],
        "multicore_total_time_s": r_mc_1m["total_time"],
        "multicore_first_task_s": min(t["start"] for t in r_mc_1m["task_logs"]),
        "dask_cold_total_time_s": r_dask_cold["total_time"],
        "dask_warm_total_time_s": r_dask_warm["total_time"],
        "dask_cluster_boot_s": cluster_boot_s,
        "dask_scatter_replicate_s": scatter_rep_s,
        "dask_warm_compute_sum_s": sum(t["end"] - t["start"] for t in r_dask_warm["task_logs"]),
        "dask_warm_wall_parallel_s": r_dask_warm["load_metrics"].get("parallel_wall_time"),
        "dask_warm_utilization_pct": r_dask_warm["load_metrics"].get("utilization_percent"),
        "dask_warm_imbalance_ratio": r_dask_warm["load_metrics"].get("imbalance_ratio"),
        "data_payload_mb": round(data_1m.nbytes / (1024 * 1024), 3),
    }
    (out_dir / "overhead_probe.json").write_text(json.dumps(overhead_probe, indent=2), encoding="utf-8")

    # 4. Scheduling Strategy Comparison (skewed workload) + Fault Tolerance Simulations
    print("\n[Scheduler & Fault Tolerance] Running verification simulations...", flush=True)
    X_sk = generate_synthetic_data(200_000, n_features=2, n_clusters=5, seed=42)
    C0_sk = initialize_centers(X_sk, 5, seed=42)
    n_sk_chunks = len(split_into_chunks(X_sk, 5_000))
    mult = np.ones(n_sk_chunks, dtype=int)
    mult[: n_sk_chunks // 4] = 6
    sched_results = compare_scheduling_strategies(
        X_sk,
        C0_sk,
        n_workers=4,
        chunk_size=5_000,
        max_iter=15,
        cost_multipliers=mult,
        verbose=False,
    )
    sched_summary = [
        _serialize_run(r, f"sched_{i}", "scheduler_comparison", 1, 4, keep_task_logs=True)
        for i, r in enumerate(sched_results)
    ]
    (out_dir / "scheduler_comparison.json").write_text(json.dumps(sched_summary, indent=2), encoding="utf-8")

    ft_kill = run_fault_tolerance_simulation(method="kill", verbose=False)
    ft_retire = run_fault_tolerance_simulation(method="retire", verbose=False)
    ft_summary = {
        mode_k: {
            "passed": sim["passed"],
            "method": sim["method"],
            "fail_at_iteration": sim["fail_at_iteration"],
            "initial_n_workers": sim["initial_n_workers"],
            "final_n_workers": sim["final_n_workers"],
            "failure_detected_and_logged": sim["failure_detected_and_logged"],
            "worker_removed": sim["worker_removed"],
            "all_tasks_completed": sim["all_tasks_completed"],
            "rescheduled_to_healthy": sim["rescheduled_to_healthy"],
            "accuracy_verified": sim["accuracy_verified"],
            "centers_max_abs_diff": sim["centers_max_abs_diff"],
            "inertia_rel_diff": sim["inertia_rel_diff"],
            "total_time_s": sim["dask_result"]["total_time"],
            "completed_tasks": sim["dask_result"]["completed_tasks"],
            "failed_tasks": sim["dask_result"]["failed_tasks"],
            "monitoring_events": sim["monitoring_events"],
        }
        for mode_k, sim in (("kill", ft_kill), ("retire", ft_retire))
    }
    (out_dir / "fault_tolerance_summary.json").write_text(json.dumps(ft_summary, indent=2), encoding="utf-8")

    # Normalize & compute derived speedup/efficiency across all runs
    combined_norm = normalize_benchmark_records(all_runs)
    chunk_norm = normalize_benchmark_records(chunk_runs)

    # Save raw JSON and CSV artifacts
    (out_dir / "benchmark_runs.json").write_text(
        json.dumps({"system_specs": specs, "runs": all_runs, "chunk_runs": chunk_runs}, indent=2),
        encoding="utf-8",
    )
    export_benchmark_metrics_csv(combined_norm, out_dir / "benchmark_metrics.csv")
    export_benchmark_metrics_csv(chunk_norm, out_dir / "chunk_benchmark_metrics.csv")
    export_experiment_logs_csv(timeline_runs, out_dir / "experiment_logs.csv")

    elapsed_total = time.perf_counter() - suite_t0
    print(f"\n=== BENCHMARK SUITE COMPLETE in {elapsed_total:.1f}s ===", flush=True)
    print(f"Core runs: {len(all_runs)} | Chunk sweep runs: {len(chunk_runs)}", flush=True)
    return {
        "core_runs": combined_norm,
        "chunk_runs": chunk_norm,
        "overhead_probe": overhead_probe,
        "scheduler_summary": sched_summary,
        "fault_tolerance": ft_summary,
        "system_specs": specs,
    }


if __name__ == "__main__":
    run_all_benchmarks()
