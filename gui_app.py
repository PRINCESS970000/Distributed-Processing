"""
Desktop GUI for Distributed K-Means Clustering (Person 5 - GUI Developer).

Built with CustomTkinter so it can embed the team's Tkinter ``ResultsScreen``
(``results_screen.py``) directly.  Three screens:

  1. Configure & Run  - K, max iterations, tolerance, synthetic data vs. file
                        upload, execution mode, workers, chunk size, scheduling,
                        repetitions (>= 3), random seed, Start / Stop and a
                        "Simulate Worker Failure" trigger for Dask mode.
  2. Live Monitor     - overall + iteration progress bars, active mode, active
                        workers, completed / failed / rescheduled tasks, live
                        CPU / RAM readouts with a rolling chart, elapsed timer
                        and a colour-coded event log (failure & recovery).
  3. Results          - the four performance charts, the experiment history
                        table (sortable, double-click for details) and the
                        CSV / PDF export buttons (from ``results_screen.py``).

Threading model
---------------
All computation runs in ``ExperimentRunner`` (a ``threading.Thread``).  The
runner never touches a widget: it writes counters into a ``SystemMonitor``
(``monitor.py``) / ``LiveState`` object and posts messages on a
``queue.Queue``.  The Tk main loop polls both every 200 ms with ``after()``,
so the window stays responsive even during 1,000,000-point runs.

Run:  python gui_app.py
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import queue  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402

import customtkinter as ctk  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from data_manager import generate_synthetic_data, initialize_centers, load_dataset  # noqa: E402
from monitor import SystemMonitor  # noqa: E402
from multicore_kmeans import run_multicore_kmeans  # noqa: E402
from results_screen import ResultsScreen  # noqa: E402
from sequential_kmeans import run_sequential_kmeans  # noqa: E402

try:  # Dask is optional: the app still works for Sequential / Multi-core without it
    from dask_kmeans import create_dask_cluster, run_dask_kmeans
    from fault_tolerance import _compute_reference_kmeans, terminate_dask_worker

    DASK_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the installed packages
    DASK_AVAILABLE = False

APP_DIR = Path(__file__).resolve().parent
HISTORY_FILE = APP_DIR / "results" / "gui_history.json"
BUNDLED_BENCHMARKS = APP_DIR / "benchmarks" / "benchmark_runs.json"
MAX_TASK_LOGS_KEPT = 20_000  # per run, enough for the Gantt chart (first iterations)

MODE_SEQ, MODE_MC, MODE_DASK, MODE_ALL = "Sequential", "Multi-core", "Dask", "All three"
SCHEDULERS = {
    "Dynamic (shared queue)": "dynamic",
    "Static (contiguous blocks)": "static_contiguous",
    "Static (round-robin)": "static_round_robin",
    "Balanced (adaptive LPT)": "balanced",
}
MODE_COLORS = {
    MODE_SEQ: "#264653",
    MODE_MC: "#2A9D8F",
    MODE_DASK: "#E76F51",
    "Idle": "#6C757D",
}
EVENT_COLORS = {
    "info": "#1F2937",
    "ok": "#15803D",
    "warn": "#B45309",
    "error": "#B91C1C",
    "fault": "#C2410C",
}


# =============================================================================
# Configuration & plan
# =============================================================================
@dataclass
class ExperimentConfig:
    k: int
    max_iter: int
    tol: float
    data_source: str            # "synthetic" | "file"
    n_samples: int
    n_features: int
    file_path: str
    mode: str                   # Sequential | Multi-core | Dask | All three
    workers: list[int]
    chunk_sizes: list[int]
    scheduler: str              # key for scheduler.make_scheduler
    scheduler_label: str
    repetitions: int
    seed: int
    include_baseline: bool
    dask_task_delay: float
    auto_fail_iteration: int | None

    def describe_dataset(self) -> str:
        if self.data_source == "file":
            return f"file '{Path(self.file_path).name}'"
        return f"synthetic N={self.n_samples:,} x {self.n_features}D"


@dataclass
class Job:
    mode: str
    n_workers: int
    chunk_size: int
    repetition: int

    def label(self) -> str:
        if self.mode == MODE_SEQ:
            return f"Sequential | rep {self.repetition}"
        return (f"{self.mode} | {self.n_workers} worker(s) | chunk {self.chunk_size:,} | "
                f"rep {self.repetition}")


def build_plan(cfg: ExperimentConfig) -> list[Job]:
    """Expand the configuration into the ordered list of runs to execute."""
    modes: list[str]
    if cfg.mode == MODE_ALL:
        modes = [MODE_SEQ, MODE_MC] + ([MODE_DASK] if DASK_AVAILABLE else [])
    elif cfg.mode == MODE_SEQ:
        modes = [MODE_SEQ]
    else:
        modes = ([MODE_SEQ] if cfg.include_baseline else []) + [cfg.mode]

    jobs: list[Job] = []
    for mode in modes:
        if mode == MODE_SEQ:
            for rep in range(1, cfg.repetitions + 1):
                jobs.append(Job(MODE_SEQ, 1, 0, rep))
            continue
        for w in cfg.workers:
            for cs in cfg.chunk_sizes:
                for rep in range(1, cfg.repetitions + 1):
                    jobs.append(Job(mode, w, cs, rep))
    return jobs


# =============================================================================
# Live state shared between the runner thread and the UI
# =============================================================================
class LiveState:
    """Thread-safe snapshot of what the experiment is doing right now."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with getattr(self, "_lock", threading.Lock()):
            self.phase = "Idle"          # Idle | Preparing | Running | Stopping | Finished | Stopped | Error
            self.mode = "Idle"
            self.run_label = "-"
            self.run_index = 0
            self.n_runs = 0
            self.iteration = 0
            self.max_iter = 1
            self.fault_status = "Healthy"
            self.t_start: float | None = None
            self.t_end: float | None = None

    def set(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, v)

    def snapshot(self) -> dict:
        with self._lock:
            if self.t_start is None:
                elapsed = 0.0
            else:
                elapsed = (self.t_end or time.perf_counter()) - self.t_start
            return {
                "phase": self.phase,
                "mode": self.mode,
                "run_label": self.run_label,
                "run_index": self.run_index,
                "n_runs": self.n_runs,
                "iteration": self.iteration,
                "max_iter": self.max_iter,
                "fault_status": self.fault_status,
                "elapsed": elapsed,
            }


# =============================================================================
# Background experiment runner (never touches Tk widgets)
# =============================================================================
class ExperimentRunner(threading.Thread):
    def __init__(self, cfg: ExperimentConfig, out_q: queue.Queue, live: LiveState,
                 monitor: SystemMonitor, exp_no: int):
        super().__init__(daemon=True, name="ExperimentRunner")
        self.cfg = cfg
        self.out_q = out_q
        self.live = live
        self.monitor = monitor
        self.exp_no = exp_no
        self.stop_event = threading.Event()

        self._counter_lock = threading.Lock()
        self._completed = 0
        self._failed = 0
        self._rescheduled = 0
        self._active_workers = 0

        # Dask state (guarded by _dask_lock)
        self._dask_lock = threading.Lock()
        self._cluster = None
        self._client = None
        self._cluster_size = 0
        self._dask_job_active = False
        self._kill_armed = False
        self._kills_this_job = 0
        self._auto_kill_done = False
        self._lost_tasks: list[tuple[int, int]] = []  # (iteration, chunk) running on a killed worker
        self._dask_run_completed = 0

    # ---------------------------------------------------------------- helpers
    def _emit(self, kind: str, payload: Any = None):
        self.out_q.put((kind, payload))

    def _log(self, text: str, level: str = "info"):
        self._emit("log", (text, level))

    def _counters(self, completed=0, failed=0, rescheduled=0, active=None):
        with self._counter_lock:
            self._completed += completed
            self._failed += failed
            self._rescheduled += rescheduled
            if active is not None:
                self._active_workers = active
            self.monitor.update(active_workers=self._active_workers,
                                completed=self._completed,
                                failed=self._failed,
                                rescheduled=self._rescheduled)

    def stop(self):
        self.stop_event.set()
        self.live.set(phase="Stopping")

    # ---------------------------------------------------------- fault trigger
    def request_worker_failure(self) -> str:
        """Called from the UI thread. Arms a worker kill for the next Dask round."""
        if not DASK_AVAILABLE:
            return "Dask is not installed."
        with self._dask_lock:
            has_dask_jobs = self.cfg.mode in (MODE_DASK, MODE_ALL)
            if not has_dask_jobs:
                return "The current experiment has no Dask runs."
            self._kill_armed = True
            if self._dask_job_active:
                return "Failure armed: one Dask worker will be killed during the next iteration."
            return "Failure armed: it will be injected as soon as the next Dask run starts."

    def _on_round_submitted(self, round_id: int, futures: list, client):
        # live per-task counters
        def _done(fut):
            try:
                if fut.status == "finished":
                    with self._dask_lock:
                        self._dask_run_completed += 1
                    self._counters(completed=1)
            except Exception:
                pass

        for f in futures:
            f.add_done_callback(_done)

        auto = self.cfg.auto_fail_iteration
        fire = False
        with self._dask_lock:
            if self._kill_armed:
                self._kill_armed = False
                fire = True
            elif auto is not None and round_id == auto and not self._auto_kill_done:
                self._auto_kill_done = True  # automatic injection happens once per experiment
                fire = True
            if fire:
                self._kills_this_job += 1
        if fire:
            threading.Thread(target=self._kill_one_worker, args=(client,), daemon=True).start()

    def _kill_one_worker(self, client):
        try:
            time.sleep(0.05)  # let the round start so tasks are really in flight
            with self._dask_lock:
                cluster = self._cluster
            target, in_flight = None, []
            try:
                processing = client.processing()
                busy = sorted(processing.items(), key=lambda kv: len(kv[1]), reverse=True)
                if busy and busy[0][1]:
                    target, in_flight = busy[0][0], [str(k) for k in busy[0][1]]
            except Exception:
                target = None
            self._log(f"[FAULT] Injecting failure: killing Dask worker {target or '(first)'} "
                      f"with {len(in_flight)} task(s) in flight...", "fault")
            info = terminate_dask_worker(client, worker_address=target, method="kill", cluster=cluster)
            lost = []
            for key in in_flight:
                m = re.search(r"round_(-?\d+)_chunk_(\d+)", key)
                if m:
                    lost.append((int(m.group(1)), int(m.group(2))))
            with self._dask_lock:
                self._lost_tasks.extend(lost)
            self.live.set(fault_status="Worker killed - unfinished tasks being rescheduled")
            self._log(f"[FAULT INJECTED] Killed Dask worker {info['worker_name']} "
                      f"({info['worker_address']}, pid={info['pid']}). {len(lost)} unfinished task(s) "
                      f"lost: {', '.join(f'iter {r} chunk {c}' for r, c in lost) or 'none'}.", "fault")
            self._emit("fault", {"event_type": "WORKER_KILLED", **info})
        except Exception as exc:
            self._log(f"Could not inject worker failure: {exc}", "error")

    def _on_monitor_event(self, event: dict):
        et = event.get("event_type", "")
        if et == "WORKER_FAILURE_DETECTED":
            remaining = len(event.get("remaining_workers", []))
            self._counters(active=remaining)
            self.live.set(fault_status=f"Failure detected - {remaining} worker(s) left, rescheduling")
            self._log(f"[DETECTED] {event.get('details', '')} Remaining workers: {remaining}.", "error")
        elif et == "TASK_RESCHEDULED":
            self._counters(failed=1, rescheduled=1)
            self.live.set(fault_status="Recovering - tasks rescheduled on healthy workers")
            self._log(f"[RESCHEDULED] {event.get('details', '')}", "warn")
        self._emit("fault", event)

    # ------------------------------------------------------------ Dask cluster
    def _get_client(self, n_workers: int):
        with self._dask_lock:
            alive = 0
            if self._client is not None:
                try:
                    alive = len(self._client.scheduler_info().get("workers", {}))
                except Exception:
                    alive = 0
            if self._client is not None and self._cluster_size == n_workers and alive == n_workers:
                return self._client
        self._close_cluster()
        self._log(f"Starting Dask LocalCluster with {n_workers} worker process(es)...")
        t0 = time.perf_counter()
        cluster, client = create_dask_cluster(n_workers=n_workers, threads_per_worker=1)
        with self._dask_lock:
            self._cluster, self._client, self._cluster_size = cluster, client, n_workers
        self._log(f"Dask cluster ready in {time.perf_counter() - t0:.2f}s "
                  f"(startup is excluded from the measured run time).")
        return client

    def _close_cluster(self):
        with self._dask_lock:
            client, cluster = self._client, self._cluster
            self._client = self._cluster = None
            self._cluster_size = 0
        try:
            if client is not None:
                client.close()
        except Exception:
            pass
        try:
            if cluster is not None:
                cluster.close()
        except Exception:
            pass

    # ------------------------------------------------------------------- run
    def run(self):
        cfg = self.cfg
        self.live.set(phase="Preparing", t_start=time.perf_counter(), t_end=None)
        self.monitor.start()
        results: list[dict] = []
        try:
            # ---- dataset
            if cfg.data_source == "file":
                self._log(f"Loading dataset from {cfg.file_path} ...")
                data = load_dataset(cfg.file_path)
            else:
                self._log(f"Generating synthetic dataset: {cfg.n_samples:,} points, "
                          f"{cfg.n_features} features, seed={cfg.seed} ...")
                data = generate_synthetic_data(cfg.n_samples, n_features=cfg.n_features,
                                               n_clusters=cfg.k, seed=cfg.seed)
            if cfg.k > len(data):
                raise ValueError(f"K={cfg.k} is larger than the dataset ({len(data)} points)")
            centers0 = initialize_centers(data, cfg.k, seed=cfg.seed)
            self._log(f"Dataset ready: {data.shape[0]:,} x {data.shape[1]} "
                      f"({data.nbytes / 1e6:.1f} MB). All modes start from the same "
                      f"{cfg.k} initial centers.", "ok")

            plan = build_plan(cfg)
            self.live.set(n_runs=len(plan), phase="Running")
            self._emit("plan", len(plan))
            self._log(f"Experiment plan: {len(plan)} run(s).")

            for idx, job in enumerate(plan, start=1):
                if self.stop_event.is_set():
                    break
                self.live.set(run_index=idx, mode=job.mode, run_label=job.label(),
                              iteration=0, max_iter=cfg.max_iter)
                self._log(f"Run {idx}/{len(plan)} started: {job.label()}")
                result = self._execute(job, data, centers0)
                if result is None:
                    continue
                self._annotate(result, job, idx)
                results.append(result)
                status = "stopped" if result.get("stopped") else "done"
                self._log(f"Run {idx}/{len(plan)} {status}: {result['total_time']:.3f}s, "
                          f"{result['iterations']} iteration(s), inertia={result['inertia']:.4f}",
                          "ok" if status == "done" else "warn")
                self._emit("result", _trim_result(result))

            self._verify_and_summarize(results)
            final_phase = "Stopped" if self.stop_event.is_set() else "Finished"
            self.live.set(phase=final_phase, t_end=time.perf_counter())
            self._emit("done", final_phase)
        except Exception as exc:
            self.live.set(phase="Error", t_end=time.perf_counter())
            self._log(f"Experiment failed: {exc}", "error")
            self._emit("error", traceback.format_exc())
        finally:
            with self._dask_lock:
                if self._kill_armed:
                    self._kill_armed = False
                    self._log("Armed worker failure was not used (no Dask round ran afterwards).", "warn")
            self._close_cluster()
            self.monitor.stop()
            self._counters(active=0)

    def _progress(self, n_chunks_per_iter: int | None):
        def cb(iteration, max_iter):
            self.live.set(iteration=iteration, max_iter=max_iter)
            if n_chunks_per_iter:
                self._counters(completed=n_chunks_per_iter)
        return cb

    def _execute(self, job: Job, data: np.ndarray, centers0: np.ndarray) -> dict | None:
        cfg = self.cfg
        n_chunks = -(-len(data) // job.chunk_size) if job.chunk_size else 1
        if job.mode == MODE_SEQ:
            self._counters(active=1)
            return run_sequential_kmeans(
                data, centers0, max_iter=cfg.max_iter, tol=cfg.tol,
                stop_event=self.stop_event, progress_callback=self._progress(1),
            )

        if job.mode == MODE_MC:
            self._counters(active=min(job.n_workers, n_chunks))
            return run_multicore_kmeans(
                data, centers0, n_workers=job.n_workers, chunk_size=job.chunk_size,
                max_iter=cfg.max_iter, tol=cfg.tol, scheduler=cfg.scheduler,
                stop_event=self.stop_event, progress_callback=self._progress(n_chunks),
            )

        # ---- Dask
        if not DASK_AVAILABLE:
            self._log("Dask is not installed - skipping distributed run.", "warn")
            return None
        n_eff = min(job.n_workers, n_chunks)
        client = self._get_client(n_eff)
        if self.stop_event.is_set():
            return None
        self._counters(active=n_eff)
        with self._dask_lock:
            self._dask_job_active = True
            self._kills_this_job = 0
            self._lost_tasks = []
            self._dask_run_completed = 0
        self.live.set(fault_status="Healthy")
        try:
            result = run_dask_kmeans(
                data, centers0, n_workers=n_eff, chunk_size=job.chunk_size,
                max_iter=cfg.max_iter, tol=cfg.tol, stop_event=self.stop_event,
                progress_callback=self._progress(None), client=client,
                task_delay_s=cfg.dask_task_delay,
                on_round_submitted=self._on_round_submitted,
                monitoring_engine=self._on_monitor_event,
            )
        finally:
            with self._dask_lock:
                self._dask_job_active = False
        with self._dask_lock:
            counted = self._dask_run_completed
        missing_completed = max(0, int(result.get("completed_tasks") or 0) - counted)
        if missing_completed:
            self._counters(completed=missing_completed)
        result["scheduler"] = "Dask scheduler (dynamic, work stealing)"

        with self._dask_lock:
            lost = list(self._lost_tasks)
        if lost:
            where = {(t.get("iteration"), t.get("chunk_id")): t["worker_id"]
                     for t in result.get("task_logs", [])}
            for r, c in lost:
                self._log(f"[RESCHEDULED] iter {r} chunk {c} was re-executed on "
                          f"{where.get((r, c), 'a surviving worker')}.", "warn")
            result["failed_tasks"] = max(int(result.get("failed_tasks") or 0), len(lost))
            result["rescheduled_tasks"] = len(lost)
        faults = result.get("fault_events") or []
        if faults or self._kills_this_job:
            self._verify_fault_recovery(result, data, centers0, job.chunk_size)
        return result

    def _verify_fault_recovery(self, result, data, centers0, chunk_size):
        if result.get("stopped"):
            return
        self._log("Verifying the recovered result against a fault-free reference run...")
        ref = _compute_reference_kmeans(data, centers0, chunk_size, max_iter=self.cfg.max_iter,
                                        tol=self.cfg.tol)
        diff = float(np.max(np.abs(ref["centers"] - result["centers"])))
        ok = diff < 1e-8 and ref["iterations"] == result["iterations"]
        result["fault_recovery_verified"] = bool(ok)
        result["notes"] = (f"Worker failure injected; {result.get('failed_tasks', 0)} task(s) "
                           f"rescheduled; max |center diff| vs reference = {diff:.2e}")
        if ok:
            self.live.set(fault_status="Recovered - result verified correct")
            self._log(f"[RECOVERED] Computation finished on {result.get('final_n_workers')} "
                      f"worker(s); centers match the reference (max |diff| = {diff:.2e}, "
                      f"iterations {result['iterations']} = {ref['iterations']}).", "ok")
        else:
            self.live.set(fault_status="Recovered - RESULT MISMATCH")
            self._log(f"[MISMATCH] Recovered result differs from reference "
                      f"(max |diff| = {diff:.2e}, iterations {result['iterations']} vs "
                      f"{ref['iterations']}).", "error")

    def _annotate(self, result: dict, job: Job, idx: int):
        cfg = self.cfg
        tag = {MODE_SEQ: "SEQ", MODE_MC: "MC", MODE_DASK: "DASK"}[job.mode]
        result["experiment_id"] = f"E{self.exp_no}-{idx:02d}-{tag}"
        result["repetition"] = job.repetition
        result["seed"] = cfg.seed
        result["dataset"] = cfg.describe_dataset()
        result["max_iter"] = cfg.max_iter
        result["timestamp"] = datetime.now().isoformat(timespec="seconds")
        if job.mode == MODE_SEQ:
            result["scheduler"] = "single-process"

    def _verify_and_summarize(self, results: list[dict]):
        done = [r for r in results if not r.get("stopped")]
        if not done:
            return
        ref = done[0]
        max_diff = max(float(np.max(np.abs(r["centers"] - ref["centers"]))) for r in done)
        same_iters = len({r["iterations"] for r in done}) == 1
        if max_diff < 1e-6 and same_iters:
            self._log(f"Correctness check: all {len(done)} completed runs agree "
                      f"(max |center diff| = {max_diff:.2e}, iterations = {ref['iterations']}).", "ok")
        else:
            self._log(f"Correctness check: runs differ (max |center diff| = {max_diff:.2e}, "
                      f"iterations = {sorted({r['iterations'] for r in done})}).", "warn")

        # Average over repetitions of each configuration
        groups: dict[tuple, list[float]] = {}
        for r in done:
            key = (r["mode"], r["n_workers"], r["chunk_size"] if r["mode"] != MODE_SEQ else None)
            groups.setdefault(key, []).append(r["total_time"])
        seq_t = np.mean(groups.get((MODE_SEQ, 1, None), [np.nan]))
        lines = ["Summary (mean of repetitions):"]
        for (mode, w, cs), times in groups.items():
            mean_t, std_t = float(np.mean(times)), float(np.std(times))
            line = f"  {mode:<10} W={w:<2} chunk={cs if cs else '-':<8} " \
                   f"time={mean_t:.4f}s +/- {std_t:.4f} (n={len(times)})"
            if mode != MODE_SEQ and np.isfinite(seq_t):
                sp = seq_t / mean_t if mean_t > 0 else float("nan")
                line += f"  speedup={sp:.2f}x  efficiency={sp / w:.2f}"
            lines.append(line)
        self._log("\n".join(lines), "info")


def _trim_result(result: dict) -> dict:
    """Keep the result small enough for the UI / history file."""
    logs = result.get("task_logs") or []
    if len(logs) > MAX_TASK_LOGS_KEPT:
        result["task_logs"] = logs[:MAX_TASK_LOGS_KEPT]
        result["task_logs_truncated"] = len(logs)
    return result


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


# =============================================================================
# UI helpers
# =============================================================================
def _parse_int_list(text: str, name: str, minimum: int = 1) -> list[int]:
    vals = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip().replace("_", "").replace(" ", "")
        if not part:
            continue
        try:
            v = int(float(part))
        except ValueError:
            raise ValueError(f"{name}: '{part}' is not a whole number") from None
        if v < minimum:
            raise ValueError(f"{name} must be >= {minimum} (got {v})")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError(f"{name} is required")
    return vals


class StatCard(ctk.CTkFrame):
    """Small card showing a title and a big value."""

    def __init__(self, master, title: str, value: str = "-", accent: str = "#1F6AA5"):
        super().__init__(master, corner_radius=10, border_width=1, border_color="#D0D7DE",
                         fg_color=("#FFFFFF", "#2B2B2B"))
        ctk.CTkFrame(self, height=4, corner_radius=2, fg_color=accent).pack(fill="x", padx=8, pady=(6, 0))
        ctk.CTkLabel(self, text=title, font=ctk.CTkFont(size=12), text_color="#57606A").pack(
            anchor="w", padx=12, pady=(4, 0))
        self.value = ctk.CTkLabel(self, text=value, font=ctk.CTkFont(size=24, weight="bold"))
        self.value.pack(anchor="w", padx=12, pady=(0, 10))

    def set(self, text: str, color: str | None = None):
        self.value.configure(text=text)
        if color:
            self.value.configure(text_color=color)


def _section(master, title: str) -> ctk.CTkFrame:
    card = ctk.CTkFrame(master, corner_radius=10, border_width=1, border_color="#D0D7DE",
                        fg_color=("#FFFFFF", "#2B2B2B"))
    ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=15, weight="bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", padx=14, pady=(10, 6))
    card.grid_columnconfigure(1, weight=1)
    return card


def _row(card, r: int, label: str, widget, hint: str = ""):
    ctk.CTkLabel(card, text=label).grid(row=r, column=0, sticky="w", padx=(14, 8), pady=5)
    widget.grid(row=r, column=1, sticky="ew", padx=(0, 8), pady=5)
    if hint:
        ctk.CTkLabel(card, text=hint, text_color="#6E7781", font=ctk.CTkFont(size=11)).grid(
            row=r, column=2, sticky="w", padx=(0, 14), pady=5)


# =============================================================================
# Main application window
# =============================================================================
class KMeansApp(ctk.CTk):
    POLL_MS = 200

    def __init__(self):
        super().__init__()
        self.title("Distributed K-Means Clustering - Sequential vs Multi-core vs Dask")
        self.geometry("1320x860")
        self.minsize(1100, 720)

        self.ui_queue: queue.Queue = queue.Queue()
        self.live = LiveState()
        self.monitor = SystemMonitor(interval=0.5)
        self.runner: ExperimentRunner | None = None
        self.exp_counter = 0
        self.file_path = ""
        self.cpu_hist: deque = deque(maxlen=600)  # last 5 minutes at 0.5 s sampling
        self.ram_hist: deque = deque(maxlen=600)
        self._last_chart_draw = 0.0
        self._history: list[dict] = self._load_history()
        self.exp_counter = 1 + max(
            (int(str(r.get("experiment_id", "E0")).split("-")[0][1:] or 0)
             for r in self._history if str(r.get("experiment_id", "")).startswith("E")
             and str(r.get("experiment_id", "")).split("-")[0][1:].isdigit()),
            default=0,
        )

        self._build_header()
        self._build_status_bar()
        self.tabs = ctk.CTkTabview(self, anchor="nw")
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.tab_cfg = self.tabs.add("1. Configure & Run")
        self.tab_mon = self.tabs.add("2. Live Monitor")
        self.tab_res = self.tabs.add("3. Results")
        self._build_config_tab()
        self._build_monitor_tab()
        self._build_results_tab()

        self._set_running_ui(False)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(self.POLL_MS, self._poll)

    # ------------------------------------------------------------------ header
    def _build_header(self):
        bar = ctk.CTkFrame(self, corner_radius=0, fg_color=("#0F2741", "#0F2741"), height=56)
        bar.pack(fill="x")
        ctk.CTkLabel(bar, text="Distributed K-Means Lab", text_color="white",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(side="left", padx=18, pady=12)
        ctk.CTkLabel(bar, text="Sequential  |  Multi-core (multiprocessing)  |  Distributed (Dask)",
                     text_color="#B6C8DC", font=ctk.CTkFont(size=12)).pack(side="left", padx=6)
        self.header_phase = ctk.CTkLabel(bar, text="  IDLE  ", corner_radius=12, fg_color="#6C757D",
                                         text_color="white", font=ctk.CTkFont(size=12, weight="bold"))
        self.header_phase.pack(side="right", padx=18)

    def _build_status_bar(self):
        bar = ctk.CTkFrame(self, corner_radius=0, height=26)
        bar.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Ready. Configure an experiment and press Start.")
        ctk.CTkLabel(bar, textvariable=self.status_var, font=ctk.CTkFont(size=12)).pack(
            side="left", padx=12)
        dask_txt = "Dask: available" if DASK_AVAILABLE else "Dask: NOT installed"
        ctk.CTkLabel(bar, text=f"{dask_txt}  |  CPU cores: {os.cpu_count()}",
                     font=ctk.CTkFont(size=12), text_color="#57606A").pack(side="right", padx=12)

    # ------------------------------------------------------- Screen 1: config
    def _build_config_tab(self):
        tab = self.tab_cfg
        tab.grid_columnconfigure((0, 1), weight=1, uniform="cfg")
        tab.grid_rowconfigure(0, weight=1)

        left = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        right = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        left.grid_columnconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)

        # ---- problem parameters
        sec = _section(left, "Problem parameters")
        sec.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.var_k = tk.StringVar(value="5")
        self.var_iter = tk.StringVar(value="300")
        self.var_tol = tk.StringVar(value="1e-6")
        _row(sec, 1, "Clusters (K)", ctk.CTkEntry(sec, textvariable=self.var_k), "e.g. 3, 5, 8")
        _row(sec, 2, "Max iterations", ctk.CTkEntry(sec, textvariable=self.var_iter), ">= 1")
        _row(sec, 3, "Tolerance", ctk.CTkEntry(sec, textvariable=self.var_tol),
             "relative, like scikit-learn")
        ctk.CTkLabel(sec, text="").grid(row=4, column=0, pady=2)

        # ---- dataset
        sec = _section(left, "Dataset")
        sec.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self.var_source = tk.StringVar(value="Synthetic")
        seg = ctk.CTkSegmentedButton(sec, values=["Synthetic", "Load file"], variable=self.var_source,
                                     command=lambda _v: self._update_source_widgets())
        _row(sec, 1, "Source", seg)
        self.var_n = tk.StringVar(value="100000")
        self.cmb_n = ctk.CTkComboBox(sec, variable=self.var_n,
                                     values=["10000", "100000", "1000000"])
        _row(sec, 2, "Points (N)", self.cmb_n, "up to 1,000,000+")
        self.var_feat = tk.StringVar(value="2")
        self.ent_feat = ctk.CTkEntry(sec, textvariable=self.var_feat)
        _row(sec, 3, "Features (D)", self.ent_feat)
        file_box = ctk.CTkFrame(sec, fg_color="transparent")
        self.btn_browse = ctk.CTkButton(file_box, text="Browse .csv / .npy ...", width=170,
                                        command=self._browse_file)
        self.btn_browse.pack(side="left")
        self.lbl_file = ctk.CTkLabel(file_box, text="no file selected", text_color="#6E7781",
                                     anchor="w")
        self.lbl_file.pack(side="left", padx=8, fill="x", expand=True)
        _row(sec, 4, "Dataset file", file_box)
        ctk.CTkLabel(sec, text="").grid(row=5, column=0, pady=2)

        # ---- experiment
        sec = _section(left, "Experiment")
        sec.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.var_reps = tk.StringVar(value="3")
        self.var_seed = tk.StringVar(value="42")
        _row(sec, 1, "Repetitions", ctk.CTkEntry(sec, textvariable=self.var_reps),
             "minimum 3 (results are averaged)")
        _row(sec, 2, "Random seed", ctk.CTkEntry(sec, textvariable=self.var_seed),
             "data + initial centers")
        ctk.CTkLabel(sec, text="").grid(row=3, column=0, pady=2)

        # ---- execution
        sec = _section(right, "Execution")
        sec.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.var_mode = tk.StringVar(value=MODE_ALL)
        modes = [MODE_SEQ, MODE_MC, MODE_DASK, MODE_ALL] if DASK_AVAILABLE else [MODE_SEQ, MODE_MC]
        if not DASK_AVAILABLE:
            self.var_mode.set(MODE_MC)
        ctk.CTkSegmentedButton(sec, values=modes, variable=self.var_mode,
                               command=lambda _v: self._update_mode_widgets()).grid(
            row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6))
        cores = os.cpu_count() or 4
        self.var_workers = tk.StringVar(value=str(min(4, cores)))
        _row(sec, 2, "Workers", ctk.CTkEntry(sec, textvariable=self.var_workers),
             "comma list for a sweep: 1,2,4")
        self.var_chunk = tk.StringVar(value="10000")
        _row(sec, 3, "Chunk size", ctk.CTkComboBox(
            sec, variable=self.var_chunk,
            values=["100", "1000", "10000", "50000", "1000,10000,50000"]),
            "points per task; comma list ok")
        self.var_sched = tk.StringVar(value=list(SCHEDULERS)[0])
        self.opt_sched = ctk.CTkOptionMenu(sec, variable=self.var_sched, values=list(SCHEDULERS))
        _row(sec, 4, "Scheduling", self.opt_sched, "multi-core engine")
        self.var_baseline = tk.BooleanVar(value=True)
        self.sw_baseline = ctk.CTkSwitch(sec, text="Also run Sequential baseline (for speedup)",
                                         variable=self.var_baseline)
        self.sw_baseline.grid(row=5, column=0, columnspan=3, sticky="w", padx=14, pady=(4, 12))

        # ---- fault tolerance
        sec = _section(right, "Fault tolerance (Dask mode)")
        sec.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self.var_delay = tk.StringVar(value="0.0")
        _row(sec, 1, "Task delay (s)", ctk.CTkEntry(sec, textvariable=self.var_delay),
             "slows tasks so a kill is visible")
        self.var_autofail = tk.BooleanVar(value=False)
        self.var_autofail_iter = tk.StringVar(value="3")
        af = ctk.CTkFrame(sec, fg_color="transparent")
        ctk.CTkSwitch(af, text="Auto-kill one worker (once) at iteration", variable=self.var_autofail).pack(
            side="left")
        ctk.CTkEntry(af, textvariable=self.var_autofail_iter, width=60).pack(side="left", padx=8)
        af.grid(row=2, column=0, columnspan=3, sticky="w", padx=14, pady=5)
        self.btn_fail_cfg = ctk.CTkButton(
            sec, text="Simulate Worker Failure", fg_color="#C2410C", hover_color="#9A3412",
            command=self._simulate_failure)
        self.btn_fail_cfg.grid(row=3, column=0, columnspan=3, sticky="ew", padx=14, pady=(6, 4))
        ctk.CTkLabel(sec, text=("Kills one busy Dask worker during the running experiment. "
                                "Its tasks are rescheduled on the remaining workers and the "
                                "final centers are re-verified."),
                     wraplength=480, justify="left", text_color="#6E7781",
                     font=ctk.CTkFont(size=11)).grid(row=4, column=0, columnspan=3, sticky="w",
                                                      padx=14, pady=(0, 12))

        # ---- run controls
        sec = _section(right, "Run")
        sec.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        btns = ctk.CTkFrame(sec, fg_color="transparent")
        btns.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6))
        btns.grid_columnconfigure((0, 1), weight=1)
        self.btn_start = ctk.CTkButton(btns, text="Start", height=42, fg_color="#15803D",
                                       hover_color="#166534",
                                       font=ctk.CTkFont(size=15, weight="bold"),
                                       command=self._start)
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.btn_stop = ctk.CTkButton(btns, text="Stop", height=42, fg_color="#B91C1C",
                                      hover_color="#991B1B",
                                      font=ctk.CTkFont(size=15, weight="bold"),
                                      command=self._stop)
        self.btn_stop.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.lbl_plan = ctk.CTkLabel(sec, text="", text_color="#57606A", justify="left",
                                     wraplength=480)
        self.lbl_plan.grid(row=2, column=0, columnspan=3, sticky="w", padx=14, pady=(0, 12))

        for var in (self.var_mode, self.var_workers, self.var_chunk, self.var_reps,
                    self.var_baseline, self.var_source, self.var_n):
            var.trace_add("write", lambda *_: self._update_plan_preview())
        self._update_source_widgets()
        self._update_mode_widgets()

    def _update_source_widgets(self):
        synthetic = self.var_source.get() == "Synthetic"
        self.cmb_n.configure(state="normal" if synthetic else "disabled")
        self.ent_feat.configure(state="normal" if synthetic else "disabled")
        self.btn_browse.configure(state="disabled" if synthetic else "normal")

    def _update_mode_widgets(self):
        mode = self.var_mode.get()
        self.opt_sched.configure(state="normal" if mode in (MODE_MC, MODE_ALL) else "disabled")
        self.sw_baseline.configure(state="normal" if mode in (MODE_MC, MODE_DASK) else "disabled")
        self._update_plan_preview()

    def _update_plan_preview(self):
        try:
            cfg = self._read_config(validate_file=False)
            plan = build_plan(cfg)
            modes = sorted({j.mode for j in plan}, key=[MODE_SEQ, MODE_MC, MODE_DASK].index)
            self.lbl_plan.configure(
                text=f"Plan: {len(plan)} run(s) - {', '.join(modes)} on {cfg.describe_dataset()}, "
                     f"{cfg.repetitions} repetitions each.", text_color="#57606A")
        except Exception as exc:
            self.lbl_plan.configure(text=f"Invalid settings: {exc}", text_color="#B91C1C")

    def _browse_file(self):
        path = filedialog.askopenfilename(
            parent=self, title="Select dataset",
            filetypes=[("Datasets", "*.csv *.npy"), ("CSV", "*.csv"), ("NumPy", "*.npy"),
                       ("All files", "*.*")])
        if path:
            self.file_path = path
            self.lbl_file.configure(text=Path(path).name, text_color="#1F2937")
            self._update_plan_preview()

    def _read_config(self, validate_file: bool = True) -> ExperimentConfig:
        def as_int(var, name, minimum=1):
            try:
                v = int(float(str(var.get()).replace(",", "").replace("_", "").strip()))
            except ValueError:
                raise ValueError(f"{name} must be a whole number") from None
            if v < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
            return v

        k = as_int(self.var_k, "K", 1)
        max_iter = as_int(self.var_iter, "Max iterations", 1)
        try:
            tol = float(self.var_tol.get())
            if tol < 0:
                raise ValueError
        except ValueError:
            raise ValueError("Tolerance must be a number >= 0") from None
        reps = as_int(self.var_reps, "Repetitions", 3)
        seed = as_int(self.var_seed, "Random seed", 0)
        source = "file" if self.var_source.get() == "Load file" else "synthetic"
        n = as_int(self.var_n, "Points (N)", 1) if source == "synthetic" else 0
        d = as_int(self.var_feat, "Features", 1) if source == "synthetic" else 0
        if source == "synthetic" and k > n:
            raise ValueError("K cannot exceed the number of points")
        if source == "file" and validate_file and not self.file_path:
            raise ValueError("Choose a dataset file or switch to Synthetic")
        workers = _parse_int_list(self.var_workers.get(), "Workers")
        chunks = _parse_int_list(self.var_chunk.get(), "Chunk size")
        try:
            delay = max(0.0, float(self.var_delay.get() or 0))
        except ValueError:
            raise ValueError("Task delay must be a number") from None
        auto = as_int(self.var_autofail_iter, "Auto-kill iteration", 1) if self.var_autofail.get() else None
        if auto is not None and self.var_mode.get() in (MODE_DASK, MODE_ALL) and max(workers) < 2:
            raise ValueError("Worker failure needs at least 2 Dask workers")
        sched_label = self.var_sched.get()
        return ExperimentConfig(
            k=k, max_iter=max_iter, tol=tol, data_source=source, n_samples=n, n_features=d,
            file_path=self.file_path, mode=self.var_mode.get(), workers=workers,
            chunk_sizes=chunks, scheduler=SCHEDULERS[sched_label], scheduler_label=sched_label,
            repetitions=reps, seed=seed, include_baseline=bool(self.var_baseline.get()),
            dask_task_delay=delay, auto_fail_iteration=auto,
        )

    # ------------------------------------------------------- Screen 2: monitor
    def _build_monitor_tab(self):
        tab = self.tab_mon
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(3, weight=1)

        # mode + run banner
        top = ctk.CTkFrame(tab, corner_radius=10, border_width=1, border_color="#D0D7DE",
                           fg_color=("#FFFFFF", "#2B2B2B"))
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top.grid_columnconfigure(1, weight=1)
        self.lbl_mode = ctk.CTkLabel(top, text="  IDLE  ", corner_radius=10, fg_color=MODE_COLORS["Idle"],
                                     text_color="white", width=170, height=44,
                                     font=ctk.CTkFont(size=18, weight="bold"))
        self.lbl_mode.grid(row=0, column=0, rowspan=2, padx=14, pady=12)
        self.lbl_run = ctk.CTkLabel(top, text="No experiment running.", anchor="w",
                                    font=ctk.CTkFont(size=15, weight="bold"))
        self.lbl_run.grid(row=0, column=1, sticky="ew", pady=(12, 0))
        self.lbl_fault = ctk.CTkLabel(top, text="Cluster health: -", anchor="w", text_color="#57606A")
        self.lbl_fault.grid(row=1, column=1, sticky="ew", pady=(0, 12))
        self.btn_stop_mon = ctk.CTkButton(top, text="Stop", width=90, fg_color="#B91C1C",
                                          hover_color="#991B1B", command=self._stop)
        self.btn_stop_mon.grid(row=0, column=2, rowspan=2, padx=(0, 8))
        self.btn_fail_mon = ctk.CTkButton(top, text="Simulate Worker Failure", width=190,
                                          fg_color="#C2410C", hover_color="#9A3412",
                                          command=self._simulate_failure)
        self.btn_fail_mon.grid(row=0, column=3, rowspan=2, padx=(0, 14))

        # progress bars
        prog = ctk.CTkFrame(tab, corner_radius=10, border_width=1, border_color="#D0D7DE",
                            fg_color=("#FFFFFF", "#2B2B2B"))
        prog.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        prog.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(prog, text="Overall progress").grid(row=0, column=0, sticky="w", padx=14, pady=(12, 4))
        self.pb_total = ctk.CTkProgressBar(prog, height=18)
        self.pb_total.grid(row=0, column=1, sticky="ew", padx=8, pady=(12, 4))
        self.lbl_total = ctk.CTkLabel(prog, text="0 %", width=150, anchor="e")
        self.lbl_total.grid(row=0, column=2, padx=14, pady=(12, 4))
        ctk.CTkLabel(prog, text="Current run").grid(row=1, column=0, sticky="w", padx=14, pady=(4, 12))
        self.pb_iter = ctk.CTkProgressBar(prog, height=12, progress_color="#2A9D8F")
        self.pb_iter.grid(row=1, column=1, sticky="ew", padx=8, pady=(4, 12))
        self.lbl_iter = ctk.CTkLabel(prog, text="iteration 0 / 0", width=150, anchor="e")
        self.lbl_iter.grid(row=1, column=2, padx=14, pady=(4, 12))
        self.pb_total.set(0)
        self.pb_iter.set(0)

        # stat cards
        cards = ctk.CTkFrame(tab, fg_color="transparent")
        cards.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        specs = [
            ("workers", "Active workers", "#1F6AA5"),
            ("completed", "Completed tasks", "#15803D"),
            ("failed", "Failed tasks", "#B91C1C"),
            ("resched", "Rescheduled tasks", "#B45309"),
            ("cpu", "CPU usage", "#7C3AED"),
            ("ram", "RAM (app + workers)", "#0E7490"),
            ("elapsed", "Elapsed time", "#374151"),
        ]
        self.cards: dict[str, StatCard] = {}
        for i, (key, title, accent) in enumerate(specs):
            cards.grid_columnconfigure(i, weight=1, uniform="cards")
            card = StatCard(cards, title, "-", accent)
            card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0))
            self.cards[key] = card

        # bottom: live chart + event log
        bottom = ctk.CTkFrame(tab, fg_color="transparent")
        bottom.grid(row=3, column=0, sticky="nsew")
        bottom.grid_columnconfigure(0, weight=3)
        bottom.grid_columnconfigure(1, weight=4)
        bottom.grid_rowconfigure(0, weight=1)

        chart_box = ctk.CTkFrame(bottom, corner_radius=10, border_width=1, border_color="#D0D7DE",
                                 fg_color=("#FFFFFF", "#2B2B2B"))
        chart_box.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.live_fig = Figure(figsize=(5, 3), dpi=100, layout="constrained")
        self.ax_cpu = self.live_fig.add_subplot(211)
        self.ax_ram = self.live_fig.add_subplot(212)
        self.live_canvas = FigureCanvasTkAgg(self.live_fig, master=chart_box)
        self.live_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self._draw_live_chart()

        log_box = ctk.CTkFrame(bottom, corner_radius=10, border_width=1, border_color="#D0D7DE",
                               fg_color=("#FFFFFF", "#2B2B2B"))
        log_box.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        hdr = ctk.CTkFrame(log_box, fg_color="transparent")
        hdr.pack(fill="x", padx=10, pady=(8, 0))
        ctk.CTkLabel(hdr, text="Event log (runs, failures, recovery)",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        ctk.CTkButton(hdr, text="Clear", width=60, height=24,
                      command=lambda: self._clear_log()).pack(side="right")
        self.log_box = ctk.CTkTextbox(log_box, wrap="word", font=ctk.CTkFont(family="Courier", size=12))
        self.log_box.pack(fill="both", expand=True, padx=8, pady=8)
        for level, color in EVENT_COLORS.items():
            self.log_box.tag_config(level, foreground=color)
        self.log_box.configure(state="disabled")

    def _draw_live_chart(self):
        for ax, data, title, color, unit in (
            (self.ax_cpu, self.cpu_hist, "CPU usage (system)", "#7C3AED", "%"),
            (self.ax_ram, self.ram_hist, "RAM (app + worker processes)", "#0E7490", "MB"),
        ):
            ax.clear()
            ax.set_title(title, fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            ax.set_ylabel(unit, fontsize=8)
            if data:
                xs = [t for t, _ in data]
                ys = [v for _, v in data]
                ax.plot(xs, ys, color=color, linewidth=1.5)
                ax.fill_between(xs, ys, color=color, alpha=0.12)
            if unit == "%":
                ax.set_ylim(0, 105)
            else:
                ax.set_ylim(bottom=0)
        self.ax_ram.set_xlabel("elapsed (s)", fontsize=8)
        self.live_canvas.draw_idle()

    def _clear_log(self):
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _log(self, text: str, level: str = "info"):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{stamp}] {text}\n", level)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------- Screen 3: results
    def _build_results_tab(self):
        tab = self.tab_res
        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.pack(fill="x", pady=(0, 4))
        self.lbl_hist = ctk.CTkLabel(bar, text="", text_color="#57606A")
        self.lbl_hist.pack(side="left", padx=4)
        ctk.CTkButton(bar, text="Clear history", width=110, fg_color="#6C757D",
                      hover_color="#495057", command=self._clear_history).pack(side="right", padx=4)
        ctk.CTkButton(bar, text="Load bundled benchmarks", width=180,
                      command=self._load_bundled).pack(side="right", padx=4)
        ctk.CTkButton(bar, text="Save history as JSON...", width=170,
                      command=self._save_history_as).pack(side="right", padx=4)

        holder = tk.Frame(tab)
        holder.pack(fill="both", expand=True)
        self.results_screen = ResultsScreen(holder, results=self._history,
                                            on_status=lambda s: self.status_var.set(s))
        self.results_screen.pack(fill="both", expand=True)
        self._enhance_history_table()
        self._update_history_label()

    def _enhance_history_table(self):
        """Make the history table interactive: click a header to sort, double-click for details."""
        tree = self.results_screen.tree
        self._sort_state: dict[str, bool] = {}

        def sort_by(col):
            rows = [(tree.set(iid, col), iid) for iid in tree.get_children("")]

            def key(item):
                txt = item[0].replace(",", "").replace("x", "").strip()
                try:
                    return (0, float(txt))
                except ValueError:
                    return (1, txt)

            desc = not self._sort_state.get(col, False)
            self._sort_state[col] = desc
            rows.sort(key=key, reverse=desc)
            for pos, (_, iid) in enumerate(rows):
                tree.move(iid, "", pos)

        for col in tree["columns"]:
            tree.heading(col, command=lambda c=col: sort_by(c))
        tree.bind("<Double-1>", self._show_run_details)

    def _show_run_details(self, _event=None):
        tree = self.results_screen.tree
        sel = tree.selection()
        if not sel:
            return
        exp_id = tree.set(sel[0], "experiment_id")
        rec = next((r for r in self.results_screen._raw_results
                    if str(r.get("experiment_id")) == exp_id), None)
        if rec is None:
            return
        keys = ["experiment_id", "mode", "dataset", "n_samples", "k", "n_workers", "final_n_workers",
                "chunk_size", "n_chunks", "scheduler", "repetition", "seed", "total_time",
                "iterations", "converged", "stopped", "inertia", "cpu_percent", "peak_ram_mb",
                "completed_tasks", "failed_tasks", "fault_recovery_verified", "notes", "timestamp"]
        lines = []
        for k_ in keys:
            if k_ in rec and rec[k_] not in (None, ""):
                v = rec[k_]
                if isinstance(v, float):
                    v = f"{v:.6g}"
                lines.append(f"{k_:<24}: {v}")
        lm = rec.get("load_metrics") or {}
        for k_ in ("utilization_percent", "idle_percent", "imbalance_ratio"):
            if k_ in lm:
                lines.append(f"{k_:<24}: {lm[k_]}")
        centers = rec.get("centers")
        if centers is not None:
            arr = np.asarray(centers)
            lines.append("final centers:")
            lines.extend("   " + np.array2string(c, precision=4) for c in arr[:20])

        win = ctk.CTkToplevel(self)
        win.title(f"Run details - {exp_id}")
        win.geometry("620x560")
        box = ctk.CTkTextbox(win, font=ctk.CTkFont(family="Courier", size=12))
        box.pack(fill="both", expand=True, padx=10, pady=10)
        box.insert("1.0", "\n".join(lines))
        box.configure(state="disabled")
        win.after(100, win.lift)

    def _update_history_label(self):
        n = len(self.results_screen._raw_results)
        self.lbl_hist.configure(
            text=f"Experiment history: {n} run(s) - saved to {HISTORY_FILE.relative_to(APP_DIR)}. "
                 f"Click a column header to sort, double-click a row for details.")

    def _load_history(self) -> list[dict]:
        try:
            if HISTORY_FILE.exists():
                payload = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
                return payload.get("runs", []) if isinstance(payload, dict) else list(payload)
        except Exception as exc:
            print(f"Could not read history file: {exc}", file=sys.stderr)
        return []

    def _save_history(self, path: Path = HISTORY_FILE):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"saved_at": datetime.now().isoformat(timespec="seconds"),
                       "runs": self.results_screen._raw_results}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, default=_to_jsonable), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            self._log(f"Could not save history: {exc}", "warn")

    def _save_history_as(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json",
                                            initialfile="experiment_history.json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            self._save_history(Path(path))
            self.status_var.set(f"History saved to {path}")

    def _clear_history(self):
        if self._is_running():
            return
        if not messagebox.askyesno("Clear history", "Remove all runs from the experiment history?",
                                   parent=self):
            return
        self.results_screen.update_results([])
        self._save_history()
        self._update_history_label()

    def _load_bundled(self):
        try:
            payload = json.loads(BUNDLED_BENCHMARKS.read_text(encoding="utf-8"))
            runs = payload.get("runs", payload) if isinstance(payload, dict) else payload
        except Exception as exc:
            messagebox.showerror("Load error", f"Could not load {BUNDLED_BENCHMARKS.name}:\n{exc}",
                                 parent=self)
            return
        self.results_screen.update_results(list(self.results_screen._raw_results) + list(runs))
        self._update_history_label()
        self.status_var.set(f"Loaded {len(runs)} bundled benchmark run(s).")

    # ------------------------------------------------------------- actions
    def _is_running(self) -> bool:
        return self.runner is not None and self.runner.is_alive()

    def _set_running_ui(self, running: bool):
        self.btn_start.configure(state="disabled" if running else "normal")
        for b in (self.btn_stop, self.btn_stop_mon):
            b.configure(state="normal" if running else "disabled")
        dask_run = running and self.runner is not None and self.runner.cfg.mode in (MODE_DASK, MODE_ALL)
        for b in (self.btn_fail_cfg, self.btn_fail_mon):
            b.configure(state="normal" if dask_run else "disabled")

    def _start(self):
        if self._is_running():
            return
        try:
            cfg = self._read_config()
        except ValueError as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self)
            return
        if cfg.mode in (MODE_DASK, MODE_ALL) and not DASK_AVAILABLE:
            messagebox.showerror("Dask missing", "Install dask[distributed] to use Dask mode.",
                                 parent=self)
            return

        self.live.reset()
        self.cpu_hist.clear()
        self.ram_hist.clear()
        self.monitor.update(active_workers=0, completed=0, failed=0, rescheduled=0)
        self._log("=" * 60)
        self._log(f"Experiment E{self.exp_counter} - mode={cfg.mode}, K={cfg.k}, "
                  f"{cfg.describe_dataset()}, workers={cfg.workers}, chunk={cfg.chunk_sizes}, "
                  f"scheduling={cfg.scheduler_label}, reps={cfg.repetitions}, seed={cfg.seed}")
        self.runner = ExperimentRunner(cfg, self.ui_queue, self.live, self.monitor, self.exp_counter)
        self.exp_counter += 1
        self.runner.start()
        self._set_running_ui(True)
        self.tabs.set("2. Live Monitor")
        self.status_var.set("Experiment running in the background - the UI stays responsive.")

    def _stop(self):
        if self._is_running():
            self.runner.stop()
            self._log("Stop requested - finishing the current iteration...", "warn")
            self.status_var.set("Stopping...")

    def _simulate_failure(self):
        if not self._is_running():
            messagebox.showinfo("Simulate worker failure",
                                "Start an experiment in Dask (or 'All three') mode first.", parent=self)
            return
        msg = self.runner.request_worker_failure()
        self._log(msg, "fault")
        self.tabs.set("2. Live Monitor")

    def _on_close(self):
        if self._is_running():
            if not messagebox.askyesno("Quit", "An experiment is running. Stop it and quit?", parent=self):
                return
            self.runner.stop()
            self.runner.join(timeout=10)
        self.destroy()

    # --------------------------------------------------------------- polling
    def _poll(self):
        try:
            self._drain_queue()
            self._refresh_monitor()
        except Exception:
            traceback.print_exc()
        self.after(self.POLL_MS, self._poll)

    def _drain_queue(self):
        for _ in range(300):
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._log(*payload)
            elif kind == "result":
                self.results_screen.add_result(payload)
                self._update_history_label()
                self._save_history()
            elif kind == "done":
                self._finish(payload)
            elif kind == "error":
                print(payload, file=sys.stderr)
                self._finish("Error")
                messagebox.showerror("Experiment failed", payload.strip().splitlines()[-1], parent=self)

    def _finish(self, phase: str):
        self._set_running_ui(False)
        self._refresh_monitor(force_chart=True)
        txt = {"Finished": "Experiment finished - see the Results screen.",
               "Stopped": "Experiment stopped by the user.",
               "Error": "Experiment failed - see the event log."}.get(phase, phase)
        self._log(txt, "ok" if phase == "Finished" else "warn" if phase == "Stopped" else "error")
        self.status_var.set(txt)

    def _refresh_monitor(self, force_chart: bool = False):
        s = self.live.snapshot()
        m = self.monitor.snapshot()
        running = self._is_running()

        phase_colors = {"Idle": "#6C757D", "Preparing": "#1F6AA5", "Running": "#15803D",
                        "Stopping": "#B45309", "Finished": "#0F766E", "Stopped": "#B45309",
                        "Error": "#B91C1C"}
        self.header_phase.configure(text=f"  {s['phase'].upper()}  ",
                                    fg_color=phase_colors.get(s["phase"], "#6C757D"))

        mode = s["mode"]
        mode_txt = "DISTRIBUTED (DASK)" if mode == MODE_DASK else mode.upper()
        self.lbl_mode.configure(text=mode_txt, fg_color=MODE_COLORS.get(mode, MODE_COLORS["Idle"]))
        if s["n_runs"]:
            self.lbl_run.configure(text=f"Run {s['run_index']} / {s['n_runs']}:  {s['run_label']}")
        elif s["phase"] == "Preparing":
            self.lbl_run.configure(text="Preparing dataset...")
        fault = s["fault_status"]
        fcolor = ("#15803D" if fault.startswith("Healthy") or "verified correct" in fault
                  else "#B91C1C" if ("detected" in fault or "killed" in fault or "MISMATCH" in fault)
                  else "#B45309")
        if mode == MODE_DASK or "Recovered" in fault or fault != "Healthy":
            self.lbl_fault.configure(text=f"Cluster health: {fault}", text_color=fcolor)
        else:
            self.lbl_fault.configure(text="Cluster health: n/a (not a Dask run)", text_color="#57606A")

        # progress
        it_frac = min(1.0, s["iteration"] / max(1, s["max_iter"]))
        if s["n_runs"]:
            done_runs = max(0, s["run_index"] - 1)
            total = (done_runs + it_frac) / s["n_runs"]
            if s["phase"] == "Finished":
                total, done_runs = 1.0, s["n_runs"]
            self.pb_total.set(total)
            self.lbl_total.configure(text=f"{total * 100:5.1f} %  ({done_runs}/{s['n_runs']} runs)")
        self.pb_iter.set(it_frac if s["phase"] != "Finished" else 1.0)
        self.lbl_iter.configure(text=f"iteration {s['iteration']} / {s['max_iter']}")

        # cards
        self.cards["workers"].set(str(m["active_workers"]) if running else "0")
        self.cards["completed"].set(f"{m['completed_tasks']:,}")
        self.cards["failed"].set(str(m["failed_tasks"]),
                                 "#B91C1C" if m["failed_tasks"] else None)
        self.cards["resched"].set(str(m["rescheduled_tasks"]),
                                  "#B45309" if m["rescheduled_tasks"] else None)
        if running:
            self.cards["cpu"].set(f"{m['cpu_percent']:.0f} %")
            self.cards["ram"].set(f"{m['ram_mb']:,.0f} MB")
        self.cards["elapsed"].set(_fmt_elapsed(s["elapsed"]))

        # rolling chart (once per second while running)
        now = time.perf_counter()
        last = self.monitor.latest_sample() if running else None
        if last is not None and (not self.cpu_hist or self.cpu_hist[-1][0] != last["t"]):
            self.cpu_hist.append((last["t"], last["cpu"]))
            self.ram_hist.append((last["t"], last["ram_mb"]))
        if force_chart or (running and now - self._last_chart_draw > 1.0):
            self._last_chart_draw = now
            self._draw_live_chart()


def _fmt_elapsed(sec: float) -> str:
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    return f"{h:02d}:{m:02d}:{s:04.1f}"


def main():
    if sys.platform.startswith("linux"):
        # Workers are forked from a clean single-threaded server instead of from the
        # Tk process (forking a multi-threaded GUI process can deadlock).
        try:
            mp.set_start_method("forkserver")
            mp.set_forkserver_preload(["numpy", "kmeans_core", "multicore_kmeans"])
        except RuntimeError:
            pass
    ctk.set_appearance_mode("light")  # the embedded ttk Results screen is light-themed
    ctk.set_default_color_theme("blue")
    app = KMeansApp()
    style = ttk.Style(app)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    app.mainloop()


if __name__ == "__main__":
    mp.freeze_support()
    main()
