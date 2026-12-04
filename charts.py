"""
Data visualization module for Distributed K-Means Clustering (Person 6).

Provides four Matplotlib visualizations integrated with the project's
Sequential, Multi-core, and Dask Distributed result schemas:
  1. Execution Time Comparison across Sequential, Multi-core, and Dask modes.
  2. Speedup and Parallel Efficiency vs. Worker Count.
  3. Chunk Size Impact on Total Execution Time.
  4. Worker Timeline Gantt Chart from actual task execution logs.

All chart builders return a ``matplotlib.figure.Figure`` created via the
object-oriented API (safe for both Tkinter ``FigureCanvasTkAgg`` embedding and
headless PDF/PNG export) and handle empty, partial, or invalid datasets safely.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from metrics_logger import efficiency as calc_efficiency
from metrics_logger import speedup as calc_speedup
from metrics_logger import timeline_rows

# Consistent colorblind-friendly palette across all charts and reports
MODE_COLORS = {
    "Sequential": "#264653",
    "Multi-core": "#2A9D8F",
    "Dask": "#E76F51",
}

MODE_DISPLAY_NAMES = {
    "Sequential": "Sequential",
    "Multi-core": "Multi-core",
    "Dask": "Distributed (Dask)",
}

MODE_MARKERS = {
    "Sequential": "s",
    "Multi-core": "o",
    "Dask": "^",
}

MODE_ORDER = ("Sequential", "Multi-core", "Dask")


# ---------------------------------------------------------------------------
# Record normalization & safe numeric helpers
# ---------------------------------------------------------------------------
def canonical_mode(mode: Any) -> str:
    """Normalize execution mode strings to 'Sequential', 'Multi-core', or 'Dask'."""
    text = str(mode or "").strip().lower()
    if text in ("seq", "sequential"):
        return "Sequential"
    if text in ("mc", "multicore", "multi-core", "multi_core", "multiprocessing"):
        return "Multi-core"
    if text in ("dask", "distributed", "dask distributed", "distributed (dask)"):
        return "Dask"
    return str(mode or "Unknown").strip() or "Unknown"


def _safe_float(value: Any) -> float | None:
    """Return a finite float or None."""
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any) -> int | None:
    """Return an int or None."""
    if value is None or value == "":
        return None
    try:
        num = float(value)
        if not math.isfinite(num):
            return None
        return int(round(num))
    except (TypeError, ValueError):
        return None


def format_count_label(value: int | float) -> str:
    """Format point/chunk counts concisely (e.g., 10000 -> '10K', 1000000 -> '1M')."""
    n = int(round(value))
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1_000 and n % 1_000 == 0:
        return f"{n // 1_000}K"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def normalize_benchmark_records(records: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize heterogeneous engine/benchmark dicts and compute missing speedup/efficiency.

    Accepts raw result dicts from ``run_sequential_kmeans``, ``run_multicore_kmeans``,
    ``run_dask_kmeans`` (with or without ``monitor.run_monitored``) as well as flat
    CSV/JSON benchmark rows.
    """
    if not records:
        return []

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(records, start=1):
        if not isinstance(raw, dict):
            continue

        mode = canonical_mode(raw.get("mode"))
        n_samples = _safe_int(raw.get("n_samples", raw.get("dataset_size")))
        k = _safe_int(raw.get("k"))
        n_workers = _safe_int(
            raw.get("n_workers", raw.get("workers_used", raw.get("workers_requested")))
        )
        if n_workers is None or n_workers <= 0:
            n_workers = 1 if mode == "Sequential" else None

        chunk_size = _safe_int(raw.get("chunk_size"))
        if chunk_size is None and mode == "Sequential" and n_samples is not None:
            chunk_size = n_samples

        total_time = _safe_float(
            raw.get("total_time", raw.get("execution_time_seconds", raw.get("execution_time_s")))
        )
        if total_time is None:
            total_time = _safe_float(raw.get("avg_time"))

        speedup_val = _safe_float(raw.get("speedup", raw.get("speedup_vs_1_worker")))
        eff_val = _safe_float(raw.get("parallel_efficiency", raw.get("efficiency")))
        if eff_val is None:
            eff_pct = _safe_float(raw.get("efficiency_percent"))
            if eff_pct is not None:
                eff_val = eff_pct / 100.0

        load_metrics = raw.get("load_metrics") if isinstance(raw.get("load_metrics"), dict) else {}
        status = raw.get("status")
        if not status:
            if raw.get("error"):
                status = "failed"
            elif raw.get("stopped"):
                status = "stopped"
            elif total_time is not None and total_time > 0:
                status = "completed"
            else:
                status = "incomplete"

        rec = {
            "experiment_id": str(raw.get("experiment_id") or f"exp_{idx:03d}"),
            "mode": mode,
            "n_samples": n_samples,
            "k": k,
            "n_workers": n_workers,
            "workers_requested": _safe_int(raw.get("workers_requested")) or n_workers,
            "chunk_size": chunk_size,
            "n_chunks": _safe_int(raw.get("n_chunks"))
            or (
                math.ceil(n_samples / chunk_size)
                if n_samples and chunk_size and chunk_size > 0
                else (1 if mode == "Sequential" else None)
            ),
            "repetition": _safe_int(raw.get("repetition")) or 1,
            "scheduler": raw.get("scheduler") or ("single-process" if mode == "Sequential" else "Dask-scheduler" if mode == "Dask" else "dynamic"),
            "total_time": total_time,
            "speedup": speedup_val,
            "parallel_efficiency": eff_val,
            "inertia": _safe_float(raw.get("inertia")),
            "iterations": _safe_int(raw.get("iterations")),
            "converged": raw.get("converged"),
            "stopped": bool(raw.get("stopped", False)),
            "cpu_percent": _safe_float(raw.get("cpu_percent")),
            "peak_ram_mb": _safe_float(raw.get("peak_ram_mb")),
            "completed_tasks": _safe_int(raw.get("completed_tasks")),
            "failed_tasks": _safe_int(raw.get("failed_tasks")) or 0,
            "utilization_percent": _safe_float(
                raw.get("utilization_percent", load_metrics.get("utilization_percent"))
            ),
            "idle_percent": _safe_float(
                raw.get("idle_percent", load_metrics.get("idle_percent"))
            ),
            "imbalance_ratio": _safe_float(
                raw.get("imbalance_ratio", load_metrics.get("imbalance_ratio"))
            ),
            "busy_cv": _safe_float(raw.get("busy_cv", load_metrics.get("busy_cv"))),
            "load_metrics": load_metrics,
            "task_logs": raw.get("task_logs") if isinstance(raw.get("task_logs"), list) else [],
            "fault_events": raw.get("fault_events") if isinstance(raw.get("fault_events"), list) else [],
            "final_n_workers": _safe_int(raw.get("final_n_workers")) or n_workers,
            "timestamp": raw.get("timestamp", ""),
            "status": status,
            "error": raw.get("error", ""),
            "notes": raw.get("notes", ""),
        }
        normalized.append(rec)

    # Build Sequential baselines keyed by (n_samples, k) and fallback (n_samples,)
    seq_by_nk: dict[tuple[int | None, int | None], list[float]] = defaultdict(list)
    seq_by_n: dict[int | None, list[float]] = defaultdict(list)
    for rec in normalized:
        if (
            rec["mode"] == "Sequential"
            and rec["status"] == "completed"
            and rec["total_time"] is not None
            and rec["total_time"] > 0
        ):
            seq_by_nk[(rec["n_samples"], rec["k"])].append(rec["total_time"])
            seq_by_n[rec["n_samples"]].append(rec["total_time"])

    for rec in normalized:
        t_par = rec["total_time"]
        if rec["status"] != "completed" or t_par is None or t_par <= 0:
            continue
        base_times = seq_by_nk.get((rec["n_samples"], rec["k"])) or seq_by_n.get(rec["n_samples"])
        if rec["mode"] == "Sequential":
            if rec["speedup"] is None:
                rec["speedup"] = 1.0
            if rec["parallel_efficiency"] is None:
                rec["parallel_efficiency"] = 1.0
        elif base_times:
            t_seq = float(np.mean(base_times))
            if rec["speedup"] is None:
                sp = calc_speedup(t_seq, t_par)
                rec["speedup"] = sp if math.isfinite(sp) else None
            if rec["parallel_efficiency"] is None and rec["speedup"] is not None and rec["n_workers"]:
                eff = calc_efficiency(t_seq, t_par, rec["n_workers"])
                rec["parallel_efficiency"] = eff if math.isfinite(eff) else None

    return normalized


def _ensure_figure(fig: Figure | None, figsize: tuple[float, float]) -> Figure:
    if fig is None:
        return Figure(figsize=figsize, dpi=100, layout="constrained")
    fig.clear()
    return fig


def _render_empty_figure(fig: Figure, title: str, message: str) -> Figure:
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=10.5,
        color="#555555",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F4F6F8", edgecolor="#CBD5E1"),
        transform=ax.transAxes,
    )
    return fig


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Chart 1: Execution Time Comparison
# ---------------------------------------------------------------------------
def plot_execution_time_comparison(
    records: Sequence[dict[str, Any]] | None,
    k_filter: int | None = None,
    worker_filter: int | None = None,
    chunk_size_filter: int | None = None,
    log_scale: bool = False,
    fig: Figure | None = None,
    title: str | None = None,
) -> Figure:
    """Chart 1: Grouped bar comparison of execution time across modes and input sizes."""
    fig = _ensure_figure(fig, figsize=(9.0, 5.2))
    chart_title = title or "Execution Time Comparison Across Execution Modes"

    rows = [
        r
        for r in normalize_benchmark_records(records)
        if r["status"] == "completed"
        and r["total_time"] is not None
        and r["total_time"] > 0
        and r["n_samples"] is not None
    ]
    if k_filter is not None:
        rows = [r for r in rows if r["k"] == k_filter]
    if chunk_size_filter is not None:
        rows = [
            r for r in rows
            if r["mode"] == "Sequential" or r["chunk_size"] == chunk_size_filter
        ]

    if not rows:
        return _render_empty_figure(
            fig,
            chart_title,
            "No valid completed benchmark measurements available for Execution Time Comparison.",
        )

    # For parallel modes, if multiple worker counts exist and worker_filter is None,
    # compare using the highest available worker count (e.g. 4 workers) so bars are apples-to-apples.
    selected_workers: dict[str, int] = {}
    filtered_rows: list[dict[str, Any]] = []
    for mode in MODE_ORDER:
        mode_rows = [r for r in rows if r["mode"] == mode]
        if not mode_rows:
            continue
        if mode == "Sequential":
            filtered_rows.extend(mode_rows)
            selected_workers[mode] = 1
        else:
            avail_w = sorted({r["n_workers"] for r in mode_rows if r["n_workers"]})
            target_w = worker_filter if (worker_filter in avail_w) else (avail_w[-1] if avail_w else None)
            if target_w is not None:
                selected_workers[mode] = target_w
                filtered_rows.extend([r for r in mode_rows if r["n_workers"] == target_w])
            else:
                filtered_rows.extend(mode_rows)

    sizes = sorted({r["n_samples"] for r in filtered_rows if r["n_samples"] is not None})
    present_modes = [m for m in MODE_ORDER if any(r["mode"] == m for r in filtered_rows)]
    if not sizes or not present_modes:
        return _render_empty_figure(
            fig,
            chart_title,
            "Insufficient input size or execution mode data to render comparison.",
        )

    ax = fig.add_subplot(111)
    _style_axis(ax)

    x = np.arange(len(sizes), dtype=np.float64)
    n_modes = len(present_modes)
    bar_width = min(0.26, 0.78 / max(n_modes, 1))
    offsets = (np.arange(n_modes) - (n_modes - 1) / 2.0) * bar_width

    max_val = 0.0
    for idx, mode in enumerate(present_modes):
        means = []
        stds = []
        for size in sizes:
            vals = [
                r["total_time"]
                for r in filtered_rows
                if r["mode"] == mode and r["n_samples"] == size
            ]
            if vals:
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
            else:
                means.append(0.0)
                stds.append(0.0)

        max_val = max(max_val, max(means, default=0.0))
        label = MODE_DISPLAY_NAMES.get(mode, mode)
        if mode != "Sequential" and mode in selected_workers:
            label = f"{label} ({selected_workers[mode]}w)"

        bars = ax.bar(
            x + offsets[idx],
            means,
            width=bar_width * 0.92,
            yerr=stds if any(s > 0 for s in stds) else None,
            capsize=3,
            color=MODE_COLORS.get(mode, "#457B9D"),
            edgecolor="white",
            linewidth=0.8,
            label=label,
        )
        for bar, val in zip(bars, means):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val,
                    f"{val:.2f}s" if val >= 0.1 else f"{val:.3f}s",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#1E293B",
                    rotation=0 if n_modes <= 3 else 15,
                )

    if log_scale and max_val > 0:
        ax.set_yscale("log")
        ax.set_ylabel("Mean Execution Time (seconds, log scale)", fontsize=10, fontweight="bold")
    else:
        ax.set_ylabel("Mean Execution Time (seconds)", fontsize=10, fontweight="bold")
        if max_val > 0:
            ax.set_ylim(0, max_val * 1.18)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:,}\n({format_count_label(s)})" for s in sizes], fontsize=9.5)
    ax.set_xlabel("Input Size (number of points)", fontsize=10, fontweight="bold")

    subtitle_parts = []
    if k_filter is not None:
        subtitle_parts.append(f"K={k_filter}")
    else:
        ks = sorted({r["k"] for r in filtered_rows if r["k"] is not None})
        if ks:
            subtitle_parts.append(f"K in {ks}")
    if chunk_size_filter is not None:
        subtitle_parts.append(f"chunk={chunk_size_filter:,}")
    full_title = title if title is not None else (chart_title + (f" ({', '.join(subtitle_parts)})" if subtitle_parts else ""))
    ax.set_title(full_title, fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
    return fig


# ---------------------------------------------------------------------------
# Chart 2: Speedup and Parallel Efficiency
# ---------------------------------------------------------------------------
def plot_speedup_and_efficiency(
    records: Sequence[dict[str, Any]] | None,
    n_samples_filter: int | None = None,
    k_filter: int | None = None,
    chunk_size_filter: int | None = None,
    fig: Figure | None = None,
    title: str | None = None,
) -> Figure:
    """Chart 2: Side-by-side Speedup and Parallel Efficiency vs. Worker Count."""
    fig = _ensure_figure(fig, figsize=(10.5, 4.8))
    chart_title = title or "Speedup and Parallel Efficiency vs. Number of Workers"

    all_rows = [
        r
        for r in normalize_benchmark_records(records)
        if r["status"] == "completed"
        and r["total_time"] is not None
        and r["total_time"] > 0
        and r["n_workers"] is not None
        and r["n_workers"] > 0
    ]
    if n_samples_filter is not None:
        all_rows = [r for r in all_rows if r["n_samples"] == n_samples_filter]
    if k_filter is not None:
        all_rows = [r for r in all_rows if r["k"] == k_filter]
    if chunk_size_filter is not None:
        all_rows = [
            r for r in all_rows
            if r["mode"] == "Sequential" or r["chunk_size"] == chunk_size_filter
        ]

    parallel_rows = [
        r
        for r in all_rows
        if r["mode"] in ("Multi-core", "Dask")
        and r["speedup"] is not None
        and math.isfinite(r["speedup"])
        and r["parallel_efficiency"] is not None
        and math.isfinite(r["parallel_efficiency"])
    ]

    if not parallel_rows:
        return _render_empty_figure(
            fig,
            chart_title,
            "No valid parallel speedup/efficiency measurements available.\n"
            "(Requires completed Sequential baseline and Multi-core or Dask runs.)",
        )

    ax_sp = fig.add_subplot(1, 2, 1)
    ax_eff = fig.add_subplot(1, 2, 2)
    _style_axis(ax_sp)
    _style_axis(ax_eff)

    all_workers = sorted({r["n_workers"] for r in parallel_rows if r["n_workers"] is not None})
    if not all_workers:
        return _render_empty_figure(fig, chart_title, "No valid worker count values found.")

    # Ideal linear speedup and ideal efficiency lines
    ax_sp.plot(
        all_workers,
        all_workers,
        linestyle="--",
        color="#64748B",
        linewidth=1.5,
        label="Ideal Linear (y = W)",
    )
    ax_sp.axhline(1.0, linestyle=":", color="#94A3B8", linewidth=1.2, label="Sequential Baseline (1.0x)")
    ax_eff.axhline(1.0, linestyle="--", color="#64748B", linewidth=1.5, label="Ideal Efficiency (1.00)")

    for mode in ("Multi-core", "Dask"):
        m_rows = [r for r in parallel_rows if r["mode"] == mode]
        if not m_rows:
            continue
        ws = sorted({r["n_workers"] for r in m_rows})
        sp_means, sp_stds = [], []
        eff_means, eff_stds = [], []
        for w in ws:
            w_rows = [r for r in m_rows if r["n_workers"] == w]
            sps = [r["speedup"] for r in w_rows]
            effs = [r["parallel_efficiency"] for r in w_rows]
            sp_means.append(float(np.mean(sps)))
            sp_stds.append(float(np.std(sps)) if len(sps) > 1 else 0.0)
            eff_means.append(float(np.mean(effs)))
            eff_stds.append(float(np.std(effs)) if len(effs) > 1 else 0.0)

        color = MODE_COLORS.get(mode, "#457B9D")
        marker = MODE_MARKERS.get(mode, "o")
        label = MODE_DISPLAY_NAMES.get(mode, mode)

        ax_sp.errorbar(
            ws,
            sp_means,
            yerr=sp_stds if any(s > 0 for s in sp_stds) else None,
            marker=marker,
            markersize=7,
            linewidth=2.2,
            capsize=3,
            color=color,
            label=label,
        )
        ax_eff.errorbar(
            ws,
            eff_means,
            yerr=eff_stds if any(s > 0 for s in eff_stds) else None,
            marker=marker,
            markersize=7,
            linewidth=2.2,
            capsize=3,
            color=color,
            label=label,
        )

        for w, sp_v, eff_v in zip(ws, sp_means, eff_means):
            ax_sp.annotate(
                f"{sp_v:.2f}x",
                (w, sp_v),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )
            ax_eff.annotate(
                f"{eff_v:.2f}",
                (w, eff_v),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

    ax_sp.set_title("Speedup (T_seq / T_parallel)", fontsize=10.5, fontweight="bold")
    ax_sp.set_xlabel("Number of Workers", fontsize=9.5, fontweight="bold")
    ax_sp.set_ylabel("Speedup (x)", fontsize=9.5, fontweight="bold")
    ax_sp.set_xticks(all_workers)
    ax_sp.set_ylim(bottom=0)
    ax_sp.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    ax_eff.set_title("Parallel Efficiency (Speedup / Workers)", fontsize=10.5, fontweight="bold")
    ax_eff.set_xlabel("Number of Workers", fontsize=9.5, fontweight="bold")
    ax_eff.set_ylabel("Efficiency (ratio, 1.0 = 100%)", fontsize=9.5, fontweight="bold")
    ax_eff.set_xticks(all_workers)
    ax_eff.set_ylim(0, max(1.15, ax_eff.get_ylim()[1] * 1.08))
    ax_eff.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    meta = []
    if n_samples_filter is not None:
        meta.append(f"N={n_samples_filter:,}")
    if k_filter is not None:
        meta.append(f"K={k_filter}")
    subtitle = "" if title is not None else (f" ({', '.join(meta)})" if meta else "")
    fig.suptitle(chart_title + subtitle, fontsize=11.5, fontweight="bold")
    return fig


# ---------------------------------------------------------------------------
# Chart 3: Chunk Size Impact
# ---------------------------------------------------------------------------
def plot_chunk_size_impact(
    records: Sequence[dict[str, Any]] | None,
    n_samples_filter: int | None = None,
    k_filter: int | None = None,
    n_workers_filter: int | None = None,
    fig: Figure | None = None,
    title: str | None = None,
) -> Figure:
    """Chart 3: Impact of chunk size on total execution time."""
    fig = _ensure_figure(fig, figsize=(9.0, 5.0))
    chart_title = title or "Chunk Size Impact on Total Execution Time"

    rows = [
        r
        for r in normalize_benchmark_records(records)
        if r["status"] == "completed"
        and r["total_time"] is not None
        and r["total_time"] > 0
    ]
    if n_samples_filter is not None:
        rows = [r for r in rows if r["n_samples"] == n_samples_filter]
    if k_filter is not None:
        rows = [r for r in rows if r["k"] == k_filter]

    parallel_rows = [
        r
        for r in rows
        if r["mode"] in ("Multi-core", "Dask")
        and r["chunk_size"] is not None
        and r["chunk_size"] > 0
    ]
    if n_workers_filter is not None:
        parallel_rows = [r for r in parallel_rows if r["n_workers"] == n_workers_filter]

    if not parallel_rows:
        return _render_empty_figure(
            fig,
            chart_title,
            "No valid chunk-size benchmark measurements available.",
        )

    # If multiple dataset sizes are present and n_samples_filter wasn't given,
    # pick the largest dataset with the most distinct chunk sizes to avoid mixing scales.
    if n_samples_filter is None:
        by_size_chunks: dict[int, set[int]] = defaultdict(set)
        for r in parallel_rows:
            if r["n_samples"] is not None and r["chunk_size"] is not None:
                by_size_chunks[r["n_samples"]].add(r["chunk_size"])
        if len(by_size_chunks) > 1:
            chosen_size = max(
                by_size_chunks,
                key=lambda sz: (len(by_size_chunks[sz]), sz),
            )
            parallel_rows = [r for r in parallel_rows if r["n_samples"] == chosen_size]
            rows = [r for r in rows if r["n_samples"] == chosen_size]
            n_samples_filter = chosen_size

    ax = fig.add_subplot(111)
    _style_axis(ax)

    all_chunks = sorted({r["chunk_size"] for r in parallel_rows if r["chunk_size"] is not None})
    plotted_any = False
    for mode in ("Multi-core", "Dask"):
        m_rows = [r for r in parallel_rows if r["mode"] == mode]
        if not m_rows:
            continue
        # If multiple worker counts exist and no filter was given, use max worker count for clarity
        if n_workers_filter is None:
            ws = sorted({r["n_workers"] for r in m_rows if r["n_workers"]})
            if len(ws) > 1:
                m_rows = [r for r in m_rows if r["n_workers"] == ws[-1]]

        chunks = sorted({r["chunk_size"] for r in m_rows if r["chunk_size"] is not None})
        means, stds = [], []
        for cs in chunks:
            vals = [r["total_time"] for r in m_rows if r["chunk_size"] == cs]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)) if len(vals) > 1 else 0.0)

        color = MODE_COLORS.get(mode, "#457B9D")
        marker = MODE_MARKERS.get(mode, "o")
        w_label = m_rows[0]["n_workers"] if m_rows else "?"
        label = f"{MODE_DISPLAY_NAMES.get(mode, mode)} ({w_label}w)"

        ax.errorbar(
            chunks,
            means,
            yerr=stds if any(s > 0 for s in stds) else None,
            marker=marker,
            markersize=7,
            linewidth=2.2,
            capsize=3,
            color=color,
            label=label,
        )
        plotted_any = True

        # Highlight optimal chunk size (lowest mean execution time)
        best_idx = int(np.argmin(means))
        best_cs = chunks[best_idx]
        best_t = means[best_idx]
        ax.scatter([best_cs], [best_t], s=170, marker="*", color=color, edgecolor="black", zorder=5)
        ax.annotate(
            f"Best {mode}: {format_count_label(best_cs)} ({best_t:.3f}s)",
            (best_cs, best_t),
            textcoords="offset points",
            xytext=(8, 10 if mode == "Multi-core" else -16),
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.85),
        )

    seq_times = [r["total_time"] for r in rows if r["mode"] == "Sequential"]
    if seq_times:
        seq_mean = float(np.mean(seq_times))
        ax.axhline(
            seq_mean,
            linestyle="--",
            color=MODE_COLORS["Sequential"],
            linewidth=1.5,
            label=f"Sequential Baseline ({seq_mean:.3f}s)",
        )

    if not plotted_any:
        return _render_empty_figure(fig, chart_title, "No valid chunk size points to plot.")

    if len(all_chunks) > 1 and max(all_chunks) / max(min(all_chunks), 1) >= 4:
        ax.set_xscale("log")
    ax.set_xticks(all_chunks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_count_label(v)))
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Chunk Size (points per chunk)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Execution Time (seconds)", fontsize=10, fontweight="bold")
    ax.set_ylim(bottom=0)

    meta = []
    if n_samples_filter is not None:
        meta.append(f"N={n_samples_filter:,}")
    if k_filter is not None:
        meta.append(f"K={k_filter}")
    subtitle = "" if title is not None else (f" ({', '.join(meta)})" if meta else "")
    ax.set_title(chart_title + subtitle, fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
    return fig


# ---------------------------------------------------------------------------
# Chart 4: Worker Timeline (Gantt Chart)
# ---------------------------------------------------------------------------
def plot_worker_timeline_gantt(
    result_or_logs: dict[str, Any] | Sequence[dict[str, Any]] | None,
    fig: Figure | None = None,
    title: str | None = None,
    max_iterations: int | None = None,
) -> Figure:
    """Chart 4: Gantt chart illustrating task intervals, worker utilization, and idle gaps."""
    fig = _ensure_figure(fig, figsize=(10.0, 4.8))
    base_title = title or "Worker Execution Timeline (Gantt Chart)"

    if result_or_logs is None:
        return _render_empty_figure(fig, base_title, "No execution result or task logs available.")

    if isinstance(result_or_logs, dict):
        result_meta = result_or_logs
        rows = timeline_rows(result_or_logs)
        mode = canonical_mode(result_meta.get("mode", ""))
    elif isinstance(result_or_logs, Sequence):
        result_meta = {}
        rows = [
            {
                "worker_id": str(t.get("worker_id", "Worker-0")),
                "task_id": str(t.get("task_id", f"task_{i}")),
                "start_time": float(t.get("start_time", t.get("start", 0.0))),
                "end_time": float(t.get("end_time", t.get("end", 0.0))),
                "duration": float(
                    t.get(
                        "duration",
                        float(t.get("end_time", t.get("end", 0.0)))
                        - float(t.get("start_time", t.get("start", 0.0))),
                    )
                ),
            }
            for i, t in enumerate(result_or_logs)
            if isinstance(t, dict)
        ]
        mode = ""
    else:
        return _render_empty_figure(fig, base_title, "Unsupported task log format.")

    # Filter out invalid/negative intervals safely
    valid_rows = [
        r
        for r in rows
        if math.isfinite(r["start_time"])
        and math.isfinite(r["end_time"])
        and r["end_time"] >= r["start_time"]
    ]
    if not valid_rows:
        return _render_empty_figure(
            fig,
            base_title,
            "No valid task timing intervals found in task_logs.",
        )

    def _parse_iter(task_id: str) -> int:
        parts = str(task_id).split("_")
        if len(parts) >= 2 and parts[0] == "iter":
            try:
                return int(parts[1])
            except ValueError:
                return 0
        return 0

    for r in valid_rows:
        r["iteration"] = _parse_iter(r["task_id"])

    # Compute full utilization statistics before any optional iteration window filter
    workers = sorted({r["worker_id"] for r in valid_rows})
    min_t = min(r["start_time"] for r in valid_rows)
    max_t = max(r["end_time"] for r in valid_rows)
    active_span = max(max_t - min_t, 1e-9)

    busy_by_worker: dict[str, float] = {w: 0.0 for w in workers}
    tasks_by_worker: dict[str, int] = {w: 0 for w in workers}
    for r in valid_rows:
        busy_by_worker[r["worker_id"]] += max(r["duration"], 0.0)
        tasks_by_worker[r["worker_id"]] += 1

    # Optionally focus visual bars on first N iterations when there are many rounds
    display_rows = valid_rows
    unique_iters = sorted({r["iteration"] for r in valid_rows if r["iteration"] > 0})
    window_note = ""
    if max_iterations is not None and len(unique_iters) > max_iterations:
        cutoff = set(unique_iters[:max_iterations])
        display_rows = [r for r in valid_rows if r["iteration"] in cutoff]
        window_note = f" | Showing first {max_iterations}/{len(unique_iters)} iterations"

    disp_min_t = min(r["start_time"] for r in display_rows)
    disp_max_t = max(r["end_time"] for r in display_rows)
    disp_span = max(disp_max_t - disp_min_t, 1e-9)

    # Dynamic height adjustment when many workers exist
    ax = fig.add_subplot(111)
    _style_axis(ax)

    iter_vals = sorted({r["iteration"] for r in display_rows})
    cmap = matplotlib.colormaps.get_cmap("tab20")
    iter_color = {
        it: cmap(idx % 20) for idx, it in enumerate(iter_vals)
    }

    worker_idx = {w: i for i, w in enumerate(workers)}
    for w in workers:
        w_idx = worker_idx[w]
        # Draw subtle idle-span background bar so idle gaps stand out visually
        ax.broken_barh(
            [(disp_min_t, disp_span)],
            (w_idx - 0.34, 0.68),
            facecolors="#F1F5F9",
            edgecolors="#E2E8F0",
            linewidth=0.6,
            zorder=1,
        )
        w_tasks = [r for r in display_rows if r["worker_id"] == w]
        # Group by iteration so broken_barh renders fast even with thousands of tasks
        by_iter: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for r in w_tasks:
            width = max(r["duration"], disp_span * 0.0015)
            by_iter[r["iteration"]].append((r["start_time"], width))
        for it, spans in by_iter.items():
            ax.broken_barh(
                spans,
                (w_idx - 0.32, 0.64),
                facecolors=iter_color[it],
                edgecolors="none",
                alpha=0.92,
                zorder=2,
            )

    # Mark fault events if present
    fault_events = result_meta.get("fault_events", []) if isinstance(result_meta, dict) else []
    if fault_events:
        ax.axvline(
            disp_max_t,
            linestyle=":",
            color="#DC2626",
            linewidth=1.2,
            alpha=0.6,
        )

    y_labels = [
        f"{w}\n({100.0 * busy_by_worker[w] / active_span:.1f}% busy, {tasks_by_worker[w]} tasks)"
        for w in workers
    ]
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_ylim(-0.6, len(workers) - 0.4)
    ax.set_xlim(max(0.0, disp_min_t - disp_span * 0.02), disp_max_t + disp_span * 0.03)
    ax.set_xlabel("Elapsed Time Since Run Start (seconds)", fontsize=10, fontweight="bold")

    # Metrics banner
    load_metrics = result_meta.get("load_metrics") if isinstance(result_meta, dict) else {}
    util_pct = (
        load_metrics.get("utilization_percent")
        if isinstance(load_metrics, dict) and load_metrics.get("utilization_percent") is not None
        else 100.0 * sum(busy_by_worker.values()) / (len(workers) * active_span)
    )
    imbal = (
        load_metrics.get("imbalance_ratio")
        if isinstance(load_metrics, dict) and load_metrics.get("imbalance_ratio") is not None
        else (
            max(busy_by_worker.values()) / (sum(busy_by_worker.values()) / len(workers))
            if sum(busy_by_worker.values()) > 0
            else 1.0
        )
    )
    mode_tag = f"{MODE_DISPLAY_NAMES.get(mode, mode)} | " if mode else ""
    n_samples = result_meta.get("n_samples")
    n_tag = f"N={n_samples:,} | " if n_samples else ""
    ax.set_title(
        f"{base_title}\n"
        f"{mode_tag}{n_tag}Tasks={len(valid_rows)} | Utilization={util_pct:.1f}% | "
        f"Imbalance Ratio={imbal:.2f}{window_note}",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    # Legend for iterations (up to 6 entries + Idle background swatch)
    handles = [
        mpatches.Patch(facecolor="#F1F5F9", edgecolor="#CBD5E1", label="Idle / Overhead"),
    ]
    for it in iter_vals[:5]:
        lbl = f"Iter {it}" if it > 0 else "Task"
        handles.append(mpatches.Patch(color=iter_color[it], label=lbl))
    if len(iter_vals) > 5:
        handles.append(mpatches.Patch(color=iter_color[iter_vals[-1]], label=f"... Iter {iter_vals[-1]}"))
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=min(len(handles), 4),
        fontsize=8,
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )
    return fig


def save_chart_png(fig: Figure, filepath: str | Path, dpi: int = 200) -> Path:
    """Save a Matplotlib Figure to disk cleanly."""
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=dpi, bbox_inches="tight")
    return out
