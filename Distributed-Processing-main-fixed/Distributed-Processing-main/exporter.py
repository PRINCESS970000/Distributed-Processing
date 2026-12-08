"""
Data export and automated PDF performance reporting module (Person 6).

Provides:
  - CSV export for detailed experiment logs (``export_experiment_logs_csv``).
  - CSV export for benchmark metrics (``export_benchmark_metrics_csv``).
  - Runtime hardware & software specification discovery (``collect_system_specs``).
  - Automated PDF performance report generation (``generate_pdf_report``)
    containing all four Matplotlib visualizations, summary tables, hardware/software
    details, and dynamically derived performance observations.
"""
from __future__ import annotations

import csv
import importlib.metadata
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence
from xml.sax.saxutils import escape as _xml_escape

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from charts import (
    MODE_DISPLAY_NAMES,
    MODE_ORDER,
    format_count_label,
    normalize_benchmark_records,
    plot_chunk_size_impact,
    plot_execution_time_comparison,
    plot_speedup_and_efficiency,
    plot_worker_timeline_gantt,
    save_chart_png,
)
from metrics_logger import timeline_rows

try:
    import psutil
except ImportError:
    psutil = None

BENCHMARK_METRICS_COLUMNS = [
    "experiment_id",
    "mode",
    "n_samples",
    "k",
    "n_workers",
    "workers_requested",
    "chunk_size",
    "n_chunks",
    "repetition",
    "scheduler",
    "execution_time_s",
    "speedup",
    "parallel_efficiency",
    "inertia",
    "iterations",
    "converged",
    "stopped",
    "cpu_percent",
    "peak_ram_mb",
    "completed_tasks",
    "failed_tasks",
    "utilization_percent",
    "idle_percent",
    "imbalance_ratio",
    "busy_cv",
    "status",
    "error",
    "timestamp",
    "notes",
]

EXPERIMENT_LOG_COLUMNS = [
    "experiment_id",
    "mode",
    "n_samples",
    "k",
    "n_workers",
    "chunk_size",
    "repetition",
    "scheduler",
    "worker_id",
    "task_id",
    "iteration",
    "chunk_id",
    "start_s",
    "end_s",
    "duration_s",
    "execution_time_s",
    "speedup",
    "parallel_efficiency",
    "status",
    "metadata",
]


def _csv_val(value: Any) -> str:
    """Format a value for CSV output while preserving numerical precision."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not math.isfinite(v):
            return ""
        return repr(v)
    return str(value)


def _parse_task_ids(task_id: str) -> tuple[str, str]:
    """Extract (iteration, chunk_id) strings from task_id if formatted as iter_X_chunk_Y."""
    parts = str(task_id or "").split("_")
    iteration = ""
    chunk_id = ""
    if len(parts) >= 2 and parts[0] == "iter":
        iteration = parts[1]
    if len(parts) >= 4 and parts[2] == "chunk":
        chunk_id = parts[3]
    return iteration, chunk_id


# ---------------------------------------------------------------------------
# A. CSV Export
# ---------------------------------------------------------------------------
def export_benchmark_metrics_csv(
    records: Iterable[dict[str, Any]] | None,
    filepath: str | Path,
) -> Path:
    """Export benchmark metrics to CSV with full precision and safe empty/missing handling."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_benchmark_records(records)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=BENCHMARK_METRICS_COLUMNS)
        writer.writeheader()
        for rec in normalized:
            writer.writerow(
                {
                    "experiment_id": _csv_val(rec["experiment_id"]),
                    "mode": _csv_val(rec["mode"]),
                    "n_samples": _csv_val(rec["n_samples"]),
                    "k": _csv_val(rec["k"]),
                    "n_workers": _csv_val(rec["n_workers"]),
                    "workers_requested": _csv_val(rec["workers_requested"]),
                    "chunk_size": _csv_val(rec["chunk_size"]),
                    "n_chunks": _csv_val(rec["n_chunks"]),
                    "repetition": _csv_val(rec["repetition"]),
                    "scheduler": _csv_val(rec["scheduler"]),
                    "execution_time_s": _csv_val(rec["total_time"]),
                    "speedup": _csv_val(rec["speedup"]),
                    "parallel_efficiency": _csv_val(rec["parallel_efficiency"]),
                    "inertia": _csv_val(rec["inertia"]),
                    "iterations": _csv_val(rec["iterations"]),
                    "converged": _csv_val(rec["converged"]),
                    "stopped": _csv_val(rec["stopped"]),
                    "cpu_percent": _csv_val(rec["cpu_percent"]),
                    "peak_ram_mb": _csv_val(rec["peak_ram_mb"]),
                    "completed_tasks": _csv_val(rec["completed_tasks"]),
                    "failed_tasks": _csv_val(rec["failed_tasks"]),
                    "utilization_percent": _csv_val(rec["utilization_percent"]),
                    "idle_percent": _csv_val(rec["idle_percent"]),
                    "imbalance_ratio": _csv_val(rec["imbalance_ratio"]),
                    "busy_cv": _csv_val(rec["busy_cv"]),
                    "status": _csv_val(rec["status"]),
                    "error": _csv_val(rec["error"]),
                    "timestamp": _csv_val(rec["timestamp"]),
                    "notes": _csv_val(rec["notes"]),
                }
            )
    return out_path


def export_experiment_logs_csv(
    records: Iterable[dict[str, Any]] | None,
    filepath: str | Path,
) -> Path:
    """Export per-task and per-experiment execution logs to CSV.

    For runs with ``task_logs``, emits one row per task with start/end/duration.
    For runs without ``task_logs`` (e.g. summary-only records or failed runs),
    emits a run-level log entry preserving all experiment metadata.
    """
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_benchmark_records(records)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENT_LOG_COLUMNS)
        writer.writeheader()
        for rec in normalized:
            t_rows = timeline_rows(rec)
            meta_parts = []
            if rec["converged"] is not None:
                meta_parts.append(f"converged={rec['converged']}")
            if rec["iterations"] is not None:
                meta_parts.append(f"iterations={rec['iterations']}")
            if rec["peak_ram_mb"] is not None:
                meta_parts.append(f"peak_ram_mb={rec['peak_ram_mb']}")
            if rec["error"]:
                meta_parts.append(f"error={rec['error']}")
            if rec["notes"]:
                meta_parts.append(str(rec["notes"]))
            metadata_str = "; ".join(meta_parts)

            if t_rows:
                for t in t_rows:
                    it_s, cid_s = _parse_task_ids(t["task_id"])
                    writer.writerow(
                        {
                            "experiment_id": _csv_val(rec["experiment_id"]),
                            "mode": _csv_val(rec["mode"]),
                            "n_samples": _csv_val(rec["n_samples"]),
                            "k": _csv_val(rec["k"]),
                            "n_workers": _csv_val(rec["n_workers"]),
                            "chunk_size": _csv_val(rec["chunk_size"]),
                            "repetition": _csv_val(rec["repetition"]),
                            "scheduler": _csv_val(rec["scheduler"]),
                            "worker_id": _csv_val(t["worker_id"]),
                            "task_id": _csv_val(t["task_id"]),
                            "iteration": it_s,
                            "chunk_id": cid_s,
                            "start_s": _csv_val(t["start_time"]),
                            "end_s": _csv_val(t["end_time"]),
                            "duration_s": _csv_val(t["duration"]),
                            "execution_time_s": _csv_val(rec["total_time"]),
                            "speedup": _csv_val(rec["speedup"]),
                            "parallel_efficiency": _csv_val(rec["parallel_efficiency"]),
                            "status": _csv_val(rec["status"]),
                            "metadata": metadata_str,
                        }
                    )
            else:
                writer.writerow(
                    {
                        "experiment_id": _csv_val(rec["experiment_id"]),
                        "mode": _csv_val(rec["mode"]),
                        "n_samples": _csv_val(rec["n_samples"]),
                        "k": _csv_val(rec["k"]),
                        "n_workers": _csv_val(rec["n_workers"]),
                        "chunk_size": _csv_val(rec["chunk_size"]),
                        "repetition": _csv_val(rec["repetition"]),
                        "scheduler": _csv_val(rec["scheduler"]),
                        "worker_id": "",
                        "task_id": "run_summary",
                        "iteration": _csv_val(rec["iterations"]),
                        "chunk_id": "",
                        "start_s": "",
                        "end_s": "",
                        "duration_s": _csv_val(rec["total_time"]),
                        "execution_time_s": _csv_val(rec["total_time"]),
                        "speedup": _csv_val(rec["speedup"]),
                        "parallel_efficiency": _csv_val(rec["parallel_efficiency"]),
                        "status": _csv_val(rec["status"]),
                        "metadata": metadata_str,
                    }
                )
    return out_path


# ---------------------------------------------------------------------------
# Hardware & Software Discovery (Actual Runtime Inspection Only)
# ---------------------------------------------------------------------------
def _detect_cpu_model() -> str:
    """Query actual CPU model name from the OS without fabricating defaults."""
    if sys.platform.startswith("win"):
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    elif Path("/proc/cpuinfo").exists():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "Unavailable"


def collect_system_specs() -> dict[str, Any]:
    """Inspect real hardware and software specifications of the execution environment."""
    ram_gb = None
    physical_cores = None
    if psutil is not None:
        try:
            ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
            physical_cores = psutil.cpu_count(logical=False)
        except Exception:
            pass

    packages = {}
    for pkg in ("numpy", "dask", "distributed", "matplotlib", "pandas", "psutil", "reportlab", "scikit-learn", "pytest"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = "not installed"

    return {
        "cpu_model": _detect_cpu_model(),
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "packages": packages,
        "collected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ---------------------------------------------------------------------------
# B. Automated PDF Performance Report
# ---------------------------------------------------------------------------
def _pick_representative_timeline(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choose the most informative run with task_logs (prefer parallel Dask/Multi-core)."""
    with_logs = [r for r in records if r.get("task_logs")]
    if not with_logs:
        return None
    for preferred_mode in ("Dask", "Multi-core", "Sequential"):
        candidates = [r for r in with_logs if r["mode"] == preferred_mode]
        if candidates:
            return max(
                candidates,
                key=lambda r: (r.get("n_workers") or 1, r.get("n_samples") or 0),
            )
    return with_logs[0]


def _build_pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#475569"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyTextCustom",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CaptionCustom",
            parent=styles["Italic"],
            fontSize=8.5,
            leading=11,
            alignment=1,
            textColor=colors.HexColor("#475569"),
            spaceAfter=10,
        )
    )
    return styles


def _styled_table(data: list[list[str]], col_widths: list[float] | None = None) -> Table:
    cell_left = ParagraphStyle("ExpCellL", fontName="Helvetica", fontSize=7.8, leading=10, textColor=colors.HexColor("#1E293B"))
    cell_center = ParagraphStyle("ExpCellC", parent=cell_left, alignment=1)
    wrapped = [data[0]]
    for row in data[1:]:
        new_row = []
        for idx, val in enumerate(row):
            txt = str(val)
            if len(txt) > 26:
                new_row.append(Paragraph(_xml_escape(txt), cell_left if idx == 0 else cell_center))
            else:
                new_row.append(txt)
        wrapped.append(new_row)

    table = Table(wrapped, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 8.0),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 1), (0, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _draw_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(doc.leftMargin, 0.45 * inch, "Distributed K-Means Clustering — Automated Performance Report")
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(
    records: Iterable[dict[str, Any]] | None,
    output_path: str | Path,
    system_specs: dict[str, Any] | None = None,
    timeline_result: dict[str, Any] | None = None,
    project_title: str = "Distributed K-Means Clustering — Performance Report",
) -> Path:
    """Generate an automated PDF performance report from actual experiment records."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    normalized = normalize_benchmark_records(records)
    completed = [
        r for r in normalized if r["status"] == "completed" and r["total_time"] is not None
    ]
    failed_runs = [r for r in normalized if r["status"] != "completed"]
    specs = system_specs or collect_system_specs()
    styles = _build_pdf_styles()
    story: list[Any] = []

    # 1. Project title and report date
    story.append(Paragraph(_xml_escape(project_title), styles["ReportTitle"]))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Total Recorded Runs: {len(normalized)} "
            f"(Completed: {len(completed)}, Non-completed/Failed: {len(failed_runs)})",
            styles["ReportSubtitle"],
        )
    )

    # 2. Executive Summary
    story.append(Paragraph("1. Executive Summary", styles["SectionHeading"]))
    if completed:
        modes_present = [m for m in MODE_ORDER if any(r["mode"] == m for r in completed)]
        sizes_present = sorted({r["n_samples"] for r in completed if r["n_samples"]})
        ks_present = sorted({r["k"] for r in completed if r["k"]})
        best_sp_rec = max(
            (r for r in completed if r["speedup"] is not None),
            key=lambda r: r["speedup"],
            default=None,
        )
        best_sp_txt = (
            f"{best_sp_rec['speedup']:.2f}x ({MODE_DISPLAY_NAMES.get(best_sp_rec['mode'], best_sp_rec['mode'])}, "
            f"N={best_sp_rec['n_samples']:,}, K={best_sp_rec['k']}, {best_sp_rec['n_workers']} workers)"
            if best_sp_rec
            else "N/A (Sequential baseline unavailable)"
        )
        story.append(
            Paragraph(
                f"This report summarizes {len(completed)} completed K-Means benchmark runs across "
                f"modes ({', '.join(MODE_DISPLAY_NAMES.get(m, m) for m in modes_present)}), "
                f"dataset sizes ({', '.join(f'{s:,}' for s in sizes_present) or 'N/A'}), and "
                f"cluster counts K ({', '.join(str(k) for k in ks_present) or 'N/A'}). "
                f"Highest observed speedup against Sequential execution: <b>{best_sp_txt}</b>.",
                styles["BodyTextCustom"],
            )
        )
    else:
        story.append(
            Paragraph(
                "No completed benchmark measurements were provided at report generation time. "
                "Charts and tables below reflect empty-state placeholders without fabricated numbers.",
                styles["BodyTextCustom"],
            )
        )

    # 3. Experiment Configuration
    story.append(Paragraph("2. Experiment Configuration", styles["SectionHeading"]))
    sizes_cfg = sorted({r["n_samples"] for r in normalized if r["n_samples"]})
    ks_cfg = sorted({r["k"] for r in normalized if r["k"]})
    workers_cfg = sorted({r["n_workers"] for r in normalized if r["n_workers"]})
    chunks_cfg = sorted({r["chunk_size"] for r in normalized if r["chunk_size"]})
    reps_cfg = max((r["repetition"] for r in normalized), default=0)
    sched_cfg = sorted({str(r["scheduler"]) for r in normalized if r["scheduler"]})
    cfg_table = _styled_table(
        [
            ["Parameter", "Observed Values"],
            ["Execution Modes", ", ".join(m for m in MODE_ORDER if any(r["mode"] == m for r in normalized)) or "None"],
            ["Input Sizes (points)", ", ".join(f"{s:,}" for s in sizes_cfg) or "None"],
            ["Cluster Counts (K)", ", ".join(str(k) for k in ks_cfg) or "None"],
            ["Worker Counts", ", ".join(str(w) for w in workers_cfg) or "None"],
            ["Chunk Sizes", ", ".join(f"{c:,}" for c in chunks_cfg) or "None"],
            ["Max Repetition Index", str(reps_cfg) if reps_cfg else "0"],
            ["Schedulers", ", ".join(sched_cfg) or "None"],
        ],
        col_widths=[2.2 * inch, 4.6 * inch],
    )
    story.append(cfg_table)
    story.append(Spacer(1, 8))

    # 4. Hardware and Software Specifications
    story.append(Paragraph("3. Hardware and Software Specifications", styles["SectionHeading"]))
    pkgs = specs.get("packages", {})
    pkg_str = ", ".join(f"{k}={v}" for k, v in pkgs.items() if v and v != "not installed")
    hw_table = _styled_table(
        [
            ["Specification", "Measured Environment Value"],
            ["CPU Model", str(specs.get("cpu_model", "Unavailable"))],
            [
                "CPU Cores (Physical / Logical)",
                f"{specs.get('physical_cores', 'N/A')} / {specs.get('logical_cores', 'N/A')}",
            ],
            ["System RAM", f"{specs.get('ram_gb')} GB" if specs.get("ram_gb") is not None else "Unavailable"],
            ["Operating System", str(specs.get("os", "Unavailable"))],
            ["Python Version", str(specs.get("python_version", "Unavailable"))],
            ["Key Dependencies", pkg_str or "Unavailable"],
        ],
        col_widths=[2.2 * inch, 4.6 * inch],
    )
    story.append(hw_table)
    story.append(Spacer(1, 8))

    # Generate all 4 Matplotlib charts to temporary PNGs and embed them
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        c1_path = save_chart_png(plot_execution_time_comparison(normalized), tmp / "chart1_time.png")
        c2_path = save_chart_png(plot_speedup_and_efficiency(normalized), tmp / "chart2_speedup_eff.png")
        c3_path = save_chart_png(plot_chunk_size_impact(normalized), tmp / "chart3_chunk.png")
        tl_target = timeline_result or _pick_representative_timeline(normalized)
        c4_path = save_chart_png(plot_worker_timeline_gantt(tl_target), tmp / "chart4_gantt.png")

        # 5. Execution Time Comparison
        story.append(Paragraph("4. Execution Time Comparison", styles["SectionHeading"]))
        story.append(
            Paragraph(
                "Wall-clock execution time compares Sequential, Multi-core (shared-memory multiprocessing), "
                "and Distributed (Dask LocalCluster) modes across tested dataset sizes.",
                styles["BodyTextCustom"],
            )
        )
        story.append(RLImage(str(c1_path), width=6.5 * inch, height=3.6 * inch))
        story.append(Paragraph("Figure 1: Mean execution time comparison across execution modes and input sizes.", styles["CaptionCustom"]))

        # 6 & 7. Speedup and Parallel Efficiency Analysis
        story.append(Paragraph("5. Speedup & Parallel Efficiency Analysis", styles["SectionHeading"]))
        story.append(
            Paragraph(
                "Speedup is calculated as T_sequential / T_parallel for matching dataset size and K, "
                "and Parallel Efficiency is Speedup / N_workers.",
                styles["BodyTextCustom"],
            )
        )
        story.append(RLImage(str(c2_path), width=6.7 * inch, height=3.1 * inch))
        story.append(Paragraph("Figure 2: Speedup (left) and Parallel Efficiency (right) versus worker count.", styles["CaptionCustom"]))

        # 8. Chunk Size Impact
        story.append(Paragraph("6. Chunk Size Impact", styles["SectionHeading"]))
        story.append(
            Paragraph(
                "Chunk size controls the trade-off between task scheduling/IPC overhead (too many small chunks) "
                "and parallelism granularity/load balancing (too few large chunks).",
                styles["BodyTextCustom"],
            )
        )
        story.append(RLImage(str(c3_path), width=6.5 * inch, height=3.5 * inch))
        story.append(Paragraph("Figure 3: Total execution time across evaluated chunk sizes.", styles["CaptionCustom"]))

        # 9. Worker Timeline Visualization
        story.append(Paragraph("7. Worker Timeline Visualization", styles["SectionHeading"]))
        story.append(
            Paragraph(
                "The Gantt chart visualizes actual per-worker task start and finish timestamps, exposing "
                "parallel overlap, startup latency, inter-iteration barriers, and idle intervals.",
                styles["BodyTextCustom"],
            )
        )
        story.append(RLImage(str(c4_path), width=6.7 * inch, height=3.2 * inch))
        story.append(Paragraph("Figure 4: Worker execution timeline (Gantt chart) from recorded task logs.", styles["CaptionCustom"]))

        # 10. Benchmark Tables
        story.append(Paragraph("8. Benchmark Summary Tables", styles["SectionHeading"]))
        grouped: dict[tuple[str, int | None, int | None, int | None, int | None], list[dict[str, Any]]] = defaultdict(list)
        for r in completed:
            grouped[(r["mode"], r["n_samples"], r["k"], r["n_workers"], r["chunk_size"])].append(r)

        if grouped:
            table_rows = [["Mode", "N", "K", "Workers", "Chunk", "Runs", "Mean Time(s)", "Speedup", "Efficiency"]]
            sorted_keys = sorted(
                grouped.keys(),
                key=lambda key: (
                    MODE_ORDER.index(key[0]) if key[0] in MODE_ORDER else 99,
                    key[1] or 0,
                    key[2] or 0,
                    key[3] or 0,
                    key[4] or 0,
                ),
            )
            for key in sorted_keys[:35]:
                mode, n_s, k_v, w_v, c_v = key
                grp = grouped[key]
                mean_t = float(np.mean([g["total_time"] for g in grp]))
                sps = [g["speedup"] for g in grp if g["speedup"] is not None]
                effs = [g["parallel_efficiency"] for g in grp if g["parallel_efficiency"] is not None]
                sp_txt = f"{np.mean(sps):.2f}x" if sps else "-"
                eff_txt = f"{np.mean(effs):.2f}" if effs else "-"
                table_rows.append(
                    [
                        MODE_DISPLAY_NAMES.get(mode, mode),
                        format_count_label(n_s) if n_s else "-",
                        str(k_v) if k_v else "-",
                        str(w_v) if w_v else "-",
                        format_count_label(c_v) if c_v else "-",
                        str(len(grp)),
                        f"{mean_t:.4f}",
                        sp_txt,
                        eff_txt,
                    ]
                )
            story.append(
                _styled_table(
                    table_rows,
                    col_widths=[1.25 * inch, 0.55 * inch, 0.4 * inch, 0.65 * inch, 0.65 * inch, 0.45 * inch, 0.95 * inch, 0.7 * inch, 0.8 * inch],
                )
            )
            if len(sorted_keys) > 35:
                story.append(
                    Paragraph(
                        f"Showing 35 of {len(sorted_keys)} grouped configurations; full unaggregated records are preserved in CSV export.",
                        styles["CaptionCustom"],
                    )
                )
        else:
            story.append(Paragraph("No completed benchmark runs available to tabulate.", styles["BodyTextCustom"]))
        story.append(Spacer(1, 8))

        # 11. Key Performance Observations
        story.append(Paragraph("9. Key Performance Observations", styles["SectionHeading"]))
        observations: list[str] = []
        if completed:
            for size in sorted({r["n_samples"] for r in completed if r["n_samples"]}):
                size_rows = [r for r in completed if r["n_samples"] == size]
                by_mode = {}
                for m in MODE_ORDER:
                    m_vals = [r["total_time"] for r in size_rows if r["mode"] == m]
                    if m_vals:
                        by_mode[m] = float(np.mean(m_vals))
                if by_mode:
                    fastest = min(by_mode, key=by_mode.get)
                    summary_str = ", ".join(f"{m}={t:.3f}s" for m, t in by_mode.items())
                    observations.append(
                        f"At N={size:,}: fastest mean mode was {MODE_DISPLAY_NAMES.get(fastest, fastest)} ({summary_str})."
                    )
            dask_rows = [r for r in completed if r["mode"] == "Dask" and r["utilization_percent"] is not None]
            if dask_rows:
                avg_util = float(np.mean([r["utilization_percent"] for r in dask_rows]))
                observations.append(
                    f"Recorded Dask worker compute utilization averaged {avg_util:.1f}%, reflecting task scheduling and IPC overhead on small chunk durations."
                )
            mc_rows = [r for r in completed if r["mode"] == "Multi-core" and r["utilization_percent"] is not None]
            if mc_rows:
                avg_mc_util = float(np.mean([r["utilization_percent"] for r in mc_rows]))
                observations.append(
                    f"Recorded Multi-core worker compute utilization averaged {avg_mc_util:.1f}% using zero-copy shared memory."
                )
            if failed_runs:
                observations.append(f"{len(failed_runs)} non-completed or failed experiment record(s) were logged and excluded from averages.")
        else:
            observations.append("Execute benchmarks to populate automated performance observations.")

        for obs in observations:
            story.append(Paragraph(f"• {_xml_escape(obs)}", styles["BodyTextCustom"]))

        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=letter,
            leftMargin=0.7 * inch,
            rightMargin=0.7 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.7 * inch,
            title=project_title,
        )
        doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return out_path
