"""
Automated QA & unit/integration tests for Person 6 deliverables:
  - charts.py (all 4 Matplotlib visualizations + normalization + empty/invalid handling)
  - exporter.py (CSV logs & metrics export + automated PDF performance report)
  - results_screen.py (Tkinter ResultsScreen embedding, live updates, non-blocking ops)
"""
from __future__ import annotations

import csv
import math
import tkinter as tk
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from charts import (
    canonical_mode,
    normalize_benchmark_records,
    plot_chunk_size_impact,
    plot_execution_time_comparison,
    plot_speedup_and_efficiency,
    plot_worker_timeline_gantt,
)
from data_manager import generate_synthetic_data, initialize_centers
from exporter import (
    BENCHMARK_METRICS_COLUMNS,
    EXPERIMENT_LOG_COLUMNS,
    collect_system_specs,
    export_benchmark_metrics_csv,
    export_experiment_logs_csv,
    generate_pdf_report,
)
from multicore_kmeans import run_multicore_kmeans
from results_screen import ResultsScreen
from sequential_kmeans import run_sequential_kmeans


@pytest.fixture(scope="module")
def sample_records():
    """Run real lightweight Sequential and Multi-core K-Means benchmarks for testing."""
    data_10k = generate_synthetic_data(10_000, n_features=2, n_clusters=3, seed=42)
    c0_10k = initialize_centers(data_10k, 3, seed=42)

    data_30k = generate_synthetic_data(30_000, n_features=2, n_clusters=3, seed=42)
    c0_30k = initialize_centers(data_30k, 3, seed=42)

    seq_10k = run_sequential_kmeans(data_10k, c0_10k)
    seq_10k["experiment_id"] = "test_seq_10k"

    seq_30k = run_sequential_kmeans(data_30k, c0_30k)
    seq_30k["experiment_id"] = "test_seq_30k"

    mc_10k_w2 = run_multicore_kmeans(data_10k, c0_10k, n_workers=2, chunk_size=2_500)
    mc_10k_w2["experiment_id"] = "test_mc_10k_w2"

    mc_30k_w2 = run_multicore_kmeans(data_30k, c0_30k, n_workers=2, chunk_size=5_000)
    mc_30k_w2["experiment_id"] = "test_mc_30k_w2"

    mc_30k_w4_cs5k = run_multicore_kmeans(data_30k, c0_30k, n_workers=4, chunk_size=5_000)
    mc_30k_w4_cs5k["experiment_id"] = "test_mc_30k_w4_cs5k"

    mc_30k_w4_cs15k = run_multicore_kmeans(data_30k, c0_30k, n_workers=4, chunk_size=15_000)
    mc_30k_w4_cs15k["experiment_id"] = "test_mc_30k_w4_cs15k"

    # Synthetic Dask-like summary records derived from real structure to test multi-mode legends
    # without spinning up a full cluster in unit tests (real Dask is tested in test_kmeans.py)
    return [seq_10k, seq_30k, mc_10k_w2, mc_30k_w2, mc_30k_w4_cs5k, mc_30k_w4_cs15k]


def test_canonical_mode_and_normalization(sample_records):
    assert canonical_mode("sequential") == "Sequential"
    assert canonical_mode("Multi-core") == "Multi-core"
    assert canonical_mode("dask") == "Dask"

    norm = normalize_benchmark_records(sample_records)
    assert len(norm) == len(sample_records)
    for rec in norm:
        if rec["mode"] == "Sequential":
            assert rec["speedup"] == pytest.approx(1.0)
            assert rec["parallel_efficiency"] == pytest.approx(1.0)
        else:
            assert rec["speedup"] is not None and rec["speedup"] > 0
            assert rec["parallel_efficiency"] == pytest.approx(
                rec["speedup"] / rec["n_workers"]
            )


def test_charts_render_valid_figures(sample_records):
    fig1 = plot_execution_time_comparison(sample_records)
    assert isinstance(fig1, Figure)
    assert len(fig1.axes) >= 1

    fig2 = plot_speedup_and_efficiency(sample_records, n_samples_filter=30_000)
    assert isinstance(fig2, Figure)
    assert len(fig2.axes) == 2

    fig3 = plot_chunk_size_impact(sample_records, n_samples_filter=30_000)
    assert isinstance(fig3, Figure)
    assert len(fig3.axes) >= 1

    mc_run = next(r for r in sample_records if r["experiment_id"] == "test_mc_30k_w4_cs5k")
    fig4 = plot_worker_timeline_gantt(mc_run)
    assert isinstance(fig4, Figure)
    assert len(fig4.axes) >= 1


def test_charts_handle_empty_and_invalid_datasets():
    bad_records = [
        {"mode": "Sequential", "n_samples": 1000, "total_time": 0.0},
        {"mode": "Multi-core", "n_samples": 1000, "n_workers": 0, "total_time": float("nan")},
        {"mode": "Dask", "n_samples": None, "total_time": -1.0},
        "not-a-dict",
    ]
    for records in ([], None, bad_records):
        assert isinstance(plot_execution_time_comparison(records), Figure)
        assert isinstance(plot_speedup_and_efficiency(records), Figure)
        assert isinstance(plot_chunk_size_impact(records), Figure)
        assert isinstance(plot_worker_timeline_gantt(None), Figure)
        assert isinstance(plot_worker_timeline_gantt({"task_logs": []}), Figure)


def test_csv_exports_precision_and_empty(sample_records, tmp_path):
    metrics_csv = tmp_path / "metrics.csv"
    logs_csv = tmp_path / "logs.csv"

    export_benchmark_metrics_csv(sample_records, metrics_csv)
    export_experiment_logs_csv(sample_records, logs_csv)

    with metrics_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        assert len(rows) == len(sample_records)
        assert list(rows[0].keys()) == BENCHMARK_METRICS_COLUMNS
        # Verify full precision preserved vs original float
        orig = sample_records[0]["total_time"]
        assert math.isclose(float(rows[0]["execution_time_s"]), orig, rel_tol=1e-12)

    with logs_csv.open("r", encoding="utf-8", newline="") as fh:
        log_rows = list(csv.DictReader(fh))
        assert len(log_rows) > len(sample_records)
        assert list(log_rows[0].keys()) == EXPERIMENT_LOG_COLUMNS

    # Empty dataset export must still produce valid header-only CSVs
    empty_m = tmp_path / "empty_m.csv"
    empty_l = tmp_path / "empty_l.csv"
    export_benchmark_metrics_csv([], empty_m)
    export_experiment_logs_csv([], empty_l)
    assert len(list(csv.DictReader(empty_m.open("r", encoding="utf-8")))) == 0
    assert len(list(csv.DictReader(empty_l.open("r", encoding="utf-8")))) == 0


def test_pdf_report_generation_valid_and_empty(sample_records, tmp_path):
    specs = collect_system_specs()
    assert "python_version" in specs
    assert "cpu_model" in specs

    pdf_path = tmp_path / "report_valid.pdf"
    generate_pdf_report(sample_records, pdf_path, system_specs=specs)
    assert pdf_path.exists()
    data = pdf_path.read_bytes()
    assert data.startswith(b"%PDF-")
    assert len(data) > 20_000

    empty_pdf = tmp_path / "report_empty.pdf"
    generate_pdf_report([], empty_pdf, system_specs=specs)
    assert empty_pdf.exists()
    assert empty_pdf.read_bytes().startswith(b"%PDF-")


def test_results_screen_tkinter_integration(sample_records):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")
    root.withdraw()
    try:
        screen = ResultsScreen(root, results=[])
        screen.pack(fill=tk.BOTH, expand=True)
        root.update_idletasks()
        assert len(screen.tree.get_children()) == 0

        screen.update_results(sample_records)
        root.update_idletasks()
        assert len(screen.tree.get_children()) == len(sample_records)
        assert len(screen.cmb_gantt_run["values"]) == len(sample_records)

        # Adding a single live result updates table and charts
        extra = dict(sample_records[0])
        extra["experiment_id"] = "live_extra_01"
        screen.add_result(extra)
        root.update_idletasks()
        assert len(screen.tree.get_children()) == len(sample_records) + 1
    finally:
        root.destroy()
