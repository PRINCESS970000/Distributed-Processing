"""
Results Screen GUI component for Distributed K-Means Clustering (Person 6).

Provides a reusable Tkinter ``ResultsScreen(ttk.Frame)`` and standalone launcher
``launch_results_screen()`` that integrates:
  - All four embedded Matplotlib visualizations (``charts.py``) inside tabs.
  - Tabular benchmark metrics view (``ttk.Treeview``).
  - Non-blocking background benchmark execution and PDF/CSV export
    (``exporter.py``) via ``threading.Thread`` + ``queue.Queue`` + ``after()``.
  - Dynamic chart & table refresh whenever new results are generated or loaded.
"""
from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Sequence

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from charts import (
    MODE_DISPLAY_NAMES,
    normalize_benchmark_records,
    plot_chunk_size_impact,
    plot_execution_time_comparison,
    plot_speedup_and_efficiency,
    plot_worker_timeline_gantt,
)
from data_manager import generate_synthetic_data, initialize_centers
from exporter import (
    export_benchmark_metrics_csv,
    export_experiment_logs_csv,
    generate_pdf_report,
)
from multicore_kmeans import run_multicore_kmeans
from sequential_kmeans import run_sequential_kmeans

try:
    from dask_kmeans import run_dask_kmeans
except ImportError:
    run_dask_kmeans = None


class _ChartPane(ttk.Frame):
    """Reusable frame hosting an embedded Matplotlib Figure + NavigationToolbar."""

    def __init__(self, parent: tk.Misc, figsize: tuple[float, float] = (9.0, 5.0)):
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.update()

        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def draw(self) -> None:
        self.canvas.draw_idle()


class ResultsScreen(ttk.Frame):
    """Embeddable Results screen displaying visualizations, metrics, and exports."""

    def __init__(
        self,
        parent: tk.Misc,
        results: Sequence[dict[str, Any]] | None = None,
        on_status: Callable[[str], None] | None = None,
    ):
        super().__init__(parent, padding=8)
        self._raw_results: list[dict[str, Any]] = list(results or [])
        self._normalized_results: list[dict[str, Any]] = []
        self._timeline_candidates: list[dict[str, Any]] = []
        self._ui_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_busy = False
        self._on_status = on_status

        self._build_ui()
        self.update_results(self._raw_results)
        self.after(100, self._poll_queue)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # Header & action toolbar
        toolbar = ttk.Frame(self)
        toolbar.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))

        ttk.Label(
            toolbar,
            text="Benchmark Results & Performance Analytics",
            font=("Segoe UI", 13, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 12))

        btn_frame = ttk.Frame(toolbar)
        btn_frame.pack(side=tk.RIGHT)

        self.btn_run_sample = ttk.Button(
            btn_frame,
            text="Run Quick Benchmark",
            command=self.start_quick_benchmark,
        )
        self.btn_run_sample.pack(side=tk.LEFT, padx=3)

        self.btn_stop = ttk.Button(
            btn_frame,
            text="Stop",
            command=self.stop_background_task,
            state=tk.DISABLED,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=3)

        self.btn_load = ttk.Button(
            btn_frame,
            text="Load JSON",
            command=self._load_results_dialog,
        )
        self.btn_load.pack(side=tk.LEFT, padx=3)

        self.btn_export_logs = ttk.Button(
            btn_frame,
            text="Export Logs CSV",
            command=self._export_logs_dialog,
        )
        self.btn_export_logs.pack(side=tk.LEFT, padx=3)

        self.btn_export_metrics = ttk.Button(
            btn_frame,
            text="Export Metrics CSV",
            command=self._export_metrics_dialog,
        )
        self.btn_export_metrics.pack(side=tk.LEFT, padx=3)

        self.btn_pdf = ttk.Button(
            btn_frame,
            text="Generate PDF Report",
            command=self._generate_pdf_dialog,
        )
        self.btn_pdf.pack(side=tk.LEFT, padx=3)

        # Notebook tabs for the 4 visualizations + summary table
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Tab 1: Execution Time Comparison
        self.tab_time = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_time, text="1. Execution Time")
        time_ctrl = ttk.Frame(self.tab_time)
        time_ctrl.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Label(time_ctrl, text="Filter K:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_time_k = tk.StringVar(value="All")
        self.cmb_time_k = ttk.Combobox(
            time_ctrl, textvariable=self.var_time_k, state="readonly", width=10
        )
        self.cmb_time_k.pack(side=tk.LEFT, padx=(0, 12))
        self.cmb_time_k.bind("<<ComboboxSelected>>", lambda _e: self._refresh_time_chart())
        self.var_time_log = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            time_ctrl,
            text="Log Scale",
            variable=self.var_time_log,
            command=self._refresh_time_chart,
        ).pack(side=tk.LEFT)
        self.pane_time = _ChartPane(self.tab_time)
        self.pane_time.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Tab 2: Speedup & Efficiency
        self.tab_speedup = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_speedup, text="2. Speedup & Efficiency")
        sp_ctrl = ttk.Frame(self.tab_speedup)
        sp_ctrl.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Label(sp_ctrl, text="Input Size:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_sp_n = tk.StringVar(value="All")
        self.cmb_sp_n = ttk.Combobox(
            sp_ctrl, textvariable=self.var_sp_n, state="readonly", width=12
        )
        self.cmb_sp_n.pack(side=tk.LEFT, padx=(0, 12))
        self.cmb_sp_n.bind("<<ComboboxSelected>>", lambda _e: self._refresh_speedup_chart())
        ttk.Label(sp_ctrl, text="K:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_sp_k = tk.StringVar(value="All")
        self.cmb_sp_k = ttk.Combobox(
            sp_ctrl, textvariable=self.var_sp_k, state="readonly", width=8
        )
        self.cmb_sp_k.pack(side=tk.LEFT)
        self.cmb_sp_k.bind("<<ComboboxSelected>>", lambda _e: self._refresh_speedup_chart())
        self.pane_speedup = _ChartPane(self.tab_speedup, figsize=(10.5, 4.8))
        self.pane_speedup.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Tab 3: Chunk Size Impact
        self.tab_chunk = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_chunk, text="3. Chunk Size Impact")
        ch_ctrl = ttk.Frame(self.tab_chunk)
        ch_ctrl.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Label(ch_ctrl, text="Input Size:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_ch_n = tk.StringVar(value="Auto")
        self.cmb_ch_n = ttk.Combobox(
            ch_ctrl, textvariable=self.var_ch_n, state="readonly", width=12
        )
        self.cmb_ch_n.pack(side=tk.LEFT)
        self.cmb_ch_n.bind("<<ComboboxSelected>>", lambda _e: self._refresh_chunk_chart())
        self.pane_chunk = _ChartPane(self.tab_chunk)
        self.pane_chunk.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Tab 4: Worker Timeline (Gantt)
        self.tab_gantt = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_gantt, text="4. Worker Timeline (Gantt)")
        gt_ctrl = ttk.Frame(self.tab_gantt)
        gt_ctrl.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Label(gt_ctrl, text="Select Run:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_gantt_run = tk.StringVar(value="")
        self.cmb_gantt_run = ttk.Combobox(
            gt_ctrl, textvariable=self.var_gantt_run, state="readonly", width=55
        )
        self.cmb_gantt_run.pack(side=tk.LEFT, padx=(0, 12))
        self.cmb_gantt_run.bind("<<ComboboxSelected>>", lambda _e: self._refresh_gantt_chart())
        self.pane_gantt = _ChartPane(self.tab_gantt, figsize=(10.0, 4.8))
        self.pane_gantt.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Tab 5: Tabular Metrics
        self.tab_table = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_table, text="5. Benchmark Table")
        cols = (
            "experiment_id",
            "mode",
            "n_samples",
            "k",
            "n_workers",
            "chunk_size",
            "total_time",
            "speedup",
            "efficiency",
            "iterations",
            "status",
        )
        self.tree = ttk.Treeview(self.tab_table, columns=cols, show="headings", height=16)
        headings = {
            "experiment_id": "Exp ID",
            "mode": "Mode",
            "n_samples": "Input Size",
            "k": "K",
            "n_workers": "Workers",
            "chunk_size": "Chunk Size",
            "total_time": "Time (s)",
            "speedup": "Speedup",
            "efficiency": "Efficiency",
            "iterations": "Iters",
            "status": "Status",
        }
        widths = {
            "experiment_id": 110,
            "mode": 115,
            "n_samples": 90,
            "k": 45,
            "n_workers": 65,
            "chunk_size": 85,
            "total_time": 85,
            "speedup": 75,
            "efficiency": 75,
            "iterations": 55,
            "status": 85,
        }
        for c in cols:
            self.tree.heading(c, text=headings[c])
            self.tree.column(c, width=widths[c], anchor=tk.CENTER)
        y_scroll = ttk.Scrollbar(self.tab_table, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=y_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Status bar
        status_bar = ttk.Frame(self)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        self.var_status = tk.StringVar(value="Ready.")
        ttk.Label(status_bar, textvariable=self.var_status).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=160)
        self.progress.pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Data & Chart Refresh
    # ------------------------------------------------------------------
    def _set_status(self, text: str) -> None:
        self.var_status.set(text)
        if self._on_status is not None:
            self._on_status(text)

    def add_result(self, result: dict[str, Any]) -> None:
        """Append a single benchmark/execution result and refresh all views."""
        self._raw_results.append(result)
        self.update_results(self._raw_results)

    def update_results(self, results: Sequence[dict[str, Any]] | None) -> None:
        """Replace current benchmark results and refresh all charts, filters, and table."""
        self._raw_results = list(results or [])
        self._normalized_results = normalize_benchmark_records(self._raw_results)

        # Update filter combobox options safely
        ks = sorted({r["k"] for r in self._normalized_results if r["k"] is not None})
        sizes = sorted({r["n_samples"] for r in self._normalized_results if r["n_samples"] is not None})

        self.cmb_time_k["values"] = ["All"] + [str(k) for k in ks]
        if self.var_time_k.get() not in self.cmb_time_k["values"]:
            self.var_time_k.set("All")

        self.cmb_sp_n["values"] = ["All"] + [str(s) for s in sizes]
        if self.var_sp_n.get() not in self.cmb_sp_n["values"]:
            self.var_sp_n.set("All")

        self.cmb_sp_k["values"] = ["All"] + [str(k) for k in ks]
        if self.var_sp_k.get() not in self.cmb_sp_k["values"]:
            self.var_sp_k.set("All")

        self.cmb_ch_n["values"] = ["Auto"] + [str(s) for s in sizes]
        if self.var_ch_n.get() not in self.cmb_ch_n["values"]:
            self.var_ch_n.set("Auto")

        self._timeline_candidates = [r for r in self._normalized_results if r.get("task_logs")]
        run_labels = [
            f"{r['experiment_id']} | {MODE_DISPLAY_NAMES.get(r['mode'], r['mode'])} | "
            f"N={r['n_samples'] or '?'} | K={r['k'] or '?'} | W={r['n_workers'] or '?'}"
            for r in self._timeline_candidates
        ]
        self.cmb_gantt_run["values"] = run_labels
        if run_labels:
            if self.var_gantt_run.get() not in run_labels:
                # Default to a parallel run if available
                default_idx = 0
                for i, rec in enumerate(self._timeline_candidates):
                    if rec["mode"] in ("Dask", "Multi-core") and (rec["n_workers"] or 1) > 1:
                        default_idx = i
                        break
                self.var_gantt_run.set(run_labels[default_idx])
        else:
            self.var_gantt_run.set("")

        self._refresh_all_views()

    def _refresh_all_views(self) -> None:
        self._refresh_time_chart()
        self._refresh_speedup_chart()
        self._refresh_chunk_chart()
        self._refresh_gantt_chart()
        self._refresh_table()
        n_total = len(self._normalized_results)
        n_ok = sum(1 for r in self._normalized_results if r["status"] == "completed")
        self._set_status(f"Loaded {n_total} benchmark record(s) ({n_ok} completed).")

    def _parse_int_filter(self, value: str) -> int | None:
        if value in ("All", "Auto", "", None):
            return None
        try:
            return int(value)
        except ValueError:
            return None

    def _refresh_time_chart(self) -> None:
        k_val = self._parse_int_filter(self.var_time_k.get())
        plot_execution_time_comparison(
            self._normalized_results,
            k_filter=k_val,
            log_scale=bool(self.var_time_log.get()),
            fig=self.pane_time.figure,
        )
        self.pane_time.draw()

    def _refresh_speedup_chart(self) -> None:
        n_val = self._parse_int_filter(self.var_sp_n.get())
        k_val = self._parse_int_filter(self.var_sp_k.get())
        plot_speedup_and_efficiency(
            self._normalized_results,
            n_samples_filter=n_val,
            k_filter=k_val,
            fig=self.pane_speedup.figure,
        )
        self.pane_speedup.draw()

    def _refresh_chunk_chart(self) -> None:
        n_val = self._parse_int_filter(self.var_ch_n.get())
        plot_chunk_size_impact(
            self._normalized_results,
            n_samples_filter=n_val,
            fig=self.pane_chunk.figure,
        )
        self.pane_chunk.draw()

    def _refresh_gantt_chart(self) -> None:
        selected_label = self.var_gantt_run.get()
        labels = list(self.cmb_gantt_run["values"])
        target = None
        if selected_label and selected_label in labels:
            idx = labels.index(selected_label)
            target = self._timeline_candidates[idx]
        elif self._timeline_candidates:
            target = self._timeline_candidates[0]

        plot_worker_timeline_gantt(
            target,
            fig=self.pane_gantt.figure,
            max_iterations=15,
        )
        self.pane_gantt.draw()

    def _refresh_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for r in self._normalized_results:
            self.tree.insert(
                "",
                tk.END,
                values=(
                    r["experiment_id"],
                    MODE_DISPLAY_NAMES.get(r["mode"], r["mode"]),
                    f"{r['n_samples']:,}" if r["n_samples"] is not None else "-",
                    r["k"] if r["k"] is not None else "-",
                    r["n_workers"] if r["n_workers"] is not None else "-",
                    f"{r['chunk_size']:,}" if r["chunk_size"] is not None else "-",
                    f"{r['total_time']:.4f}" if r["total_time"] is not None else "-",
                    f"{r['speedup']:.2f}x" if r["speedup"] is not None else "-",
                    f"{r['parallel_efficiency']:.2f}" if r["parallel_efficiency"] is not None else "-",
                    r["iterations"] if r["iterations"] is not None else "-",
                    r["status"],
                ),
            )

    # ------------------------------------------------------------------
    # Non-blocking Background Operations
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self._worker_busy = busy
        state_normal = tk.DISABLED if busy else tk.NORMAL
        for btn in (
            self.btn_run_sample,
            self.btn_load,
            self.btn_export_logs,
            self.btn_export_metrics,
            self.btn_pdf,
        ):
            btn.configure(state=state_normal)
        self.btn_stop.configure(state=tk.NORMAL if busy else tk.DISABLED)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()
        if status_text:
            self._set_status(status_text)

    def _poll_queue(self) -> None:
        try:
            while True:
                msg_type, payload = self._ui_queue.get_nowait()
                if msg_type == "status":
                    self._set_status(payload)
                elif msg_type == "add_result":
                    self.add_result(payload)
                elif msg_type == "replace_results":
                    self.update_results(payload)
                elif msg_type == "done":
                    self._set_busy(False, payload)
                elif msg_type == "notify_info":
                    title, text = payload
                    messagebox.showinfo(title, text, parent=self)
                elif msg_type == "notify_error":
                    title, text = payload
                    self._set_busy(False, f"Error: {text}")
                    messagebox.showerror(title, text, parent=self)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll_queue)

    def stop_background_task(self) -> None:
        self._stop_event.set()
        self._set_status("Stopping active benchmark...")

    def start_quick_benchmark(self) -> None:
        """Run a non-blocking quick benchmark across Sequential, Multi-core, and Dask."""
        if self._worker_busy:
            return
        self._stop_event.clear()
        self._set_busy(True, "Running quick benchmark in background...")

        def _worker():
            try:
                sizes = [10_000, 100_000]
                k = 5
                new_runs = []
                for n in sizes:
                    if self._stop_event.is_set():
                        break
                    self._ui_queue.put(("status", f"Generating dataset N={n:,}, K={k}..."))
                    data = generate_synthetic_data(n, n_features=2, n_clusters=k, seed=42)
                    c0 = initialize_centers(data, k, seed=42)

                    self._ui_queue.put(("status", f"Running Sequential (N={n:,})..."))
                    r_seq = run_sequential_kmeans(data, c0, stop_event=self._stop_event)
                    r_seq["experiment_id"] = f"quick_seq_{n}_k{k}"
                    new_runs.append(r_seq)
                    self._ui_queue.put(("add_result", r_seq))

                    for w in (2, 4):
                        if self._stop_event.is_set():
                            break
                        self._ui_queue.put(("status", f"Running Multi-core {w}w (N={n:,})..."))
                        r_mc = run_multicore_kmeans(
                            data, c0, n_workers=w, chunk_size=10_000, stop_event=self._stop_event
                        )
                        r_mc["experiment_id"] = f"quick_mc_{n}_k{k}_w{w}"
                        new_runs.append(r_mc)
                        self._ui_queue.put(("add_result", r_mc))

                    if run_dask_kmeans is not None and not self._stop_event.is_set():
                        for w in (2, 4):
                            if self._stop_event.is_set():
                                break
                            self._ui_queue.put(("status", f"Running Dask {w}w (N={n:,})..."))
                            r_dk = run_dask_kmeans(
                                data, c0, n_workers=w, chunk_size=10_000, stop_event=self._stop_event
                            )
                            r_dk["experiment_id"] = f"quick_dask_{n}_k{k}_w{w}"
                            new_runs.append(r_dk)
                            self._ui_queue.put(("add_result", r_dk))

                msg = (
                    "Quick benchmark stopped by user."
                    if self._stop_event.is_set()
                    else f"Quick benchmark finished ({len(new_runs)} runs)."
                )
                self._ui_queue.put(("done", msg))
            except Exception as exc:
                self._ui_queue.put(("notify_error", ("Benchmark Failed", str(exc))))

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Dialogs & Background Exports
    # ------------------------------------------------------------------
    def _load_results_dialog(self) -> None:
        if self._worker_busy:
            return
        path = filedialog.askopenfilename(
            parent=self,
            title="Load Benchmark Results (JSON)",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "runs" in payload:
                records = payload["runs"]
            elif isinstance(payload, list):
                records = payload
            else:
                raise ValueError("JSON must be a list of runs or an object with a 'runs' list.")
            self.update_results(records)
        except Exception as exc:
            messagebox.showerror("Load Error", f"Could not load benchmark file:\n{exc}", parent=self)

    def _export_logs_dialog(self) -> None:
        if not self._normalized_results:
            messagebox.showwarning("No Data", "No experiment logs available to export.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save Experiment Logs CSV",
            defaultextension=".csv",
            initialfile="experiment_logs.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self._run_export_task(
            lambda: export_experiment_logs_csv(self._normalized_results, path),
            f"Exporting experiment logs to {Path(path).name}...",
            "CSV Export Complete",
            f"Experiment logs exported successfully to:\n{path}",
        )

    def _export_metrics_dialog(self) -> None:
        if not self._normalized_results:
            messagebox.showwarning("No Data", "No benchmark metrics available to export.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save Benchmark Metrics CSV",
            defaultextension=".csv",
            initialfile="benchmark_metrics.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self._run_export_task(
            lambda: export_benchmark_metrics_csv(self._normalized_results, path),
            f"Exporting benchmark metrics to {Path(path).name}...",
            "CSV Export Complete",
            f"Benchmark metrics exported successfully to:\n{path}",
        )

    def _generate_pdf_dialog(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save Automated PDF Performance Report",
            defaultextension=".pdf",
            initialfile="performance_report.pdf",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )
        if not path:
            return
        selected_tl = None
        selected_label = self.var_gantt_run.get()
        labels = list(self.cmb_gantt_run["values"])
        if selected_label and selected_label in labels:
            selected_tl = self._timeline_candidates[labels.index(selected_label)]

        self._run_export_task(
            lambda: generate_pdf_report(
                self._normalized_results,
                path,
                timeline_result=selected_tl,
            ),
            f"Generating PDF report {Path(path).name}...",
            "PDF Report Ready",
            f"Automated PDF performance report generated at:\n{path}",
        )

    def _run_export_task(
        self,
        fn: Callable[[], Any],
        busy_msg: str,
        success_title: str,
        success_msg: str,
    ) -> None:
        if self._worker_busy:
            return
        self._set_busy(True, busy_msg)

        def _worker():
            try:
                fn()
                self._ui_queue.put(("done", success_title))
                self._ui_queue.put(("notify_info", (success_title, success_msg)))
            except Exception as exc:
                self._ui_queue.put(("notify_error", ("Export Failed", str(exc))))

        threading.Thread(target=_worker, daemon=True).start()


def launch_results_screen(results: Sequence[dict[str, Any]] | None = None) -> None:
    """Launch the Results screen in a standalone Tkinter window."""
    if results is None:
        default_json = Path(__file__).resolve().parent / "benchmarks" / "benchmark_runs.json"
        if default_json.exists():
            try:
                payload = json.loads(default_json.read_text(encoding="utf-8"))
                results = payload.get("runs", payload) if isinstance(payload, dict) else payload
            except Exception:
                results = []

    root = tk.Tk()
    root.title("Distributed K-Means — Results & Analytics")
    root.geometry("1180x760")
    screen = ResultsScreen(root, results=results)
    screen.pack(fill=tk.BOTH, expand=True)
    root.mainloop()


if __name__ == "__main__":
    launch_results_screen()
