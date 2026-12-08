import os
import threading
import time
try:
    import psutil
except ImportError:
    psutil = None


class SystemMonitor:
    """Background thread: samples CPU % and RAM (MB), tracks task counters."""

    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self.active_workers = 0
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.rescheduled_tasks = 0
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._lock = threading.Lock()

    def _ram_mb(self):
        if psutil is None:
            return 0.0
        me = psutil.Process(os.getpid())
        total = me.memory_info().rss
        for c in me.children(recursive=True):
            try:
                total += c.memory_info().rss
            except psutil.Error:
                pass
        return total / (1024 * 1024)

    def _loop(self):
        if psutil is not None:
            psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            time.sleep(self.interval)
            cpu_val = psutil.cpu_percent(interval=None) if psutil is not None else 0.0
            s = {"t": time.perf_counter() - self._t0,
                 "cpu": cpu_val,
                 "ram_mb": self._ram_mb()}
            with self._lock:
                self.samples.append(s)

    def start(self):
        self._stop.clear()
        self.samples = []
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def update(self, active_workers=None, completed=None, failed=None, rescheduled=None):
        with self._lock:
            if active_workers is not None: self.active_workers = active_workers
            if completed is not None: self.completed_tasks = completed
            if failed is not None: self.failed_tasks = failed
            if rescheduled is not None: self.rescheduled_tasks = rescheduled

    def snapshot(self):
        with self._lock:
            last = self.samples[-1] if self.samples else {"cpu": 0.0, "ram_mb": 0.0}
            return {
                "elapsed_s": round(time.perf_counter() - self._t0, 3) if self._t0 else 0.0,
                "cpu_percent": last["cpu"],
                "ram_mb": round(last["ram_mb"], 1),
                "peak_ram_mb": round(max((s["ram_mb"] for s in self.samples), default=0.0), 1),
                "active_workers": self.active_workers,
                "completed_tasks": self.completed_tasks,
                "failed_tasks": self.failed_tasks,
                "rescheduled_tasks": self.rescheduled_tasks,
            }

    def latest_sample(self):
        with self._lock:
            return dict(self.samples[-1]) if self.samples else None


def run_monitored(fn, *args, interval=0.5, **kwargs):
    """Runs any engine (sequential / multicore / dask) under the monitor.
    Adds result['monitor'] (final snapshot) and result['monitor_samples'] (CPU/RAM curve)."""
    mon = SystemMonitor(interval=interval)
    mon.start()
    try:
        result = fn(*args, **kwargs)
    finally:
        mon.stop()
    resched = sum(1 for e in result.get("fault_events", [])
                  if e.get("event_type") == "TASK_RESCHEDULED")
    mon.update(active_workers=result.get("final_n_workers", result["n_workers"]),
               completed=result["completed_tasks"],
               failed=result["failed_tasks"],
               rescheduled=resched)
    result["monitor"] = mon.snapshot()
    result["monitor_samples"] = list(mon.samples)
    return result