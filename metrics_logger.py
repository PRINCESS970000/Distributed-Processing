import csv
import numpy as np


def timeline_rows(result):
    """worker_id, task_id, start_time, end_time, duration for every task."""
    return [{
        "worker_id": t["worker_id"],
        "task_id": t["task_id"],
        "start_time": t["start"],
        "end_time": t["end"],
        "duration": t["end"] - t["start"],
    } for t in result.get("task_logs", [])]


def save_timeline_csv(result, path):
    rows = timeline_rows(result)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def speedup(t1, tn):
    return t1 / tn if tn > 0 else float("nan")


def efficiency(t1, tn, n):
    return speedup(t1, tn) / n if n > 0 else float("nan")


def summarize_runs(runs):
    """Average over repeated runs of the same configuration."""
    r0 = runs[0]
    times = [r["total_time"] for r in runs]
    durations = [t["duration"] for r in runs for t in timeline_rows(r)]
    return {
        "mode": r0["mode"],
        "n_workers": r0["n_workers"],
        "avg_time": float(np.mean(times)),
        "std_time": float(np.std(times)),
        "avg_task_time": float(np.mean(durations)) if durations else 0.0,
        "avg_cpu_percent": float(np.mean([r["cpu_percent"] for r in runs])),
        "peak_ram_mb": float(max(r["peak_ram_mb"] for r in runs)),
        "avg_iterations": float(np.mean([r["iterations"] for r in runs])),
        "completed_tasks": int(np.mean([r["completed_tasks"] for r in runs])),
        "failed_tasks": int(np.mean([r["failed_tasks"] for r in runs])),
    }


def plot_timeline(result, ax=None, title="Worker Timeline"):
    import matplotlib.pyplot as plt
    rows = timeline_rows(result)
    workers = sorted({r["worker_id"] for r in rows})
    idx = {w: i for i, w in enumerate(workers)}
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3 + 0.3 * len(workers)))
    for r in rows:
        ax.barh(idx[r["worker_id"]], r["duration"], left=r["start_time"], height=0.6)
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(workers)
    ax.set_xlabel("Time (s)")
    ax.set_title(title)
    return ax


def plot_cpu_ram(result, title="CPU & RAM over time"):
    import matplotlib.pyplot as plt
    s = result["monitor_samples"]
    t = [x["t"] for x in s]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    ax[0].plot(t, [x["cpu"] for x in s]); ax[0].set_title("CPU %"); ax[0].set_xlabel("s")
    ax[1].plot(t, [x["ram_mb"] for x in s]); ax[1].set_title("RAM (MB)"); ax[1].set_xlabel("s")
    fig.suptitle(title)
    return fig