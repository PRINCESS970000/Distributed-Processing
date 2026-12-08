
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402


# ----------------------------------------------------------------------------
# Assignment algorithms (pure functions, easy to test)
# ----------------------------------------------------------------------------
def contiguous_assignment(n_tasks: int, n_workers: int) -> list:
    """Worker w gets one consecutive block of tasks (what a naive static split does)."""
    blocks = np.array_split(np.arange(n_tasks), n_workers)
    return [b.tolist() for b in blocks]


def round_robin_assignment(n_tasks: int, n_workers: int) -> list:
    """Task i goes to worker i % n_workers."""
    return [list(range(w, n_tasks, n_workers)) for w in range(n_workers)]


def lpt_assignment(costs, n_workers: int) -> list:
    """Longest-Processing-Time-first greedy balancing.

    Sort tasks by cost (descending); give each one to the least-loaded worker.
    Known to be within 4/3 of the optimal makespan.
    Returns a list (per worker) of task ids, kept in ascending id order.
    """
    costs = np.asarray(costs, dtype=np.float64)
    loads = np.zeros(n_workers)
    assignment = [[] for _ in range(n_workers)]
    for tid in np.argsort(-costs, kind="stable"):
        w = int(np.argmin(loads))
        assignment[w].append(int(tid))
        loads[w] += costs[tid]
    return [sorted(a) for a in assignment]


# ----------------------------------------------------------------------------
# Scheduler objects used by multicore_kmeans.py
# ----------------------------------------------------------------------------
class Scheduler:
    name = "base"
    label = "base"
    uses_shared_queue = False  # True => workers pull tasks from one shared queue

    def plan(self, n_chunks, n_workers, chunk_sizes, last_costs):
        """Return list (per worker) of chunk ids, or None for a shared queue."""
        raise NotImplementedError


class StaticScheduler(Scheduler):
    name = "static"

    def __init__(self, strategy: str = "contiguous"):
        if strategy not in ("contiguous", "round_robin"):
            raise ValueError("strategy must be 'contiguous' or 'round_robin'")
        self.strategy = strategy
        self.label = f"Static ({strategy})"

    def plan(self, n_chunks, n_workers, chunk_sizes, last_costs):
        if self.strategy == "contiguous":
            return contiguous_assignment(n_chunks, n_workers)
        return round_robin_assignment(n_chunks, n_workers)


class DynamicScheduler(Scheduler):
    name = "dynamic"
    label = "Dynamic (shared queue)"
    uses_shared_queue = True

    def plan(self, n_chunks, n_workers, chunk_sizes, last_costs):
        return None


class BalancedScheduler(Scheduler):
    name = "balanced"
    label = "Balanced (LPT, adaptive)"

    def plan(self, n_chunks, n_workers, chunk_sizes, last_costs):
        costs = last_costs if last_costs is not None else chunk_sizes
        return lpt_assignment(costs, n_workers)


def make_scheduler(spec) -> Scheduler:
    """Accepts a Scheduler instance or one of:
    'static', 'static_contiguous', 'static_round_robin', 'dynamic', 'balanced'."""
    if isinstance(spec, Scheduler):
        return spec
    spec = str(spec).lower()
    if spec in ("static", "static_contiguous"):
        return StaticScheduler("contiguous")
    if spec == "static_round_robin":
        return StaticScheduler("round_robin")
    if spec == "dynamic":
        return DynamicScheduler()
    if spec == "balanced":
        return BalancedScheduler()
    raise ValueError(f"Unknown scheduler '{spec}'")


# ----------------------------------------------------------------------------
# Load-balance metrics
# ----------------------------------------------------------------------------
def compute_load_metrics(round_stats: list, n_workers: int) -> dict:
    """Quantifies how well the work was spread.

    round_stats: one dict per K-Means iteration:
        {"wall": seconds from dispatch until the last result arrived,
         "busy": [seconds each worker spent computing, length n_workers]}

    Definitions
      idle time of worker w in a round = wall - busy[w]
      utilization       = total busy / (n_workers * total wall)      (1.0 = perfect)
      imbalance_ratio   = mean over rounds of max(busy) / mean(busy) (1.0 = perfect)
      busy_cv           = std/mean of the per-worker busy totals     (0 = perfect)
    """
    if not round_stats:
        return {}
    busy = np.array([r["busy"] for r in round_stats], dtype=np.float64)   # (rounds, W)
    wall = np.array([r["wall"] for r in round_stats], dtype=np.float64)   # (rounds,)

    idle = np.maximum(wall[:, None] - busy, 0.0)
    busy_tot = busy.sum(axis=0)
    idle_tot = idle.sum(axis=0)
    total_wall = float(wall.sum())

    mean_busy_round = busy.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(mean_busy_round > 0, busy.max(axis=1) / mean_busy_round, 1.0)

    return {
        "n_rounds": len(round_stats),
        "parallel_wall_time": total_wall,
        "worker_busy_time": busy_tot.tolist(),
        "worker_idle_time": idle_tot.tolist(),
        "total_idle_time": float(idle_tot.sum()),
        "idle_percent": float(100.0 * idle_tot.sum() / (n_workers * total_wall)) if total_wall > 0 else 0.0,
        "utilization_percent": float(100.0 * busy_tot.sum() / (n_workers * total_wall)) if total_wall > 0 else 0.0,
        "imbalance_ratio": float(ratios.mean()),
        "busy_cv": float(busy_tot.std() / busy_tot.mean()) if busy_tot.mean() > 0 else 0.0,
    }


def format_comparison_table(results: list) -> str:
    """Return a more readable summary of scheduling performance."""
    header = (f"{'Strategy':<26}{'Time(s)':>10}{'Util%':>9}{'Idle%':>9}"
              f"{'Imbal':>9}{'BusyCV':>9}{'Idle(s)':>10}")
    lines = [header, "-" * len(header)]
    for r in results:
        m = r["load_metrics"]
        lines.append(
            f"{r['scheduler']:<26}{r['total_time']:>10.3f}"
            f"{m.get('utilization_percent', 0):>9.1f}"
            f"{m.get('idle_percent', 0):>9.1f}"
            f"{m.get('imbalance_ratio', 0):>9.2f}"
            f"{m.get('busy_cv', 0):>9.2f}"
            f"{m.get('total_idle_time', 0):>10.3f}"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Before / after comparison
# ----------------------------------------------------------------------------
def compare_scheduling_strategies(
    data,
    initial_centers,
    n_workers: int,
    chunk_size: int,
    max_iter: int = 20,
    tol: float = 1e-6,
    cost_multipliers=None,
    strategies=("static_contiguous", "static_round_robin", "dynamic", "balanced"),
    verbose: bool = True,
) -> list:
    """Runs the multi-core engine once per strategy with IDENTICAL data, initial
    centers, chunks and worker count, and returns the list of result dicts.

    The first strategy is the "before" (naive static); the others are "after".
    cost_multipliers: optional per-chunk integer weights that make some chunks
    more expensive (simulates skewed / heterogeneous workloads). Results are not
    changed by it, only the time each task takes.
    """
    from multicore_kmeans import run_multicore_kmeans  # lazy: avoids circular import

    results = []
    for s in strategies:
        res = run_multicore_kmeans(
            data, initial_centers, n_workers=n_workers, chunk_size=chunk_size,
            max_iter=max_iter, tol=tol, scheduler=s, cost_multipliers=cost_multipliers,
        )
        results.append(res)

    if verbose:
        print("\n" + "=" * 100)
        print("SCHEDULING & LOAD-BALANCING COMPARISON")
        print("=" * 100)
        print(f"Dataset: {len(data):,} points | Workers: {n_workers} | Chunk size: {chunk_size:,} | Max iterations: {max_iter}")
        print("\nOVERALL RESULTS (lower time/idle/imbalance is better; higher utilization is better)")
        print(format_comparison_table(results))

        base = results[0]
        bm = base["load_metrics"]
        print("\nBEFORE / AFTER (baseline = first strategy)")
        print(f"Baseline: {base['scheduler']}")
        print(f"  Total idle time : {bm.get('total_idle_time', 0):.3f} s")
        print(f"  Idle percentage : {bm.get('idle_percent', 0):.2f}%")
        print(f"  CPU utilization : {bm.get('utilization_percent', 0):.2f}%")
        print(f"  Imbalance ratio: {bm.get('imbalance_ratio', 0):.3f} (1.00 is ideal)")

        for r in results[1:]:
            m = r["load_metrics"]
            base_idle = bm.get("total_idle_time", 0.0)
            new_idle = m.get("total_idle_time", 0.0)
            idle_saved = base_idle - new_idle
            idle_reduction = (100.0 * idle_saved / base_idle) if base_idle > 0 else 0.0
            util_gain = m.get("utilization_percent", 0.0) - bm.get("utilization_percent", 0.0)
            base_imb = bm.get("imbalance_ratio", 0.0)
            new_imb = m.get("imbalance_ratio", 0.0)
            imbalance_reduction = (100.0 * (base_imb - new_imb) / base_imb) if base_imb > 0 else 0.0
            speedup = base["total_time"] / r["total_time"] if r["total_time"] > 0 else float("nan")
            print(f"\n{r['scheduler']}:")
            print(f"  Idle time saved       : {idle_saved:+.3f} s ({idle_reduction:+.2f}%)")
            print(f"  Idle percentage change: {bm.get('idle_percent', 0):.2f}% -> {m.get('idle_percent', 0):.2f}%")
            print(f"  Utilization change    : {bm.get('utilization_percent', 0):.2f}% -> {m.get('utilization_percent', 0):.2f}% ({util_gain:+.2f} percentage points)")
            print(f"  Imbalance change       : {base_imb:.3f} -> {new_imb:.3f} ({imbalance_reduction:+.2f}% reduction)")
            print(f"  Execution time         : {base['total_time']:.3f} s -> {r['total_time']:.3f} s ({speedup:.2f}x baseline)")

        print("\nWORKER LOAD DISTRIBUTION (busy / idle seconds and task count)")
        for r in results:
            m = r["load_metrics"]
            logs = r.get("task_logs", [])
            task_counts = [0] * r.get("n_workers", n_workers)
            for entry in logs:
                wid_text = str(entry.get("worker_id", "Worker-0"))
                try:
                    wid = int(wid_text.split("-")[-1])
                    if 0 <= wid < len(task_counts):
                        task_counts[wid] += 1
                except (ValueError, IndexError):
                    pass
            print(f"\n{r['scheduler']}:")
            for wid, (busy, idle) in enumerate(zip(m.get("worker_busy_time", []), m.get("worker_idle_time", []))):
                print(f"  Worker-{wid}: busy={busy:.3f}s | idle={idle:.3f}s | completed tasks={task_counts[wid]}")

        ref = results[0]["centers"]
        same = all(np.allclose(r["centers"], ref) for r in results[1:])
        print("\nCORRECTNESS CHECK")
        print(f"  All strategies give the same centroids: {same}")
        print("=" * 100)
    return results


if __name__ == "__main__":
    # Demo: skewed workload (first quarter of the chunks is 6x more expensive).
    from data_manager import generate_synthetic_data, initialize_centers, split_into_chunks

    n, k, w, cs = 200_000, 5, 4, 5_000
    X = generate_synthetic_data(n, n_features=2, n_clusters=k)
    C0 = initialize_centers(X, k)
    n_chunks = len(split_into_chunks(X, cs))
    mult = np.ones(n_chunks, dtype=int)
    mult[: n_chunks // 4] = 6
    compare_scheduling_strategies(X, C0, n_workers=w, chunk_size=cs, max_iter=15,
                                  cost_multipliers=mult)
