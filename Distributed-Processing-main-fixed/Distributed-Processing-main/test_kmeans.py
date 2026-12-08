"""
Run with:  pytest test_kmeans.py -v
(or: python test_kmeans.py)

To plug in the other modes, add them to MODES at the bottom of the
"mode registry" section. Every function must have the same signature as
run_sequential_kmeans(data, init_centers, max_iter=, tol=, ...) and return the
standard result dict.
"""
import threading

import numpy as np
import pytest

from data_manager import (
    generate_synthetic_data,
    initialize_centers,
    load_dataset,
    save_centers,
    load_centers,
    split_into_chunks,
)
from kmeans_core import partial_sums, update_centers, combine_partials, scaled_tol, center_shift
from sequential_kmeans import run_sequential_kmeans
from multicore_kmeans import run_multicore_kmeans

try:
    from dask_kmeans import run_dask_kmeans
except ImportError:
    run_dask_kmeans = None

sklearn_cluster = pytest.importorskip("sklearn.cluster")
SklearnKMeans = sklearn_cluster.KMeans


# ----------------------------------------------------------------------------
# Mode registry  (teammates: add multicore / dask here)
# ----------------------------------------------------------------------------
MODES = {
    "sequential": run_sequential_kmeans,
    "multicore": run_multicore_kmeans,
}
if run_dask_kmeans is not None:
    MODES["dask"] = run_dask_kmeans


def run_chunked_reference(data, init_centers, chunk_size, max_iter=300, tol=1e-6):
    """Single-process emulation of the multi-core/Dask algorithm:
    split into chunks -> partial sums per chunk -> combine IN CHUNK ORDER -> update.
    Lets us verify the chunking logic (uneven chunks, tiny chunks, chunk > n)
    before the real parallel modes exist."""
    chunks = split_into_chunks(data, chunk_size)
    tol_abs = scaled_tol(data, tol)
    centers = init_centers.copy()
    iterations = 0
    for it in range(1, max_iter + 1):
        partials = [partial_sums(c, centers) for c in chunks]
        sums, counts, _ = combine_partials(partials)
        assert counts.sum() == len(data), "point lost or counted twice"
        new_centers = update_centers(sums, counts, centers)
        iterations = it
        shift = center_shift(new_centers, centers)
        centers = new_centers
        if shift <= tol_abs:
            break
    inertia = combine_partials([partial_sums(c, centers) for c in chunks])[2]
    return {"centers": centers, "iterations": iterations, "inertia": inertia}


# ----------------------------------------------------------------------------
# 1. Correctness vs scikit-learn
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n,d,k,seed", [(10_000, 4, 5, 42), (100_000, 3, 8, 1)])
def test_against_sklearn_strict(n, d, k, seed):
    """tol=0 on both sides -> both stop when assignments stop changing."""
    data = generate_synthetic_data(n, n_features=d, n_clusters=k, seed=seed)
    init = initialize_centers(data, k=k, seed=seed)

    res = run_sequential_kmeans(data, init, max_iter=300, tol=0)
    sk = SklearnKMeans(n_clusters=k, init=init, n_init=1, max_iter=300, tol=0,
                       algorithm="lloyd").fit(data)

    assert np.allclose(res["centers"], sk.cluster_centers_, atol=1e-6), "centers mismatch"
    assert np.isclose(res["inertia"], sk.inertia_, rtol=1e-6), "inertia mismatch"
    assert res["iterations"] == sk.n_iter_, f"iterations {res['iterations']} vs {sk.n_iter_}"


def test_against_sklearn_scaled_tol():
    """Default relative tolerance behaves like sklearn's tol."""
    data = generate_synthetic_data(10_000, n_features=4, n_clusters=5, seed=42)
    init = initialize_centers(data, k=5, seed=42)

    res = run_sequential_kmeans(data, init, max_iter=300, tol=1e-4)
    sk = SklearnKMeans(n_clusters=5, init=init, n_init=1, max_iter=300, tol=1e-4,
                       algorithm="lloyd").fit(data)

    assert np.allclose(res["centers"], sk.cluster_centers_, atol=1e-4)
    assert np.isclose(res["inertia"], sk.inertia_, rtol=1e-4)
    assert abs(res["iterations"] - sk.n_iter_) <= 1


# ----------------------------------------------------------------------------
# 2. Chunking: uneven sizes, nothing lost / duplicated, same result as sequential
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n,chunk", [(10_003, 1_000), (10_000, 3_333), (1_000, 7), (50, 100_000)])
def test_split_into_chunks_no_loss(n, chunk):
    data = generate_synthetic_data(n, n_features=3, n_clusters=4, seed=7)
    chunks = split_into_chunks(data, chunk)
    assert sum(len(c) for c in chunks) == n
    assert np.array_equal(np.vstack(chunks), data)
    assert all(len(c) == chunk for c in chunks[:-1])          # chunk size is respected
    assert 0 < len(chunks[-1]) <= chunk
    assert len(chunks) == int(np.ceil(n / chunk))


def test_split_invalid_chunk_size():
    data = generate_synthetic_data(10)
    for bad in (0, -5):
        with pytest.raises(ValueError):
            split_into_chunks(data, bad)


@pytest.mark.parametrize("chunk", [1_000, 4_999, 50_000, 1_000_000])
def test_chunked_equals_sequential(chunk):
    """Uneven chunks (and a chunk bigger than the data) give the same centers/iterations."""
    data = generate_synthetic_data(10_003, n_features=3, n_clusters=4, seed=7)
    init = initialize_centers(data, k=4, seed=7)

    seq = run_sequential_kmeans(data, init, tol=1e-6)
    ref = run_chunked_reference(data, init, chunk, tol=1e-6)

    assert ref["iterations"] == seq["iterations"]
    assert np.allclose(ref["centers"], seq["centers"], atol=1e-8)
    assert np.isclose(ref["inertia"], seq["inertia"], rtol=1e-9)


def test_more_workers_than_chunks_scenario():
    """tiny dataset -> 1 chunk, so 8 workers would have only 1 task. Result must still be right."""
    data = generate_synthetic_data(100, n_features=2, n_clusters=3, seed=3)
    init = initialize_centers(data, k=3, seed=3)
    chunks = split_into_chunks(data, 1_000)
    assert len(chunks) == 1 < 8
    seq = run_sequential_kmeans(data, init)
    ref = run_chunked_reference(data, init, 1_000)
    assert np.allclose(seq["centers"], ref["centers"])


def test_partial_sums_counts_add_up():
    data = generate_synthetic_data(5_001, n_features=3, n_clusters=4, seed=5)
    init = initialize_centers(data, k=4, seed=5)
    parts = [partial_sums(c, init) for c in split_into_chunks(data, 777)]
    sums, counts, _ = combine_partials(parts)
    assert counts.sum() == len(data)
    assert np.allclose(sums.sum(axis=0), data.sum(axis=0))


# ----------------------------------------------------------------------------
# 3. All registered modes vs sequential, on 10K / 100K / 1M
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n", [10_000, 100_000, 1_000_000])
@pytest.mark.parametrize("mode", list(MODES))
def test_mode_matches_sequential_and_boundary_sizes(mode, n):
    data = generate_synthetic_data(n, n_features=5, n_clusters=8, seed=99)
    init = initialize_centers(data, k=8, seed=99)

    seq = run_sequential_kmeans(data, init, max_iter=100, tol=1e-6)
    res = MODES[mode](data, init, max_iter=100, tol=1e-6)

    assert res["centers"].shape == (8, 5)
    assert res["iterations"] > 0
    assert res["iterations"] == seq["iterations"]
    assert np.allclose(res["centers"], seq["centers"], atol=1e-6)
    assert np.isclose(res["inertia"], seq["inertia"], rtol=1e-6)
    print(f"[{mode}] n={n:,} iters={res['iterations']} time={res['total_time']:.3f}s "
          f"RAM={res['peak_ram_mb']}MB")


# ----------------------------------------------------------------------------
# 4. Sequential engine behaviour / edge cases
# ----------------------------------------------------------------------------
def test_result_dict_has_required_keys():
    data = generate_synthetic_data(1_000, seed=1)
    res = run_sequential_kmeans(data, initialize_centers(data, 3))
    for key in ("mode", "centers", "inertia", "iterations", "converged", "stopped",
                "total_time", "cpu_percent", "peak_ram_mb", "n_workers", "chunk_size",
                "completed_tasks", "failed_tasks", "task_logs"):
        assert key in res, key
    assert res["converged"] and not res["stopped"]
    assert res["completed_tasks"] == res["iterations"] == len(res["task_logs"])


def test_stop_event_stops_and_flags():
    data = generate_synthetic_data(5_000, seed=1)
    init = initialize_centers(data, 4)
    ev = threading.Event()
    ev.set()
    res = run_sequential_kmeans(data, init, stop_event=ev)
    assert res["stopped"] and not res["converged"]
    assert res["iterations"] == 0


def test_progress_callback_called():
    data = generate_synthetic_data(2_000, seed=1)
    calls = []
    res = run_sequential_kmeans(data, initialize_centers(data, 3),
                                progress_callback=lambda i, m: calls.append((i, m)))
    assert len(calls) == res["iterations"]


def test_does_not_modify_inputs():
    data = generate_synthetic_data(2_000, seed=1)
    init = initialize_centers(data, 3)
    data_copy, init_copy = data.copy(), init.copy()
    run_sequential_kmeans(data, init)
    assert np.array_equal(data, data_copy) and np.array_equal(init, init_copy)


def test_k_equals_one():
    data = generate_synthetic_data(1_000, seed=2)
    res = run_sequential_kmeans(data, initialize_centers(data, 1))
    assert np.allclose(res["centers"][0], data.mean(axis=0))


def test_k_equals_n():
    data = generate_synthetic_data(10, seed=2)
    res = run_sequential_kmeans(data, initialize_centers(data, 10), tol=0)
    assert res["inertia"] < 1e-9


def test_empty_cluster_keeps_old_center():
    data = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1]])
    init = np.array([[0.05, 0.05], [100.0, 100.0]])   # 2nd center never gets points
    res = run_sequential_kmeans(data, init)
    assert np.allclose(res["centers"][1], [100.0, 100.0])


# ----------------------------------------------------------------------------
# 5. Data manager
# ----------------------------------------------------------------------------
def test_generate_is_deterministic_and_shaped():
    a = generate_synthetic_data(1_000, n_features=4, seed=5)
    b = generate_synthetic_data(1_000, n_features=4, seed=5)
    c = generate_synthetic_data(1_000, n_features=4, seed=6)
    assert a.shape == (1_000, 4) and a.dtype == np.float64 and a.flags["C_CONTIGUOUS"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_generate_invalid_args():
    with pytest.raises(ValueError):
        generate_synthetic_data(0)


def test_initial_centers_same_for_all_modes_and_saved(tmp_path):
    data = generate_synthetic_data(5_000, seed=1)
    c1 = initialize_centers(data, 5, seed=11)
    c2 = initialize_centers(data, 5, seed=11)
    assert np.array_equal(c1, c2)
    p = tmp_path / "centers.npy"
    save_centers(c1, str(p))
    assert np.array_equal(load_centers(str(p)), c1)
    with pytest.raises(FileNotFoundError):
        load_centers(str(tmp_path / "missing.npy"))


@pytest.mark.parametrize("k", [0, -1, 11])
def test_initialize_centers_invalid_k(k):
    data = generate_synthetic_data(10)
    with pytest.raises(ValueError):
        initialize_centers(data, k)


def test_load_csv_with_and_without_header(tmp_path):
    plain = tmp_path / "plain.csv"
    plain.write_text("1,2\n3,4\n5,6\n")
    assert load_dataset(str(plain)).shape == (3, 2)

    header = tmp_path / "header.csv"
    header.write_text("x,y\n1,2\n3,4\n")
    d = load_dataset(str(header))
    assert d.shape == (2, 2) and d[0, 0] == 1.0


def test_load_csv_single_row_and_single_column(tmp_path):
    row = tmp_path / "row.csv"
    row.write_text("1,2,3\n")
    assert load_dataset(str(row)).shape == (1, 3)

    col = tmp_path / "col.csv"
    col.write_text("1\n2\n3\n")
    assert load_dataset(str(col)).shape == (3, 1)


def test_load_npy_and_1d(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.arange(10, dtype=np.float32))
    d = load_dataset(str(p))
    assert d.shape == (10, 1) and d.dtype == np.float64


def test_load_removes_nan_inf_with_warning(tmp_path):
    p = tmp_path / "bad.npy"
    np.save(p, np.array([[1.0, 2.0], [np.nan, 1.0], [np.inf, 0.0], [3.0, 4.0]]))
    with pytest.warns(UserWarning, match="removed 2"):
        d = load_dataset(str(p))
    assert d.shape == (2, 2)


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(str(tmp_path / "nope.csv"))
    bad = tmp_path / "x.txt"
    bad.write_text("1,2")
    with pytest.raises(ValueError):
        load_dataset(str(bad))
    allnan = tmp_path / "nan.npy"
    np.save(allnan, np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        with pytest.warns(UserWarning):
            load_dataset(str(allnan))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
