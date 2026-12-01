import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans

from data_manager import generate_synthetic_data, initialize_centers
from sequential_kmeans import run_sequential_kmeans


def test_against_sklearn():
    data = generate_synthetic_data(n_samples=10_000, n_features=4, n_clusters=5, seed=42)
    init_centers = initialize_centers(data, k=5, seed=42)

    seq_res = run_sequential_kmeans(data, init_centers, max_iter=300, tol=1e-8)

    sk_model = SklearnKMeans(
        n_clusters=5,
        init=init_centers,
        n_init=1,
        max_iter=300,
        tol=1e-8,
        algorithm="lloyd",
    )
    sk_model.fit(data)

    assert np.allclose(seq_res["centers"], sk_model.cluster_centers_, atol=1e-4), (
        "Centers mismatch with scikit-learn!"
    )
    assert np.isclose(seq_res["inertia"], sk_model.inertia_, rtol=1e-4), (
        f"Inertia mismatch: {seq_res['inertia']} vs {sk_model.inertia_}"
    )
    print(
        f"[PASS] Sklearn Match | Iterations: {seq_res['iterations']} "
        f"| Inertia: {seq_res['inertia']:.2f} | Time: {seq_res['total_time']:.4f}s"
    )


def test_non_divisible_chunks():
    # Ensure splitting uneven dataset sizes preserves every single point
    data = generate_synthetic_data(n_samples=10_003, n_features=3, n_clusters=4, seed=7)
    chunk_size = 1_000
    num_chunks = int(np.ceil(len(data) / chunk_size))
    chunks = np.array_split(data, num_chunks)

    reconstructed = np.vstack(chunks)
    assert len(reconstructed) == len(data) and np.array_equal(reconstructed, data), (
        "Data loss or duplication detected during uneven chunk splitting!"
    )
    print(f"[PASS] Non-divisible Chunk Split ({len(data)} points into {num_chunks} chunks)")


def test_large_scale_1m():
    data = generate_synthetic_data(n_samples=1_000_000, n_features=5, n_clusters=8, seed=99)
    init_centers = initialize_centers(data, k=8, seed=99)

    res = run_sequential_kmeans(data, init_centers, max_iter=100, tol=1e-6)
    assert res["centers"].shape == (8, 5)
    assert res["iterations"] > 0
    print(
        f"[PASS] 1M Points Benchmark | Iterations: {res['iterations']} "
        f"| Time: {res['total_time']:.4f}s | Peak RAM: {res['peak_ram_mb']} MB"
    )


if __name__ == "__main__":
    test_against_sklearn()
    test_non_divisible_chunks()
    test_large_scale_1m()