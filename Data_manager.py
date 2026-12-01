
 import os
import warnings

# Keep BLAS/OpenMP single-threaded so "Sequential" is really one core and the
# multi-core / Dask workers do not oversubscribe the CPU.
# This only works if it runs BEFORE numpy is imported (setdefault keeps any
# value the user already chose).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402


# ----------------------------------------------------------------------------
# Dataset generation / loading
# ----------------------------------------------------------------------------
def generate_synthetic_data(
    n_samples: int,
    n_features: int = 2,
    n_clusters: int = 5,
    seed: int = 42,
    cluster_std: float = 1.2,
) -> np.ndarray:
    """Generates synthetic clustered data of shape (n_samples, n_features)."""
    if n_samples <= 0 or n_features <= 0 or n_clusters <= 0:
        raise ValueError("n_samples, n_features and n_clusters must be positive")

    rng = np.random.default_rng(seed)
    true_centers = rng.uniform(-15.0, 15.0, size=(n_clusters, n_features))

    cluster_assignments = rng.integers(0, n_clusters, size=n_samples)
    noise = rng.normal(0.0, cluster_std, size=(n_samples, n_features))
    data = true_centers[cluster_assignments] + noise

    return np.ascontiguousarray(data, dtype=np.float64)


def load_dataset(file_path: str) -> np.ndarray:
    """Loads a numerical dataset from a .npy or .csv file.

    - CSV with a header row is supported (the header is skipped automatically).
    - Rows containing NaN / Inf are removed and a warning reports how many.
    - Always returns a C-contiguous float64 array of shape (n, d).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".npy":
        data = np.load(file_path)
    elif ext == ".csv":
        try:
            data = np.loadtxt(file_path, delimiter=",", ndmin=2)
        except ValueError:
            # Retry skipping header row if present
            data = np.loadtxt(file_path, delimiter=",", skiprows=1, ndmin=2)
    else:
        raise ValueError("Unsupported file format. Use .csv or .npy")

    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise ValueError(f"Dataset must be 2-D (n_samples, n_features), got {data.ndim}-D")

    data = data.astype(np.float64, copy=False)

    # Remove rows containing NaN or Inf (and tell the user instead of hiding it)
    valid_mask = np.isfinite(data).all(axis=1)
    n_dropped = int((~valid_mask).sum())
    if n_dropped:
        warnings.warn(f"load_dataset: removed {n_dropped} row(s) containing NaN/Inf")
    data = data[valid_mask]

    if len(data) == 0:
        raise ValueError("Dataset is empty after removing invalid rows")

    return np.ascontiguousarray(data, dtype=np.float64)


# ----------------------------------------------------------------------------
# Initial centers (generate once, store, reuse in all three modes)
# ----------------------------------------------------------------------------
def initialize_centers(data: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """Selects k distinct initial centroids (distinct rows by index) from the dataset."""
    if k <= 0 or k > len(data):
        raise ValueError(f"Invalid number of clusters k={k} for dataset size {len(data)}")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(data), size=k, replace=False)
    return np.ascontiguousarray(data[indices].copy(), dtype=np.float64)


def save_centers(centers: np.ndarray, file_path: str) -> None:
    """Stores initial centers (.npy) so every mode can start from the same baseline."""
    np.save(file_path, np.ascontiguousarray(centers, dtype=np.float64))


def load_centers(file_path: str) -> np.ndarray:
    """Loads centers saved with save_centers."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Centers file not found: {file_path}")
    return np.ascontiguousarray(np.load(file_path), dtype=np.float64)


# ----------------------------------------------------------------------------
# Chunking (shared by multi-core and Dask modes)
# ----------------------------------------------------------------------------
def split_into_chunks(data: np.ndarray, chunk_size: int) -> list:
    """Splits data into consecutive chunks of exactly `chunk_size` rows
    (the last chunk may be smaller). Returns views (no copies), in order.

    Every point appears in exactly one chunk, so nothing is lost or duplicated.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
