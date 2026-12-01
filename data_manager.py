import os
import numpy as np


def generate_synthetic_data(
    n_samples: int,
    n_features: int = 2,
    n_clusters: int = 5,
    seed: int = 42,
    cluster_std: float = 1.2,
) -> np.ndarray:
    """Generates synthetic clustered data of shape (n_samples, n_features)."""
    rng = np.random.default_rng(seed)
    true_centers = rng.uniform(-15.0, 15.0, size=(n_clusters, n_features))

    cluster_assignments = rng.integers(0, n_clusters, size=n_samples)
    noise = rng.normal(0.0, cluster_std, size=(n_samples, n_features))
    data = true_centers[cluster_assignments] + noise

    return np.ascontiguousarray(data, dtype=np.float64)


def load_dataset(file_path: str) -> np.ndarray:
    """Loads a numerical dataset from a .npy or .csv file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".npy":
        data = np.load(file_path)
    elif ext == ".csv":
        try:
            data = np.loadtxt(file_path, delimiter=",")
        except ValueError:
            # Retry skipping header row if present
            data = np.loadtxt(file_path, delimiter=",", skiprows=1)
    else:
        raise ValueError("Unsupported file format. Use .csv or .npy")

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    # Remove rows containing NaN or Inf
    valid_mask = np.isfinite(data).all(axis=1)
    data = data[valid_mask]

    return np.ascontiguousarray(data, dtype=np.float64)


def initialize_centers(data: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """Selects k distinct initial centroids from the dataset."""
    if k <= 0 or k > len(data):
        raise ValueError(f"Invalid number of clusters k={k} for dataset size {len(data)}")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(data), size=k, replace=False)
    return np.ascontiguousarray(data[indices].copy(), dtype=np.float64)