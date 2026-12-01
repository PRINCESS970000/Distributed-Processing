"""
Shared K-Means kernel used by ALL three execution modes
(Sequential, Multi-core, Dask).

Using the exact same functions everywhere guarantees the modes compute the
same thing; only HOW the chunks are executed differs.

Rules every mode must follow:
  * workers call `partial_sums(chunk, centers)` and return (sums, counts, inertia)
  * the main process adds the partials IN CHUNK ORDER (not completion order),
    because floating-point addition order changes the last digits
  * the main process calls `update_centers(...)`
  * the tolerance is computed once with `scaled_tol(...)` on the full dataset
"""
import numpy as np


def partial_sums(chunk: np.ndarray, centers: np.ndarray):
    """Assign every point of `chunk` to its nearest center.

    Returns (sums[k, d], counts[k], inertia) where
      sums    = sum of the points assigned to each cluster
      counts  = number of points assigned to each cluster
      inertia = sum of squared distances to the assigned center
    """
    k = len(centers)
    chunk_sq = np.einsum("ij,ij->i", chunk, chunk)[:, None]
    centers_sq = np.einsum("ij,ij->i", centers, centers)
    dists_sq = np.maximum(chunk_sq + centers_sq - 2.0 * (chunk @ centers.T), 0.0)

    labels = np.argmin(dists_sq, axis=1)
    counts = np.bincount(labels, minlength=k)

    sums = np.empty_like(centers)
    for j in range(chunk.shape[1]):
        sums[:, j] = np.bincount(labels, weights=chunk[:, j], minlength=k)

    inertia = float(dists_sq[np.arange(len(chunk)), labels].sum())
    return sums, counts, inertia


def update_centers(sums: np.ndarray, counts: np.ndarray, old_centers: np.ndarray) -> np.ndarray:
    """New centers = sums / counts.
    Empty-cluster policy (same in all modes): keep the old center."""
    new_centers = old_centers.copy()
    nonempty = counts > 0
    new_centers[nonempty] = sums[nonempty] / counts[nonempty, None]
    return new_centers


def combine_partials(partials):
    """Adds a list of (sums, counts, inertia) tuples in the order given."""
    sums = partials[0][0].copy()
    counts = partials[0][1].copy()
    inertia = partials[0][2]
    for s, c, i in partials[1:]:
        sums += s
        counts += c
        inertia += i
    return sums, counts, inertia


def scaled_tol(data: np.ndarray, tol: float) -> float:
    """Same convergence scaling as scikit-learn: tol * mean(variance per feature).
    Compute it ONCE on the full dataset and pass the same value to every mode."""
    return float(tol * np.mean(np.var(data, axis=0)))


def center_shift(new_centers: np.ndarray, old_centers: np.ndarray) -> float:
    """Sum of squared center movements (used for the convergence test)."""
    return float(np.sum((new_centers - old_centers) ** 2))
