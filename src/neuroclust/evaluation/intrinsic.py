"""Intrinsic metrics: judge a clustering from the data alone (no ground truth).

In real studies these are all one has. Comparing them to the extrinsic metrics shows how
far "internally good" and "actually right" can diverge.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def _valid(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    keep = labels >= 0  # ignore HDBSCAN noise
    if len(np.unique(labels[keep])) < 2:
        return None
    return X[keep], labels[keep]


def silhouette(X: np.ndarray, labels: np.ndarray, max_samples: int = 3000, seed: int = 0) -> float:
    """Mean silhouette in [-1, 1]: how much closer points are to their own cluster than
    to the next one. Computed on a random subsample for speed."""
    v = _valid(X, labels)
    if v is None:
        return float("nan")
    X, labels = v
    if len(X) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), max_samples, replace=False)
        # Make sure every cluster is represented, even a tiny one.
        firsts = [np.flatnonzero(labels == k)[0] for k in np.unique(labels)]
        idx = np.unique(np.r_[idx, firsts])
        X, labels = X[idx], labels[idx]
    if len(np.unique(labels)) >= len(labels):
        return float("nan")
    return float(silhouette_score(X, labels))


def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """Between- to within-cluster dispersion ratio (higher = better separated)."""
    v = _valid(X, labels)
    return float("nan") if v is None else float(calinski_harabasz_score(*v))


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Average similarity of each cluster to its most similar one (lower = better)."""
    v = _valid(X, labels)
    return float("nan") if v is None else float(davies_bouldin_score(*v))
