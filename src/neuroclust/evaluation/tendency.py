"""Clustering tendency: is there any cluster structure to find at all?"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def hopkins(X: np.ndarray, sample_frac: float = 0.05, seed: int = 0, n_repeats: int = 5) -> float:
    """Hopkins statistic H in [0, 1].

    Compares nearest-neighbour distances of real points with those of uniformly random
    points in the data's bounding box. H ~ 0.5: no more structure than uniform noise;
    H -> 1: strongly clustered. (Convention: ``H = sum(u) / (sum(u) + sum(w))`` with ``u``
    the distances from random points and ``w`` from real points, both to the data.)
    Averaged over ``n_repeats`` random draws.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    m = max(10, int(sample_frac * n))
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    rng = np.random.default_rng(seed)
    lo, hi = X.min(axis=0), X.max(axis=0)
    values = []
    for _ in range(n_repeats):
        U = rng.uniform(lo, hi, size=(m, d))
        u = nn.kneighbors(U, n_neighbors=1)[0][:, 0]
        idx = rng.choice(n, m, replace=False)
        w = nn.kneighbors(X[idx], n_neighbors=2)[0][:, 1]  # skip the point itself
        values.append((u**d).sum() / ((u**d).sum() + (w**d).sum()))
    return float(np.mean(values))
