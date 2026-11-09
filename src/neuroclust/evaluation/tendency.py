"""Clustering tendency: is there any cluster structure to find at all?"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def hopkins(X: np.ndarray, sample_frac: float = 0.05, seed: int = 0, n_repeats: int = 5) -> float:
    """Hopkins statistic H in [0, 1].

    Compares nearest-neighbour distances of real points with those of uniformly random
    points in the data's bounding box. H ~ 0.5: no more structure than uniform noise;
    H -> 1: strongly clustered. We use the dimension-corrected form
    ``H = sum(u**d) / (sum(u**d) + sum(w**d))``, with ``u`` the nearest-neighbour distances
    from random points and ``w`` from real points, both to the data, and ``d`` the number of
    features. Averaged over ``n_repeats`` random draws.

    **Caveat:** in more than two or three dimensions a single Gaussian blob also scores close
    to 1, so H ~ 1 does not show that there are clusters, only that the data are not
    uniform. Compare with :func:`hopkins_gaussian_null`.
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


def hopkins_gaussian_null(X: np.ndarray, n_sim: int = 5, seed: int = 0, **kwargs) -> float:
    """Hopkins statistic of data simulated from ONE Gaussian with the same mean and covariance.

    Comparing ``hopkins(X)`` with this null tells you whether the data are more clustered
    than one elliptical cloud, which is the question that matters before clustering.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    mean, cov = X.mean(axis=0), np.cov(X, rowvar=False)
    sims = [
        hopkins(rng.multivariate_normal(mean, cov, size=len(X)), seed=seed + i, **kwargs)
        for i in range(n_sim)
    ]
    return float(np.mean(sims))
