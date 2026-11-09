"""Spectral clustering, step by step: neighbour graph, Laplacian eigenvectors, clusters."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import KMeans
from sklearn.neighbors import kneighbors_graph

from ... import style
from .common import toy_data


def spectral_steps(k: int = 4, n_neighbors: int = 10, seed: int = 0) -> plt.Figure:
    """Four panels: the k-nearest-neighbour graph, the eigenvalues of its normalised
    Laplacian, the windows in the spectral embedding (eigenvectors 2 and 3), and the final
    clusters back in the original space.

    Uses the Ng-Jordan-Weiss recipe: symmetric normalised Laplacian, first ``k``
    eigenvectors, rows scaled to unit length, then k-means in that embedding.
    """
    from ...evaluation import match_labels

    X, y, names = toy_data()
    A = kneighbors_graph(X, n_neighbors, include_self=False)
    A = ((A + A.T) > 0).astype(float).toarray()  # symmetric: i~j if either is a neighbour
    L = laplacian(A, normed=True)
    vals, vecs = eigh(L)
    U = vecs[:, :k]
    U_norm = U / np.linalg.norm(U, axis=1, keepdims=True)
    labels = KMeans(k, n_init=10, random_state=seed).fit_predict(U_norm)
    # Colour each cluster like the true state it overlaps most, as on the rest of the page.
    labels = match_labels(y, labels)
    colors = style.cluster_colors(max(k, int(labels.max()) + 1))
    point_colors = [colors[j] for j in labels]

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), gridspec_kw={"width_ratios": [1, 0.8, 1, 1]})

    ax = axes[0]
    i, j = np.nonzero(np.triu(A))
    ax.add_collection(
        LineCollection(
            np.stack([X[i], X[j]], axis=1),
            colors=style.INK["muted"],
            linewidths=0.4,
            alpha=0.6,
            zorder=1,
        )
    )
    ax.scatter(X[:, 0], X[:, 1], s=6, color=style.INK["primary"], lw=0, zorder=2)
    ax.set_title(f"1. Link {n_neighbors} nearest neighbours", fontsize=9.5)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])

    ax = axes[1]
    n_show = 10
    ax.plot(np.arange(1, n_show + 1), vals[:n_show], color=style.INK["muted"], lw=1, zorder=1)
    ax.scatter(
        np.arange(1, n_show + 1),
        vals[:n_show],
        s=28,
        zorder=2,
        c=[style.INK["primary"] if m < k else style.INK["muted"] for m in range(n_show)],
    )
    ax.axvspan(0.5, k + 0.5, color=style.INK["grid"], zorder=0)
    ax.text(
        k / 2 + 0.5,
        vals[n_show - 1] * 0.95,
        f"keep first {k}",
        ha="center",
        va="top",
        fontsize=8.5,
        color=style.INK["secondary"],
    )
    ax.set_xticks(range(1, n_show + 1))
    ax.set_title("2. Laplacian eigenvalues", fontsize=9.5)
    ax.set_xlabel("Eigenvector number")
    ax.set_ylabel("Eigenvalue (a.u.)")

    ax = axes[2]
    ax.scatter(U_norm[:, 1], U_norm[:, 2], s=7, c=point_colors, lw=0, alpha=0.75)
    ax.set_title("3. Cluster in the eigenvector space", fontsize=9.5)
    ax.set_xlabel("Eigenvector 2 (a.u.)")
    ax.set_ylabel("Eigenvector 3 (a.u.)")

    ax = axes[3]
    ax.scatter(X[:, 0], X[:, 1], s=7, c=point_colors, lw=0, alpha=0.8)
    ax.set_title("4. Map clusters back to windows", fontsize=9.5)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])

    fig.tight_layout()
    return fig
