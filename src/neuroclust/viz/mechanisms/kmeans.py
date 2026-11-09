"""k-means, step by step: initialise, assign, update, repeat."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ... import style
from .common import toy_data


def kmeans_steps(k: int = 4, seed: int = 3) -> plt.Figure:
    """Four panels: random initial centroids, first assignment, first update, convergence."""
    X, _, names = toy_data()
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]
    colors = style.cluster_colors(k)

    def assign(c: np.ndarray) -> np.ndarray:
        return ((X[:, None, :] - c[None]) ** 2).sum(axis=2).argmin(axis=1)

    snapshots = [("1. Pick k random\nstarting centroids", None, centers.copy())]
    labels = assign(centers)
    snapshots.append(("2. Assign each window\nto the nearest centroid", labels, centers.copy()))
    new = np.array([X[labels == j].mean(axis=0) for j in range(k)])
    snapshots.append(
        ("3. Move each centroid to\nthe mean of its windows", labels, new.copy(), centers.copy())
    )
    centers = new
    for _ in range(50):
        labels = assign(centers)
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    snapshots.append(("4. Repeat 2-3 until\nnothing changes", labels, centers.copy()))

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharex=True, sharey=True)
    for ax, snap in zip(axes, snapshots, strict=True):
        title, lab, cen = snap[0], snap[1], snap[2]
        if lab is None:
            ax.scatter(X[:, 0], X[:, 1], s=7, color=style.NOISE_COLOR, lw=0)
        else:
            ax.scatter(X[:, 0], X[:, 1], s=7, c=[colors[j] for j in lab], lw=0, alpha=0.7)
        if len(snap) == 4:  # show how centroids moved
            for a, b in zip(snap[3], cen, strict=True):
                ax.annotate(
                    "",
                    xy=b,
                    xytext=a,
                    arrowprops={"arrowstyle": "->", "color": style.INK["primary"], "lw": 1.2},
                )
        ax.scatter(
            cen[:, 0], cen[:, 1], s=140, marker="X", c=colors, edgecolor="white", lw=1.5, zorder=5
        )
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(names[0])
    axes[0].set_ylabel(names[1])
    fig.tight_layout()
    return fig
