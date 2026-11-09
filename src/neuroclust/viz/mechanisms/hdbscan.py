"""HDBSCAN, step by step: local density (core distance), then the effect of min_cluster_size."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from sklearn.cluster import HDBSCAN
from sklearn.neighbors import NearestNeighbors

from ... import style
from .common import toy_data


def hdbscan_steps(min_samples: int = 5, sizes: tuple[int, ...] = (10, 20, 40)) -> plt.Figure:
    """Four panels: every window's core distance (how far to its ``min_samples``-th
    neighbour, counting itself: small = dense), then HDBSCAN results for three values of
    ``min_cluster_size``, with noise windows in grey."""
    X, _, names = toy_data()
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    core = nn.kneighbors(X)[0][:, -1]

    fig, axes = plt.subplots(1, 1 + len(sizes), figsize=(13, 3.6), sharex=True, sharey=True)

    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list(
        "density", [style.OKABE_ITO["blue"], style.OKABE_ITO["sky"], style.INK["grid"]]
    )
    order = np.argsort(-core)  # dense points on top
    sc = ax.scatter(
        X[order, 0],
        X[order, 1],
        s=9,
        c=core[order],
        cmap=cmap,
        lw=0,
        vmin=np.percentile(core, 2),
        vmax=np.percentile(core, 98),
    )
    # One dense and one sparse example window, each with its core-distance circle.
    centre = np.abs(X).max(axis=1) < 1.5  # keep the circles away from the plot edges
    dense = int(np.flatnonzero(centre)[np.argmin(core[centre])])
    sparse = int(np.flatnonzero(centre)[np.argmax(core[centre])])
    for idx, word in ((dense, "dense"), (sparse, "sparse")):
        ax.add_patch(
            Circle(X[idx], core[idx], fill=False, ec=style.INK["primary"], lw=1.1, zorder=5)
        )
        ax.scatter(*X[idx], s=14, color=style.INK["primary"], zorder=6)
        ax.annotate(
            word,
            X[idx],
            xytext=(X[idx][0] + core[idx] + 0.1, X[idx][1]),
            fontsize=8.5,
            va="center",
            color=style.INK["primary"],
            zorder=6,
            bbox={"facecolor": style.SURFACE, "edgecolor": "none", "pad": 1, "alpha": 0.85},
        )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    cbar.set_label("Core distance (z-units)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)
    ax.set_title("1. Local density (core distance)", fontsize=9.5)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])

    for step, (ax, size) in enumerate(zip(axes[1:], sizes, strict=True), start=2):
        labels = HDBSCAN(min_cluster_size=size, min_samples=min_samples).fit_predict(X)
        n_found = len(set(labels.tolist()) - {-1})
        colors = style.cluster_colors(max(n_found, 1))
        noise = labels < 0
        ax.scatter(X[noise, 0], X[noise, 1], s=6, color=style.NOISE_COLOR, lw=0, alpha=0.7)
        ax.scatter(X[~noise, 0], X[~noise, 1], s=9, lw=0, c=[colors[j] for j in labels[~noise]])
        ax.set_title(f"{step}. min_cluster_size = {size}", fontsize=9.5)
        ax.text(
            0.98,
            0.98,
            f"{n_found} clusters\n{noise.mean():.0%} noise (grey)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=style.INK["secondary"],
        )
        ax.set_xlabel(names[0])
    ax.set_xlim(X[:, 0].min() - 0.3, X[:, 0].max() + 0.3)
    ax.set_ylim(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3)
    fig.tight_layout()
    return fig
