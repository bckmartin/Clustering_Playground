"""Agglomerative hierarchical clustering, step by step, and why the linkage matters."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial import ConvexHull

from ... import style
from .common import toy_data


def _merge_state(Z: np.ndarray, n: int, n_merges: int) -> np.ndarray:
    """Cluster label of each of ``n`` points after the first ``n_merges`` merges of ``Z``."""
    labels = np.arange(n)
    for i in range(n_merges):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        labels[(labels == a) | (labels == b)] = n + i
    return labels


def _draw_groups(ax: plt.Axes, X: np.ndarray, labels: np.ndarray) -> None:
    """Points, with a light outline around every group of two or more points."""
    ink = style.INK
    for lab in np.unique(labels):
        pts = X[labels == lab]
        if len(pts) == 2:
            ax.plot(pts[:, 0], pts[:, 1], color=ink["secondary"], lw=1.0, zorder=2)
        elif len(pts) > 2:
            try:
                hull = pts[ConvexHull(pts).vertices]
            except Exception:  # collinear points: fall back to a line
                ax.plot(pts[:, 0], pts[:, 1], color=ink["secondary"], lw=1.0, zorder=2)
                continue
            ax.fill(
                hull[:, 0], hull[:, 1], color=ink["grid"], ec=ink["secondary"], lw=0.9, zorder=1
            )
    ax.scatter(X[:, 0], X[:, 1], s=16, color=ink["primary"], lw=0, zorder=3)


def _matched_colors(y: np.ndarray, labels: np.ndarray) -> dict[int, str]:
    """Give each cluster the colour of the true state it overlaps most (Hungarian match)."""
    from ...evaluation import match_labels

    matched = match_labels(y, labels)
    cols = style.cluster_colors(max(int(matched.max()) + 1, 4))
    return {int(c): cols[int(m)] for c, m in zip(labels, matched, strict=True)}


def _dendrogram(
    ax: plt.Axes, Z: np.ndarray, labels: np.ndarray, colors: dict[int, str], k: int
) -> None:
    """Dendrogram truncated to its top 40 branches; branches below the cut take the colour
    of their cluster, branches above the cut are grey."""
    n = len(labels)
    members: dict[int, set[int]] = {i: {int(labels[i])} for i in range(n)}
    for i, (a, b) in enumerate(Z[:, :2].astype(int)):
        members[n + i] = members[a] | members[b]

    def link_color(node: int) -> str:
        m = members[node]
        return colors[next(iter(m))] if len(m) == 1 else style.INK["muted"]

    dendrogram(
        Z,
        ax=ax,
        truncate_mode="lastp",
        p=40,
        no_labels=True,
        link_color_func=link_color,
        above_threshold_color=style.INK["muted"],
    )
    cut = 0.5 * (Z[-k, 2] + Z[-k + 1, 2])
    ax.axhline(cut, color=style.INK["primary"], lw=1, ls="--")
    ax.text(
        ax.get_xlim()[1],
        cut,
        f" cut → {k} clusters",
        va="bottom",
        ha="right",
        fontsize=8.5,
        color=style.INK["primary"],
        bbox={"facecolor": style.SURFACE, "edgecolor": "none", "pad": 1},
    )
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_xlabel("Windows (top 40 branches)")
    ax.set_ylabel("Merge distance (a.u.)")


def hierarchical_steps(k: int = 4, n_small: int = 40, seed: int = 1) -> plt.Figure:
    """Two rows. Top: Ward agglomeration on a small subsample (every point starts alone,
    the closest pair merges, repeat). Bottom: Ward and average linkage on all toy windows,
    each as a dendrogram with the cut at ``k`` clusters next to the resulting partition."""
    X, y, names = toy_data()
    rng = np.random.default_rng(seed)
    small = X[rng.choice(len(X), n_small, replace=False)]
    Zs = linkage(small, method="ward")

    fig = plt.figure(figsize=(12, 7.4))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.55, wspace=0.32)

    steps = [
        (0, f"1. {n_small} windows, each alone"),
        (n_small // 2, f"2. After {n_small // 2} merges"),
        (n_small - 8, f"3. After {n_small - 8} merges"),
        (n_small - k, f"4. Stop at {k} clusters"),
    ]
    top = [fig.add_subplot(grid[0, i]) for i in range(4)]
    for ax, (n_merges, title) in zip(top, steps, strict=True):
        _draw_groups(ax, small, _merge_state(Zs, n_small, n_merges))
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(names[0])
        ax.set_xlim(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2)
        ax.set_ylim(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2)
        if ax is not top[0]:
            ax.tick_params(labelleft=False)
    top[0].set_ylabel(names[1])

    bottom = [fig.add_subplot(grid[1, i]) for i in range(4)]
    for j, method in enumerate(("ward", "average")):
        Z = linkage(X, method=method)
        labels = fcluster(Z, k, criterion="maxclust")
        colors = _matched_colors(y, labels)
        dax, sax = bottom[2 * j], bottom[2 * j + 1]
        _dendrogram(dax, Z, labels, colors, k)
        dax.set_title(f"{method.capitalize()} linkage: tree", fontsize=9.5)
        sax.scatter(X[:, 0], X[:, 1], s=7, c=[colors[c] for c in labels], lw=0, alpha=0.8)
        sizes = np.bincount(labels)[1:]
        sax.set_title(f"{method.capitalize()}: {k} clusters", fontsize=9.5)
        sax.text(
            0.02,
            0.02,
            "sizes " + " · ".join(str(s) for s in sorted(sizes, reverse=True)),
            transform=sax.transAxes,
            fontsize=8,
            color=style.INK["secondary"],
        )
        sax.set_xlabel(names[0])
        sax.set_ylabel(names[1])
    return fig
