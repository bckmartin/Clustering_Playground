"""Self-organising map, step by step: the prototype grid unfolds over the data, then the
prototypes (not the windows) are grouped into k clusters."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from minisom import MiniSom
from scipy.cluster.hierarchy import fcluster, linkage

from ... import style
from .common import toy_data


def _train_snapshots(
    X: np.ndarray, grid: int, steps: tuple[int, ...], seed: int
) -> list[np.ndarray]:
    """Train a SOM one window at a time and keep a copy of the prototypes at ``steps``."""
    som = MiniSom(grid, grid, X.shape[1], sigma=2.0, learning_rate=0.5, random_seed=seed)
    som.random_weights_init(X)  # prototypes start on random windows: a tangled grid
    rng = np.random.default_rng(seed)
    order = rng.integers(0, len(X), size=max(steps))
    snaps = {0: som.get_weights().copy()}
    for t, i in enumerate(order, start=1):
        som.update(X[i], som.winner(X[i]), t - 1, max(steps))
        if t in steps:
            snaps[t] = som.get_weights().copy()
    return [snaps[s] for s in steps]


def _draw_mesh(ax: plt.Axes, W: np.ndarray, node_colors: list[str] | None = None) -> None:
    """Draw prototypes as nodes, joined to their grid neighbours (rows and columns)."""
    g = W.shape[0]
    for i in range(g):
        ax.plot(W[i, :, 0], W[i, :, 1], color=style.INK["primary"], lw=0.8, alpha=0.8, zorder=3)
        ax.plot(W[:, i, 0], W[:, i, 1], color=style.INK["primary"], lw=0.8, alpha=0.8, zorder=3)
    flat = W.reshape(-1, 2)
    cols = node_colors or [style.INK["primary"]] * len(flat)
    ax.scatter(flat[:, 0], flat[:, 1], s=22, c=cols, edgecolor="white", lw=0.7, zorder=4)


def som_training(
    grid: int = 8, steps: tuple[int, ...] = (0, 150, 1000, 6000), seed: int = 1
) -> plt.Figure:
    """Four panels: the prototype grid at several training steps, drawn over the windows."""
    X, _, names = toy_data()
    snaps = _train_snapshots(X, grid, tuple(sorted(set(steps) | {0})), seed)
    titles = [
        "1. Start: prototypes sit on\nrandom windows (tangled grid)",
        f"2. After {steps[1]:,} updates:\nneighbours pulled together",
        f"3. After {steps[2]:,} updates:\nthe grid unfolds",
        f"4. After {steps[3]:,} updates:\nit covers the data",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.7), sharex=True, sharey=True)
    for ax, W, title in zip(axes, snaps, titles, strict=True):
        ax.scatter(X[:, 0], X[:, 1], s=6, color=style.NOISE_COLOR, lw=0, alpha=0.8)
        _draw_mesh(ax, W)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(names[0])
    axes[0].set_ylabel(names[1])
    fig.tight_layout()
    return fig


def som_two_stage(k: int = 4, grid: int = 8, seed: int = 1) -> plt.Figure:
    """Three panels: Ward groups of the trained prototypes in data space, the same groups
    on the 2-D map, and the windows coloured by the group of their best-matching node."""
    X, _, names = toy_data()
    W = _train_snapshots(X, grid, (6000,), seed)[0]
    flat = W.reshape(-1, 2)
    node_lab = fcluster(linkage(flat, method="ward"), k, criterion="maxclust") - 1
    colors = style.cluster_colors(k)
    node_cols = [colors[j] for j in node_lab]
    bmu = ((X[:, None, :] - flat[None]) ** 2).sum(axis=2).argmin(axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 0.8, 1]})
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=6, color=style.NOISE_COLOR, lw=0, alpha=0.6)
    _draw_mesh(ax, W, node_cols)
    ax.set_title(f"1. Group the {grid * grid} prototypes (Ward)", fontsize=9.5)
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])

    ax = axes[1]
    grid_rgb = np.array([[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] for c in node_cols])
    ax.imshow(grid_rgb.reshape(grid, grid, 3), origin="lower")
    for b in np.arange(grid - 1) + 0.5:  # thin white lines show the individual map nodes
        ax.axvline(b, color="white", lw=0.8)
        ax.axhline(b, color="white", lw=0.8)
    ax.set_title("2. The same groups on the map", fontsize=9.5)
    ax.set_xlabel("Map column")
    ax.set_ylabel("Map row")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)

    ax = axes[2]
    ax.scatter(X[:, 0], X[:, 1], s=8, c=[node_cols[b] for b in bmu], lw=0, alpha=0.75)
    ax.set_title("3. Each window takes its node's group", fontsize=9.5)
    ax.set_xlabel(names[0])
    ax.sharex(axes[0])
    ax.sharey(axes[0])
    fig.tight_layout()
    return fig


def _hex_rgb(c: str) -> np.ndarray:
    return np.array([int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def _group_borders(ax: plt.Axes, node_lab: np.ndarray) -> None:
    """Thick lines between neighbouring map nodes that belong to different SOM clusters."""
    g = node_lab.shape[0]
    for i in range(g):
        for j in range(g):
            if i + 1 < g and node_lab[i, j] != node_lab[i + 1, j]:
                ax.plot([i + 0.5, i + 0.5], [j - 0.5, j + 0.5], color=style.INK["primary"], lw=2.2)
            if j + 1 < g and node_lab[i, j] != node_lab[i, j + 1]:
                ax.plot([i - 0.5, i + 0.5], [j + 0.5, j + 0.5], color=style.INK["primary"], lw=2.2)


def som_maps(
    u_matrix: np.ndarray,
    node_labels: np.ndarray,
    bmu: np.ndarray,
    truth: np.ndarray,
    state_keys: tuple[str, ...],
) -> plt.Figure:
    """U-matrix and majority-true-state map of a trained SOM, with SOM-cluster borders.

    ``u_matrix`` is ``(g, g)``; ``node_labels`` the Ward cluster of each of the ``g * g``
    nodes (MiniSom order, node ``i * g + j`` is map cell ``(i, j)``); ``bmu`` the
    best-matching node of every window; ``truth`` its true state. In the right panel the
    colour is the most common true state of a node's windows and its strength is that
    state's share (pale = mixed node); empty nodes are left blank.
    """
    g = u_matrix.shape[0]
    lab = node_labels.reshape(g, g)
    n_states = len(state_keys)
    counts = np.zeros((g * g, n_states))
    np.add.at(counts, (bmu, truth), 1)
    hits = counts.sum(axis=1)
    major = counts.argmax(axis=1)
    share = np.where(hits > 0, counts.max(axis=1) / np.maximum(hits, 1), 0)
    rgb = np.ones((g * g, 3))
    for n in range(g * g):
        if hits[n] > 0:
            col = _hex_rgb(style.STATE_COLORS[state_keys[major[n]]])
            a = 0.25 + 0.75 * (share[n] - 1 / n_states) / (1 - 1 / n_states)
            rgb[n] = 1 - a * (1 - col)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    im = axes[0].imshow(u_matrix.T, cmap="Greys", origin="lower")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cb.set_label("Distance to neighbouring prototypes\n(relative; dark = border)", fontsize=8.5)
    cb.outline.set_visible(False)
    axes[0].set_title("U-matrix: where the map stretches")
    # imshow(...T) puts node (i, j) at x = i, y = j, matching _group_borders.
    axes[1].imshow(rgb.reshape(g, g, 3).transpose(1, 0, 2), origin="lower")
    for n in np.flatnonzero(hits == 0):
        axes[1].text(n // g, n % g, "·", ha="center", va="center", color=style.INK["muted"])
    axes[1].set_title("Most common true state per node")
    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_SHORT[k]) for k in state_keys]
    handles.append(
        plt.Line2D([], [], color=style.INK["primary"], lw=2.2, label="SOM cluster border")
    )
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8.5)
    for ax in axes:
        _group_borders(ax, lab)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Map column")
        ax.set_ylabel("Map row")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    return fig
