"""Figures that compare clustering methods on the same data."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from sklearn.decomposition import PCA

from .. import style
from ..evaluation import confusion, match_labels
from ..synth import STATE_KEYS

UNMATCHED = "#555555"


def label_colors(labels: np.ndarray) -> list[str]:
    """State colour for labels 0..3, dark grey for extra clusters, light grey for noise."""
    out = []
    for k in labels:
        if k < 0:
            out.append(style.NOISE_COLOR)
        elif k < len(STATE_KEYS):
            out.append(style.STATE_COLORS[STATE_KEYS[k]])
        else:
            out.append(UNMATCHED)
    return out


def pca_2d(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """First two principal components (the shared 2-D view used in method galleries)."""
    return PCA(2, random_state=seed).fit_transform(X)


def label_gallery(
    Z: np.ndarray,
    truth: np.ndarray,
    results: dict[str, np.ndarray],
    scores: dict[str, float] | None = None,
    max_points: int = 3000,
    seed: int = 0,
) -> plt.Figure:
    """Grid of 2-D scatter plots: the truth first, then each method's (matched) labels."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Z))[:max_points]
    panels = [("Ground truth", truth)] + [
        (style.METHOD_LABELS.get(k, k), v) for k, v in results.items()
    ]
    keys = [None, *results.keys()]
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10.5, 3.3 * nrow), sharex=True, sharey=True)
    for ax in axes.ravel()[len(panels) :]:
        ax.set_visible(False)
    for ax, (title, lab), key in zip(axes.ravel(), panels, keys, strict=False):
        shown = lab if key is None else match_labels(truth, lab)
        ax.scatter(
            Z[idx, 0], Z[idx, 1], c=label_colors(shown[idx]), s=4, lw=0, alpha=0.7, rasterized=True
        )
        sub = "" if key is None or scores is None else f"   ARI {scores[key]:.2f}"
        ax.set_title(title + sub, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(style.INK["grid"])
    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_SHORT[k]) for k in STATE_KEYS]
    handles += [
        Patch(color=UNMATCHED, label="extra cluster"),
        Patch(color=style.NOISE_COLOR, label="noise (HDBSCAN)"),
    ]
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.supxlabel("Principal component 1", y=0.045, fontsize=9, color=style.INK["secondary"])
    fig.supylabel("Principal component 2", x=0.005, fontsize=9, color=style.INK["secondary"])
    fig.tight_layout(rect=(0.01, 0.06, 1, 1))
    return fig


def confusion_grid(truth: np.ndarray, results: dict[str, np.ndarray]) -> plt.Figure:
    """Row-normalised confusion matrices (true state x matched cluster) for each method.

    Rows sum to 1 over *all* windows of a state, including those labelled noise."""
    n = len(results)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10.5, 2.75 * nrow))
    names = [style.STATE_SHORT[k] for k in STATE_KEYS]
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, (key, lab) in zip(axes.ravel(), results.items(), strict=False):
        M = confusion(truth, lab)
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] >= 0.05:
                    ax.text(
                        j,
                        i,
                        f"{M[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if M[i, j] > 0.55 else style.INK["primary"],
                    )
        ax.set_title(style.METHOD_LABELS.get(key, key), fontsize=9.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if ax in axes[:, 0] else [], fontsize=8)
        n_extra = M.shape[1] - len(names) - int((lab < 0).any())
        cols = names + ["extra"] * n_extra + (["noise"] if (lab < 0).any() else [])
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.supxlabel(
        "Cluster (matched to the most similar true state)", fontsize=9, color=style.INK["secondary"]
    )
    fig.supylabel("True state", fontsize=9, color=style.INK["secondary"])
    fig.tight_layout()
    return fig


def timeline_ribbons(
    meta, truth: np.ndarray, results: dict[str, np.ndarray], patient: str, window_min: int
) -> plt.Figure:
    """One patient's state sequence as coloured ribbons: truth on top, then each method."""
    sel = (meta["patient"] == patient).to_numpy()
    t0 = meta.loc[sel, "t_start_s"].to_numpy() / 3600
    w = window_min / 60
    rows = [("Ground truth", truth[sel])] + [
        (style.METHOD_LABELS.get(k, k), match_labels(truth, v)[sel]) for k, v in results.items()
    ]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1.2))
    for i, (_, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.broken_barh([(t, w) for t in t0], (y - 0.38, 0.76), facecolors=label_colors(lab), lw=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9)
    ax.set_xlabel("Time since monitoring start (h)")
    ax.set_xlim(0, t0.max() + w)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axhline(len(rows) - 1.5, color=style.INK["muted"], lw=0.8)
    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_SHORT[k]) for k in STATE_KEYS]
    ax.legend(handles=handles, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_title(f"Synthetic patient {patient}: the same hours through different methods", pad=26)
    fig.tight_layout()
    return fig


def metric_dots(table, metrics: list[tuple[str, str, bool]]) -> plt.Figure:
    """Dot plot of several metrics per method (one panel per metric, methods sorted by ARI).

    ``metrics`` is a list of ``(column, title, higher_is_better)``.
    """
    order = table.sort_values("ari")["method"].tolist()
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics) + 1.5, 3.6), sharey=True)
    y = np.arange(len(order))
    for ax, (col, title, better_high) in zip(axes, metrics, strict=True):
        vals = table.set_index("method").loc[order, col].to_numpy()
        for yi, key, v in zip(y, order, vals, strict=True):
            ax.plot([0 if better_high else v, v], [yi, yi], color=style.INK["grid"], lw=2, zorder=1)
            ax.scatter(
                v,
                yi,
                s=110 if key == "hmm" else 60,
                color=style.METHOD_COLORS[key],
                marker=style.METHOD_MARKERS[key],
                zorder=2,
                edgecolor="white",
                lw=0.8,
            )
            ax.text(
                v, yi + 0.32, f"{v:.2f}", ha="center", fontsize=7.5, color=style.INK["secondary"]
            )
        ax.set_title(title + ("" if better_high else " (lower = better)"), fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(order) - 0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([style.METHOD_LABELS[k] for k in order])
    fig.tight_layout()
    return fig
