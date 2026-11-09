"""Trajectory clustering, step by step: a GBTM-like mixture of polynomial curves fitted by
EM, and how dynamic time warping (DTW) matches curves differently from Euclidean distance."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

from ... import style

# Toy group curves (ICP in mmHg over 48 h): improving, stable, deteriorating.
_TOY_CURVES = {
    "improving": lambda t: 22 - 9 * t + 2 * t**2,
    "stable": lambda t: 15 + 0 * t,
    "deteriorating": lambda t: 13 + 3 * t + 5 * t**2,
}


def toy_trajectories(
    n_per_group: int = 15, n_times: int = 16, noise: float = 4.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Toy patient curves around three quadratic group curves (no patient offsets).

    Returns ``(hours, Y, group)`` with ``Y`` of shape ``(3 * n_per_group, n_times)``:
    3-hourly ICP (mmHg) over 48 h.
    """
    rng = np.random.default_rng(seed)
    hours = np.linspace(0, 48, n_times)
    t = hours / 48
    rows, group = [], []
    for g, f in enumerate(_TOY_CURVES.values()):
        rows.append(f(t)[None] + rng.normal(0, noise, (n_per_group, n_times)))
        group += [g] * n_per_group
    return hours, np.vstack(rows), np.array(group)


def _basis(n_times: int, degree: int = 2) -> np.ndarray:
    return np.vander(np.linspace(-1, 1, n_times), degree + 1, increasing=True)


def _em(Y: np.ndarray, R: np.ndarray, B: np.ndarray, n_iter: int):
    """``n_iter`` EM iterations of a mixture of polynomial curves, starting from
    responsibilities ``R``. Same updates as :class:`neuroclust.methods.GBTMMethod`."""
    n, T = Y.shape
    proj = np.linalg.pinv(B)
    for _ in range(n_iter):
        nk = R.sum(axis=0) + 1e-10
        w = nk / n
        coef = ((R.T @ Y) / nk[:, None]) @ proj.T  # M-step: weighted mean curve -> polynomial
        mu = coef @ B.T
        resid2 = ((Y[:, None, :] - mu[None]) ** 2).sum(axis=2)
        var = np.maximum((R * resid2).sum(axis=0) / (T * nk), 1e-6)
        L = np.log(w)[None] - 0.5 * T * np.log(2 * np.pi * var)[None] - 0.5 * resid2 / var[None]
        R = np.exp(L - logsumexp(L, axis=1, keepdims=True))  # E-step: posterior membership
    return R, mu


def gbtm_em(k: int = 3, iterations: tuple[int, ...] = (1, 3, 30), seed: int = 2) -> plt.Figure:
    """EM for a mixture of quadratic trajectories on toy data: group curves after a few
    iterations from a random start, then each patient's posterior group membership."""
    hours, Y, _ = toy_trajectories()
    B = _basis(Y.shape[1])
    rng = np.random.default_rng(seed)
    R0 = rng.dirichlet(np.ones(k), size=len(Y))  # random soft start: all curves look alike
    colors = style.cluster_colors(k)

    fig, axes = plt.subplots(
        1, 4, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]}
    )
    for ax, it in zip(axes[:3], iterations, strict=True):
        R, mu = _em(Y, R0, B, it)
        lab = R.argmax(axis=1)
        for i in range(len(Y)):
            ax.plot(hours, Y[i], color=colors[lab[i]], lw=0.7, alpha=0.35)
        for g in range(k):
            ax.plot(hours, mu[g], color=colors[g], lw=3)
        word = "iteration" if it == 1 else "iterations"
        ax.set_title(f"After {it} EM {word}", fontsize=9.5)
        ax.set_xlabel("Time (h)")
        ax.set_xticks([0, 12, 24, 36, 48])
    axes[0].set_ylabel("ICP, 3-hourly mean (mmHg)")
    for ax in axes[1:3]:
        ax.sharey(axes[0])
        ax.tick_params(labelleft=False)

    # Posterior membership of each patient at convergence, sorted by group and certainty.
    R, _ = _em(Y, R0, B, iterations[-1])
    lab = R.argmax(axis=1)
    order = np.lexsort((-R.max(axis=1), lab))
    ax = axes[3]
    left = np.zeros(len(Y))
    for g in range(k):
        ax.barh(np.arange(len(Y)), R[order, g], left=left, color=colors[g], height=1.0, lw=0)
        left += R[order, g]
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(Y) - 0.5)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xlabel("Posterior probability of each group")
    ax.set_ylabel("Patient")
    ax.set_title("Membership is a probability", fontsize=9.5)
    ax.grid(False)
    fig.tight_layout()
    return fig


def _bump(hours: np.ndarray, centre: float) -> np.ndarray:
    return 12 + 13 * np.exp(-0.5 * ((hours - centre) / 2.0) ** 2)


def dtw_vs_euclidean(shift_h: int = 3, radius: int = 3, offset: float = 18.0) -> plt.Figure:
    """Two hourly ICP curves with the same surge, ``shift_h`` hours apart: point pairs
    matched by Euclidean distance (same hour) and by DTW (Sakoe-Chiba band of ``radius``
    hours, as in the DTW k-means wrapper), plus DTW's cost matrix and warping path."""
    from tslearn.metrics import dtw_path

    hours = np.arange(36.0)
    a = _bump(hours, 18)
    b = _bump(hours, 18 + shift_h)
    path, dist = dtw_path(
        a[:, None], b[:, None], global_constraint="sakoe_chiba", sakoe_chiba_radius=radius
    )
    eucl = float(np.sqrt(((a - b) ** 2).sum()))
    ca, cb = style.OKABE_ITO["blue"], style.OKABE_ITO["vermillion"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    pairs = [list(zip(range(len(a)), range(len(b)), strict=True)), path]
    titles = [
        f"Euclidean: same hour to same hour\ndistance {eucl:.1f} mmHg",
        f"DTW: each point to its best match\ndistance {dist:.1f} mmHg",
    ]
    for ax, pp, title in zip(axes[:2], pairs, titles, strict=True):
        for i, j in pp:
            ax.plot(
                [hours[i], hours[j]],
                [a[i], b[j] + offset],
                color=style.INK["muted"],
                lw=0.7,
                zorder=1,
            )
        ax.plot(hours, a, color=ca, lw=2.2, marker="o", ms=3)
        ax.plot(hours, b + offset, color=cb, lw=2.2, marker="o", ms=3)
        ax.text(hours[-1], a[-1] - 2.0, "Patient A", ha="right", va="top", color=ca, fontsize=8.5)
        ax.text(
            hours[0],
            b[0] + offset + 2.0,
            f"Patient B (+{offset:.0f} mmHg)",
            ha="left",
            va="bottom",
            color=cb,
            fontsize=8.5,
            bbox={"boxstyle": "square,pad=0.1", "fc": style.SURFACE, "ec": "none"},
        )
        # A scale bar replaces the y axis, which the display offset would make misleading.
        ax.plot([-2, -2], [14, 24], color=style.INK["primary"], lw=1.5)
        ax.text(
            -2.6,
            19,
            "10 mmHg",
            rotation=90,
            ha="right",
            va="center",
            fontsize=8.5,
            color=style.INK["secondary"],
        )
        ax.set_xlim(-4.5, hours[-1] + 1)
        ax.set_ylim(4, 2 * offset + 12)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Time (h)")
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)

    ax = axes[2]
    C = (a[:, None] - b[None, :]) ** 2
    ax.imshow(C, cmap="Greys", origin="lower", vmax=np.percentile(C, 97))
    for sgn in (-1, 1):  # edges of the Sakoe-Chiba band |i - j| <= radius
        ax.plot(hours, hours + sgn * radius, color=style.OKABE_ITO["sky"], lw=1.2, ls="--")
    ax.set_xlim(-0.5, hours[-1] + 0.5)
    ax.set_ylim(-0.5, hours[-1] + 0.5)
    p = np.array(path)
    ax.plot(p[:, 1], p[:, 0], color=style.OKABE_ITO["orange"], lw=2)
    ax.set_xlabel("Patient B, hour")
    ax.set_ylabel("Patient A, hour")
    ax.set_title(f"Cost matrix, warping path (orange)\nand ±{radius} h band (blue)", fontsize=9.5)
    ax.grid(False)
    fig.tight_layout()
    return fig


def trajectory_fits(
    hours: np.ndarray,
    T: np.ndarray,
    truth: np.ndarray,
    fits: list[tuple[str, np.ndarray, np.ndarray, bool]],
    trajectory_keys: tuple[str, ...],
) -> plt.Figure:
    """True trajectory groups and several fitted solutions on hourly patient curves.

    ``fits`` holds ``(title, matched_labels, group_curves, centred)`` per panel: labels
    already matched to the true groups (so colours mean the same group), the fitted group
    curves in the same order, and whether the curves were centred on each patient's mean.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), sharex=True)
    axes = axes.ravel()
    for k, name in enumerate(trajectory_keys):
        col = style.TRAJECTORY_COLORS[name]
        axes[0].plot(hours, T[truth == k].T, color=col, alpha=0.2, lw=0.7)
        axes[0].plot(hours, T[truth == k].mean(axis=0), color=col, lw=2.5, label=name.capitalize())
    axes[0].set_title("True trajectory groups (bold = group mean)", fontsize=10)
    axes[0].legend(fontsize=8, ncol=3, loc="upper left")
    for ax, (title, lab, curves, centred) in zip(axes[1:], fits, strict=True):
        shown = T - T.mean(axis=1, keepdims=True) if centred else T
        for k, name in enumerate(trajectory_keys):
            ax.plot(
                hours, shown[lab == k].T, color=style.TRAJECTORY_COLORS[name], alpha=0.2, lw=0.8
            )
        for k, name in enumerate(trajectory_keys):
            if k < len(curves) and (lab == k).any():
                ax.plot(
                    np.linspace(hours[0], hours[-1], curves.shape[1]),
                    curves[k],
                    color=style.TRAJECTORY_COLORS[name],
                    lw=2.5,
                )
        ax.set_title(title, fontsize=10)
    for ax in axes[2:]:
        ax.set_xlabel("Time since monitoring start (h)")
    axes[0].set_ylabel("Hourly ICP (mmHg)")
    axes[2].set_ylabel("Hourly ICP (mmHg)")
    axes[1].sharey(axes[0])
    axes[2].sharey(axes[0])
    axes[3].set_ylabel("ICP minus patient mean (mmHg)")
    fig.tight_layout()
    return fig


def bic_curve(
    ks: list[int], bics: dict[str, list[float]], colors: dict[str, str], true_k: int = 3
) -> plt.Figure:
    """BIC against the number of groups for one or more model variants (lower is better)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, vals in bics.items():
        v = np.asarray(vals)
        ax.plot(ks, v - v.min(), marker="o", color=colors[name], lw=2, label=name)
    ax.axvline(true_k, color=style.INK["muted"], ls="--", lw=1)
    ax.text(
        true_k + 0.05,
        ax.get_ylim()[1] * 0.95,
        "true number\nof groups",
        va="top",
        fontsize=8.5,
        color=style.INK["secondary"],
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Number of trajectory groups k")
    ax.set_ylabel("BIC minus its minimum\n(lower = preferred)")
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return fig
