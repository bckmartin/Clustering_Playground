"""Gaussian mixture model, step by step: expectation-maximisation and soft membership."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from ... import style
from .common import toy_data


def _ellipse(ax: plt.Axes, mean: np.ndarray, cov: np.ndarray, color: str) -> None:
    """Draw the 1- and 2-SD contours of a 2-D Gaussian."""
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    for n_sd, lw in ((1, 1.8), (2, 1.0)):
        w, h = 2 * n_sd * np.sqrt(vals[::-1])
        ax.add_patch(Ellipse(mean, w, h, angle=angle, fill=False, ec=color, lw=lw, zorder=4))


def _fit(X: np.ndarray, means: np.ndarray, n_iter: int) -> GaussianMixture:
    """EM from fixed starting means (identity covariances, equal weights) for ``n_iter`` steps."""
    k = len(means)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianMixture(
            k,
            covariance_type="full",
            max_iter=n_iter,
            means_init=means,
            precisions_init=np.repeat(np.eye(2)[None], k, axis=0),
            weights_init=np.full(k, 1 / k),
            tol=1e-6,
        ).fit(X)


def _blend(resp: np.ndarray, colors: list[str]) -> np.ndarray:
    """RGB colour per point: mixture of cluster colours weighted by membership probability."""
    return np.clip(resp @ np.array([to_rgb(c) for c in colors]), 0, 1)


def gmm_steps(k: int = 4, seed: int = 3, iterations: tuple[int, int] = (1, 5)) -> plt.Figure:
    """Four panels: starting Gaussians, EM after a few iterations, converged mixture, and
    soft membership (colours blended by probability; uncertain windows look washed out)."""
    X, _, names = toy_data()
    rng = np.random.default_rng(seed)
    means0 = X[rng.choice(len(X), k, replace=False)]
    colors = style.cluster_colors(k)

    snapshots = [("1. Start: k round Gaussians", None, means0, np.repeat(np.eye(2)[None], k, 0))]
    for n_iter in iterations:
        g = _fit(X, means0, n_iter)
        word = "iteration" if n_iter == 1 else "iterations"
        snapshots.append(
            (
                f"2. After {n_iter} EM {word}"
                if n_iter == iterations[0]
                else f"3. After {n_iter} EM {word}",
                g,
                g.means_,
                g.covariances_,
            )
        )
    final = _fit(X, means0, 500)
    snapshots.append(
        (f"4. Converged ({final.n_iter_} iterations)", final, final.means_, final.covariances_)
    )

    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.5), sharex=True, sharey=True)
    for ax, (title, model, means, covs) in zip(axes[:4], snapshots, strict=True):
        if model is None:
            ax.scatter(X[:, 0], X[:, 1], s=7, color=style.NOISE_COLOR, lw=0)
        else:
            lab = model.predict(X)
            ax.scatter(X[:, 0], X[:, 1], s=7, c=[colors[j] for j in lab], lw=0, alpha=0.7)
        for j in range(k):
            _ellipse(ax, means[j], covs[j], colors[j])
        ax.scatter(means[:, 0], means[:, 1], s=60, c=colors, edgecolor="white", lw=1.2, zorder=5)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(names[0])

    ax = axes[4]
    resp = final.predict_proba(X)
    certainty = resp.max(axis=1)
    order = np.argsort(-certainty)  # uncertain points on top, so they are visible
    ax.scatter(X[order, 0], X[order, 1], s=9, c=_blend(resp[order], colors), lw=0)
    share = float(np.mean(certainty < 0.8))
    ax.set_title("5. Soft membership", fontsize=9.5)
    ax.text(
        0.98,
        0.98,
        f"{share:.0%} of windows:\nmax. probability < 0.8",
        transform=ax.transAxes,
        fontsize=8,
        color=style.INK["secondary"],
        va="top",
        ha="right",
    )
    ax.set_xlabel(names[0])
    axes[0].set_ylabel(names[1])
    ax.set_xlim(X[:, 0].min() - 0.3, X[:, 0].max() + 0.3)
    ax.set_ylim(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3)
    fig.tight_layout()
    return fig
