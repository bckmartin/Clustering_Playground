"""Cohort-level figures: trajectories, state occupancy over time, feature space."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import style
from ..synth import N_STATES, STATE_KEYS, TRAJECTORY_KEYS, Cohort


def plot_trajectories(
    T: np.ndarray, trajectories: list[str], ax: plt.Axes | None = None, ylabel: str = "ICP (mmHg)"
) -> plt.Axes:
    """Spaghetti plot of per-patient hourly trajectories with the class mean in bold."""
    ax = ax or plt.subplots(figsize=(6, 3.6))[1]
    hours = np.arange(T.shape[1]) + 0.5
    traj = np.asarray(trajectories)
    for k in TRAJECTORY_KEYS:
        rows = T[traj == k]
        if not len(rows):
            continue
        c = style.TRAJECTORY_COLORS[k]
        ax.plot(hours, rows.T, color=c, alpha=0.18, lw=0.8)
        ax.plot(hours, rows.mean(axis=0), color=c, lw=2.4, label=k)
        ax.annotate(
            k,
            (hours[-1], rows.mean(axis=0)[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=style.INK["primary"],
        )
    ax.set_xlabel("Time since monitoring start (h)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, hours[-1] + 0.5)
    return ax


def plot_occupancy(cohort: Cohort, axes: np.ndarray | None = None) -> np.ndarray:
    """Share of patients in each true state over time, one panel per trajectory."""
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, k in zip(axes, TRAJECTORY_KEYS, strict=True):
        S = np.vstack([p.states for p in cohort.patients if p.trajectory == k])
        hours = S.shape[1] // 60
        S = S[:, : hours * 60].reshape(len(S), hours, 60)
        frac = np.stack([(S == s).mean(axis=(0, 2)) for s in range(N_STATES)])
        ax.stackplot(
            np.arange(hours) + 0.5,
            frac,
            colors=style.state_colors(),
            alpha=0.85,
            lw=0.6,
            edgecolor="white",
        )
        ax.set_title(f"{k} (n = {len(S)})", fontsize=10)
        ax.set_xlim(0.5, hours - 0.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Hour")
        ax.grid(False)
    axes[0].set_ylabel("Share of time")
    return axes


def plot_feature_pairs(
    X_raw: np.ndarray,
    feature_names: list[str],
    labels: np.ndarray,
    pairs: list[tuple[str, str]],
    colors: list[str] | None = None,
    label_names: list[str] | None = None,
    max_points: int = 4000,
    seed: int = 0,
    axes: np.ndarray | None = None,
) -> np.ndarray:
    """Scatter selected feature pairs coloured by a labelling (true states by default)."""
    colors = colors or style.state_colors()
    label_names = label_names or [style.STATE_SHORT[k] for k in STATE_KEYS]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_raw))[:max_points]
    if axes is None:
        _, axes = plt.subplots(1, len(pairs), figsize=(3.4 * len(pairs), 3.3))
    axes = np.atleast_1d(axes)
    for ax, (a, b) in zip(axes, pairs, strict=True):
        ia, ib = feature_names.index(a), feature_names.index(b)
        for k in np.unique(labels):
            sel = idx[labels[idx] == k]
            col = style.NOISE_COLOR if k < 0 else colors[k % len(colors)]
            name = "noise" if k < 0 else label_names[k % len(label_names)]
            ax.scatter(
                X_raw[sel, ia],
                X_raw[sel, ib],
                s=6,
                color=col,
                alpha=0.55,
                lw=0,
                label=name,
                rasterized=True,
            )
        ax.set_xlabel(style.label(a))
        ax.set_ylabel(style.label(b))
    return axes
