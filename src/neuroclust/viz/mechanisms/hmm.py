"""Hidden Markov model, step by step: states linked by a transition matrix, and what the
time order buys over labelling each window on its own."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from ... import style


def transition_diagram(
    P: np.ndarray,
    names: list[str],
    colors: list[str],
    window_min: int = 10,
    min_prob: float = 0.005,
) -> plt.Figure:
    """State-transition diagram of a fitted transition matrix ``P`` (rows sum to 1), with
    the full matrix as a heatmap beside it.

    Each node shows the probability of staying in the state from one window to the next
    and the mean dwell time that implies (``window_min / (1 - p_stay)``). Arrows show
    transitions to other states; arrow width is proportional to the probability, and
    probabilities below ``min_prob`` are not drawn. Exact values are in the heatmap.
    """
    n = len(P)
    angles = np.pi / 2 + np.pi / 4 - 2 * np.pi * np.arange(n) / n  # square, clockwise
    pos = np.c_[np.cos(angles), np.sin(angles)] * 1.45
    radius = 0.38
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [1.25, 1]})
    for i in range(n):
        for j in range(n):
            if i == j or P[i, j] < min_prob:
                continue
            u = (pos[j] - pos[i]) / np.linalg.norm(pos[j] - pos[i])
            ax.add_patch(
                FancyArrowPatch(
                    pos[i] + u * (radius + 0.05),
                    pos[j] - u * (radius + 0.05),
                    connectionstyle="arc3,rad=0.2",
                    arrowstyle="-|>",
                    mutation_scale=11,
                    lw=0.5 + 40 * P[i, j],
                    color=colors[i],
                    alpha=0.8,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=1,
                )
            )
    for i in range(n):
        ax.add_patch(Circle(pos[i], radius, color=colors[i], zorder=3))
        stay = P[i, i]
        dwell = window_min / max(1 - stay, 1e-9)
        ax.text(
            *pos[i],
            f"stay\n{stay:.2f}",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold",
            zorder=4,
        )
        above = pos[i, 1] > 0
        ax.text(
            pos[i, 0],
            pos[i, 1] + (1 if above else -1) * (radius + 0.12),
            f"{names[i]}\nmean stay ≈ {dwell:.0f} min",
            ha="center",
            va="bottom" if above else "top",
            fontsize=9.5,
            color=style.INK["primary"],
        )
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.45, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Fitted transitions (arrow width = probability)")

    axh.imshow(P, cmap="Greys", vmin=0, vmax=1.15)
    for i in range(n):
        for j in range(n):
            axh.text(
                j,
                i,
                f"{P[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if P[i, j] > 0.5 else style.INK["primary"],
            )
    axh.set_xticks(range(n))
    axh.set_xticklabels([nm.replace(" ", "\n", 1) for nm in names], fontsize=8.5)
    axh.set_yticks(range(n))
    axh.set_yticklabels(names, fontsize=8.5)
    axh.set_xlabel("State in the next window")
    axh.set_ylabel("State in this window")
    axh.set_title("Transition matrix (rows sum to 1)")
    axh.grid(False)
    axh.tick_params(length=0)
    for s in axh.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def _toy_sequence(
    n: int, stay: float, means: tuple[float, float], sd: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """A two-state Markov chain and noisy 1-D observations of it."""
    rng = np.random.default_rng(seed)
    z = np.zeros(n, dtype=int)
    for t in range(1, n):
        z[t] = z[t - 1] if rng.random() < stay else 1 - z[t - 1]
    x = np.asarray(means)[z] + rng.normal(0, sd, n)
    return z, x


def hmm_toy(
    n: int = 288,
    stay: float = 0.97,
    means: tuple[float, float] = (14.0, 21.0),
    sd: float = 3.5,
    window_min: int = 10,
    seed: int = 4,
) -> plt.Figure:
    """1-D toy: noisy ICP from two persistent states, labelled window by window (Gaussian
    mixture) and as a sequence (HMM, Viterbi path), against the truth.

    Both models see exactly the same values; only the HMM knows their order.
    """
    from hmmlearn.hmm import GaussianHMM
    from sklearn.mixture import GaussianMixture

    z, x = _toy_sequence(n, stay, means, sd, seed)
    X = x[:, None]
    gmm = GaussianMixture(2, random_state=0).fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hmm = GaussianHMM(2, n_iter=100, random_state=0).fit(X)
    # Name each model's states by their mean (lower mean = state 0), as in the truth.
    lab_gmm = np.argsort(np.argsort(gmm.means_.ravel()))[gmm.predict(X)]
    lab_hmm = np.argsort(np.argsort(hmm.means_.ravel()))[hmm.predict(X)]

    hours = np.arange(n) * window_min / 60
    w = window_min / 60
    cols = [style.STATE_COLORS["stable"], style.STATE_COLORS["intracranial_hypertension"]]
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3]}
    )
    ax.plot(hours, x, color=style.INK["muted"], lw=0.7, zorder=1)
    ax.scatter(hours, x, s=9, c=[cols[k] for k in z], lw=0, zorder=2)
    for k, m in enumerate(means):
        ax.axhline(m, color=cols[k], lw=0.9, ls="--")
    ax.set_ylabel("ICP, 10-min mean (mmHg)")
    ax.set_title("Two persistent states, noisy windows (colour = true state)")

    def switches(lab: np.ndarray) -> int:
        return int(np.count_nonzero(np.diff(lab)))

    rows = [
        (f"Truth ({switches(z)} switches)", z),
        (
            f"Gaussian mixture, window by window\n{(lab_gmm == z).mean():.0%} correct, "
            f"{switches(lab_gmm)} switches",
            lab_gmm,
        ),
        (
            f"HMM, Viterbi path\n{(lab_hmm == z).mean():.0%} correct, {switches(lab_hmm)} switches",
            lab_hmm,
        ),
    ]
    for i, (_, lab) in enumerate(rows):
        y = len(rows) - 1 - i
        axr.broken_barh(
            [(t, w) for t in hours], (y - 0.38, 0.76), facecolors=[cols[k] for k in lab], lw=0
        )
    axr.set_yticks(range(len(rows)))
    axr.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
    axr.set_xlabel("Time (h)")
    axr.set_xlim(0, hours[-1] + w)
    axr.grid(False)
    axr.tick_params(axis="y", length=0)
    axr.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


def dwell_comparison(
    series: dict[str, np.ndarray], lengths: list[int], colors: dict[str, str], window_min: int = 10
) -> plt.Figure:
    """Survival curves of episode durations ("share of episodes longer than x") for the
    truth and several labelings of the same windows. Episodes are cut at data gaps."""
    from ...evaluation import dwell_times

    dashes = ["-", (0, (5, 2)), (0, (1, 1.5)), "-", (0, (3, 1, 1, 1))]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for (name, lab), ls in zip(series.items(), dashes, strict=False):
        d = np.concatenate(list(dwell_times(lab, lengths).values())) * window_min
        xs = np.sort(d)
        ax.step(
            xs,
            1 - np.arange(len(xs)) / len(xs),
            where="post",
            color=colors[name],
            lw=2,
            ls=ls,
            label=f"{name} (median {np.median(d):.0f}, mean {d.mean():.0f} min)",
        )
    ax.set_xscale("log")
    ticks = [10, 20, 30, 60, 120, 240, 480]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Episode duration (min, log scale)")
    ax.set_ylabel("Share of episodes longer than x")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig
