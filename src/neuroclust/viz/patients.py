"""Patient-level figures: multimodal signal panels with the true states shaded."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .. import style
from ..synth import STATE_KEYS, Patient


def _state_runs(states: np.ndarray) -> list[tuple[int, int, int]]:
    """Run-length encode a state sequence into ``(start, stop, state)`` triples."""
    change = np.flatnonzero(np.diff(states)) + 1
    starts = np.r_[0, change]
    stops = np.r_[change, len(states)]
    return [(int(a), int(b), int(states[a])) for a, b in zip(starts, stops, strict=True)]


def shade_states(
    ax: plt.Axes, states: np.ndarray, minutes_per_unit: float = 60.0, alpha: float = 0.22
) -> None:
    """Shade the background of ``ax`` by state (x axis in hours by default)."""
    for a, b, k in _state_runs(states):
        ax.axvspan(
            a / minutes_per_unit,
            b / minutes_per_unit,
            color=style.STATE_COLORS[STATE_KEYS[k]],
            alpha=alpha,
            lw=0,
        )


def plot_patient(
    patient: Patient,
    prx: np.ndarray | None = None,
    signals: tuple[str, ...] = ("icp", "map", "pbto2", "hr", "eeg_adr"),
    hours: tuple[float, float] | None = None,
) -> plt.Figure:
    """Stacked raw signals for one patient, background shaded by the true latent state.

    Parameters
    ----------
    prx
        Optional minute-level PRx (from the pipeline) to add as an extra row.
    hours
        Optional ``(start, end)`` window in hours to zoom in.
    """
    rows = list(signals) + (["prx"] if prx is not None else [])
    fig, axes = plt.subplots(
        len(rows) + 1,
        1,
        figsize=(10, 1.45 * len(rows) + 1.2),
        sharex=True,
        gridspec_kw={"height_ratios": [0.28] + [1] * len(rows)},
    )
    # Top ribbon: the true state in full colour (the background shading is only a guide).
    ribbon, axes = axes[0], axes[1:]
    for a, b, k in _state_runs(patient.states):
        ribbon.axvspan(a / 60, b / 60, color=style.STATE_COLORS[STATE_KEYS[k]], lw=0)
    ribbon.set_yticks([])
    ribbon.set_ylabel("True state", rotation=0, ha="right", va="center", labelpad=8)
    ribbon.grid(False)
    for side in ("left", "bottom"):
        ribbon.spines[side].set_visible(False)
    ribbon.tick_params(axis="x", length=0)
    for ax, key in zip(axes, rows, strict=True):
        shade_states(ax, patient.states, alpha=0.13)
        if key == "prx":
            t = np.arange(len(prx)) / 60.0
            ax.plot(t, prx, color=style.INK["primary"], lw=0.8)
            ax.axhline(0.3, color=style.INK["muted"], lw=0.8, ls="--")
            ax.text(
                1.0,
                0.3,
                " 0.3",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
                color=style.INK["secondary"],
            )
        else:
            s = patient.signals[key]
            ax.plot(s.index / 3600.0, s.values, color=style.INK["primary"], lw=0.5)
        v = style.VARIABLES[key]
        ax.set_ylabel(
            v.name + (f"\n({v.unit})" if v.unit else ""),
            rotation=0,
            ha="right",
            va="center",
            labelpad=8,
        )
        ax.set_ylim(v.vmin, v.vmax)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("Time since monitoring start (h)")
    if hours is not None:
        axes[-1].set_xlim(*hours)
    else:
        axes[-1].set_xlim(0, patient.n_minutes / 60.0)
    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_SHORT[k]) for k in STATE_KEYS]
    ribbon.legend(
        handles=handles,
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        fontsize=9,
        handlelength=1.2,
        columnspacing=1.2,
    )
    ribbon.set_title(f"Synthetic patient {patient.pid} · trajectory: {patient.trajectory}", pad=28)
    fig.align_ylabels([ribbon, *axes])
    fig.tight_layout(h_pad=0.4)
    return fig
