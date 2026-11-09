"""The README hero figure: simulate -> cluster -> profile, in one strip.

Run:  uv run python scripts/hero_figure.py   (writes figures/hero.png and figures/hero_dark.png)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from neuroclust import evaluation as ev
from neuroclust import style
from neuroclust.report import default_run
from neuroclust.synth import STATE_KEYS
from neuroclust.viz.methods import label_colors
from neuroclust.viz.patients import _state_runs
from neuroclust.viz.radar import radar

warnings.filterwarnings("ignore")


def hero(dark: bool = False) -> plt.Figure:
    style.use(dark=dark)
    ink = style.INK_DARK if dark else style.INK
    cohort, data, labels = default_run()
    p = next(q for q in cohort.patients if q.trajectory == "deteriorating")
    hours = (6, 22)

    fig = plt.figure(figsize=(14, 5.2))
    outer = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.95, 0.95], wspace=0.3)

    # A. Simulate: raw multimodal signals with true states.
    gs_a = outer[0].subgridspec(4, 1, height_ratios=[0.22, 1, 1, 1], hspace=0.12)
    rib = fig.add_subplot(gs_a[0])
    for a, b, k in _state_runs(p.states):
        rib.axvspan(a / 60, b / 60, color=style.STATE_COLORS[STATE_KEYS[k]], lw=0)
    rib.set_xlim(*hours)
    rib.axis("off")
    rib.set_title(
        "1  Simulate multimodal monitoring\n    with known latent states",
        loc="left",
        fontsize=12,
        color=ink["primary"],
    )
    prx = data.minutes[p.pid]["prx"]
    rows = [("icp", p.signals["icp"]), ("pbto2", p.signals["pbto2"]), ("prx", prx)]
    for i, (key, s) in enumerate(rows):
        ax = fig.add_subplot(gs_a[i + 1], sharex=rib)
        t = s.index.to_numpy() / 3600
        ax.plot(t, s.to_numpy(), color=ink["primary"], lw=0.6)
        v = style.VARIABLES[key]
        ax.set_ylabel(
            v.name + (f"\n({v.unit})" if v.unit else ""),
            rotation=0,
            ha="right",
            va="center",
            fontsize=9,
        )
        ax.set_ylim(v.vmin, v.vmax if key != "icp" else 45)
        ax.grid(axis="x", visible=False)
        if i < 2:
            ax.tick_params(labelbottom=False)
    ax.set_xlabel("Hours")

    # B. Cluster: the same hours through four methods.
    ax = fig.add_subplot(outer[1])
    sel = (data.meta["patient"] == p.pid).to_numpy()
    t0 = data.meta.loc[sel, "t_start_s"].to_numpy() / 3600
    w = data.config.window_min / 60
    short = {"kmeans": "k-means", "gmm": "GMM", "hdbscan": "HDBSCAN", "hmm": "HMM"}
    shown = [("Truth", data.y)] + [(short[m], labels[m]) for m in short]
    for i, (name, lab) in enumerate(shown):
        lab = lab if name == "Truth" else ev.match_labels(data.y, lab)
        y = len(shown) - 1 - i
        ax.broken_barh(
            [(t, w) for t in t0], (y - 0.36, 0.72), facecolors=label_colors(lab[sel]), lw=0
        )
        a = "" if name == "Truth" else f"ARI {ev.ari(data.y, lab):.2f}"
        ax.text(hours[1] + 0.3, y, a, va="center", fontsize=8.5, color=ink["secondary"])
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([s[0] for s in shown][::-1], fontsize=9.5)
    ax.set_xlim(*hours)
    ax.set_xlabel("Hours")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axhline(len(shown) - 1.5, color=ink["muted"], lw=0.8)
    ax.set_title(
        "2  Cluster with the methods used\n    in neurocritical care research",
        loc="left",
        fontsize=12,
        color=ink["primary"],
    )

    # C. Profile: multimodal fingerprints of the recovered states.
    ax = fig.add_subplot(outer[2], projection="polar")
    colors = {i: style.STATE_COLORS[k] for i, k in enumerate(STATE_KEYS)}
    names = {i: style.STATE_SHORT[k] for i, k in enumerate(STATE_KEYS)}
    radar(
        ax,
        data.profiles,
        ev.match_labels(data.y, labels["hmm"]),
        colors,
        names,
        show_iqr=True,
        spoke_labels=False,
    )
    ax.set_facecolor(style.SURFACE_DARK if dark else style.SURFACE)
    ax.tick_params(axis="x", labelsize=9, colors=ink["secondary"], pad=2)
    ax.set_title(
        "3  Profile what each\n    cluster means",
        loc="left",
        fontsize=12,
        color=ink["primary"],
        pad=34,
        y=0.98,
    )

    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_LABELS[k]) for k in STATE_KEYS]
    handles.append(Patch(color=style.NOISE_COLOR, label="Noise (HDBSCAN)"))
    fig.legend(
        handles=handles,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        fontsize=9.5,
        labelcolor=ink["primary"],
    )
    fig.text(
        0.99,
        -0.07,
        "Synthetic data · not clinical findings",
        ha="right",
        fontsize=8,
        color=ink["muted"],
        style="italic",
    )
    return fig


def main() -> None:
    out = Path("figures")
    out.mkdir(exist_ok=True)
    for dark, name in [(False, "hero.png"), (True, "hero_dark.png")]:
        fig = hero(dark)
        fig.savefig(out / name, dpi=170)
        plt.close(fig)
        print("wrote", out / name)
    Path("report/assets").mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy(out / "hero.png", "report/assets/hero.png")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
