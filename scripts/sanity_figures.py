"""M1/M2 sanity-check figures: what does a synthetic patient look like, before and after cleaning?

Run:  uv run python scripts/sanity_figures.py   (writes PNGs to figures/sanity/)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from neuroclust import style
from neuroclust.pipeline import PipelineConfig, clean_signal, patient_trajectories, run_pipeline
from neuroclust.synth import STATE_KEYS, SynthConfig, generate_cohort
from neuroclust.viz.cohort import plot_feature_pairs, plot_occupancy, plot_trajectories
from neuroclust.viz.patients import plot_patient

OUT = Path("figures/sanity")


def _runs(t: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Start and end times of consecutive True runs in ``mask``."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(t[a], t[min(b, len(t) - 1)]) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def save(fig: plt.Figure, name: str, takeaway: str) -> None:
    style.caption(fig, takeaway)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def main() -> None:
    style.use()
    synth = SynthConfig.from_yaml("configs/default.yaml")
    pipe = PipelineConfig.from_yaml("configs/default.yaml")
    cohort = generate_cohort(synth)
    data = run_pipeline(cohort, pipe)

    # 1. One patient, all modalities, true states shaded.
    p = next(q for q in cohort.patients if q.trajectory == "deteriorating")
    prx = data.minutes[p.pid]["prx"].to_numpy()
    fig = plot_patient(p, prx=prx)
    save(
        fig,
        "01_patient_panel",
        "Each latent state leaves a fingerprint across modalities: ICP crises raise ICP, "
        "impaired autoregulation pushes PRx above 0.3, hypoxia drops PbtO₂.",
    )

    # 2. Raw vs cleaned ICP and MAP, zoomed on an injected ICP spike.
    # Show injected artefacts and detections separately, so false positives stay visible.
    s_icp = p.signals["icp"]
    spike_t = s_icp.index[p.artefact_masks["icp"]] / 3600
    t_art = float(spike_t[len(spike_t) // 2]) if len(spike_t) else 2.0
    lo, hi = max(0, t_art - 1.5), t_art + 1.5
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for ax, sig in zip(axes, ["icp", "map"], strict=True):
        raw = p.signals[sig]
        clean, removed = clean_signal(raw, sig, pipe)
        truth = p.artefact_masks[sig]
        t = raw.index.to_numpy() / 3600
        sel = (t >= lo) & (t <= hi)
        for a, b in _runs(t, truth & sel):
            ax.axvspan(a, b, color=style.OKABE_ITO["vermillion"], alpha=0.15, lw=0)
        ax.plot(t[sel], raw.values[sel], color=style.INK["muted"], lw=0.7)
        ax.plot(t[sel], clean.values[sel], color=style.INK["primary"], lw=0.8)
        fp = removed & ~truth & sel
        ax.scatter(t[fp], raw.values[fp], s=10, color=style.OKABE_ITO["blue"], zorder=3, lw=0)
        ax.set_ylabel(style.label(sig))
        ax.grid(axis="x", visible=False)
    handles = [
        Patch(color=style.OKABE_ITO["vermillion"], alpha=0.3, label="injected artefact"),
        plt.Line2D([], [], color=style.INK["muted"], label="raw (removed parts)"),
        plt.Line2D([], [], color=style.INK["primary"], label="kept after cleaning"),
        plt.Line2D(
            [],
            [],
            color=style.OKABE_ITO["blue"],
            marker="o",
            ls="",
            label="removed but clean (false positive)",
        ),
    ]
    axes[0].legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, fontsize=8.5
    )
    axes[0].set_title(f"Artefact removal, patient {p.pid}", pad=24)
    axes[1].set_xlabel("Time since monitoring start (h)")
    axes[1].set_xlim(lo, hi)
    fig.tight_layout()
    save(
        fig,
        "02_artefact_removal",
        "Spikes and frozen segments are removed, at the cost of a few clean samples next to "
        "them (the 30-s safety margin); slow ICP drift is invisible to all detectors and stays.",
    )

    # 3. Patient trajectories and state occupancy.
    T, pids = patient_trajectories(data, "icp", 60)
    traj = [next(q.trajectory for q in cohort.patients if q.pid == pid) for pid in pids]
    fig = plt.figure(figsize=(11, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, :])
    plot_trajectories(T, traj, ax)
    ax.set_title("Hourly ICP per patient (thin) and trajectory-group mean (bold)")
    occ_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    plot_occupancy(cohort, np.array(occ_axes))
    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_SHORT[k]) for k in STATE_KEYS]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(
        fig,
        "03_trajectories_occupancy",
        "Trajectory groups differ in their slow ICP trend and in how much time they spend in "
        "pathological states, but individual patients overlap a lot.",
    )

    # 4. Feature space coloured by true state.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    plot_feature_pairs(
        data.X_raw,
        data.feature_names,
        data.y,
        [("icp", "pbto2"), ("map", "prx"), ("hr", "eeg_adr")],
        axes=axes,
    )
    axes[-1].legend(markerscale=3, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(
        "10-minute windows in feature space, coloured by the true state",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(
        fig,
        "04_feature_space",
        "No single pair of variables separates all four states, so clustering has to combine "
        "modalities, which is where multimodal monitoring earns its keep.",
    )

    # 5. The difficulty knobs, shown on the same ICP-PbtO2 projection.
    knobs = [
        ("Reference", {}),
        ("Low separation", {"separation": 0.4}),
        ("Curved, elongated clusters", {"shape": 1.5}),
        ("Strong patient offsets", {"heterogeneity": 2.5}),
        ("Imbalanced states", {"imbalance": 1.2}),
        ("Heavy noise", {"noise": 4.0}),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    axes[0, 0].set_xlim(-8, 60)
    axes[0, 0].set_ylim(-1, 55)
    for ax, (title, change) in zip(axes.ravel(), knobs, strict=True):
        c = generate_cohort(synth.replace(n_patients=20, **change))
        d = run_pipeline(c, pipe)
        plot_feature_pairs(d.X_raw, d.feature_names, d.y, [("icp", "pbto2")], axes=ax)
        ax.set_title(title, fontsize=10)
        ax.label_outer()
    handles = [Patch(color=style.STATE_COLORS[k], label=style.STATE_SHORT[k]) for k in STATE_KEYS]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(
        fig,
        "05_difficulty_knobs",
        "Each generator parameter changes one aspect of the problem, so its effect on every "
        "clustering method can be measured in isolation.",
    )


if __name__ == "__main__":
    main()
