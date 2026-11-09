"""M3/M4 figures: every method on the same default cohort, with all evaluation metrics.

Run:  uv run python scripts/method_figures.py   (writes PNGs to figures/methods/ and a CSV
of metrics to results/default_cohort_metrics.csv)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from neuroclust import evaluation as ev
from neuroclust import style
from neuroclust.methods import WINDOW_METHODS, make_method
from neuroclust.pipeline import PipelineConfig, patient_trajectories, run_pipeline
from neuroclust.synth import STATE_KEYS, TRAJECTORY_KEYS, SynthConfig, generate_cohort
from neuroclust.viz.methods import (
    confusion_grid,
    label_gallery,
    metric_dots,
    pca_2d,
    timeline_ribbons,
)
from neuroclust.viz.radar import profile_heatmap, radar, radar_small_multiples

warnings.filterwarnings("ignore")
OUT = Path("figures/methods")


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
    y = data.y

    # --- fit every window-level method ---------------------------------------------------
    results, models, rows = {}, {}, []
    for key in WINDOW_METHODS:
        m = make_method(key, n_clusters=4, random_state=0).fit(data.X, data.lengths)
        results[key], models[key] = m.labels_, m
        row = {"method": key, **ev.summarize(y, m.labels_, data.X, data.lengths)}
        stab = ev.subsample_stability(
            lambda s, k=key: make_method(k, random_state=s), data, n_runs=6
        )
        row.update(stab)
        rows.append(row)
        print(f"{key:22s} ARI {row['ari']:.2f}  stability {row['stability']:.2f}")
    table = pd.DataFrame(rows)
    table["hopkins"] = ev.hopkins(data.X)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/default_cohort_metrics.csv", index=False)
    scores = dict(zip(table["method"], table["ari"], strict=True))

    # --- 1. gallery -------------------------------------------------------------------------
    Z = pca_2d(data.X)
    fig = label_gallery(Z, y, results, scores)
    save(
        fig,
        "01_method_gallery",
        "The same 10-minute windows clustered eight ways: compact-cluster methods agree on "
        "the broad structure, while HDBSCAN calls most windows noise.",
    )

    # --- 2. confusion matrices -----------------------------------------------------------
    fig = confusion_grid(y, results)
    save(
        fig,
        "02_confusion",
        "Most errors are between neighbouring states (impaired autoregulation versus the "
        "others), not random; hypoxia is the easiest state to recover.",
    )

    # --- 3. metric dashboard --------------------------------------------------------------
    fig = metric_dots(
        table,
        [
            ("ari", "ARI vs truth", True),
            ("nmi", "NMI vs truth", True),
            ("silhouette", "Silhouette", True),
            ("stability", "Stability (patient subsampling)", True),
        ],
    )
    save(
        fig,
        "03_metric_dashboard",
        f"Intrinsic quality and stability do not rank methods the same way as agreement "
        f"with the truth (Hopkins statistic of the data: {table['hopkins'].iloc[0]:.2f}).",
    )

    # --- 4. timeline for one patient --------------------------------------------------------
    pid = data.meta["patient"].iloc[0]
    fig = timeline_ribbons(
        data.meta,
        y,
        {k: results[k] for k in ["kmeans", "gmm", "hdbscan", "hmm"]},
        pid,
        pipe.window_min,
    )
    save(
        fig,
        "04_timeline",
        "For this patient, k-means, the GMM and the HMM recover the main episodes and HDBSCAN "
        "labels much of the time as noise; white gaps are windows dropped for missing data.",
    )

    # --- 5. dwell times --------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = {
        "Ground truth": y,
        "k-means": results["kmeans"],
        "Gaussian mixture": results["gmm"],
        "Hidden Markov model": results["hmm"],
    }
    colors = [
        style.INK["muted"],
        style.METHOD_COLORS["kmeans"],
        style.METHOD_COLORS["gmm"],
        style.METHOD_COLORS["hmm"],
    ]
    for (name, lab), col in zip(series.items(), colors, strict=True):
        d = np.concatenate(list(ev.dwell_times(lab, data.lengths).values())) * pipe.window_min
        xs = np.sort(d)
        ax.step(
            xs,
            1 - np.arange(len(xs)) / len(xs),
            where="post",
            color=col,
            lw=2,
            label=f"{name} (median {np.median(d):.0f} min)",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Episode duration (min)")
    ax.set_ylabel("Share of episodes longer than x")
    ax.legend(fontsize=8.5)
    ax.set_title("How long do detected states last?")
    fig.tight_layout()
    save(
        fig,
        "05_dwell_times",
        "Ignoring time shortens episodes: k-means and the GMM cut true episodes into shorter "
        "pieces, while the HMM's episode durations match the truth.",
    )

    # --- 6. radar: true states vs k-means clusters -------------------------------------
    names = {i: style.STATE_SHORT[k] for i, k in enumerate(STATE_KEYS)}
    colors = {i: style.STATE_COLORS[k] for i, k in enumerate(STATE_KEYS)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), subplot_kw={"projection": "polar"})
    radar(axes[0], data.profiles, y, colors, names)
    axes[0].set_title("True states", pad=30)
    radar(
        axes[1],
        data.profiles,
        ev.match_labels(y, results["hmm"]),
        colors,
        {i: f"HMM → {n}" for i, n in names.items()},
    )
    axes[1].set_title("Hidden Markov model clusters", pad=30)
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    fig.tight_layout()
    save(
        fig,
        "06_radar_states_vs_hmm",
        "Each state has a distinct multimodal fingerprint; the HMM's clusters reproduce "
        "them closely (line = median, band = interquartile range).",
    )

    fig = radar_small_multiples(
        data.profiles,
        results["kmeans"],
        y,
        "k-means clusters (colour) vs. matched true state (dashed)",
    )
    save(
        fig,
        "07_radar_small_multiples",
        "Small multiples make each cluster readable on its own and show where it departs "
        "from the state it is supposed to represent.",
    )

    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    profile_heatmap(ax, data.profiles, y, names)
    ax.set_title("True-state medians (colour = position in the cohort's 5–95% range)")
    fig.tight_layout()
    save(
        fig,
        "08_profile_heatmap",
        "The same profiles as a heatmap with values in physical units, which is easier to read "
        "precisely than a radar.",
    )

    # --- 7. dendrogram ----------------------------------------------------------------------
    ward = models["hierarchical_ward"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    Zl = ward.linkage_matrix()
    dendrogram(
        Zl,
        ax=ax,
        no_labels=True,
        color_threshold=Zl[-3, 2],
        above_threshold_color=style.INK["muted"],
        truncate_mode="lastp",
        p=60,
    )
    ax.axhline(
        Zl[-4, 2] + 0.5 * (Zl[-3, 2] - Zl[-4, 2]),
        color=style.OKABE_ITO["vermillion"],
        ls="--",
        lw=1,
    )
    ax.set_ylabel("Ward merge distance")
    ax.set_xlabel("Windows (subsample, last 60 merges shown)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Ward dendrogram: cutting the tree at the dashed line gives four clusters")
    fig.tight_layout()
    save(
        fig,
        "09_dendrogram",
        "The dendrogram suggests 2 to 4 clusters equally well: the tree alone cannot tell you "
        "the true number of states.",
    )

    # --- 8. SOM U-matrix ---------------------------------------------------------------------
    som = models["som"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(som.u_matrix().T, cmap="Greys", origin="lower")
    axes[0].set_title("U-matrix (dark = cluster border)")
    g = som.u_matrix().shape[0]
    node_lab = som.node_labels_.reshape(g, g)
    bmu = som._bmu(data.X)
    node_truth = np.full(g * g, -1)
    for n in range(g * g):
        if (bmu == n).any():
            node_truth[n] = np.bincount(y[bmu == n], minlength=4).argmax()
    rgb = np.array(
        [
            [int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]
            for c in [style.STATE_COLORS[k] for k in STATE_KEYS] + ["#FFFFFF"]
        ]
    )
    axes[1].imshow(rgb[node_truth.reshape(g, g).T], origin="lower")
    for i in range(g):
        for j in range(g):
            axes[1].text(
                i,
                j,
                str(ev.match_labels(node_truth, node_lab.ravel()).reshape(g, g)[i, j] + 1),
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
    axes[1].set_title("Majority true state per node (number = SOM cluster)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    save(
        fig,
        "10_som",
        "The SOM lays similar windows next to each other; true states occupy contiguous "
        "regions of the map, separated by ridges in the U-matrix.",
    )

    # --- 9. trajectories: GBTM and DTW ------------------------------------------------------
    tcohort = generate_cohort(SynthConfig.from_yaml("configs/trajectory.yaml"))
    tdata = run_pipeline(tcohort, PipelineConfig.from_yaml("configs/trajectory.yaml"))
    T, pids = patient_trajectories(tdata, "icp", 60)
    traj_true = tcohort.trajectory_labels()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    hours = np.arange(T.shape[1]) + 0.5
    for k, name in enumerate(TRAJECTORY_KEYS):
        axes[0].plot(
            hours, T[traj_true == k].T, color=style.TRAJECTORY_COLORS[name], alpha=0.25, lw=0.8
        )
        axes[0].plot(
            hours,
            T[traj_true == k].mean(axis=0),
            color=style.TRAJECTORY_COLORS[name],
            lw=2.5,
            label=name,
        )
    axes[0].set_title("True trajectory groups")
    axes[0].legend(fontsize=8)
    traj_rows = []
    for ax, key in zip(axes[1:], ["gbtm", "trajectory_kmeans"], strict=True):
        m = make_method(key, n_clusters=3, random_state=0).fit(T)
        lab = ev.match_labels(traj_true, m.labels_)
        a = ev.ari(traj_true, m.labels_)
        traj_rows.append({"method": key, "ari": a})
        for k, name in enumerate(TRAJECTORY_KEYS):
            ax.plot(hours, T[lab == k].T, color=style.TRAJECTORY_COLORS[name], alpha=0.2, lw=0.8)
        curves = m.group_curves()
        order = ev.match_labels(traj_true, m.labels_)
        for c in range(3):
            target = order[m.labels_ == c][0] if (m.labels_ == c).any() else c
            ax.plot(
                np.linspace(hours[0], hours[-1], curves.shape[1]),
                curves[c],
                color=style.TRAJECTORY_COLORS[TRAJECTORY_KEYS[target]],
                lw=2.5,
            )
        ax.set_title(f"{style.METHOD_LABELS[key]}   ARI {a:.2f}", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Hour")
    axes[0].set_ylabel("Hourly ICP (mmHg)")
    fig.tight_layout()
    pd.DataFrame(traj_rows).to_csv("results/default_cohort_trajectory_metrics.csv", index=False)
    save(
        fig,
        "11_trajectories",
        "Patients change at different times: DTW k-means can align these shifts, while the "
        "GBTM-like mixture assumes one shared curve per group and misassigns more patients "
        "(72-hour cohort).",
    )


if __name__ == "__main__":
    main()
