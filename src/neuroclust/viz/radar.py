"""Spider (radar) plots of cluster and state profiles across the monitoring variables.

Reading guide
-------------
* Each spoke is one variable. Spokes are scaled to the cohort's 5th-95th percentile range,
  printed at the tip of each spoke in physical units, so "further out" always means
  "higher value", never "worse".
* The line is the cluster **median**; the shaded band is its interquartile range (IQR). A
  wide band means the cluster is heterogeneous on that variable.
* Values outside the 5th-95th percentile range are drawn at the edge of the plot; a
  median that is cut off this way is shown as a hollow marker (bands are cut silently).
* Pressure variables sit next to each other (ICP, CPP, MAP), followed by heart rate, EEG,
  oxygenation and autoregulation (PRx), so related variables form neighbouring spokes.

Radar plots exaggerate area differences and depend on spoke order. We therefore also
offer :func:`profile_heatmap`, the same numbers as a table-like heatmap.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import style

RADAR_VARIABLES = ("icp", "cpp", "map", "hr", "eeg_adr", "pbto2", "prx")


def profile_table(
    profiles: pd.DataFrame, labels: np.ndarray, variables: tuple[str, ...] = RADAR_VARIABLES
) -> dict[str, pd.DataFrame]:
    """Per-cluster median, 25th and 75th percentile of each variable (physical units).

    Noise (label -1) is excluded. Returns ``{"median": df, "q25": df, "q75": df, "n": series}``.
    """
    df = profiles[list(variables)].copy()
    df["_label"] = np.asarray(labels)
    df = df[df["_label"] >= 0]
    g = df.groupby("_label")
    return {
        "median": g.median(),
        "q25": g.quantile(0.25),
        "q75": g.quantile(0.75),
        "n": g.size(),
    }


def _scale(profiles: pd.DataFrame, variables: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.nanpercentile(profiles[list(variables)].to_numpy(), 5, axis=0)
    hi = np.nanpercentile(profiles[list(variables)].to_numpy(), 95, axis=0)
    return lo, np.where(hi > lo, hi, lo + 1)


def _fmt(key: str, v: float) -> str:
    return f"{v:.2f}" if key in ("prx", "eeg_adr") else f"{v:.0f}"


def _spoke_label(key: str, lo: float, hi: float) -> str:
    var = style.VARIABLES[key]
    unit = f" {var.unit}" if var.unit else ""
    return f"{var.name}\n{_fmt(key, lo)}–{_fmt(key, hi)}{unit}"


def radar(
    ax: plt.Axes,
    profiles: pd.DataFrame,
    labels: np.ndarray,
    colors: dict[int, str],
    names: dict[int, str] | None = None,
    variables: tuple[str, ...] = RADAR_VARIABLES,
    show_iqr: bool = True,
    reference: pd.DataFrame | None = None,
    linestyles: dict[int, str] | None = None,
    spoke_labels: bool = True,
) -> None:
    """Draw cluster profiles on a polar axes.

    Parameters
    ----------
    ax
        A polar axes (``subplot_kw={"projection": "polar"}``).
    profiles, labels
        Window-level profiles (``WindowData.profiles``) and the labels to group them by.
    colors, names
        Colour and legend name per label to draw (labels not in ``colors`` are skipped).
    reference
        Profiles that define the spoke scaling (defaults to ``profiles``). Use the same
        reference for several radars so they are comparable.
    """
    names = names or {k: str(k) for k in colors}
    linestyles = linestyles or {}
    tab = profile_table(profiles, labels, variables)
    lo, hi = _scale(reference if reference is not None else profiles, variables)
    n = len(variables)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    theta_c = np.r_[theta, theta[0]]

    def norm(row: np.ndarray) -> np.ndarray:
        r = np.clip((row - lo) / (hi - lo), -0.05, 1.08)
        return np.r_[r, r[0]]

    for k, col in colors.items():
        if k not in tab["median"].index:
            continue
        med = norm(tab["median"].loc[k].to_numpy())
        if show_iqr:
            ax.fill_between(
                theta_c,
                norm(tab["q25"].loc[k].to_numpy()),
                norm(tab["q75"].loc[k].to_numpy()),
                color=col,
                alpha=0.13,
                lw=0,
            )
        ax.plot(
            theta_c,
            med,
            color=col,
            lw=2.2,
            ls=linestyles.get(k, "-"),
            label=f"{names[k]} (n = {tab['n'].loc[k]})",
        )
        raw = (tab["median"].loc[k].to_numpy() - lo) / (hi - lo)
        clipped = (raw < -0.05) | (raw > 1.08)
        ax.scatter(
            theta[~clipped],
            med[:-1][~clipped],
            s=14,
            color=col,
            zorder=3,
            edgecolor="white",
            lw=0.8,
        )
        # Medians beyond the 5-95 % range are drawn at the edge as hollow markers.
        ax.scatter(
            theta[clipped],
            med[:-1][clipped],
            s=26,
            facecolor="white",
            edgecolor=col,
            lw=1.6,
            zorder=4,
        )

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(-0.05, 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels([])
    ax.set_xticks(theta)
    if spoke_labels:
        ax.set_xticklabels(
            [_spoke_label(v, a, b) for v, a, b in zip(variables, lo, hi, strict=True)],
            fontsize=8.5,
            color=style.INK["secondary"],
        )
        ax.tick_params(axis="x", pad=10)
    else:
        ax.set_xticklabels([style.VARIABLES[v].name for v in variables], fontsize=8)
    ax.spines["polar"].set_visible(False)
    ax.grid(color=style.INK["grid"], lw=0.8)


def radar_small_multiples(
    profiles: pd.DataFrame,
    labels: np.ndarray,
    truth: np.ndarray,
    title: str = "",
    variables: tuple[str, ...] = RADAR_VARIABLES,
) -> plt.Figure:
    """One radar per cluster, each overlaid on the profile of its best-matching true state.

    Clusters are matched to true states with the Hungarian algorithm, so the colour of a
    cluster is the colour of the state it most resembles. The grey dashed line is that true
    state's median profile.
    """
    from ..evaluation import match_labels
    from ..synth import STATE_KEYS

    matched = match_labels(truth, labels)
    clusters = sorted(set(matched.tolist()) - {-1})
    ncol = min(4, len(clusters))
    nrow = int(np.ceil(len(clusters) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(4.3 * ncol, 4.4 * nrow + 0.5),
        subplot_kw={"projection": "polar"},
        squeeze=False,
    )
    for ax in axes.ravel()[len(clusters) :]:
        ax.set_visible(False)
    for ax, k in zip(axes.ravel(), clusters, strict=False):
        is_state = k < len(STATE_KEYS)
        col = style.STATE_COLORS[STATE_KEYS[k]] if is_state else "#555555"
        if is_state:
            radar(
                ax,
                profiles,
                truth,
                {k: style.INK["muted"]},
                {k: "true state"},
                variables,
                show_iqr=False,
                reference=profiles,
                linestyles={k: "--"},
                spoke_labels=False,
            )
        radar(
            ax,
            profiles,
            matched,
            {k: col},
            {k: "cluster"},
            variables,
            reference=profiles,
            spoke_labels=True,
        )
        ax.tick_params(axis="x", labelsize=7, pad=6)
        n = int((matched == k).sum())
        name = style.STATE_SHORT[STATE_KEYS[k]] if is_state else "unmatched"
        ax.set_title(f"Cluster → {name}\n{n} windows", fontsize=9.5, pad=26)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93) if title else None)
    return fig


def profile_heatmap(
    ax: plt.Axes,
    profiles: pd.DataFrame,
    labels: np.ndarray,
    names: dict[int, str],
    variables: tuple[str, ...] = RADAR_VARIABLES,
) -> None:
    """Cluster medians as a heatmap: colour = position in the cohort's 5-95 % range,
    text = the median in physical units. The honest companion of a radar plot."""
    tab = profile_table(profiles, labels, variables)
    lo, hi = _scale(profiles, variables)
    keys = [k for k in names if k in tab["median"].index]
    med = tab["median"].loc[keys].to_numpy()
    Z = np.clip((med - lo) / (hi - lo), 0, 1)
    ax.imshow(Z, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
    for i in range(len(keys)):
        for j, v in enumerate(variables):
            ax.text(
                j,
                i,
                _fmt(v, med[i, j]),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if Z[i, j] > 0.6 else style.INK["primary"],
            )
    ax.set_xticks(range(len(variables)))
    ax.set_xticklabels([style.label(v).replace(" (", "\n(") for v in variables], fontsize=8.5)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([names[k] for k in keys])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)


def radar_plotly(
    profiles: pd.DataFrame,
    labels: np.ndarray,
    colors: dict[int, str],
    names: dict[int, str],
    variables: tuple[str, ...] = RADAR_VARIABLES,
    title: str = "",
):
    """Interactive radar (plotly): hover shows the median and IQR in physical units."""
    import plotly.graph_objects as go

    tab = profile_table(profiles, labels, variables)
    lo, hi = _scale(profiles, variables)
    cats = [style.VARIABLES[v].name for v in variables]
    fig = go.Figure()
    for k, col in colors.items():
        if k not in tab["median"].index:
            continue
        med = tab["median"].loc[k].to_numpy()
        q25, q75 = tab["q25"].loc[k].to_numpy(), tab["q75"].loc[k].to_numpy()
        r = np.clip((med - lo) / (hi - lo), -0.05, 1.08)
        hover = [
            f"<b>{names[k]}</b><br>{style.label(v)}: {_fmt(v, m)} (IQR {_fmt(v, a)}–{_fmt(v, b)})"
            for v, m, a, b in zip(variables, med, q25, q75, strict=True)
        ]
        fig.add_trace(
            go.Scatterpolar(
                r=np.r_[r, r[0]],
                theta=cats + cats[:1],
                name=f"{names[k]} (n = {tab['n'].loc[k]})",
                line={"color": col, "width": 2.5},
                fill="toself",
                fillcolor=_rgba(col, 0.08),
                marker={"size": 7},
                hovertext=hover + hover[:1],
                hoverinfo="text",
            )
        )
    tick = [
        f"{c}<br><sup>{_fmt(v, a)}–{_fmt(v, b)}</sup>"
        for c, v, a, b in zip(cats, variables, lo, hi, strict=True)
    ]
    fig.update_layout(
        title=title,
        polar={
            "radialaxis": {"range": [-0.05, 1.1], "showticklabels": False, "ticks": ""},
            "angularaxis": {
                "tickvals": cats,
                "ticktext": tick,
                "direction": "clockwise",
                "rotation": 90,
            },
        },
        legend={"orientation": "h", "y": -0.12},
        margin={"l": 60, "r": 60, "t": 60, "b": 60},
        height=520,
    )
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
