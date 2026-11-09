"""One visual style for every figure in the project.

All colours come from the Okabe-Ito palette (Okabe & Ito, 2008), which stays
distinguishable under the common forms of colour-vision deficiency. Colours
follow the *entity* (a state, a method, a trajectory), never its rank, so a
given state has the same colour in every figure, report page and README image.

Usage::

    from neuroclust import style
    style.use()                        # matplotlib defaults
    style.STATE_COLORS["hypoxia"]      # -> "#CC79A7"
    style.label("icp")                 # -> "ICP (mmHg)"
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- Okabe-Ito -----------------------------------------------------------------
OKABE_ITO = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "green": "#009E73",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}

# Neutral inks (text, axes, grid) for light and dark surfaces.
INK = {"primary": "#1F1F1F", "secondary": "#55534E", "muted": "#9A988F", "grid": "#E6E4DF"}
INK_DARK = {"primary": "#F0EFEC", "secondary": "#C3C2B7", "muted": "#85847C", "grid": "#3A3A37"}
SURFACE = "#FFFFFF"
SURFACE_DARK = "#1A1A19"

# --- Entities --------------------------------------------------------------------
STATES = ("stable", "intracranial_hypertension", "impaired_autoregulation", "hypoxia")
STATE_LABELS = {
    "stable": "Stable / intact autoregulation",
    "intracranial_hypertension": "Intracranial hypertension",
    "impaired_autoregulation": "Impaired autoregulation",
    "hypoxia": "Brain tissue hypoxia",
}
STATE_SHORT = {
    "stable": "Stable",
    "intracranial_hypertension": "ICP crisis",
    "impaired_autoregulation": "Impaired AR",
    "hypoxia": "Hypoxia",
}
STATE_COLORS = {
    "stable": OKABE_ITO["blue"],
    "intracranial_hypertension": OKABE_ITO["vermillion"],
    "impaired_autoregulation": OKABE_ITO["orange"],
    "hypoxia": OKABE_ITO["purple"],
}

TRAJECTORIES = ("improving", "stable", "deteriorating")
# Trajectories use hues that no state uses, so a colour never means two things on one page.
TRAJECTORY_COLORS = {
    "improving": OKABE_ITO["green"],
    "stable": "#8C8C8C",
    "deteriorating": OKABE_ITO["black"],
}

# Window-level methods share one fixed order; marker shapes give a second encoding.
METHODS = (
    "kmeans",
    "hierarchical_ward",
    "hierarchical_average",
    "gmm",
    "spectral",
    "hdbscan",
    "som",
    "hmm",
)
METHOD_LABELS = {
    "kmeans": "k-means",
    "hierarchical_ward": "Hierarchical (Ward)",
    "hierarchical_average": "Hierarchical (average)",
    "gmm": "Gaussian mixture",
    "spectral": "Spectral",
    "hdbscan": "HDBSCAN",
    "som": "Self-organising map",
    "hmm": "Hidden Markov model",
    "trajectory_kmeans": "Trajectory k-means (DTW)",
    "gbtm": "Trajectory mixture (GBTM-like)",
}
METHOD_COLORS = {
    "kmeans": OKABE_ITO["blue"],
    "hierarchical_ward": OKABE_ITO["vermillion"],
    "hierarchical_average": OKABE_ITO["orange"],
    "gmm": OKABE_ITO["green"],
    "spectral": OKABE_ITO["purple"],
    "hdbscan": OKABE_ITO["sky"],
    "som": "#7A6A00",  # darkened yellow: the pure yellow is unreadable on white
    "hmm": OKABE_ITO["black"],
    "trajectory_kmeans": OKABE_ITO["purple"],
    "gbtm": OKABE_ITO["blue"],
}
METHOD_MARKERS = {
    "kmeans": "o",
    "hierarchical_ward": "s",
    "hierarchical_average": "D",
    "gmm": "^",
    "spectral": "v",
    "hdbscan": "P",
    "som": "X",
    "hmm": "*",
    "trajectory_kmeans": "o",
    "gbtm": "s",
}
# Plotly marker symbols matching METHOD_MARKERS.
METHOD_SYMBOLS = {
    "kmeans": "circle",
    "hierarchical_ward": "square",
    "hierarchical_average": "diamond",
    "gmm": "triangle-up",
    "spectral": "triangle-down",
    "hdbscan": "cross",
    "som": "x",
    "hmm": "star",
    "trajectory_kmeans": "circle",
    "gbtm": "square",
}
NOISE_COLOR = "#B5B3AC"  # HDBSCAN "noise" label (-1)


# --- Variables -------------------------------------------------------------------
@dataclass(frozen=True)
class Variable:
    """A monitoring variable with its display name, unit and plotting range."""

    key: str
    name: str
    unit: str
    vmin: float
    vmax: float

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name


VARIABLES = {
    v.key: v
    for v in (
        Variable("icp", "ICP", "mmHg", 0, 50),
        Variable("map", "MAP", "mmHg", 40, 130),
        Variable("cpp", "CPP", "mmHg", 30, 120),
        Variable("prx", "PRx", "", -1, 1),
        Variable("pbto2", "PbtO₂", "mmHg", 0, 45),
        Variable("hr", "Heart rate", "bpm", 40, 150),
        Variable("eeg_adr", "EEG alpha/delta ratio", "", 0, 1.2),
    )
}


def label(key: str) -> str:
    """Axis label with unit for a variable key, e.g. ``"ICP (mmHg)"``."""
    if key in VARIABLES:
        return VARIABLES[key].label
    base = key.rsplit("_", 1)
    if len(base) == 2 and base[0] in VARIABLES:
        return f"{VARIABLES[base[0]].name} {base[1]}"
    return key


def state_colors(n: int | None = None) -> list[str]:
    """State colours in canonical order (optionally the first ``n``)."""
    cols = [STATE_COLORS[s] for s in STATES]
    return cols if n is None else cols[:n]


def cluster_colors(n: int) -> list[str]:
    """Colours for ``n`` anonymous clusters, in fixed order (never cycled silently)."""
    base = [
        OKABE_ITO["blue"],
        OKABE_ITO["vermillion"],
        OKABE_ITO["orange"],
        OKABE_ITO["purple"],
        OKABE_ITO["green"],
        OKABE_ITO["sky"],
        "#7A6A00",
        "#555555",
    ]
    if n > len(base):
        # Beyond eight clusters identity by colour is no longer readable; fall back to grey.
        return base + ["#888888"] * (n - len(base))
    return base[:n]


# --- matplotlib --------------------------------------------------------------------
def use(dark: bool = False) -> None:
    """Apply the project's matplotlib style (light by default)."""
    ink = INK_DARK if dark else INK
    surface = SURFACE_DARK if dark else SURFACE
    mpl.rcParams.update(
        {
            "figure.facecolor": surface,
            "axes.facecolor": surface,
            "savefig.facecolor": surface,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "figure.dpi": 110,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.labelcolor": ink["secondary"],
            "axes.edgecolor": ink["muted"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": ink["grid"],
            "grid.linewidth": 0.6,
            "xtick.color": ink["secondary"],
            "ytick.color": ink["secondary"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": ink["primary"],
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.6,
            "lines.markersize": 6,
            "axes.prop_cycle": mpl.cycler(color=cluster_colors(8)),
        }
    )


def caption(fig: plt.Figure, text: str, y: float = -0.02, dark: bool = False) -> None:
    """Add the one-sentence takeaway under a figure, plus a small synthetic-data note.

    Every figure in the project carries the note, so an image copied out of context still
    says that it shows simulated data.
    """
    import textwrap

    ink = INK_DARK if dark else INK
    width_in, height_in = fig.get_size_inches()
    # Wrap explicitly (about 0.55 em per character) so we know how many lines we use.
    chars = max(40, int(width_in * 72 / (9.5 * 0.53)))
    lines = textwrap.wrap(text, chars)
    fig.text(
        0.01,
        y,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=9.5,
        color=ink["secondary"],
        linespacing=1.3,
    )
    line_frac = 9.5 * 1.3 / 72 / height_in
    fig.text(
        0.99,
        y - line_frac * len(lines) - 0.25 * line_frac,
        "Synthetic data \u00b7 not clinical findings",
        ha="right",
        va="top",
        fontsize=7.5,
        color=ink["muted"],
        style="italic",
    )


# --- plotly ------------------------------------------------------------------------
def plotly_template(dark: bool = False) -> dict:
    """A minimal plotly layout template matching the matplotlib style."""
    ink = INK_DARK if dark else INK
    surface = SURFACE_DARK if dark else SURFACE
    return {
        "layout": {
            "font": {
                "family": "Inter, Helvetica Neue, Arial, sans-serif",
                "size": 13,
                "color": ink["primary"],
            },
            "paper_bgcolor": surface,
            "plot_bgcolor": surface,
            "colorway": cluster_colors(8),
            "xaxis": {
                "gridcolor": ink["grid"],
                "zeroline": False,
                "linecolor": ink["muted"],
                "ticks": "outside",
                "tickcolor": ink["muted"],
            },
            "yaxis": {
                "gridcolor": ink["grid"],
                "zeroline": False,
                "linecolor": ink["muted"],
                "ticks": "outside",
                "tickcolor": ink["muted"],
            },
            "polar": {
                "bgcolor": surface,
                "radialaxis": {"gridcolor": ink["grid"], "linecolor": ink["grid"]},
                "angularaxis": {"gridcolor": ink["grid"], "linecolor": ink["muted"]},
            },
            "legend": {"bgcolor": "rgba(0,0,0,0)"},
            "hoverlabel": {"font": {"family": "Inter, Arial, sans-serif"}},
            "margin": {"l": 60, "r": 20, "t": 50, "b": 50},
        }
    }


def register_plotly_template() -> None:
    """Register ``neuroclust`` (and ``neuroclust_dark``) as plotly templates and make it default."""
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.templates["neuroclust"] = go.layout.Template(plotly_template(False))
    pio.templates["neuroclust_dark"] = go.layout.Template(plotly_template(True))
    pio.templates.default = "simple_white+neuroclust"
