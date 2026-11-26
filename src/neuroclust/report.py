"""Helpers for the Quarto report: cached default results and standard interactive figures.

Report pages should stay short: load cached data with these helpers, then draw. Heavy
computation is cached on disk (``results/cache``) so the site renders quickly.
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import style

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "cache"


def root_path(*parts: str) -> Path:
    """Path relative to the repository root (pages render from ``report/``)."""
    return ROOT.joinpath(*parts)


@lru_cache(maxsize=4)
def default_run(config: str = "configs/default.yaml"):
    """Default cohort, its pipeline output and every window method's fitted labels.

    Returns ``(cohort, data, labels)`` where ``labels`` maps method key to label array.
    Labels are cached on disk, keyed by the config file contents.
    """
    import hashlib

    from joblib import Memory

    from .pipeline import PipelineConfig, run_pipeline
    from .synth import SynthConfig, generate_cohort

    path = root_path(config)
    synth = SynthConfig.from_yaml(path)
    pipe = PipelineConfig.from_yaml(path)
    cohort = generate_cohort(synth)
    data = run_pipeline(cohort, pipe)
    key = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    labels = Memory(CACHE, verbose=0).cache(_fit_all)(key, data.X, tuple(data.lengths))
    return cohort, data, labels


def _fit_all(key: str, X: np.ndarray, lengths: tuple[int, ...]) -> dict[str, np.ndarray]:
    from .methods import WINDOW_METHODS, make_method

    warnings.filterwarnings("ignore")
    return {
        k: make_method(k, n_clusters=4, random_state=0).fit(X, list(lengths)).labels_
        for k in WINDOW_METHODS
    }


def load_experiment(name: str) -> tuple[pd.DataFrame, dict]:
    """Cached experiment results and their saved description."""
    from .experiments import load_results

    return load_results(name, root_path("results", "experiments"))


def sweep_figure(
    df: pd.DataFrame,
    x: str,
    metric: str = "ari",
    x_title: str | None = None,
    y_title: str | None = None,
    log_x: bool = False,
    facet: str | None = None,
    facet_titles: dict | None = None,
    methods: list[str] | None = None,
    height: int = 430,
    y_range: tuple[float, float] | None = None,
):
    """Mean +/- 1 SD (across seeds) of ``metric`` against ``x``, one line per method.

    ``facet`` splits the figure into side-by-side panels (e.g. artefact removal on/off).
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    methods = methods or [
        m for m in (*style.METHODS, "gbtm", "trajectory_kmeans") if m in set(df["method"])
    ]
    facets = [None] if facet is None else list(dict.fromkeys(df[facet]))
    titles = None
    if facet is not None:
        titles = [(facet_titles or {}).get(f, f"{facet} = {f}") for f in facets]
    fig = make_subplots(
        rows=1, cols=len(facets), shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.06
    )
    for col, fval in enumerate(facets, start=1):
        sub = df if fval is None else df[df[facet] == fval]
        for m in methods:
            g = sub[sub["method"] == m].groupby(x)[metric].agg(["mean", "std", "count"])
            g = g.reset_index().sort_values(x)
            if g.empty:
                continue
            color = style.METHOD_COLORS[m]
            name = style.METHOD_LABELS.get(m, m)
            sd = g["std"].fillna(0).to_numpy()
            xs = g[x].tolist()
            fig.add_trace(
                go.Scatter(
                    x=xs + xs[::-1],
                    y=list(g["mean"] + sd) + list((g["mean"] - sd)[::-1]),
                    fill="toself",
                    fillcolor=_rgba(color, 0.10),
                    line={"width": 0},
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=m,
                ),
                row=1,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=g["mean"],
                    mode="lines+markers",
                    name=name,
                    legendgroup=m,
                    showlegend=col == 1,
                    line={"color": color, "width": 2},
                    marker={
                        "symbol": style.METHOD_SYMBOLS.get(m, "circle"),
                        "size": 9,
                        "line": {"color": "white", "width": 1},
                    },
                    customdata=np.c_[sd, g["count"]],
                    hovertemplate=f"<b>{name}</b><br>{x_title or x}: %{{x}}<br>"
                    f"{y_title or metric}: %{{y:.2f}} ± %{{customdata[0]:.2f}} "
                    f"(n = %{{customdata[1]}} seeds)<extra></extra>",
                ),
                row=1,
                col=col,
            )
        fig.update_xaxes(title_text=x_title or x, type="log" if log_x else None, row=1, col=col)
    fig.update_yaxes(title_text=y_title or metric.upper(), row=1, col=1)
    if y_range:
        fig.update_yaxes(range=list(y_range))
    fig.update_layout(
        template="simple_white",
        height=height,
        hovermode="closest",
        legend={"orientation": "h", "y": -0.25, "x": 0},
        margin={"l": 60, "r": 20, "t": 40, "b": 40},
        font={"family": "Inter, Helvetica Neue, Arial, sans-serif", "size": 13},
    )
    fig.update_xaxes(gridcolor=style.INK["grid"], showgrid=True)
    fig.update_yaxes(gridcolor=style.INK["grid"], showgrid=True)
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def method_table(df: pd.DataFrame, columns: dict[str, str], digits: int = 2) -> pd.DataFrame:
    """Rename method keys to display names and select/rename columns for a table."""
    out = df.copy()
    out["Method"] = out["method"].map(lambda m: style.METHOD_LABELS.get(m, m))
    out = out[["Method", *columns]].rename(columns=columns)
    return out.round(digits)


def check_page(path: str | Path) -> None:
    """Execute the Python cells of a ``.qmd`` page in order (a stand-in for ``quarto render``
    when Quarto is not installed). Raises on the first failing cell."""
    import re

    import matplotlib

    matplotlib.use("Agg")
    text = Path(path).read_text()
    cells = re.findall(r"```\{python[^}]*\}\n(.*?)```", text, flags=re.S)
    env: dict = {"__name__": "__qmd__"}
    cwd = os.getcwd()
    os.chdir(Path(path).parent)
    try:
        for i, code in enumerate(cells):
            try:
                exec(compile(code, f"{path}:cell{i}", "exec"), env)
            except Exception as exc:
                raise RuntimeError(f"{path}: cell {i} failed: {exc!r}") from exc
    finally:
        os.chdir(cwd)


def design_markdown(meta: dict) -> str:
    """A short markdown description of an experiment's design from its saved YAML."""
    exp = meta["experiment"]
    base = meta.get("base_config", {}).get("synth", {})
    over = exp.get("overrides", {}).get("synth", {})
    n_pat = over.get("n_patients", base.get("n_patients"))
    hours = over.get("duration_h", base.get("duration_h"))
    lines = [f"**Question.** {exp['question']}", ""]
    grid = "; ".join(
        f"`{k}` ∈ {{{', '.join(str(v) for v in vals)}}}" for k, vals in exp.get("grid", {}).items()
    )
    if "pipeline.features" in exp.get("grid", {}):
        grid = f"{len(exp['grid']['pipeline.features'])} feature sets (see figure)"
    lines.append(
        f"**Design.** Everything as in `{exp.get('base', 'configs/default.yaml')}`"
        + (
            f" (with fixed changes {_fmt_overrides(exp['overrides'])})"
            if exp.get("overrides")
            else ""
        )
        + f" except: {grid}. "
        f"{len(exp['seeds'])} independent "
        + ("cohort (seed)" if len(exp["seeds"]) == 1 else "cohorts (seeds)")
        + " per condition"
        + (
            f", {n_pat} patients × {hours} h each"
            if "synth.n_patients" not in exp.get("grid", {})
            else f", {hours} h each"
        )
        + "."
    )
    if exp.get("notes"):
        lines += ["", f"*Note.* {exp['notes'].strip()}"]
    return "\n".join(lines)


def _fmt_overrides(overrides: dict) -> str:
    return ", ".join(f"`{sec}.{k}` = {v}" for sec, d in overrides.items() for k, v in d.items())


def glance(key: str, label: str = "") -> str:
    """A row of "at a glance" stat tiles (HTML) for the top of a method page.

    ``label`` is appended to the tile labels, e.g. " (Ward)".
    """
    from .methods import make_method

    review = make_method(key).info.review_studies
    if key == "gbtm":
        traj = pd.read_csv(root_path("results", "default_cohort_trajectory_metrics.csv"))
        ari = traj.set_index(["method", "center"])["ari"]
        cohort = "72-hour synthetic trajectory cohort"
        tiles = [
            (ari["gbtm", False], "ARI, raw ICP", "Agreement with the true trajectory groups"),
            (ari["gbtm", True], "ARI, baseline removed", "After subtracting each patient's mean"),
            (ari["trajectory_kmeans", False], "DTW k-means ARI", "Raw hourly ICP, for comparison"),
        ]
    else:
        metrics = pd.read_csv(root_path("results", "default_cohort_metrics.csv"))
        m = metrics.set_index("method").loc[key]
        cohort = "default synthetic cohort"
        tiles = [
            (m.ari, f"ARI vs true states{label}", "1 = perfect agreement, 0 = chance"),
            (m.stability, f"Stability{label}", "Agreement between refits on 80% of patients"),
            (m.silhouette, f"Silhouette{label}", "Internal compactness; not the same as accuracy"),
        ]
    tiles = [(f"{value:.2f}", label, tip) for value, label, tip in tiles]
    family = "Studies using this method family in Tas et al. 2025"
    tiles.append((f"{review or 0} / 18", "Reviewed studies", family))
    cells = "".join(
        f'<div class="glance-tile" title="{tip}"><div class="glance-value">{value}</div>'
        f'<div class="glance-label">{label}</div></div>'
        for value, label, tip in tiles
    )
    note = f"On the {cohort}. Tip: hover over a number to see what it means."
    html = f'<div class="glance">{cells}</div><p class="glance-note">{note}</p>'
    return f"```{{=html}}\n{html}\n```\n"
