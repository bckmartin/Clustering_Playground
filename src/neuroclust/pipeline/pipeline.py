"""The preprocessing pipeline: raw device signals -> a feature matrix for clustering.

Steps (each can be switched off through :class:`PipelineConfig`):

1. artefact detection (range check, Hampel spike filter, flat-line detector)
2. alignment of all devices onto a common grid (10 s for ICP/MAP, 1 min for everything)
3. derived signals: CPP = MAP - ICP and PRx (moving correlation of 10-s MAP and ICP)
4. gap filling (short gaps only)
5. windowing: aggregate minutes into analysis windows (e.g. 10 min or 1 h)
6. missing-value handling for windows, then feature scaling
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import from_dict, load_yaml
from ..synth import SIGNALS, Cohort, Patient
from . import steps

FEATURES = ("icp", "map", "cpp", "prx", "pbto2", "hr", "eeg_adr")
DEFAULT_FEATURES = ("icp", "map", "prx", "pbto2", "hr", "eeg_adr")


@dataclass
class PipelineConfig:
    """Switches and parameters of the preprocessing pipeline."""

    remove_artefacts: bool = True
    range_check: bool = True
    hampel: bool = True
    hampel_window_s: float = 600.0
    hampel_sigmas: float = 4.0
    flatline: bool = True
    flatline_min_s: float = 120.0
    artefact_margin_s: float = 30.0
    fill_max_gap_min: int = 5
    window_min: int = 10
    stats: list[str] = field(default_factory=lambda: ["mean"])
    min_coverage: float = 0.5
    # CPP is left out by default: CPP = MAP - ICP is an exact linear combination, which
    # double-weights pressure in distance-based methods and makes full covariance matrices
    # singular (GMM, HMM). It is still computed and available for profiles.
    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    missing: str = "drop"  # "drop" windows with any NaN, or "median" impute
    scaling: str = "standard"  # "standard" | "robust" | "none"
    per_patient_scaling: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> PipelineConfig:
        data = load_yaml(path)
        data = data.get("pipeline", data)
        data.update(overrides)
        return from_dict(cls, data)

    def replace(self, **changes) -> PipelineConfig:
        from dataclasses import replace

        return replace(self, **changes)


@dataclass
class WindowData:
    """Output of the pipeline: one row per (patient, window).

    Attributes
    ----------
    X
        Scaled feature matrix, rows ordered by patient then time.
    X_raw
        The same features before scaling (in physical units), for profiles and radar plots.
    feature_names
        Column names of ``X``.
    meta
        DataFrame with ``patient``, ``t_start_s``, ``state`` (true majority state),
        ``purity`` (share of the window in that state), ``trajectory`` and ``segment``
        (runs of consecutive windows; see :attr:`lengths`).
    minutes
        Per-patient minute-level DataFrames (after cleaning), for plotting.
    profiles
        Window means of *all* variables in physical units (including CPP even when it is not
        a clustering feature), same rows as ``X``. Used for cluster profiles and radar plots.
    """

    X: np.ndarray
    X_raw: np.ndarray
    feature_names: list[str]
    meta: pd.DataFrame
    minutes: dict[str, pd.DataFrame]
    config: PipelineConfig
    profiles: pd.DataFrame | None = None

    @property
    def y(self) -> np.ndarray:
        return self.meta["state"].to_numpy()

    @property
    def groups(self) -> np.ndarray:
        return self.meta["patient"].to_numpy()

    @property
    def lengths(self) -> list[int]:
        """Lengths of runs of consecutive windows (for sequence models such as HMMs).

        A run ends at a patient boundary *and* wherever windows were dropped for missing
        data, so a sequence model never treats two windows hours apart as neighbours.
        """
        return self.meta.groupby("segment", sort=False).size().tolist()


def clean_signal(x: pd.Series, signal: str, cfg: PipelineConfig) -> tuple[pd.Series, np.ndarray]:
    """Detect artefacts in one raw signal and set them to NaN. Returns ``(clean, mask)``."""
    mask = np.zeros(len(x), dtype=bool)
    if not cfg.remove_artefacts or len(x) < 3:
        return x.copy(), mask
    period = float(np.median(np.diff(x.index.to_numpy())))
    if cfg.range_check:
        mask |= steps.range_mask(x, signal)
    if cfg.flatline:
        mask |= steps.flatline_mask(x, max(3, int(cfg.flatline_min_s / period)))
    if cfg.hampel:
        # At least 21 samples, so slow signals (PbtO2 at 1/min) get enough context.
        window = max(21, int(cfg.hampel_window_s / period) | 1)
        mask |= steps.hampel_mask(x.where(~mask), window, cfg.hampel_sigmas)
    mask = steps.dilate(mask, int(round(cfg.artefact_margin_s / period)))
    return x.where(~mask), mask


def patient_minutes(patient: Patient, cfg: PipelineConfig) -> pd.DataFrame:
    """Steps 1-4 for one patient: a cleaned, aligned minute-level DataFrame."""
    duration = patient.n_minutes * 60.0
    clean = {s: clean_signal(patient.signals[s], s, cfg)[0] for s in SIGNALS}

    # ICP and MAP on the 10-s grid for CPP and PRx.
    icp10 = steps.to_grid(clean["icp"], 10.0, duration)
    map10 = steps.to_grid(clean["map"], 10.0, duration)
    prx10 = steps.compute_prx(icp10, map10)
    cpp10 = steps.compute_cpp(icp10, map10)

    cols = {s: steps.to_grid(clean[s], 60.0, duration) for s in SIGNALS}
    cols["cpp"] = steps.to_grid(cpp10, 60.0, duration)
    # PRx is sampled once per minute: the centred 5-minute correlation at mid-minute.
    mid = prx10[prx10.index % 60.0 == 30.0]
    prx_min = pd.Series(mid.to_numpy(), index=mid.index - 30.0)
    cols["prx"] = prx_min.reindex(cols["icp"].index)
    df = pd.DataFrame(cols)[list(FEATURES)]
    df = steps.fill_gaps(df, cfg.fill_max_gap_min)
    df.index.name = "t_start_s"
    return df


def run_pipeline(cohort: Cohort, cfg: PipelineConfig | None = None) -> WindowData:
    """Run the full pipeline on a cohort and return a :class:`WindowData`."""
    cfg = cfg or PipelineConfig()
    frames, metas, profiles, minutes = [], [], [], {}
    for p in cohort.patients:
        mdf = patient_minutes(p, cfg)
        minutes[p.pid] = mdf
        wdf = steps.aggregate_windows(
            mdf[cfg.features], cfg.window_min, tuple(cfg.stats), cfg.min_coverage
        )
        wdf = wdf[_columns(cfg)]
        prof = steps.aggregate_windows(
            mdf[list(FEATURES)], cfg.window_min, ("mean",), cfg.min_coverage
        )
        labels, purity = steps.window_truth(p.states, cfg.window_min)
        meta = pd.DataFrame(
            {
                "patient": p.pid,
                "t_start_s": wdf.index.to_numpy(),
                "state": labels[: len(wdf)],
                "purity": purity[: len(wdf)],
                "trajectory": p.trajectory,
            }
        )
        frames.append(wdf.reset_index(drop=True))
        profiles.append(prof.reset_index(drop=True))
        metas.append(meta)

    feats = pd.concat(frames, ignore_index=True)
    prof_all = pd.concat(profiles, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    if cfg.missing == "drop":
        keep = feats.notna().all(axis=1).to_numpy()
        feats, meta = feats[keep].reset_index(drop=True), meta[keep].reset_index(drop=True)
        prof_all = prof_all[keep].reset_index(drop=True)
    elif cfg.missing == "median":
        feats = feats.fillna(feats.median())
        feats = feats.fillna(0.0)  # a feature missing for everyone
    else:
        raise ValueError(f"unknown missing strategy {cfg.missing!r}")

    # Segment id: a new segment starts at each patient and after every dropped window.
    step = cfg.window_min * 60.0
    new_seg = (meta["patient"] != meta["patient"].shift()) | (meta["t_start_s"].diff() != step)
    meta["segment"] = new_seg.cumsum() - 1

    X_raw = feats.to_numpy(dtype=float)
    groups = meta["patient"].to_numpy() if cfg.per_patient_scaling else None
    X = steps.scale(X_raw, cfg.scaling, groups)
    return WindowData(X, X_raw, list(feats.columns), meta, minutes, cfg, prof_all)


def _columns(cfg: PipelineConfig) -> list[str]:
    cols = []
    for stat in cfg.stats:
        for f in cfg.features:
            cols.append(f if stat == "mean" else f"{f}_{stat}")
    return cols


def patient_trajectories(
    data: WindowData | dict[str, pd.DataFrame], variable: str = "icp", window_min: int = 60
) -> tuple[np.ndarray, list[str]]:
    """Per-patient time series of one variable aggregated to ``window_min`` (default hourly).

    Returns ``(array of shape (n_patients, n_windows), patient ids)``. Remaining gaps are
    linearly interpolated (and edge-filled) so every trajectory is complete.
    """
    minutes = data.minutes if isinstance(data, WindowData) else data
    rows, pids = [], []
    for pid, mdf in minutes.items():
        w = steps.aggregate_windows(mdf[[variable]], window_min, ("mean",), 0.25)[variable]
        rows.append(w.interpolate(limit_direction="both").to_numpy())
        pids.append(pid)
    n = min(len(r) for r in rows)
    return np.vstack([r[:n] for r in rows]), pids
