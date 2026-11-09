"""Small, independently testable preprocessing steps.

Every function takes plain pandas/numpy objects and returns new ones; nothing is
modified in place. :mod:`neuroclust.pipeline.pipeline` chains them together and lets
each step be switched on or off.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Physiologically plausible ranges used by the range check. Values outside are artefacts.
PLAUSIBLE_RANGE = {
    "icp": (-5.0, 70.0),
    "map": (35.0, 160.0),
    "pbto2": (0.0, 70.0),
    "hr": (30.0, 180.0),
    "eeg_adr": (0.0, 2.5),
}


# --- 1. artefact detection ---------------------------------------------------------
def range_mask(x: pd.Series, signal: str) -> np.ndarray:
    """Flag samples outside the plausible range of ``signal``."""
    lo, hi = PLAUSIBLE_RANGE[signal]
    v = x.to_numpy()
    return (v < lo) | (v > hi)


def hampel_mask(x: pd.Series, window: int, n_sigmas: float = 4.0) -> np.ndarray:
    """Hampel filter: flag samples far from the rolling median in robust-sigma units.

    ``window`` is in samples (centred). The robust sigma is ``1.4826 * MAD``. At least half
    of the window must be valid, otherwise the sample is not judged (too little context).
    """
    min_periods = max(5, window // 2)
    med = x.rolling(window, center=True, min_periods=min_periods).median()
    mad = (x - med).abs().rolling(window, center=True, min_periods=min_periods).median()
    sigma = 1.4826 * mad
    # A floor on sigma avoids flagging everything in very quiet segments.
    floor = 0.25 * np.nanmedian(sigma.to_numpy()) if np.isfinite(sigma).any() else 0.0
    dev = (x - med).abs() / np.maximum(sigma, floor + 1e-12)
    return (dev > n_sigmas).to_numpy()


def flatline_mask(x: pd.Series, min_samples: int, tol: float = 1e-6) -> np.ndarray:
    """Flag runs of at least ``min_samples`` (nearly) identical consecutive values."""
    v = x.to_numpy()
    same = np.r_[False, np.abs(np.diff(v)) <= tol]
    mask = np.zeros(len(v), dtype=bool)
    run_start = None
    for i, s in enumerate(np.r_[same, False]):
        if s and run_start is None:
            run_start = i - 1
        elif not s and run_start is not None:
            if i - run_start >= min_samples:
                mask[run_start:i] = True
            run_start = None
    return mask


def dilate(mask: np.ndarray, n: int) -> np.ndarray:
    """Grow a boolean mask by ``n`` samples on each side (artefacts have ragged edges)."""
    if n <= 0 or not mask.any():
        return mask
    kernel = np.ones(2 * n + 1)
    return np.convolve(mask.astype(float), kernel, mode="same") > 0


# --- 2. alignment -------------------------------------------------------------------
def to_grid(x: pd.Series, step_s: float, duration_s: float, min_count: int = 1) -> pd.Series:
    """Average irregular samples into bins ``[k*step, (k+1)*step)`` on a common time grid.

    Bins with fewer than ``min_count`` valid samples become NaN. The result is indexed
    by bin start time (s), so every signal ends up on exactly the same grid.
    """
    n_bins = int(np.ceil(duration_s / step_s))
    t = x.index.to_numpy(dtype=float)
    v = x.to_numpy(dtype=float)
    ok = np.isfinite(v) & (t >= 0) & (t < n_bins * step_s)
    b = (t[ok] // step_s).astype(int)
    sums = np.bincount(b, weights=v[ok], minlength=n_bins)
    counts = np.bincount(b, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(counts >= min_count, sums / counts, np.nan)
    return pd.Series(out, index=np.arange(n_bins) * step_s, name=x.name)


# --- 3. derived signals -----------------------------------------------------------------
def compute_cpp(icp: pd.Series, map_: pd.Series) -> pd.Series:
    """Cerebral perfusion pressure, CPP = MAP - ICP (same grid required)."""
    return (map_ - icp).rename("cpp")


def compute_prx(
    icp: pd.Series, map_: pd.Series, window: int = 30, min_periods: int = 20, center: bool = True
) -> pd.Series:
    """Pressure reactivity index: moving Pearson correlation of MAP and ICP.

    PRx was introduced by Czosnyka et al. (1997). We use the common ICM+ convention:
    10-second means of ICP and MAP correlated over a moving window of 30 values (5 minutes).
    Inputs must be on a 10-s grid. A window with fewer than ``min_periods`` valid pairs
    (20, i.e. 3.3 minutes) gives NaN.

    ``center=True`` places each value in the middle of its 5-minute window. That is fine for
    retrospective analysis and keeps PRx aligned with the other features; a bedside monitor
    can only use a trailing window (``center=False``), which lags by about 2.5 minutes.
    """
    r = icp.rolling(window, min_periods=min_periods, center=center).corr(map_)
    return r.clip(-1, 1).rename("prx")


# --- 4. gaps ------------------------------------------------------------------------------
def fill_gaps(df: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Interpolate gaps of at most ``max_gap`` consecutive samples; longer gaps stay NaN."""
    if max_gap <= 0:
        return df.copy()
    out = df.copy()
    for c in out.columns:
        s = out[c]
        isna = s.isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        interp = s.interpolate(method="linear", limit_area="inside")
        fillable = isna & (run_len <= max_gap)
        out[c] = s.where(~fillable, interp)
    return out


# --- 5. windowing --------------------------------------------------------------------------
def aggregate_windows(
    df: pd.DataFrame, window: int, stats: tuple[str, ...] = ("mean",), min_coverage: float = 0.5
) -> pd.DataFrame:
    """Aggregate consecutive rows into non-overlapping windows of ``window`` rows.

    A feature is NaN when fewer than ``min_coverage`` of its values in the window are valid.
    Columns are named ``<signal>`` for the mean and ``<signal>_<stat>`` otherwise.
    """
    w = np.arange(len(df)) // window
    g = df.groupby(w)
    coverage = g.count() / g.size().to_numpy()[:, None]
    parts = []
    for stat in stats:
        a = g.agg(stat)
        a = a.where(coverage >= min_coverage)
        a.columns = [c if stat == "mean" else f"{c}_{stat}" for c in a.columns]
        parts.append(a)
    out = pd.concat(parts, axis=1)
    out.index = df.index[::window][: len(out)]
    return out


def window_truth(states: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Majority true state per window and its share of the window ("window purity")."""
    n = len(states) // window * window + (window if len(states) % window else 0)
    labels, purity = [], []
    for start in range(0, n, window):
        chunk = states[start : start + window]
        counts = np.bincount(chunk)
        labels.append(int(counts.argmax()))
        purity.append(counts.max() / len(chunk))
    return np.array(labels), np.array(purity)


# --- 6. scaling ---------------------------------------------------------------------------
def scale(X: np.ndarray, method: str = "standard", groups: np.ndarray | None = None) -> np.ndarray:
    """Scale features column-wise.

    ``method`` is ``"standard"`` (z-score), ``"robust"`` (median / IQR) or ``"none"``.
    If ``groups`` is given, scaling is done separately within each group (e.g. per
    patient), which removes between-patient offsets but also any real between-patient
    differences in level: a trade-off worth seeing.
    """
    if method == "none":
        return X.astype(float).copy()
    if groups is not None:
        out = np.empty_like(X, dtype=float)
        for g in np.unique(groups):
            idx = groups == g
            out[idx] = scale(X[idx], method)
        return out
    if method == "standard":
        center = np.nanmean(X, axis=0)
        spread = np.nanstd(X, axis=0)
    elif method == "robust":
        center = np.nanmedian(X, axis=0)
        q75, q25 = np.nanpercentile(X, [75, 25], axis=0)
        spread = q75 - q25
    else:
        raise ValueError(f"unknown scaling method {method!r}")
    spread = np.where(spread > 0, spread, 1.0)
    return (X - center) / spread
