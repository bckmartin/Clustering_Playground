"""Building blocks for continuous physiological signals."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .states import SIGNALS, StateProfile

# Slow physiological variability within a state (not controlled by `shape`), per signal.
PHYSIO_SD = {"icp": 1.5, "map": 4.0, "pbto2": 2.0, "hr": 4.0, "eeg_adr": 0.05}
# White measurement noise at noise = 1, per signal.
MEASUREMENT_SD = {"icp": 0.6, "map": 1.5, "pbto2": 0.8, "hr": 2.0, "eeg_adr": 0.05}
# Between-patient baseline offsets at heterogeneity = 1, per signal.
PATIENT_OFFSET_SD = {"icp": 3.0, "map": 7.0, "pbto2": 4.0, "hr": 9.0, "eeg_adr": 0.08}
# Lower/upper physical limits used to clip simulated values.
LIMITS = {
    "icp": (-3, 90),
    "map": (30, 180),
    "pbto2": (0, 80),
    "hr": (30, 200),
    "eeg_adr": (0.02, 3.0),
}


def ar1(n: int, tau: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) process with correlation time ``tau`` (in samples) and std ``sd``."""
    phi = float(np.exp(-1.0 / max(tau, 1e-9)))
    eps = rng.normal(0.0, sd * np.sqrt(1.0 - phi**2), n)
    x = lfilter([1.0], [1.0, -phi], eps)
    # Start in the stationary distribution instead of at zero.
    x += rng.normal(0.0, sd) * phi ** np.arange(n)
    return x


def smooth(x: np.ndarray, tau: float) -> np.ndarray:
    """First-order low-pass (exponential smoothing) with time constant ``tau`` samples.

    Used so that state changes ramp over a few minutes instead of jumping instantly.
    """
    if tau <= 0:
        return x.astype(float)
    a = float(np.exp(-1.0 / tau))
    y = lfilter([1.0 - a], [1.0, -a], x - x[0]) + x[0]
    return y


def minute_targets(
    states: np.ndarray,
    profiles: list[StateProfile],
    severity: np.ndarray,
    shape: float,
    offsets: dict[str, float],
    icp_trend: np.ndarray,
    rng: np.random.Generator,
    transition_tau_min: float = 4.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Noise-free minute-level signal levels and the ICP/MAP coupling gain.

    Returns
    -------
    targets
        Dict of minute-level arrays for each signal in :data:`SIGNALS`.
    gain
        Minute-level ICP-on-MAP gain, which determines PRx.
    """
    n = len(states)
    z = severity
    targets: dict[str, np.ndarray] = {}
    for s in SIGNALS:
        level = np.array([p.means[s] for p in profiles])[states]
        load = np.array([p.loadings.get(s, 0.0) for p in profiles])[states]
        curv = np.array([p.curvature.get(s, 0.0) for p in profiles])[states]
        within = shape * (load * z + curv * (z**2 - 1.0))
        physio = ar1(n, tau=20.0, sd=PHYSIO_SD[s], rng=rng)
        targets[s] = smooth(level + within, transition_tau_min) + physio + offsets[s]
    targets["icp"] = targets["icp"] + icp_trend
    gain = smooth(np.array([p.ar_gain for p in profiles])[states], transition_tau_min)
    return targets, gain


def to_rate(
    minute_values: np.ndarray, period_s: float, start_offset_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate a minute-level curve onto a device's own sampling grid.

    Returns ``(times_s, values)``. Each device starts at its own offset, so different
    devices are never perfectly aligned (as in a real ICU).
    """
    n_minutes = len(minute_values)
    t_end = n_minutes * 60.0
    times = np.arange(start_offset_s, t_end, period_s)
    minute_times = np.arange(n_minutes) * 60.0 + 30.0
    return times, np.interp(times, minute_times, minute_values)


def couple_icp_map(
    icp_level: np.ndarray,
    map_level: np.ndarray,
    gain: np.ndarray,
    rng: np.random.Generator,
    period_s: float,
    wave_sd: float = 4.0,
    own_sd: float = 1.5,
    wave_tau_s: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Add slow vasogenic waves to MAP and make ICP respond with a state-dependent gain.

    ``MAP = level + w(t)`` and ``ICP = level + gain(t) * w(t) + e(t)``, where ``w`` and
    ``e`` are slow AR(1) processes (period ~ minutes). The correlation between ICP and MAP
    over a 5-minute window, i.e. PRx, is then roughly
    ``gain * sd_w / sqrt(gain**2 * sd_w**2 + sd_e**2)``. Measured PRx is closer to zero than
    this formula suggests, because measurement noise and the slower physiological drifts
    also enter the correlation, and a 5-minute correlation is itself very noisy.
    """
    n = len(icp_level)
    tau = wave_tau_s / period_s
    w = ar1(n, tau, wave_sd, rng)
    e = ar1(n, tau, own_sd, rng)
    return icp_level + gain * w + e, map_level + w


def clip(signal: str, x: np.ndarray) -> np.ndarray:
    """Clip values to the physical limits of a signal."""
    lo, hi = LIMITS[signal]
    return np.clip(x, lo, hi)
