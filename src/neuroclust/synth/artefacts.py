"""Measurement artefacts and missing data.

Every injector returns a *new* array plus a boolean mask marking affected samples, so
the ground truth of where artefacts are is kept for testing artefact detection.

Artefact types (each modelled on a common bedside cause):

* **spike**: short excursions, e.g. coughing or suctioning (ICP), a line flush (MAP),
  ECG lead noise (HR) or muscle artefact (EEG);
* **flat line**: a disconnected or clamped transducer reports a constant value;
* **drift**: slow zero drift of an ICP probe (a known issue with parenchymal sensors).
  Drift is *not* detectable from a single signal, which is a useful lesson in itself;
* **gap**: data simply missing (probe out, monitor disconnected, export failure).
"""

from __future__ import annotations

import numpy as np

# (amplitude low, amplitude high, duration low s, duration high s); amplitude is additive.
SPIKE_SPECS = {
    "icp": (15.0, 45.0, 20.0, 90.0),
    "map": (90.0, 180.0, 20.0, 60.0),
    "hr": (30.0, 80.0, 10.0, 60.0),  # sign drawn separately: drop-outs and double-counting
    "eeg_adr": (0.5, 1.5, 30.0, 120.0),
    "pbto2": (8.0, 20.0, 60.0, 180.0),
}
FLATLINE_DURATION_S = (300.0, 1800.0)
FLATLINE_SIGNALS = ("icp", "map", "pbto2")


def _events(rate_per_day: float, duration_s: float, rng: np.random.Generator) -> int:
    return int(rng.poisson(rate_per_day * duration_s / 86400.0))


def inject_spikes(
    times: np.ndarray, x: np.ndarray, signal: str, rate_per_day: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Add short, large excursions with a sharp onset and decay."""
    x = x.copy()
    mask = np.zeros(len(x), dtype=bool)
    if signal not in SPIKE_SPECS or len(x) == 0:
        return x, mask
    a_lo, a_hi, d_lo, d_hi = SPIKE_SPECS[signal]
    for _ in range(_events(rate_per_day, times[-1] - times[0], rng)):
        t0 = rng.uniform(times[0], times[-1])
        dur = rng.uniform(d_lo, d_hi)
        amp = rng.uniform(a_lo, a_hi)
        if signal == "hr" and rng.random() < 0.4:
            amp = -amp
        idx = (times >= t0) & (times < t0 + dur)
        if not idx.any():
            continue
        phase = (times[idx] - t0) / dur
        x[idx] += amp * np.sin(np.pi * phase) ** 0.5  # fast rise, plateau, fast fall
        mask[idx] = True
    return x, mask


def inject_flatlines(
    times: np.ndarray, x: np.ndarray, rate_per_day: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Replace segments by a constant: either zero (disconnected) or the last value (frozen)."""
    x = x.copy()
    mask = np.zeros(len(x), dtype=bool)
    if len(x) == 0:
        return x, mask
    for _ in range(_events(rate_per_day, times[-1] - times[0], rng)):
        t0 = rng.uniform(times[0], times[-1])
        dur = rng.uniform(*FLATLINE_DURATION_S)
        idx = np.flatnonzero((times >= t0) & (times < t0 + dur))
        if len(idx) == 0:
            continue
        x[idx] = 0.0 if rng.random() < 0.5 else x[idx[0]]
        mask[idx] = True
    return x, mask


def drift(times: np.ndarray, max_slope_per_day: float, rng: np.random.Generator) -> np.ndarray:
    """Linear zero drift (mmHg) with a random slope in ``[-max, +max]`` per day."""
    slope = rng.uniform(-max_slope_per_day, max_slope_per_day)
    return slope * (times - times[0]) / 86400.0


def gap_mask(
    times: np.ndarray, missing_fraction: float, rng: np.random.Generator, mean_gap_s: float = 1800
) -> np.ndarray:
    """Boolean mask of missing samples: random gaps whose total covers ~``missing_fraction``."""
    mask = np.zeros(len(times), dtype=bool)
    if missing_fraction <= 0 or len(times) == 0:
        return mask
    span = times[-1] - times[0]
    n_gaps = rng.poisson(missing_fraction * span / mean_gap_s)
    for _ in range(n_gaps):
        t0 = rng.uniform(times[0], times[-1])
        dur = rng.exponential(mean_gap_s)
        mask[(times >= t0) & (times < t0 + dur)] = True
    return mask
