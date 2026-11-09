"""Generate a synthetic multimodal neuromonitoring cohort with known ground truth.

Example::

    from neuroclust.synth import SynthConfig, generate_cohort
    cohort = generate_cohort(SynthConfig(n_patients=20, duration_h=24, seed=1))
    p = cohort.patients[0]
    p.signals["icp"]          # pd.Series, index = seconds since monitoring start
    p.states                  # true state per minute (int, see STATE_KEYS)
    p.trajectory              # "improving" | "stable" | "deteriorating"

Each patient gets its own random stream derived from ``(seed, patient index)`` and its
trajectory from a fixed block assignment, so a cohort of 40 patients contains exactly the
same first 20 patients as a cohort of 20. This makes sample-size experiments nested and fair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import from_dict, load_yaml
from . import artefacts as art
from .markov import (
    TRAJECTORY_KEYS,
    burden_curve,
    entry_weights,
    imbalance_split,
    simulate_states,
)
from .signals import (
    MEASUREMENT_SD,
    PATIENT_OFFSET_SD,
    ar1,
    clip,
    couple_icp_map,
    minute_targets,
    to_rate,
)
from .states import N_STATES, SIGNALS, STATE_KEYS, separated_profiles


@dataclass
class SynthConfig:
    """All generator parameters. Every realistic difficulty has its own knob.

    Attributes
    ----------
    n_patients, duration_h, seed
        Cohort size, recording length per patient and the master seed.
    separation
        Distance between state means (1 = reference, 0 = identical states).
    shape
        Strength of within-state elongation/curvature (0 = roughly spherical clusters).
    imbalance
        0 = equal long-run state occupancy. Larger values make occupancy decay as
        ``exp(-imbalance * k)`` over the states in canonical order: stable most common,
        hypoxia rarest (1.0 targets about 64 / 24 / 9 / 3 %). It changes both how often
        and how long states occur; see :func:`~neuroclust.synth.markov.imbalance_split`.
    heterogeneity
        Scale of between-patient baseline offsets (0 = all patients share one baseline).
    noise
        Scale of white measurement noise.
    artefacts_per_day
        Expected number of each artefact type (spike, flat line) per signal per day.
    drift_max_per_day
        Maximum ICP zero drift in mmHg/day (0 disables drift).
    missing_fraction
        Approximate fraction of each signal lost in random gaps.
    missing_modality_prob
        Probability that a patient has no PbtO2 or no EEG at all (probe never placed).
    mean_dwell_min
        Mean time (minutes) spent in a state before leaving it, per state or one value.
    trajectory_mix
        Proportions of improving / stable / deteriorating patients.
    trajectory_strength
        How strongly the trajectory changes state occupancy and the ICP trend over time.
    icp_trend_mmhg
        ICP change over the full recording per trajectory, before scaling by strength.
    sampling_period_s
        Each device's sampling period in seconds (devices are not aligned).
    severity_tau_min
        Correlation time of the within-state latent severity factor.
    """

    n_patients: int = 40
    duration_h: float = 24.0
    seed: int = 0
    separation: float = 1.0
    shape: float = 0.5
    imbalance: float = 0.0
    heterogeneity: float = 1.0
    noise: float = 1.0
    artefacts_per_day: float = 4.0
    drift_max_per_day: float = 2.0
    missing_fraction: float = 0.03
    missing_modality_prob: float = 0.0
    mean_dwell_min: float | list[float] = 75.0
    trajectory_mix: list[float] = field(default_factory=lambda: [1 / 3, 1 / 3, 1 / 3])
    trajectory_strength: float = 1.0
    icp_trend_mmhg: dict[str, float] = field(
        default_factory=lambda: {"improving": -4.0, "stable": 0.0, "deteriorating": 6.0}
    )
    sampling_period_s: dict[str, float] = field(
        default_factory=lambda: {
            "icp": 10.0,
            "map": 10.0,
            "hr": 5.0,
            "pbto2": 60.0,
            "eeg_adr": 30.0,
        }
    )
    severity_tau_min: float = 30.0

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> SynthConfig:
        data = load_yaml(path)
        data = data.get("synth", data)
        data.update(overrides)
        return from_dict(cls, data)

    def replace(self, **changes) -> SynthConfig:
        """Return a copy with some fields changed (used by experiment sweeps)."""
        from dataclasses import replace

        return replace(self, **changes)


@dataclass
class Patient:
    """One synthetic patient.

    ``signals[s]`` holds NaN where data is missing; ``artefact_masks[s]`` marks samples
    corrupted by an injected artefact (same index as the signal).
    """

    pid: str
    trajectory: str
    signals: dict[str, pd.Series]
    states: np.ndarray
    burden: np.ndarray
    offsets: dict[str, float]
    artefact_masks: dict[str, np.ndarray]

    @property
    def n_minutes(self) -> int:
        return len(self.states)

    def state_series(self) -> pd.Series:
        """True state per minute as a Series indexed by minute start (seconds)."""
        return pd.Series(self.states, index=np.arange(self.n_minutes) * 60.0, name="state")


@dataclass
class Cohort:
    """A list of patients plus the config that produced them."""

    config: SynthConfig
    patients: list[Patient]

    def __len__(self) -> int:
        return len(self.patients)

    @property
    def state_keys(self) -> tuple[str, ...]:
        return STATE_KEYS

    def trajectory_labels(self) -> np.ndarray:
        return np.array([TRAJECTORY_KEYS.index(p.trajectory) for p in self.patients])

    def state_occupancy(self) -> pd.Series:
        """Fraction of all minutes spent in each true state."""
        counts = np.bincount(np.concatenate([p.states for p in self.patients]), minlength=N_STATES)
        return pd.Series(counts / counts.sum(), index=STATE_KEYS)


def _assign_trajectories(cfg: SynthConfig) -> list[str]:
    """Assign trajectories in shuffled blocks so that cohorts are nested and balanced.

    Patients are taken in consecutive blocks of 12. Each block holds the trajectories in
    the proportions of ``trajectory_mix`` (rounded) and is shuffled with its own seed.
    Because block ``j`` never depends on ``n_patients``, patient ``i`` has the same
    trajectory in a cohort of 20 as in a cohort of 200.
    """
    block = 12
    mix = np.asarray(cfg.trajectory_mix, dtype=float)
    counts = np.floor(mix / mix.sum() * block).astype(int)
    for i in np.argsort(-(mix / mix.sum() * block - counts))[: block - counts.sum()]:
        counts[i] += 1
    template = np.repeat(np.array(TRAJECTORY_KEYS), counts)
    labels: list[str] = []
    for j in range(int(np.ceil(cfg.n_patients / block))):
        rng = np.random.default_rng([cfg.seed, 10_000_000, j])
        labels.extend(rng.permutation(template).tolist())
    return labels[: cfg.n_patients]


def generate_patient(cfg: SynthConfig, index: int, trajectory: str) -> Patient:
    """Generate one patient. Deterministic given ``(cfg, index, trajectory)``."""
    rng = np.random.default_rng([cfg.seed, index])
    n_min = int(round(cfg.duration_h * 60))
    profiles = separated_profiles(cfg.separation)

    # 1. Latent ground truth: burden curve -> Markov state sequence.
    burden = burden_curve(trajectory, n_min, rng, cfg.trajectory_strength)
    weights = entry_weights(burden, cfg.imbalance, N_STATES)
    dwell = np.broadcast_to(np.asarray(cfg.mean_dwell_min, dtype=float), (N_STATES,))
    dwell = dwell * imbalance_split(cfg.imbalance, N_STATES)[1]
    states = simulate_states(weights, dwell, rng)

    # 2. Noise-free minute-level physiology.
    offsets = {s: float(rng.normal(0, PATIENT_OFFSET_SD[s] * cfg.heterogeneity)) for s in SIGNALS}
    severity = ar1(n_min, cfg.severity_tau_min, 1.0, rng)
    trend = (
        cfg.icp_trend_mmhg.get(trajectory, 0.0) * cfg.trajectory_strength * np.linspace(0, 1, n_min)
    )
    targets, gain = minute_targets(states, profiles, severity, cfg.shape, offsets, trend, rng)

    # 3. Device-level signals at their own sampling rates.
    signals: dict[str, pd.Series] = {}
    masks: dict[str, np.ndarray] = {}
    period = cfg.sampling_period_s
    start = {s: float(rng.uniform(0, period[s])) for s in SIGNALS}

    # ICP and MAP share the bedside monitor clock so PRx can be computed from them.
    t_bp, icp = to_rate(targets["icp"], period["icp"], start["icp"])
    _, mapv = to_rate(targets["map"], period["icp"], start["icp"])
    _, g = to_rate(gain, period["icp"], start["icp"])
    icp, mapv = couple_icp_map(icp, mapv, g, rng, period["icp"])
    raw = {"icp": (t_bp, icp), "map": (t_bp, mapv)}
    for s in ("pbto2", "hr", "eeg_adr"):
        raw[s] = to_rate(targets[s], period[s], start[s])

    absent = set()
    if rng.random() < cfg.missing_modality_prob:
        absent.add(rng.choice(["pbto2", "eeg_adr"]))

    for s in SIGNALS:
        t, x = raw[s]
        x = x + rng.normal(0, MEASUREMENT_SD[s] * cfg.noise, len(x))
        if s == "icp" and cfg.drift_max_per_day > 0:
            x = x + art.drift(t, cfg.drift_max_per_day, rng)
        mask = np.zeros(len(x), dtype=bool)
        if cfg.artefacts_per_day > 0:
            x, m = art.inject_spikes(t, x, s, cfg.artefacts_per_day, rng)
            mask |= m
            if s in art.FLATLINE_SIGNALS:
                x, m = art.inject_flatlines(t, x, cfg.artefacts_per_day / 2, rng)
                mask |= m
        x = clip(s, x)
        missing = art.gap_mask(t, cfg.missing_fraction, rng)
        if s in absent:
            missing[:] = True
        x[missing] = np.nan
        signals[s] = pd.Series(x, index=pd.Index(t, name="time_s"), name=s)
        masks[s] = mask & ~missing

    return Patient(
        pid=f"P{index:03d}",
        trajectory=trajectory,
        signals=signals,
        states=states,
        burden=burden,
        offsets=offsets,
        artefact_masks=masks,
    )


def generate_cohort(cfg: SynthConfig | None = None) -> Cohort:
    """Generate a full cohort from a config (defaults if ``None``)."""
    cfg = cfg or SynthConfig()
    trajectories = _assign_trajectories(cfg)
    patients = [generate_patient(cfg, i, trajectories[i]) for i in range(cfg.n_patients)]
    return Cohort(cfg, patients)
