"""Latent physiological states and their signal profiles.

Each state is described by:

* ``means``: the typical level of each slowly varying signal while in that state;
* ``ar_gain``: how strongly ICP follows slow MAP waves. A gain near or below zero
  means intact cerebrovascular pressure reactivity (vessels counter-regulate, PRx <= 0);
  a large positive gain means a pressure-passive bed (PRx > 0.3). PRx is therefore
  *not* sampled directly: it emerges from the simulated coupling and is computed by
  the pipeline as a moving correlation, exactly as on a real monitor;
* ``loadings`` and ``curvature``: how a slow latent "severity" factor moves the signals
  within the state. These are switched on by ``SynthConfig.shape`` and make clusters
  elongated (loadings) and curved (curvature) instead of spherical.

The numbers are physiologically *plausible*, chosen to resemble typical ranges
reported in the TBI monitoring literature. They are **not** clinically validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Slowly varying signals that the generator controls directly. CPP and PRx are derived.
SIGNALS = ("icp", "map", "pbto2", "hr", "eeg_adr")


@dataclass(frozen=True)
class StateProfile:
    """Signal profile of one latent state."""

    key: str
    means: dict[str, float]
    ar_gain: float
    loadings: dict[str, float] = field(default_factory=dict)
    curvature: dict[str, float] = field(default_factory=dict)


STATE_PROFILES: tuple[StateProfile, ...] = (
    StateProfile(
        key="stable",
        means={"icp": 10.0, "map": 88.0, "pbto2": 26.0, "hr": 72.0, "eeg_adr": 0.75},
        ar_gain=-0.05,
        loadings={"map": 4.0, "hr": 4.0, "pbto2": 2.0},
        curvature={"icp": 0.8},
    ),
    StateProfile(
        key="intracranial_hypertension",
        means={"icp": 27.0, "map": 98.0, "pbto2": 18.0, "hr": 88.0, "eeg_adr": 0.50},
        ar_gain=0.12,
        loadings={"icp": 4.5, "map": 3.0, "pbto2": -3.0, "hr": 4.0, "eeg_adr": -0.06},
        curvature={"pbto2": -2.0, "map": 2.0},
    ),
    StateProfile(
        key="impaired_autoregulation",
        means={"icp": 15.0, "map": 80.0, "pbto2": 20.0, "hr": 80.0, "eeg_adr": 0.55},
        ar_gain=0.35,
        loadings={"map": 6.0, "icp": 2.5, "pbto2": 2.5},
        curvature={"icp": 1.5, "hr": 3.0},
    ),
    StateProfile(
        key="hypoxia",
        means={"icp": 13.0, "map": 76.0, "pbto2": 9.0, "hr": 98.0, "eeg_adr": 0.32},
        ar_gain=0.06,
        loadings={"pbto2": -3.0, "hr": 6.0, "eeg_adr": -0.08},
        curvature={"pbto2": 1.5, "eeg_adr": 0.05},
    ),
)

STATE_KEYS: tuple[str, ...] = tuple(p.key for p in STATE_PROFILES)
N_STATES = len(STATE_PROFILES)


def separated_profiles(separation: float) -> list[StateProfile]:
    """Return state profiles with means and gains pulled towards (or pushed from) the grand mean.

    ``separation = 1`` keeps the reference profiles, ``0`` makes all states identical,
    values above 1 exaggerate the differences.
    """
    grand = {s: sum(p.means[s] for p in STATE_PROFILES) / N_STATES for s in SIGNALS}
    grand_gain = sum(p.ar_gain for p in STATE_PROFILES) / N_STATES
    out = []
    for p in STATE_PROFILES:
        means = {s: grand[s] + separation * (p.means[s] - grand[s]) for s in SIGNALS}
        gain = grand_gain + separation * (p.ar_gain - grand_gain)
        out.append(StateProfile(p.key, means, gain, dict(p.loadings), dict(p.curvature)))
    return out
