"""Patient trajectories and the time-varying Markov chain that drives latent states.

Two levels of ground truth:

* a **trajectory** per patient (improving / stable / deteriorating) defines a slow
  "burden" curve ``b(t)`` in [0, 1];
* **states** evolve minute by minute as a Markov chain. Each state has a mean dwell
  time (persistence). When the chain leaves a state, the next state is drawn with
  weights that depend on the current burden: a high burden favours pathological
  states, a low burden favours the stable state.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

TRAJECTORY_KEYS = ("improving", "stable", "deteriorating")


def burden_curve(
    trajectory: str, n_minutes: int, rng: np.random.Generator, strength: float = 1.0
) -> np.ndarray:
    """Slow pathological burden ``b(t)`` in [0, 1] for one patient.

    Improving patients go from high to low burden, deteriorating patients from low to
    high, stable patients hover around the middle. The timing of the change (sigmoid
    midpoint and steepness) varies between patients.
    """
    t = np.linspace(0.0, 1.0, n_minutes)
    midpoint = rng.uniform(0.3, 0.7)
    steepness = rng.uniform(6.0, 14.0)
    s = 1.0 / (1.0 + np.exp(-steepness * (t - midpoint)))
    amp = 0.35 * strength
    if trajectory == "improving":
        b = 0.5 + amp - 2 * amp * s
    elif trajectory == "deteriorating":
        b = 0.5 - amp + 2 * amp * s
    elif trajectory == "stable":
        b = 0.5 + 0.05 * np.sin(2 * np.pi * t * rng.uniform(0.5, 1.5) + rng.uniform(0, 6.3))
    else:
        raise ValueError(f"unknown trajectory {trajectory!r}")
    return np.clip(b, 0.0, 1.0)


def base_entry_weights(target_occupancy: np.ndarray) -> np.ndarray:
    """Entry weights that give a desired long-run occupancy (with equal dwell times).

    When leaving state ``j`` we jump to ``k != j`` with probability ``w_k / (1 - w_j)``. The
    stationary distribution of this jump chain is proportional to ``w_k * (1 - w_k)``, so
    time spent in state ``k`` is proportional to ``w_k * (1 - w_k)`` (for equal dwell times).
    Simply using ``w = target`` therefore over-represents frequent states' *neighbours*;
    here we solve ``w_k (1 - w_k) ∝ target_k`` instead.
    """
    o = np.asarray(target_occupancy, dtype=float)
    o = o / o.sum()

    def residual(logits: np.ndarray) -> np.ndarray:
        w = np.exp(logits - logits.max())
        w /= w.sum()
        occ = w * (1 - w)
        return occ / occ.sum() - o

    sol = least_squares(residual, np.log(o), xtol=1e-12, ftol=1e-12)
    w = np.exp(sol.x - sol.x.max())
    return w / w.sum()


def imbalance_split(imbalance: float, n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Split a target occupancy ``∝ exp(-imbalance * k)`` into entry frequency and dwell time.

    With equal dwell times no state can occupy much more than half of the time (every
    episode of it must be followed by an episode of something else). So imbalance acts on
    both: the square root of the target occupancy sets how *often* a state is entered and
    the other square root sets how *long* it lasts. Returns ``(entry_target, dwell_factor)``,
    where ``dwell_factor`` has mean 1.
    """
    target = np.exp(-imbalance * np.arange(n_states))
    root = np.sqrt(target / target.sum())
    return root / root.sum(), root / root.mean()


def entry_weights(burden: np.ndarray, imbalance: float, n_states: int) -> np.ndarray:
    """Weights for entering each state, shape ``(n_minutes, n_states)``.

    State 0 is the stable state; states ``1..n-1`` are pathological. The base weights are
    the entry part of :func:`imbalance_split` (equal for ``imbalance = 0``). The patient's
    burden then tilts the weights over time: a burden above 0.5 favours the pathological
    states, below 0.5 the stable state.
    """
    base = base_entry_weights(imbalance_split(imbalance, n_states)[0])
    sign = np.where(np.arange(n_states) == 0, -1.0, 1.0)
    # Burden of 0.5 is neutral; the exponent shifts weight between stable and pathological.
    tilt = np.exp(np.outer(2.0 * (burden - 0.5), sign) * 1.6)
    w = base[None, :] * tilt
    return w / w.sum(axis=1, keepdims=True)


def simulate_states(
    weights: np.ndarray, mean_dwell_min: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Simulate a minute-resolution state sequence.

    Parameters
    ----------
    weights
        ``(n_minutes, n_states)`` entry weights from :func:`entry_weights`.
    mean_dwell_min
        Mean dwell time per state in minutes (geometric dwell distribution).
    """
    n_minutes, n_states = weights.shape
    stay = 1.0 - 1.0 / np.maximum(mean_dwell_min, 1.0)
    states = np.empty(n_minutes, dtype=np.int64)
    states[0] = rng.choice(n_states, p=weights[0])
    u = rng.random(n_minutes)
    for t in range(1, n_minutes):
        k = states[t - 1]
        if u[t] < stay[k]:
            states[t] = k
            continue
        w = weights[t].copy()
        w[k] = 0.0  # a "leave" event always moves to a different state
        states[t] = rng.choice(n_states, p=w / w.sum())
    return states
