"""Stability: would we get the same clusters from a slightly different cohort?

Resampling is done at the **patient** level. Windows from one patient are strongly
correlated, so resampling windows would overstate stability, much as treating repeated
measurements as independent overstates certainty.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from ..methods import ClusterMethod
from ..pipeline import WindowData


def _segment_lengths(meta_subset) -> list[int]:
    return meta_subset.groupby("segment", sort=False).size().tolist()


def subsample_stability(
    make: Callable[[int], ClusterMethod],
    data: WindowData,
    n_runs: int = 10,
    frac: float = 0.8,
    seed: int = 0,
) -> dict[str, float]:
    """Fit on random subsets of patients and compare the resulting labelings.

    Each run fits ``make(run_seed)`` on ``frac`` of the patients (without replacement) and
    then labels *all* windows with ``predict``. Agreement is the mean pairwise ARI between
    runs on all windows (1 = perfectly stable).

    Two sources of variation are mixed on purpose: each run uses a different patient subset
    *and* a different random seed, as an analyst repeating the study would. With
    ``frac = 0.8`` about 64% of the cohort is in the
    training set of both runs (80% of each run's patients). For HDBSCAN, noise
    (-1) counts as a label of its own in the ARI. The design follows the "refit, then
    predict on common data" approach of Lange et al. (2004).

    Returns ``{"stability": mean pairwise ARI, "stability_sd": its SD,
    "ari_mean": mean ARI vs truth across runs}``.
    """
    rng = np.random.default_rng(seed)
    patients = data.meta["patient"].unique()
    n_pick = max(2, int(round(frac * len(patients))))
    all_labels = []
    for r in range(n_runs):
        chosen = set(rng.choice(patients, n_pick, replace=False))
        idx = data.meta["patient"].isin(chosen).to_numpy()
        m = make(r)
        m.fit(data.X[idx], _segment_lengths(data.meta[idx]))
        all_labels.append(m.predict(data.X, data.lengths))
    pair = [adjusted_rand_score(a, b) for a, b in combinations(all_labels, 2)]
    truth = [adjusted_rand_score(data.y, lab) for lab in all_labels]
    return {
        "stability": float(np.mean(pair)),
        "stability_sd": float(np.std(pair)),
        "ari_mean": float(np.mean(truth)),
    }


def seed_stability(
    make: Callable[[int], ClusterMethod],
    X: np.ndarray,
    n_runs: int = 5,
    lengths: list[int] | None = None,
) -> float:
    """Mean pairwise ARI between fits that differ only in their random seed."""
    labels = [make(r).fit(X, lengths).labels_ for r in range(n_runs)]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]))
