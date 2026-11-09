"""Shared toy data for mechanism figures."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def toy_data(n: int = 500, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """A small 2-D view of the synthetic cohort: z-scored ICP and PbtO2 of 10-min windows.

    Returns ``(X, y, feature_names)`` with ``n`` randomly chosen windows and their true states.
    ICP and PbtO2 are chosen because they separate the four states reasonably in 2-D, so a
    reader can follow each algorithm by eye.
    """
    from ...pipeline import PipelineConfig, run_pipeline
    from ...synth import SynthConfig, generate_cohort

    cohort = generate_cohort(SynthConfig(n_patients=20, seed=seed))
    data = run_pipeline(cohort, PipelineConfig())
    cols = [data.feature_names.index("icp"), data.feature_names.index("pbto2")]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data.X), size=min(n, len(data.X)), replace=False)
    X = data.X_raw[idx][:, cols]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, data.y[idx], ["ICP (z-score)", "PbtO₂ (z-score)"]
