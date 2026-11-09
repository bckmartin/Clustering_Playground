"""Evaluation: extrinsic (vs. truth), intrinsic, stability, tendency and temporal metrics."""

from __future__ import annotations

import numpy as np

from .extrinsic import accuracy_matched, ari, confusion, contingency, match_labels, nmi, purity
from .intrinsic import calinski_harabasz, davies_bouldin, silhouette
from .stability import seed_stability, subsample_stability
from .temporal import dwell_times, sequence_accuracy, switch_rate, transition_matrix
from .tendency import hopkins, hopkins_gaussian_null


def summarize(
    y_true: np.ndarray, labels: np.ndarray, X: np.ndarray, lengths: list[int] | None = None
) -> dict[str, float]:
    """All single-number metrics for one clustering, as a flat dict."""
    labels = np.asarray(labels)
    return {
        "ari": ari(y_true, labels),
        "nmi": nmi(y_true, labels),
        "purity": purity(y_true, labels),
        "accuracy": accuracy_matched(y_true, labels),
        "silhouette": silhouette(X, labels),
        "calinski_harabasz": calinski_harabasz(X, labels),
        "davies_bouldin": davies_bouldin(X, labels),
        "n_clusters": int(len(set(labels.tolist()) - {-1})),
        "noise_frac": float(np.mean(labels < 0)),
        "switch_rate": switch_rate(labels, lengths),
    }


__all__ = [
    "accuracy_matched",
    "ari",
    "calinski_harabasz",
    "confusion",
    "contingency",
    "davies_bouldin",
    "dwell_times",
    "hopkins",
    "hopkins_gaussian_null",
    "match_labels",
    "nmi",
    "purity",
    "seed_stability",
    "sequence_accuracy",
    "silhouette",
    "subsample_stability",
    "summarize",
    "switch_rate",
    "transition_matrix",
]
