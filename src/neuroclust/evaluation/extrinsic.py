"""Extrinsic metrics: compare a clustering to the known ground truth."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def ari(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Adjusted Rand index: 1 = identical partitions, ~0 = chance agreement."""
    return float(adjusted_rand_score(y_true, y_pred))


def nmi(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalised mutual information in [0, 1]."""
    return float(normalized_mutual_info_score(y_true, y_pred))


def purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of points whose cluster's majority true class equals their own class.

    Purity rewards many small clusters (it is 1 when every point is its own cluster), so
    always read it next to ARI or NMI.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total = 0
    for c in np.unique(y_pred):
        total += np.bincount(y_true[y_pred == c]).max()
    return float(total / len(y_true))


def contingency(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts table ``C[i, j]`` = points with true class ``i`` in cluster ``j``.

    Returns ``(C, true_classes, clusters)``. Noise (-1) is kept as its own column.
    """
    classes, clusters = np.unique(y_true), np.unique(y_pred)
    C = np.zeros((len(classes), len(clusters)), dtype=int)
    ti = np.searchsorted(classes, y_true)
    pj = np.searchsorted(clusters, y_pred)
    np.add.at(C, (ti, pj), 1)
    return C, classes, clusters


def match_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Relabel clusters to best match the true classes (Hungarian algorithm).

    Cluster labels are arbitrary; matching them to the truth lets every figure use the true
    state's colour for "its" cluster. Clusters that cannot be matched (more clusters than
    classes) get new labels ``n_classes, n_classes + 1, ...``. Noise stays -1.
    """
    y_pred = np.asarray(y_pred)
    C, classes, clusters = contingency(y_true, y_pred)
    keep = clusters >= 0
    C, clusters = C[:, keep], clusters[keep]
    rows, cols = linear_sum_assignment(-C)
    mapping = {clusters[c]: classes[r] for r, c in zip(rows, cols, strict=True)}
    extra = iter(range(int(classes.max()) + 1, int(classes.max()) + 1 + len(clusters)))
    for c in clusters:
        if c not in mapping:
            mapping[c] = next(extra)
    out = np.array([mapping.get(c, -1) for c in y_pred])
    return out


def confusion(y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Confusion matrix after :func:`match_labels` (rows = true classes).

    Columns are the matched clusters ``0..n-1``. If any point is labelled noise (-1), a final
    column counts the noise, so a method that discards most windows cannot look perfect.
    With ``normalize``, each row is divided by the *total* number of windows of that class.
    """
    y_true = np.asarray(y_true)
    matched = match_labels(y_true, y_pred)
    n_cols = max(int(np.max(y_true)), int(np.max(matched))) + 1
    has_noise = bool(np.any(matched < 0))
    M = np.zeros((int(np.max(y_true)) + 1, n_cols + int(has_noise)))
    cols = np.where(matched < 0, n_cols, matched)
    np.add.at(M, (y_true, cols), 1)
    if normalize:
        M = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
    return M


def accuracy_matched(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy after optimal one-to-one matching of clusters to classes."""
    return float(np.mean(match_labels(y_true, y_pred) == np.asarray(y_true)))
