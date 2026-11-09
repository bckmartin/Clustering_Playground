"""Metrics for state sequences: dwell times, transitions and sequence accuracy."""

from __future__ import annotations

import numpy as np

from .extrinsic import match_labels


def _split(labels: np.ndarray, lengths: list[int] | None) -> list[np.ndarray]:
    labels = np.asarray(labels)
    if lengths is None:
        return [labels]
    return np.split(labels, np.cumsum(lengths)[:-1])


def dwell_times(labels: np.ndarray, lengths: list[int] | None = None) -> dict[int, np.ndarray]:
    """Lengths (in windows) of uninterrupted runs of each label, per label.

    Runs are cut at sequence boundaries (``lengths``), so a run never spans two patients
    or a data gap.
    """
    runs: dict[int, list[int]] = {}
    for seq in _split(labels, lengths):
        if len(seq) == 0:
            continue
        change = np.flatnonzero(np.diff(seq)) + 1
        starts = np.r_[0, change]
        stops = np.r_[change, len(seq)]
        for a, b in zip(starts, stops, strict=True):
            runs.setdefault(int(seq[a]), []).append(int(b - a))
    return {k: np.array(v) for k, v in sorted(runs.items())}


def transition_matrix(
    labels: np.ndarray, lengths: list[int] | None = None, n_states: int | None = None
) -> np.ndarray:
    """Row-normalised matrix of transitions between consecutive windows."""
    labels = np.asarray(labels)
    n = n_states or int(labels.max()) + 1
    T = np.zeros((n, n))
    for seq in _split(labels, lengths):
        if len(seq) > 1:
            a, b = seq[:-1], seq[1:]
            ok = (a >= 0) & (b >= 0)  # noise interrupts a sequence; never bridge across it
            np.add.at(T, (a[ok], b[ok]), 1)
    return T / np.maximum(T.sum(axis=1, keepdims=True), 1)


def switch_rate(labels: np.ndarray, lengths: list[int] | None = None) -> float:
    """Fraction of consecutive window pairs whose label changes (0 = never switches)."""
    changes = pairs = 0
    for seq in _split(labels, lengths):
        if len(seq) > 1:
            changes += int(np.count_nonzero(np.diff(seq)))
            pairs += len(seq) - 1
    return changes / pairs if pairs else float("nan")


def sequence_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of windows whose (optimally matched) predicted state equals the true state."""
    return float(np.mean(match_labels(y_true, y_pred) == np.asarray(y_true)))
