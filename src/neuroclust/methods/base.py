"""A common interface for every clustering method in the playground.

All methods follow the same small protocol::

    m = make_method("kmeans", n_clusters=4, random_state=0)
    m.fit(X)                # X: (n_samples, n_features); sequence models also take lengths
    m.labels_               # cluster label per row (-1 = noise, HDBSCAN only)
    m.predict(X_new)        # labels for new data (validation cohorts)
    m.info                  # MethodInfo: family, what input it expects, review usage, ...

This mirrors scikit-learn so it feels familiar, while ``info`` carries the metadata the
report needs (e.g. how many of the 18 reviewed studies used the method).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

InputKind = Literal["windows", "sequences", "trajectories"]


@dataclass(frozen=True)
class MethodInfo:
    """Descriptive metadata for a clustering method.

    Attributes
    ----------
    key, name, family
        Identifier, display name and method family.
    input
        ``"windows"``: independent rows; ``"sequences"``: rows ordered in time per patient
        (needs ``lengths``); ``"trajectories"``: one row per patient, columns = time.
    needs_k
        Whether the number of clusters must be chosen in advance.
    temporal
        Whether the method uses the order of observations in time.
    review_studies
        Number of the 18 studies in Tas et al. (2025) using this family (``None`` = not used).
    """

    key: str
    name: str
    family: str
    input: InputKind
    needs_k: bool
    temporal: bool
    review_studies: int | None
    summary: str


class ClusterMethod(ABC):
    """Base class: subclasses implement :meth:`_fit` and optionally :meth:`_predict`."""

    info: ClassVar[MethodInfo]

    def __init__(self, n_clusters: int = 4, random_state: int = 0, **params) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.params = params
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray, lengths: list[int] | None = None) -> ClusterMethod:
        """Fit on ``X`` and store ``labels_``. ``lengths`` is used by sequence models only."""
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or inf; handle missing values in the pipeline")
        self.labels_ = np.asarray(self._fit(X, lengths), dtype=int)
        return self

    def fit_predict(self, X: np.ndarray, lengths: list[int] | None = None) -> np.ndarray:
        return self.fit(X, lengths).labels_

    def predict(self, X: np.ndarray, lengths: list[int] | None = None) -> np.ndarray:
        """Assign new data to the fitted clusters."""
        if self.labels_ is None:
            raise RuntimeError("call fit() first")
        return np.asarray(self._predict(np.asarray(X, dtype=float), lengths), dtype=int)

    @abstractmethod
    def _fit(self, X: np.ndarray, lengths: list[int] | None) -> np.ndarray: ...

    def _predict(self, X: np.ndarray, lengths: list[int] | None) -> np.ndarray:
        raise NotImplementedError(f"{self.info.name} cannot label new data")

    def __repr__(self) -> str:
        extra = "".join(f", {k}={v!r}" for k, v in self.params.items())
        return f"{type(self).__name__}(n_clusters={self.n_clusters}{extra})"


class SubsampledMethod(ClusterMethod):
    """Mixin for methods without a native ``predict`` or with O(n^2) cost.

    Hierarchical, spectral and density-based clustering scale badly with the number of
    rows. Above ``max_fit_samples`` rows they are fitted on a random subsample, and every
    row (including new data) is labelled by its nearest fitted neighbours. This is a common
    practical compromise; it is noted in the method's documentation.
    """

    default_max_fit_samples = 3000

    def fit(self, X: np.ndarray, lengths: list[int] | None = None) -> ClusterMethod:
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or inf; handle missing values in the pipeline")
        cap = self.params.get("max_fit_samples", self.default_max_fit_samples)
        rng = np.random.default_rng(self.random_state)
        idx = np.sort(rng.choice(len(X), cap, replace=False)) if len(X) > cap else np.arange(len(X))
        self.fit_index_ = idx
        self.X_fit_ = X[idx]
        fit_labels = np.asarray(self._fit(self.X_fit_, None), dtype=int)
        self.fit_labels_ = fit_labels
        self._knn = KNeighborsClassifier(n_neighbors=min(5, len(idx))).fit(self.X_fit_, fit_labels)
        if len(idx) == len(X):
            self.labels_ = fit_labels
        else:
            self.labels_ = self._knn.predict(X)
            self.labels_[idx] = fit_labels
        return self

    def _predict(self, X: np.ndarray, lengths: list[int] | None) -> np.ndarray:
        return self._knn.predict(X)
