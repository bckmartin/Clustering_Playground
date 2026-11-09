"""Patient-level trajectory clustering: one row per patient, columns = time.

Two analogues of group-based trajectory modelling (GBTM; Nagin, 2005; used by Jha et al.,
2018 for ICP trajectories):

* :class:`GBTMMethod`: a finite mixture of polynomial trajectories fitted by EM. This is
  the statistical core of GBTM. Differences from GBTM software (e.g. ``traj`` in Stata/SAS):
  only a Gaussian outcome (no censored-normal, Poisson or logit link), one polynomial degree
  shared by all groups, no time-varying covariates, and missing time points must be filled
  beforehand. The number of groups would normally be chosen by BIC (``bic_``).
Both accept ``center=True`` to remove each patient's baseline level before clustering
(see :func:`_center`). On our cohorts, between-patient baseline offsets are the main reason
trajectory groups are hard to recover.

* :class:`DTWKMeansMethod`: time-series k-means with dynamic time warping (tslearn). This
  is *not* a model of trajectories: DTW lets curves stretch in time, so it groups similar
  *shapes* even when they happen at different moments.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from tslearn.clustering import TimeSeriesKMeans

from .base import ClusterMethod, MethodInfo


def _center(X: np.ndarray, center: bool) -> np.ndarray:
    """Optionally subtract each patient's own mean, so only the *shape* of the curve counts.

    Without centring, a patient whose ICP is simply 5 mmHg higher throughout can be pulled
    into another group; with centring, real differences in level are ignored.
    """
    return X - X.mean(axis=1, keepdims=True) if center else X


class GBTMMethod(ClusterMethod):
    """Mixture of polynomial trajectories (latent class growth model) fitted by EM.

    Group ``k`` has mean trajectory ``B @ beta_k`` (B = polynomial basis in time) and
    Gaussian residual variance ``sigma_k^2``. Each patient gets posterior group-membership
    probabilities (``posterior_``), the quantity GBTM papers report as "average posterior
    probability" to judge classification quality.
    """

    info = MethodInfo(
        key="gbtm",
        name="Trajectory mixture (GBTM-like)",
        family="trajectory / model-based",
        input="trajectories",
        needs_k=True,
        temporal=True,
        review_studies=1,
        summary="Each group follows a polynomial curve over time; patients get membership "
        "probabilities.",
    )

    def _basis(self, n_times: int) -> np.ndarray:
        t = np.linspace(-1, 1, n_times)
        return np.vander(t, self.params.get("degree", 2) + 1, increasing=True)

    def _loglik(self, Y: np.ndarray) -> np.ndarray:
        """Per-patient, per-group log-likelihood including log mixing weights."""
        mu = self.coef_ @ self.B_.T  # (k, T)
        resid2 = ((Y[:, None, :] - mu[None]) ** 2).sum(axis=2)  # (n, k)
        T = Y.shape[1]
        return (
            np.log(self.weights_)[None]
            - 0.5 * T * np.log(2 * np.pi * self.var_)[None]
            - 0.5 * resid2 / self.var_[None]
        )

    def _fit(self, X, lengths):
        X = _center(X, self.params.get("center", False))
        n, T = X.shape
        self.B_ = self._basis(T)
        proj = np.linalg.pinv(self.B_)  # (p, T): least-squares projection
        ols = X @ proj.T  # per-patient polynomial coefficients
        best = None
        for i in range(self.params.get("n_init", 5)):
            init = KMeans(self.n_clusters, n_init=1, random_state=self.random_state + i).fit(ols)
            R = np.eye(self.n_clusters)[init.labels_]
            ll_old = -np.inf
            for _ in range(self.params.get("max_iter", 200)):
                # M-step: weighted mean curve per group, then its least-squares polynomial.
                nk = R.sum(axis=0) + 1e-10
                self.weights_ = nk / n
                mean_curves = (R.T @ X) / nk[:, None]
                self.coef_ = mean_curves @ proj.T
                mu = self.coef_ @ self.B_.T
                resid2 = ((X[:, None, :] - mu[None]) ** 2).sum(axis=2)
                self.var_ = np.maximum((R * resid2).sum(axis=0) / (T * nk), 1e-6)
                # E-step
                L = self._loglik(X)
                ll = logsumexp(L, axis=1).sum()
                R = np.exp(L - logsumexp(L, axis=1, keepdims=True))
                if ll - ll_old < 1e-6 * abs(ll):
                    break
                ll_old = ll
            if best is None or ll > best[0]:
                best = (ll, self.coef_.copy(), self.var_.copy(), self.weights_.copy(), R)
        ll, self.coef_, self.var_, self.weights_, self.posterior_ = best
        self.log_likelihood_ = ll
        n_params = self.coef_.size + self.var_.size + self.n_clusters - 1
        self.bic_ = -2 * ll + n_params * np.log(n)
        return self.posterior_.argmax(axis=1)

    def _predict(self, X, lengths):
        return self._loglik(_center(X, self.params.get("center", False))).argmax(axis=1)

    def group_curves(self, n_times: int | None = None) -> np.ndarray:
        """Fitted mean trajectory of each group, shape ``(k, n_times)``."""
        B = self.B_ if n_times is None else self._basis(n_times)
        return self.coef_ @ B.T


class DTWKMeansMethod(ClusterMethod):
    """Time-series k-means with a dynamic-time-warping distance (tslearn)."""

    info = MethodInfo(
        key="trajectory_kmeans",
        name="Trajectory k-means (DTW)",
        family="trajectory / partitional",
        input="trajectories",
        needs_k=True,
        temporal=True,
        review_studies=None,
        summary="k-means where distance allows curves to stretch in time; groups by shape.",
    )

    def _fit(self, X, lengths):
        self.model_ = TimeSeriesKMeans(
            self.n_clusters,
            metric=self.params.get("metric", "dtw"),
            metric_params={
                "global_constraint": "sakoe_chiba",
                "sakoe_chiba_radius": self.params.get("radius", 3),
            },
            n_init=self.params.get("n_init", 3),
            max_iter=50,
            random_state=self.random_state,
        )
        X = _center(X, self.params.get("center", False))
        return self.model_.fit_predict(X[:, :, None])

    def _predict(self, X, lengths):
        return self.model_.predict(_center(X, self.params.get("center", False))[:, :, None])

    def group_curves(self) -> np.ndarray:
        return self.model_.cluster_centers_[:, :, 0]
