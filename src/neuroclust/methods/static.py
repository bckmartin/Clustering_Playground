"""Static (time-agnostic) clustering methods: every window is treated independently."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

from .base import ClusterMethod, MethodInfo, SubsampledMethod


class KMeansMethod(ClusterMethod):
    """k-means: assign points to the nearest of k centroids, move centroids, repeat."""

    info = MethodInfo(
        key="kmeans",
        name="k-means",
        family="partitional",
        input="windows",
        needs_k=True,
        temporal=False,
        review_studies=6,
        summary="Minimises within-cluster squared distance; finds compact, round, similar-sized "
        "clusters.",
    )

    def _fit(self, X, lengths):
        self.model_ = KMeans(
            self.n_clusters, n_init=self.params.get("n_init", 10), random_state=self.random_state
        ).fit(X)
        return self.model_.labels_

    def _predict(self, X, lengths):
        return self.model_.predict(X)

    @property
    def centers_(self) -> np.ndarray:
        return self.model_.cluster_centers_


class HierarchicalMethod(SubsampledMethod):
    """Agglomerative clustering: start with every point alone, repeatedly merge the closest pair.

    ``linkage`` decides what "closest" means: ``"ward"`` merges the pair that increases
    within-cluster variance least (compact clusters, like k-means); ``"average"`` uses the
    mean pairwise distance (can follow elongated shapes but is sensitive to outliers).
    """

    def __init__(
        self, n_clusters: int = 4, random_state: int = 0, linkage: str = "ward", **params
    ) -> None:
        super().__init__(n_clusters, random_state, linkage=linkage, **params)

    @property
    def info(self) -> MethodInfo:  # type: ignore[override]
        link = self.params["linkage"]
        return MethodInfo(
            key=f"hierarchical_{link}",
            name=f"Hierarchical ({link})",
            family="hierarchical",
            input="windows",
            needs_k=True,
            temporal=False,
            review_studies=10,
            summary="Builds a tree of nested merges (dendrogram); k is chosen by cutting the tree.",
        )

    def _fit(self, X, lengths):
        self.model_ = AgglomerativeClustering(self.n_clusters, linkage=self.params["linkage"])
        return self.model_.fit_predict(X)

    def linkage_matrix(self) -> np.ndarray:
        """SciPy linkage matrix of the fitted (sub)sample, for dendrograms."""
        return linkage(self.X_fit_, method=self.params["linkage"])


class GMMMethod(ClusterMethod):
    """Gaussian mixture model fitted by expectation-maximisation.

    The accessible stand-in for the model-based / Bayesian approaches in the review: each
    cluster is a Gaussian with its own mean and covariance, so clusters may be elongated
    and of different sizes, and every point gets a membership *probability*.
    """

    info = MethodInfo(
        key="gmm",
        name="Gaussian mixture",
        family="model-based",
        input="windows",
        needs_k=True,
        temporal=False,
        review_studies=2,
        summary="Soft, probabilistic clusters with their own covariance; BIC can guide k.",
    )

    def _fit(self, X, lengths):
        self.model_ = GaussianMixture(
            self.n_clusters,
            covariance_type=self.params.get("covariance_type", "full"),
            n_init=self.params.get("n_init", 3),
            random_state=self.random_state,
            reg_covar=1e-4,
        ).fit(X)
        return self.model_.predict(X)

    def _predict(self, X, lengths):
        return self.model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


class SpectralMethod(SubsampledMethod):
    """Spectral clustering on a k-nearest-neighbour graph.

    Builds a similarity graph, embeds points using the leading eigenvectors of its graph
    Laplacian and clusters in that embedding. Good at connected, non-convex shapes.
    """

    info = MethodInfo(
        key="spectral",
        name="Spectral",
        family="graph-based",
        input="windows",
        needs_k=True,
        temporal=False,
        review_studies=1,
        summary="Clusters the connectivity of a neighbour graph; handles non-convex shapes.",
    )

    def _fit(self, X, lengths):
        self.model_ = SpectralClustering(
            self.n_clusters,
            affinity="nearest_neighbors",
            n_neighbors=self.params.get("n_neighbors", 15),
            assign_labels="cluster_qr",
            random_state=self.random_state,
        )
        return self.model_.fit_predict(X)


class HDBSCANMethod(SubsampledMethod):
    """HDBSCAN: clusters are dense regions; sparse points are labelled noise (-1).

    It does not take a number of clusters. ``min_cluster_size`` sets the smallest group
    worth calling a cluster. The number of clusters found is itself a result to report.
    """

    info = MethodInfo(
        key="hdbscan",
        name="HDBSCAN",
        family="density-based",
        input="windows",
        needs_k=False,
        temporal=False,
        review_studies=None,
        summary="Finds dense regions of any shape and labels outliers as noise; no k needed.",
    )

    def _fit(self, X, lengths):
        min_size = self.params.get("min_cluster_size", max(15, len(X) // 100))
        self.model_ = HDBSCAN(
            min_cluster_size=min_size, min_samples=self.params.get("min_samples", 5)
        )

        return self.model_.fit_predict(X)

    @property
    def n_clusters_found(self) -> int:
        return int(len(set(self.labels_) - {-1}))
