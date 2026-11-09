"""Kohonen self-organising map (SOM) followed by clustering of its prototypes."""

from __future__ import annotations

import numpy as np
from minisom import MiniSom
from scipy.cluster.hierarchy import fcluster, linkage

from .base import ClusterMethod, MethodInfo


class SOMMethod(ClusterMethod):
    """Self-organising map with a two-stage clustering (Vesanto & Alhoniemi, 2000).

    Stage 1: a grid of prototype vectors is trained so that neighbouring grid nodes
    represent similar data: a 2-D "map" of the data that preserves topology.
    Stage 2: the prototypes (not the raw data) are grouped into ``n_clusters`` with Ward
    linkage, and each window inherits the cluster of its best-matching prototype.

    Parameters (via ``**params``): ``grid`` (side length, default 8), ``sigma``,
    ``learning_rate``, ``n_iter``.
    """

    info = MethodInfo(
        key="som",
        name="Self-organising map",
        family="neural / prototype-based",
        input="windows",
        needs_k=True,
        temporal=False,
        review_studies=1,
        summary="Learns a topology-preserving 2-D map of prototypes; clusters are groups of "
        "map nodes.",
    )

    def _fit(self, X, lengths):
        g = self.params.get("grid", 8)
        self.som_ = MiniSom(
            g,
            g,
            X.shape[1],
            sigma=self.params.get("sigma", 1.5),
            learning_rate=self.params.get("learning_rate", 0.5),
            random_seed=self.random_state,
        )
        if X.shape[1] >= 2:
            self.som_.pca_weights_init(X)
        else:  # PCA initialisation needs two features
            self.som_.random_weights_init(X)
        self.som_.train(X, self.params.get("n_iter", 20 * len(X)), random_order=True)
        self.codebook_ = self.som_.get_weights().reshape(g * g, -1)
        Z = linkage(self.codebook_, method="ward")
        self.node_labels_ = fcluster(Z, self.n_clusters, criterion="maxclust") - 1
        return self._predict(X, lengths)

    def _bmu(self, X: np.ndarray) -> np.ndarray:
        d = ((X[:, None, :] - self.codebook_[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def _predict(self, X, lengths):
        return self.node_labels_[self._bmu(X)]

    def u_matrix(self) -> np.ndarray:
        """Mean distance of each node to its neighbours (high values = cluster borders)."""
        return self.som_.distance_map()
