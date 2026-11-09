"""Clustering methods behind one interface. Use :func:`make_method` to build one by key."""

from __future__ import annotations

from .base import ClusterMethod, MethodInfo
from .hmm import HMMMethod
from .som import SOMMethod
from .static import GMMMethod, HDBSCANMethod, HierarchicalMethod, KMeansMethod, SpectralMethod
from .trajectory import DTWKMeansMethod, GBTMMethod

# Window-level methods (compared on the same 10-minute windows).
WINDOW_METHODS = (
    "kmeans",
    "hierarchical_ward",
    "hierarchical_average",
    "gmm",
    "spectral",
    "hdbscan",
    "som",
    "hmm",
)
# Patient-level trajectory methods.
TRAJECTORY_METHODS = ("gbtm", "trajectory_kmeans")


def make_method(key: str, n_clusters: int = 4, random_state: int = 0, **params) -> ClusterMethod:
    """Build a method by key, e.g. ``make_method("hierarchical_ward", n_clusters=4)``."""
    simple = {
        "kmeans": KMeansMethod,
        "gmm": GMMMethod,
        "spectral": SpectralMethod,
        "hdbscan": HDBSCANMethod,
        "som": SOMMethod,
        "hmm": HMMMethod,
        "gbtm": GBTMMethod,
        "trajectory_kmeans": DTWKMeansMethod,
    }
    if key in simple:
        return simple[key](n_clusters, random_state, **params)
    if key.startswith("hierarchical_"):
        return HierarchicalMethod(n_clusters, random_state, linkage=key.split("_", 1)[1], **params)
    raise KeyError(f"unknown method {key!r}")


__all__ = [
    "ClusterMethod",
    "DTWKMeansMethod",
    "GBTMMethod",
    "GMMMethod",
    "HDBSCANMethod",
    "HMMMethod",
    "HierarchicalMethod",
    "KMeansMethod",
    "MethodInfo",
    "SOMMethod",
    "SpectralMethod",
    "TRAJECTORY_METHODS",
    "WINDOW_METHODS",
    "make_method",
]
