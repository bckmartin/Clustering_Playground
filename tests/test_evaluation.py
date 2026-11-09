import numpy as np
import pytest

from neuroclust import evaluation as ev
from neuroclust.methods import make_method


def test_extrinsic_perfect_and_permuted():
    y = np.array([0, 0, 1, 1, 2, 2])
    perm = np.array([2, 2, 0, 0, 1, 1])
    assert ev.ari(y, perm) == pytest.approx(1)
    assert ev.nmi(y, perm) == pytest.approx(1)
    assert ev.purity(y, perm) == 1
    np.testing.assert_array_equal(ev.match_labels(y, perm), y)
    np.testing.assert_allclose(ev.confusion(y, perm), np.eye(3))


def test_purity_rewards_singletons():
    y = np.array([0, 0, 1, 1])
    assert ev.purity(y, np.arange(4)) == 1.0
    assert ev.ari(y, np.arange(4)) < 0.5


def test_match_labels_extra_clusters_and_noise():
    y = np.array([0, 0, 1, 1, 1])
    pred = np.array([5, 5, 7, 8, -1])
    m = ev.match_labels(y, pred)
    assert m[0] == m[1] == 0 and m[-1] == -1 and m[2] != m[3]


def test_intrinsic_metrics_handle_single_cluster():
    X = np.random.default_rng(0).normal(size=(50, 2))
    assert np.isnan(ev.silhouette(X, np.zeros(50, int)))
    assert np.isnan(ev.davies_bouldin(X, np.r_[np.zeros(49, int), -1]))


def test_hopkins_separates_uniform_from_clustered():
    # Not seed 0: hopkins() draws its reference points with seed 0 and would reproduce the data.
    rng = np.random.default_rng(123)
    uniform = rng.uniform(size=(500, 2))
    clustered = np.r_[rng.normal(0, 0.05, (250, 2)), rng.normal(1, 0.05, (250, 2))]
    assert 0.35 < ev.hopkins(uniform) < 0.65
    assert ev.hopkins(clustered) > 0.85


def test_dwell_times_and_transitions_respect_lengths():
    labels = np.array([0, 0, 1, 1, 1, 0, 0])
    d = ev.dwell_times(labels, lengths=[4, 3])
    assert d[0].tolist() == [2, 2] and d[1].tolist() == [2, 1]
    T = ev.transition_matrix(labels, lengths=[4, 3], n_states=2)
    np.testing.assert_allclose(T, [[2 / 3, 1 / 3], [0.5, 0.5]])
    assert ev.switch_rate(labels, [4, 3]) == pytest.approx(2 / 5)


def test_subsample_stability(small_windows):
    res = ev.subsample_stability(
        lambda s: make_method("kmeans", random_state=s), small_windows, n_runs=3
    )
    assert 0 <= res["stability"] <= 1 and set(res) == {"stability", "stability_sd", "ari_mean"}


def test_summarize_keys(small_windows):
    d = small_windows
    labels = make_method("kmeans").fit(d.X).labels_
    s = ev.summarize(d.y, labels, d.X, d.lengths)
    assert {"ari", "silhouette", "switch_rate", "n_clusters"} <= set(s)
