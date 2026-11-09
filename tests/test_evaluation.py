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


def test_hopkins_single_gaussian_in_6d_is_high_and_null_matches():
    rng = np.random.default_rng(7)
    blob = rng.normal(size=(1500, 6))
    h = ev.hopkins(blob, seed=1)
    assert h > 0.9  # the documented caveat: one blob looks "clustered" vs. uniform
    assert abs(h - ev.hopkins_gaussian_null(blob, n_sim=2, seed=3)) < 0.05


def test_confusion_counts_noise():
    y = np.array([0, 0, 0, 0, 1, 1])
    pred = np.array([0, -1, -1, -1, 1, 1])
    M = ev.confusion(y, pred)
    assert M.shape == (2, 3)
    np.testing.assert_allclose(M[0], [0.25, 0, 0.75])


def test_transition_matrix_does_not_bridge_noise():
    labels = np.array([0, -1, 1, 1])
    T = ev.transition_matrix(labels, n_states=2)
    assert T[0, 1] == 0 and T[1, 1] == 1


def test_subsampled_method_predicts_new_data():
    from sklearn.datasets import make_blobs

    X, y = make_blobs(400, centers=3, random_state=1)
    m = make_method("spectral", n_clusters=3, max_fit_samples=100).fit(X[:300])
    assert ev.ari(y[300:], m.predict(X[300:])) > 0.9


def test_gbtm_loglik_increases_with_restarts_and_centering(small_windows):
    from neuroclust.pipeline import patient_trajectories

    T, _ = patient_trajectories(small_windows, "icp", 60)
    a = make_method("gbtm", n_clusters=2, n_init=1).fit(T).log_likelihood_
    b = make_method("gbtm", n_clusters=2, n_init=5).fit(T).log_likelihood_
    assert b >= a - 1e-6
    c = make_method("gbtm", n_clusters=2, center=True).fit(T)
    assert c.labels_.shape == (len(T),)


def test_silhouette_subsample_keeps_tiny_clusters():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(size=(5000, 2)), rng.normal(10, 0.1, size=(2, 2))]
    labels = np.r_[np.zeros(5000, int), np.ones(2, int)]
    assert np.isfinite(ev.silhouette(X, labels, max_samples=100))
