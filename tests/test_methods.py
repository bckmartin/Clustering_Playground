import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from neuroclust.methods import TRAJECTORY_METHODS, WINDOW_METHODS, make_method


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(600, centers=4, cluster_std=0.6, random_state=0)
    return X, y


@pytest.mark.parametrize("key", WINDOW_METHODS)
def test_window_methods_recover_easy_blobs(key, blobs):
    X, y = blobs
    m = make_method(key, n_clusters=4, random_state=0)
    labels = m.fit(X, lengths=[300, 300]).labels_
    assert labels.shape == (600,)
    assert adjusted_rand_score(y, labels) > 0.8, key
    assert m.info.key == key


@pytest.mark.parametrize("key", [k for k in WINDOW_METHODS if k != "hdbscan"])
def test_predict_matches_fit_on_training_data(key, blobs):
    X, _ = blobs
    m = make_method(key, n_clusters=4, random_state=0).fit(X, [600])
    agree = adjusted_rand_score(m.labels_, m.predict(X, [600]))
    assert agree > 0.95


@pytest.mark.parametrize("key", WINDOW_METHODS)
def test_reproducible(key, blobs):
    X, _ = blobs
    a = make_method(key, random_state=3).fit(X, [600]).labels_
    b = make_method(key, random_state=3).fit(X, [600]).labels_
    np.testing.assert_array_equal(a, b)


def test_subsampling_labels_everything(blobs):
    X, y = blobs
    m = make_method("hierarchical_ward", max_fit_samples=150).fit(X)
    assert len(m.labels_) == 600 and len(m.fit_index_) == 150
    assert adjusted_rand_score(y, m.labels_) > 0.8
    assert m.linkage_matrix().shape == (149, 4)


def test_nan_input_rejected(blobs):
    X, _ = blobs
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        make_method("kmeans").fit(X)


def test_hmm_uses_time_order():
    """With noisy, persistent states the HMM should beat a GMM that ignores time."""
    rng = np.random.default_rng(0)
    states = np.repeat(rng.integers(0, 2, 60), 20)
    X = states[:, None] * 1.0 + rng.normal(0, 0.7, (len(states), 1))
    hmm = make_method("hmm", n_clusters=2).fit(X, [len(X)])
    gmm = make_method("gmm", n_clusters=2).fit(X)
    assert adjusted_rand_score(states, hmm.labels_) > adjusted_rand_score(states, gmm.labels_)
    assert hmm.transmat_.shape == (2, 2) and np.all(np.diag(hmm.transmat_) > 0.8)


@pytest.fixture(scope="module")
def trajectories():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 24)
    curves = np.array([15 - 6 * t, 15 + 0 * t, 15 + 8 * t])
    y = np.repeat([0, 1, 2], 20)
    X = curves[y] + rng.normal(0, 1.5, (60, 24)) + rng.normal(0, 1.0, (60, 1))
    return X, y


@pytest.mark.parametrize("key", TRAJECTORY_METHODS)
def test_trajectory_methods(key, trajectories):
    X, y = trajectories
    m = make_method(key, n_clusters=3).fit(X)
    assert adjusted_rand_score(y, m.labels_) > 0.7
    assert m.group_curves().shape[0] == 3


def test_gbtm_posterior_and_bic(trajectories):
    X, _ = trajectories
    m = make_method("gbtm", n_clusters=3).fit(X)
    np.testing.assert_allclose(m.posterior_.sum(axis=1), 1.0)
    bic2 = make_method("gbtm", n_clusters=2).fit(X).bic_
    assert m.bic_ < bic2  # the true number of groups has the better (lower) BIC


def test_unknown_method():
    with pytest.raises(KeyError):
        make_method("dbscan_plus_plus")


@pytest.mark.parametrize("key", WINDOW_METHODS)
def test_single_feature_input(key):
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (100, 1)), rng.normal(6, 1, (100, 1))]
    labels = make_method(key, n_clusters=2).fit(X, [200]).labels_
    assert len(labels) == 200
