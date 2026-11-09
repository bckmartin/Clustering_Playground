import numpy as np
import pytest

from neuroclust.config import load_yaml
from neuroclust.synth import N_STATES, SIGNALS, SynthConfig, generate_cohort, generate_patient
from neuroclust.synth.markov import burden_curve, entry_weights, simulate_states
from neuroclust.synth.states import separated_profiles


def test_reproducible():
    cfg = SynthConfig(n_patients=2, duration_h=2, seed=7)
    a, b = generate_cohort(cfg), generate_cohort(cfg)
    for pa, pb in zip(a.patients, b.patients, strict=True):
        np.testing.assert_array_equal(pa.states, pb.states)
        np.testing.assert_array_equal(pa.signals["icp"].values, pb.signals["icp"].values)


def test_patients_are_nested_across_cohort_sizes():
    small = generate_patient(SynthConfig(n_patients=5, duration_h=2), 0, "stable")
    large = generate_patient(SynthConfig(n_patients=50, duration_h=2), 0, "stable")
    np.testing.assert_array_equal(small.states, large.states)


def test_shapes_and_sampling_rates(small_cohort):
    p = small_cohort.patients[0]
    assert len(p.states) == 8 * 60
    periods = {s: np.median(np.diff(p.signals[s].index)) for s in SIGNALS}
    assert periods["icp"] == pytest.approx(10)
    assert periods["pbto2"] == pytest.approx(60)
    assert periods["hr"] == pytest.approx(5)
    assert set(p.artefact_masks) == set(SIGNALS)


def test_trajectory_proportions():
    c = generate_cohort(SynthConfig(n_patients=24, duration_h=1))
    assert np.bincount(c.trajectory_labels()).tolist() == [8, 8, 8]


def test_cohorts_are_nested():
    small = generate_cohort(SynthConfig(n_patients=20, duration_h=2))
    large = generate_cohort(SynthConfig(n_patients=40, duration_h=2))
    for a, b in zip(small.patients, large.patients[:20], strict=True):
        assert a.trajectory == b.trajectory
        np.testing.assert_array_equal(a.states, b.states)
        np.testing.assert_array_equal(a.signals["icp"].values, b.signals["icp"].values)


@pytest.mark.parametrize("imbalance", [0.0, 1.0])
def test_imbalance_controls_occupancy(imbalance):
    cfg = SynthConfig(
        n_patients=40, duration_h=24, imbalance=imbalance, artefacts_per_day=0, missing_fraction=0
    )
    occ = generate_cohort(cfg).state_occupancy().to_numpy()
    target = np.exp(-imbalance * np.arange(N_STATES))
    np.testing.assert_allclose(occ, target / target.sum(), atol=0.06)


def test_separation_zero_makes_states_identical():
    profiles = separated_profiles(0.0)
    for s in SIGNALS:
        assert len({round(p.means[s], 9) for p in profiles}) == 1


def test_markov_dwell_time_matches_config():
    rng = np.random.default_rng(0)
    w = np.full((50_000, N_STATES), 1.0 / N_STATES)
    states = simulate_states(w, np.full(N_STATES, 40.0), rng)
    n_runs = 1 + np.count_nonzero(np.diff(states))
    assert len(states) / n_runs == pytest.approx(40, rel=0.1)


def test_entry_weights_order():
    b = np.full(10, 0.5)
    w = entry_weights(b, imbalance=1.0, n_states=N_STATES)
    assert np.all(np.diff(w[0]) < 0)
    np.testing.assert_allclose(entry_weights(b, 0.0, N_STATES)[0], 0.25, atol=1e-6)


def test_missing_modality():
    c = generate_cohort(SynthConfig(n_patients=6, duration_h=2, missing_modality_prob=1.0))
    for p in c.patients:
        assert p.signals["pbto2"].isna().all() or p.signals["eeg_adr"].isna().all()


def test_burden_direction():
    rng = np.random.default_rng(0)
    up = burden_curve("deteriorating", 100, rng)
    down = burden_curve("improving", 100, rng)
    assert up[-1] > up[0] and down[-1] < down[0]


def test_no_artefacts_or_gaps_when_disabled():
    cfg = SynthConfig(n_patients=1, duration_h=4, artefacts_per_day=0, missing_fraction=0)
    p = generate_cohort(cfg).patients[0]
    for s in SIGNALS:
        assert not p.artefact_masks[s].any()
        assert p.signals[s].notna().all()


def test_state_means_are_recovered_without_noise_sources():
    cfg = SynthConfig(
        n_patients=4,
        duration_h=24,
        heterogeneity=0,
        artefacts_per_day=0,
        drift_max_per_day=0,
        missing_fraction=0,
        shape=0,
        trajectory_strength=0,
    )
    c = generate_cohort(cfg)
    icp_by_state = {k: [] for k in range(N_STATES)}
    for p in c.patients:
        icp_min = p.signals["icp"].groupby(p.signals["icp"].index // 60).mean().to_numpy()
        for k in range(N_STATES):
            icp_by_state[k].append(icp_min[: len(p.states)][p.states == k])
    means = [np.concatenate(v).mean() for v in icp_by_state.values()]
    # ICP crisis state must have clearly the highest ICP
    assert np.argmax(means) == 1 and means[1] - max(means[0], means[2], means[3]) > 6


def test_default_yaml_matches_dataclass(tmp_path):
    cfg = SynthConfig.from_yaml("configs/default.yaml")
    assert cfg.n_patients == load_yaml("configs/default.yaml")["synth"]["n_patients"]
    with pytest.raises(ValueError):
        SynthConfig.from_yaml("configs/default.yaml", not_a_field=1)
