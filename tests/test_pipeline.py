import numpy as np
import pandas as pd
import pytest

from neuroclust.pipeline import (
    PipelineConfig,
    clean_signal,
    patient_trajectories,
    run_pipeline,
    steps,
)


def test_to_grid_averages_bins():
    x = pd.Series([1.0, 3.0, 10.0, np.nan], index=[0.0, 30.0, 60.0, 130.0])
    g = steps.to_grid(x, 60.0, 180.0)
    np.testing.assert_allclose(g.to_numpy(), [2.0, 10.0, np.nan])
    assert g.index.tolist() == [0.0, 60.0, 120.0]


def test_prx_sign_follows_coupling():
    rng = np.random.default_rng(0)
    w = rng.normal(size=300)
    m = pd.Series(90 + 4 * w)
    passive = steps.compute_prx(pd.Series(10 + 2 * w + 0.3 * rng.normal(size=300)), m)
    active = steps.compute_prx(pd.Series(10 - 2 * w + 0.3 * rng.normal(size=300)), m)
    assert passive.dropna().mean() > 0.8 and active.dropna().mean() < -0.8


def test_flatline_mask():
    x = pd.Series([1.0, 2.0, 5.0, 5.0, 5.0, 5.0, 3.0])
    assert steps.flatline_mask(x, 4).tolist() == [False, False, True, True, True, True, False]
    assert not steps.flatline_mask(x, 5).any()


def test_hampel_flags_spike():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=500))
    x[250:253] += 30
    m = steps.hampel_mask(x, 61)
    assert m[250:253].all() and m.mean() < 0.02


def test_fill_gaps_respects_max_gap():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan, np.nan, np.nan, 7.0]})
    out = steps.fill_gaps(df, 2)
    assert out["a"].tolist()[:3] == [1.0, 2.0, 3.0]
    assert out["a"].isna().sum() == 3


def test_aggregate_windows_coverage():
    df = pd.DataFrame({"a": [1.0, 2, 3, np.nan, np.nan, np.nan]})
    out = steps.aggregate_windows(df, 3, ("mean",), min_coverage=0.5)
    assert out["a"].iloc[0] == 2.0 and np.isnan(out["a"].iloc[1])


def test_window_truth_majority():
    labels, purity = steps.window_truth(np.array([0, 0, 1, 2, 2, 2]), 3)
    assert labels.tolist() == [0, 2] and purity.tolist() == pytest.approx([2 / 3, 1.0])


@pytest.mark.parametrize("method", ["standard", "robust"])
def test_scale_per_patient(method):
    X = np.r_[
        np.full((5, 1), 10.0) + np.arange(5)[:, None], np.full((5, 1), 50.0) + np.arange(5)[:, None]
    ]
    g = np.repeat(["a", "b"], 5)
    Z = steps.scale(X, method, g)
    np.testing.assert_allclose(Z[:5], Z[5:])


def test_clean_signal_finds_injected_artefacts(small_cohort):
    p = small_cohort.patients[0]
    _, mask = clean_signal(p.signals["map"], "map", PipelineConfig())
    truth = p.artefact_masks["map"]
    if truth.any():
        assert (mask & truth).sum() / truth.sum() > 0.8


def test_run_pipeline_outputs(small_windows):
    d = small_windows
    assert d.X.shape == d.X_raw.shape and d.X.shape[0] == len(d.meta)
    assert d.feature_names == ["icp", "map", "prx", "pbto2", "hr", "eeg_adr"]
    assert np.isfinite(d.X).all()
    np.testing.assert_allclose(d.X.mean(axis=0), 0, atol=1e-8)
    assert sum(d.lengths) == len(d.X)
    # within a segment, windows are exactly one window apart
    step = d.config.window_min * 60
    for _, seg in d.meta.groupby("segment"):
        assert (seg["t_start_s"].diff().dropna() == step).all()
        assert seg["patient"].nunique() == 1


def test_pipeline_switches(small_cohort):
    d = run_pipeline(
        small_cohort,
        PipelineConfig(window_min=60, stats=["mean", "std"], scaling="none", missing="median"),
    )
    assert "icp_std" in d.feature_names and len(d.feature_names) == 12
    assert len(d.X) == 6 * 8


def test_patient_trajectories(small_windows):
    T, pids = patient_trajectories(small_windows, "icp", 60)
    assert T.shape == (6, 8) and np.isfinite(T).all() and len(pids) == 6


def test_artefact_detection_precision_is_similar_across_states():
    from neuroclust.synth import SIGNALS, SynthConfig, generate_cohort

    c = generate_cohort(SynthConfig(n_patients=8, duration_h=12, seed=5))
    cfg = PipelineConfig()
    for sig in SIGNALS:
        fp, n = np.zeros(4), np.zeros(4)
        for p in c.patients:
            _, m = clean_signal(p.signals[sig], sig, cfg)
            ok = p.signals[sig].notna().to_numpy() & ~p.artefact_masks[sig]
            minute = np.minimum(
                (p.signals[sig].index.to_numpy() // 60).astype(int), len(p.states) - 1
            )
            st = p.states[minute]
            for k in range(4):
                fp[k] += (m & ok & (st == k)).sum()
                n[k] += (ok & (st == k)).sum()
        rate = fp / np.maximum(n, 1)
        assert rate.max() < 0.04, (sig, rate)


def test_window_truth_aligns_with_windows_for_ragged_duration():
    from neuroclust.synth import SynthConfig, generate_cohort

    c = generate_cohort(SynthConfig(n_patients=2, duration_h=1.25, seed=2))  # 75 min
    d = run_pipeline(c, PipelineConfig(window_min=10, missing="median"))
    assert len(d.meta) == 2 * 8  # 7 full windows + 1 partial per patient
    p = c.patients[0]
    first = d.meta[d.meta.patient == p.pid]
    assert first["state"].iloc[0] == np.bincount(p.states[:10]).argmax()


def test_patient_trajectories_with_missing_modality():
    from neuroclust.synth import SynthConfig, generate_cohort

    c = generate_cohort(SynthConfig(n_patients=3, duration_h=4, missing_modality_prob=1.0))
    d = run_pipeline(c, PipelineConfig(missing="median"))
    T, _ = patient_trajectories(d, "icp", 60)
    assert np.isfinite(T).all()
