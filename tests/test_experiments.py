import pandas as pd

from neuroclust.experiments import Experiment, build_configs, run_experiment


def _tiny(tmp_path, **kw):
    base = tmp_path / "base.yaml"
    base.write_text("synth: {n_patients: 4, duration_h: 4}\npipeline: {window_min: 10}\n")
    return Experiment(name="tiny", question="?", base=str(base), seeds=[0], **kw)


def test_conditions_cartesian(tmp_path):
    exp = _tiny(tmp_path, grid={"synth.noise": [1, 2], "pipeline.scaling": ["standard", "robust"]})
    assert len(exp.conditions()) == 4


def test_build_configs_applies_overrides(tmp_path):
    exp = _tiny(tmp_path, overrides={"synth": {"shape": 0.0}})
    s, p, m = build_configs(exp, {"synth.noise": 3.0, "method.n_clusters": 5}, seed=7)
    assert s.noise == 3.0 and s.shape == 0.0 and s.seed == 7 and s.n_patients == 4
    assert m == {"n_clusters": 5}


def test_run_and_cache(tmp_path):
    exp = _tiny(tmp_path, grid={"synth.separation": [0.5, 1.0]}, methods=["kmeans", "gmm"])
    df = run_experiment(exp, n_jobs=1, out_dir=tmp_path / "res")
    assert len(df) == 4 and {"ari", "silhouette", "synth.separation"} <= set(df.columns)
    (tmp_path / "res" / "tiny.csv").write_text(df.head(1).to_csv(index=False))
    cached = run_experiment(exp, n_jobs=1, out_dir=tmp_path / "res")
    assert len(cached) == 1  # served from the cache, not recomputed
    assert isinstance(cached, pd.DataFrame)


def test_trajectory_and_validation_modes(tmp_path):
    traj = _tiny(
        tmp_path, mode="trajectory", methods=["gbtm"], overrides={"synth": {"n_patients": 6}}
    )
    df = run_experiment(traj, n_jobs=1, out_dir=tmp_path / "t")
    assert df["method"].tolist() == ["gbtm"] and "ari" in df
    val = _tiny(tmp_path, mode="validation", methods=["kmeans"])
    val.name = "val"
    df = run_experiment(val, n_jobs=1, out_dir=tmp_path / "v")
    assert {"ari_validation", "replication"} <= set(df.columns)
