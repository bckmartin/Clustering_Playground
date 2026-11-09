"""Config-driven experiments: vary one difficulty at a time and score every method.

An experiment config (YAML) looks like::

    name: separation
    question: How far apart must states be before the methods can find them?
    base: configs/default.yaml        # starting synth + pipeline config
    mode: windows                     # windows | trajectory | validation
    overrides:                        # fixed changes to the base config
      synth: {n_patients: 40}
    grid:                             # the sweep: cartesian product of these values
      synth.separation: [0.2, 0.4, 0.6, 0.8, 1.0, 1.3]
    seeds: [0, 1, 2]
    methods: [kmeans, gmm, hmm]       # optional, default: all methods of the mode
    n_clusters: 4                     # optional, default: the true number

Grid keys are ``synth.<field>``, ``pipeline.<field>`` or ``method.<param>`` (passed to
every method, e.g. ``method.n_clusters``). Each (condition, seed) pair is one job; results
are one row per job and method, cached in ``results/experiments/<name>.csv`` together with
the fully resolved config, so figures can be rebuilt without rerunning anything.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import evaluation as ev
from .config import load_yaml, save_yaml, to_dict
from .methods import TRAJECTORY_METHODS, WINDOW_METHODS, make_method
from .pipeline import PipelineConfig, patient_trajectories, run_pipeline
from .synth import N_STATES, SynthConfig, generate_cohort

RESULTS_DIR = Path("results/experiments")


@dataclass
class Experiment:
    """A parsed experiment config."""

    name: str
    question: str
    base: str = "configs/default.yaml"
    mode: str = "windows"
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    grid: dict[str, list[Any]] = field(default_factory=dict)
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    methods: list[str] | None = None
    n_clusters: int | None = None
    hopkins: bool = False
    stability: bool = False
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> Experiment:
        return cls(**load_yaml(path))

    def method_keys(self) -> list[str]:
        if self.methods:
            return list(self.methods)
        return list(TRAJECTORY_METHODS if self.mode == "trajectory" else WINDOW_METHODS)

    def conditions(self) -> list[dict[str, Any]]:
        """All grid combinations as dicts ``{"synth.separation": 0.4, ...}``."""
        if not self.grid:
            return [{}]
        keys = list(self.grid)
        return [
            dict(zip(keys, vals, strict=True)) for vals in itertools.product(*self.grid.values())
        ]

    def config_hash(self) -> str:
        """Hash of the resolved experiment (including the base config file contents)."""
        payload = {"exp": to_dict(self), "base": load_yaml(self.base)}
        return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[
            :12
        ]


def build_configs(
    exp: Experiment, condition: dict[str, Any], seed: int
) -> tuple[SynthConfig, PipelineConfig, dict[str, Any]]:
    """Resolve base config + overrides + one grid condition into concrete configs."""
    base = load_yaml(exp.base)
    synth = dict(base.get("synth", {}))
    pipe = dict(base.get("pipeline", {}))
    synth.update(exp.overrides.get("synth", {}))
    pipe.update(exp.overrides.get("pipeline", {}))
    method_params: dict[str, Any] = dict(exp.overrides.get("method", {}))
    for key, value in condition.items():
        section, name = key.split(".", 1)
        {"synth": synth, "pipeline": pipe, "method": method_params}[section][name] = value
    synth["seed"] = seed
    return SynthConfig(**synth), PipelineConfig(**pipe), method_params


def run_job(exp: Experiment, condition: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Run every method for one (condition, seed) and return one result row per method."""
    warnings.filterwarnings("ignore")
    synth_cfg, pipe_cfg, mparams = build_configs(exp, condition, seed)
    k = mparams.pop("n_clusters", exp.n_clusters)
    cohort = generate_cohort(synth_cfg)
    data = run_pipeline(cohort, pipe_cfg)
    base_row = {
        "experiment": exp.name,
        "seed": seed,
        **condition,
        "n_windows": len(data.X),
        "n_patients": synth_cfg.n_patients,
    }
    if exp.hopkins and exp.mode != "trajectory":
        base_row["hopkins"] = ev.hopkins(data.X, seed=seed)

    rows = []
    if exp.mode == "windows":
        for key in exp.method_keys():
            t0 = time.perf_counter()
            m = make_method(key, n_clusters=k or N_STATES, random_state=seed, **mparams)
            m.fit(data.X, data.lengths)
            row = {
                **base_row,
                "method": key,
                "seconds": time.perf_counter() - t0,
                **ev.summarize(data.y, m.labels_, data.X, data.lengths),
            }
            row["true_switch_rate"] = ev.switch_rate(data.y, data.lengths)
            if exp.stability:
                row.update(
                    ev.subsample_stability(
                        lambda s, key=key: make_method(
                            key, n_clusters=k or N_STATES, random_state=s, **mparams
                        ),
                        data,
                        n_runs=5,
                        seed=seed,
                    )
                )
            rows.append(row)

    elif exp.mode == "trajectory":
        variable = mparams.pop("variable", "icp")
        T, _ = patient_trajectories(data, variable, 60)
        y = cohort.trajectory_labels()
        for key in exp.method_keys():
            t0 = time.perf_counter()
            m = make_method(key, n_clusters=k or 3, random_state=seed, **mparams).fit(T)
            rows.append(
                {
                    **base_row,
                    "method": key,
                    "seconds": time.perf_counter() - t0,
                    "ari": ev.ari(y, m.labels_),
                    "nmi": ev.nmi(y, m.labels_),
                    "accuracy": ev.accuracy_matched(y, m.labels_),
                }
            )

    elif exp.mode == "validation":
        # Derivation cohort = this seed; validation cohort = an independent cohort.
        val_cohort = generate_cohort(synth_cfg.replace(seed=seed + 1000))
        val = run_pipeline(val_cohort, pipe_cfg)
        # Scale the validation cohort with the derivation cohort's parameters (as in practice).
        val_X = _rescale_like(val.X_raw, data.X_raw, pipe_cfg)
        for key in exp.method_keys():
            m = make_method(key, n_clusters=k or N_STATES, random_state=seed, **mparams)
            m.fit(data.X, data.lengths)
            transferred = m.predict(val_X, val.lengths)
            refit = make_method(key, n_clusters=k or N_STATES, random_state=seed, **mparams)
            refit.fit(val_X, val.lengths)
            rows.append(
                {
                    **base_row,
                    "method": key,
                    "ari_derivation": ev.ari(data.y, m.labels_),
                    "ari_validation": ev.ari(val.y, transferred),
                    "replication": ev.ari(transferred, refit.labels_),
                    "noise_frac_validation": float(np.mean(transferred < 0)),
                }
            )
    else:
        raise ValueError(f"unknown mode {exp.mode!r}")
    return rows


def _rescale_like(X_new_raw: np.ndarray, X_ref_raw: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Apply the reference cohort's (global) scaling to new data."""
    if cfg.scaling == "none":
        return X_new_raw.copy()
    if cfg.scaling == "robust":
        center = np.median(X_ref_raw, axis=0)
        q75, q25 = np.percentile(X_ref_raw, [75, 25], axis=0)
        spread = q75 - q25
    else:
        center, spread = X_ref_raw.mean(axis=0), X_ref_raw.std(axis=0)
    return (X_new_raw - center) / np.where(spread > 0, spread, 1.0)


def run_experiment(
    exp: Experiment, n_jobs: int = -1, force: bool = False, out_dir: Path = RESULTS_DIR
) -> pd.DataFrame:
    """Run (or load from cache) all jobs of an experiment and return the results table."""
    from joblib import Parallel, delayed, parallel_config

    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{exp.name}.csv"
    meta = out_dir / f"{exp.name}.yaml"
    h = exp.config_hash()
    if csv.exists() and meta.exists() and not force:
        cached = load_yaml(meta)
        if cached.get("hash") == h:
            return pd.read_csv(csv)

    jobs = [(c, s) for c in exp.conditions() for s in exp.seeds]
    t0 = time.perf_counter()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        out = Parallel(n_jobs=n_jobs, verbose=0)(delayed(run_job)(exp, c, s) for c, s in jobs)
    df = pd.DataFrame([row for rows in out for row in rows])
    df.to_csv(csv, index=False)
    save_yaml(
        {
            "hash": h,
            "runtime_s": round(time.perf_counter() - t0, 1),
            "experiment": to_dict(exp),
            "base_config": load_yaml(exp.base),
        },
        meta,
    )
    return df


def load_results(name: str, out_dir: Path = RESULTS_DIR) -> tuple[pd.DataFrame, dict]:
    """Load cached results and the saved experiment description."""
    return pd.read_csv(out_dir / f"{name}.csv"), yaml.safe_load(open(out_dir / f"{name}.yaml"))
