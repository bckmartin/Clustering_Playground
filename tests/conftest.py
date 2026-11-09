import pytest

from neuroclust.pipeline import PipelineConfig, run_pipeline
from neuroclust.synth import SynthConfig, generate_cohort


@pytest.fixture(scope="session")
def small_cohort():
    return generate_cohort(SynthConfig(n_patients=6, duration_h=8, seed=3))


@pytest.fixture(scope="session")
def small_windows(small_cohort):
    return run_pipeline(small_cohort, PipelineConfig(window_min=10))
