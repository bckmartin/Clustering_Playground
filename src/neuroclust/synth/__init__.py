"""Synthetic multimodal neuromonitoring data with known latent ground truth."""

from .generator import Cohort, Patient, SynthConfig, generate_cohort, generate_patient
from .markov import TRAJECTORY_KEYS
from .states import N_STATES, SIGNALS, STATE_KEYS, STATE_PROFILES

__all__ = [
    "Cohort",
    "N_STATES",
    "Patient",
    "SIGNALS",
    "STATE_KEYS",
    "STATE_PROFILES",
    "SynthConfig",
    "TRAJECTORY_KEYS",
    "generate_cohort",
    "generate_patient",
]
