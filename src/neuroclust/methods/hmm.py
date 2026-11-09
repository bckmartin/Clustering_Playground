"""Hidden Markov model for within-patient physiological states."""

from __future__ import annotations

import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM

from .base import ClusterMethod, MethodInfo


class HMMMethod(ClusterMethod):
    """Gaussian hidden Markov model (in the spirit of Asgari et al., 2019, who modelled hourly
    ICP, CPP, PRx and RAP; here it runs on 10-minute multimodal windows).

    Like a Gaussian mixture, each hidden state emits observations from its own Gaussian.
    Unlike a mixture, states are linked over time by a transition matrix: the state at
    window t depends on the state at t-1. This lets the model "smooth through" a noisy
    window and gives transition probabilities and dwell times for free.

    ``fit`` needs ``lengths``: the number of consecutive windows per patient, so that
    the chain is not connected across patients. Several random restarts are run and the
    model with the highest likelihood is kept (``n_init``, default 3).
    """

    info = MethodInfo(
        key="hmm",
        name="Hidden Markov model",
        family="temporal / model-based",
        input="sequences",
        needs_k=True,
        temporal=True,
        review_studies=1,
        summary="Gaussian states linked by a transition matrix; uses the time order of windows.",
    )

    def _fit(self, X, lengths):
        if lengths is None:
            lengths = [len(X)]
        best, best_score = None, -np.inf
        for i in range(self.params.get("n_init", 3)):
            model = GaussianHMM(
                self.n_clusters,
                covariance_type=self.params.get("covariance_type", "full"),
                n_iter=self.params.get("n_iter", 100),
                random_state=self.random_state + i,
                min_covar=1e-3,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X, lengths)
                score = model.score(X, lengths)
            if score > best_score:
                best, best_score = model, score
        self.model_ = best
        self.log_likelihood_ = best_score
        return best.predict(X, lengths)

    def _predict(self, X, lengths):
        return self.model_.predict(X, lengths)

    @property
    def transmat_(self) -> np.ndarray:
        return self.model_.transmat_
