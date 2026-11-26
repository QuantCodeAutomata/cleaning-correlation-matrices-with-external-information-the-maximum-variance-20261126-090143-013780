"""Synthetic data generation for the Monte Carlo test of Section 3.

Draws independent Gaussian return vectors with a known reference covariance,
exactly as described in the paper: "100 samples of T=150 independent
Gaussian vectors with covariance equal to a reference correlation matrix are
generated". This is the only synthetic-data generator used by the
experiments; the empirical correlation matrices used in Section 4 (exp_2)
are estimated from real futures data loaded by ``data/data_loader.py``.
"""

from __future__ import annotations

import numpy as np


def generate_gaussian_sample(
    reference_corr: np.ndarray, n_obs: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n_obs`` i.i.d. zero-mean Gaussian vectors with covariance
    ``reference_corr`` (Section 3, step 2 of the Monte Carlo procedure).

    Returns the raw (n_obs, n) sample matrix; the caller estimates the
    empirical correlation matrix from it.
    """
    n = reference_corr.shape[0]
    assert reference_corr.shape == (n, n), "reference_corr must be square"
    assert n_obs > 0, "n_obs must be positive"
    return rng.multivariate_normal(mean=np.zeros(n), cov=reference_corr, size=n_obs)
