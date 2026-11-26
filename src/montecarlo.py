"""Monte Carlo procedure of Section 3: measurement-noise reduction test.

Custom implementation following the paper's description step by step: draw
T independent Gaussian vectors with a known reference covariance, estimate
the empirical correlation matrix, clean it with MaxVar and RIE, and compare
the Frobenius distance (Eq. 9) of each estimate to the reference.
"""

from __future__ import annotations

import numpy as np

from data.generate_synthetic import generate_gaussian_sample
from src.maxvar import maxvar_estimator
from src.metrics import frobenius_distance
from src.rie import rie_estimator


def simulate_correlation_sample(
    reference: np.ndarray, n_obs: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n_obs`` i.i.d. zero-mean Gaussian vectors with covariance
    ``reference`` and return their empirical correlation matrix."""
    sample = generate_gaussian_sample(reference, n_obs, rng)
    empirical_cov = np.cov(sample, rowvar=False, ddof=1)
    scale = np.sqrt(np.diag(empirical_cov))
    empirical_corr = empirical_cov / np.outer(scale, scale)
    np.fill_diagonal(empirical_corr, 1.0)
    return empirical_corr


def run_monte_carlo(
    reference: np.ndarray,
    groups: list[list[int]],
    n_samples: int,
    n_obs: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Run the Monte Carlo test of Section 3.

    Returns a dict with one array of ``n_samples`` Frobenius distances per
    estimator: "empirical", "rie", "maxvar".
    """
    rng = np.random.default_rng(seed)
    distances = {"empirical": [], "rie": [], "maxvar": []}
    for _ in range(n_samples):
        empirical = simulate_correlation_sample(reference, n_obs, rng)
        rie = rie_estimator(empirical, n_obs=n_obs)
        clean = maxvar_estimator(empirical, groups)
        distances["empirical"].append(frobenius_distance(empirical, reference))
        distances["rie"].append(frobenius_distance(rie, reference))
        distances["maxvar"].append(frobenius_distance(clean, reference))
    return {key: np.array(values) for key, values in distances.items()}
