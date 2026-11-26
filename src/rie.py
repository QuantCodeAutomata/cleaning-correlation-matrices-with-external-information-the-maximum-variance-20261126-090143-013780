"""Rotationally invariant estimator (RIE) of a correlation matrix.

Custom implementation of the nonlinear-shrinkage RIE of Bun, Bouchaud & Potters
(2016, "Cleaning large correlation matrices: tools from random matrix theory",
Physics Reports; 2017 review), cited in the paper's Introduction and Sections
2-4 as the benchmark the MaxVar estimator is compared with.

skfolio was checked first (Context7, `skfolio.moments.DenoiseCovariance`): it
only performs eigenvalue clipping against the Marchenko-Pastur edge, which
keeps the noisy bulk eigenvalues unchanged rather than applying the nonlinear
shrinkage transform of Bun et al. pyportfolioopt and scikit-learn only offer
Ledoit-Wolf *linear* shrinkage. None of the available libraries implement the
RIE as specified by the paper, so it is implemented here from the numerical
recipe of Bun, Bouchaud & Potters (2017 review, Sec. 4.2, Eq. (4.14)-(4.18)):
for each empirical eigenvalue lambda_i, the cleaned eigenvalue is

    xi_i = lambda_i / |1 - q + q * lambda_i * s_n(lambda_i - i*eta)|^2

where s_n is the sample Stieltjes transform evaluated with a small imaginary
regulator eta (eta ~ n^{-1/2}, the scale of the eigenvalue spacing), and
q = n / T is the aspect ratio. The cleaned matrix keeps the empirical
eigenvectors and replaces only the eigenvalues, then is renormalised to a
correlation matrix (diagonal equal to one).
"""

from __future__ import annotations

import numpy as np


def _sample_stieltjes_transform(z: complex, eigenvalues: np.ndarray) -> complex:
    """s_n(z) = (1/n) sum_j 1/(z - lambda_j), the sample Stieltjes transform."""
    return np.mean(1.0 / (z - eigenvalues))


def rie_estimator(corr: np.ndarray, n_obs: int, eigenvalue_floor: float = 1e-8) -> np.ndarray:
    """Clean an empirical correlation matrix with the RIE.

    Parameters
    ----------
    corr : (n, n) ndarray
        Empirical correlation matrix C.
    n_obs : int
        Number of independent observations T used to estimate ``corr``.
    eigenvalue_floor : float
        Minimum value imposed on the cleaned eigenvalues (not specified in
        the paper; needed for numerical positive-definiteness when q > 1).

    Returns
    -------
    (n, n) ndarray
        The RIE correlation matrix: empirical eigenvectors, nonlinearly
        shrunk eigenvalues, renormalised to a unit diagonal.
    """
    n = corr.shape[0]
    assert corr.shape == (n, n), "corr must be a square matrix"
    assert n_obs > 0, "n_obs must be positive"
    q = n / n_obs

    eigvals, eigvecs = np.linalg.eigh(corr)  # ascending order
    eigvals = np.clip(eigvals, eigenvalue_floor, None)

    # Regulator of the order of the eigenvalue spacing (Bun et al. 2017,
    # Sec. 4.2): eta = n^{-1/2} is the standard numerical choice.
    eta = n ** -0.5
    cleaned = np.empty(n)
    for i, lam in enumerate(eigvals):
        z = lam - 1j * eta * lam
        s_n = _sample_stieltjes_transform(z, eigvals)
        denom = abs(1 - q + q * lam * s_n) ** 2
        cleaned[i] = lam / max(denom, eigenvalue_floor)
    cleaned = np.clip(cleaned, eigenvalue_floor, None)

    # Preserve the trace (= n for a correlation matrix), as the true
    # eigenvalues must sum to n.
    cleaned *= n / cleaned.sum()

    rie = eigvecs @ np.diag(cleaned) @ eigvecs.T
    diag = np.diag(rie)
    assert np.all(diag > 0), "RIE matrix must have a strictly positive diagonal"
    scale = np.sqrt(diag)
    rie_hat = rie / np.outer(scale, scale)
    np.fill_diagonal(rie_hat, 1.0)
    return rie_hat
