"""Maximum Variance (MaxVar) correlation-matrix estimator.

Custom implementation of Valeyre (2026), "Cleaning correlation matrices with
external information: the Maximum Variance estimator", Section 2. No library
in the environment implements this estimator (skfolio and pyportfolioopt only
offer generic shrinkage/denoising of eigenvalues, not a group-constrained
eigenvector correction), so it is implemented from scratch, following Eq.
(1)-(7) step by step.
"""

from __future__ import annotations

import numpy as np


def _symmetric_inverse_sqrt(matrix: np.ndarray) -> np.ndarray:
    """G^{-1/2} for a symmetric positive-definite matrix G (Eq. 3)."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    assert np.all(eigvals > -1e-10), "G must be positive semi-definite"
    inv_sqrt_eigvals = 1.0 / np.sqrt(np.clip(eigvals, 1e-12, None))
    return eigvecs @ np.diag(inv_sqrt_eigvals) @ eigvecs.T


def leading_eigenvector(sub_matrix: np.ndarray) -> np.ndarray:
    """Unit-norm eigenvector of the largest eigenvalue (Eq. 1)."""
    eigvals, eigvecs = np.linalg.eigh(sub_matrix)
    p = eigvecs[:, np.argmax(eigvals)]
    # Sign convention (not specified in the paper): make the dominant
    # loading positive so the estimator is deterministic across runs.
    if p[np.argmax(np.abs(p))] < 0:
        p = -p
    return p


def maxvar_components(
    corr: np.ndarray, groups: list[list[int]]
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Run the MaxVar construction (Eq. 1-7) and return every intermediate.

    Returns ``(f_hat, mu, delta, f_matrix)`` where ``f_hat`` is the cleaned
    correlation matrix, ``mu`` the K constrained eigenvalues (descending),
    ``delta`` the completion level of Eq. (6), and ``f_matrix`` the
    pre-normalisation matrix F of Eq. (5) (``Tr[F] = n`` by construction).
    """
    n = corr.shape[0]
    assert corr.shape == (n, n), "corr must be a square matrix"
    assert np.allclose(corr, corr.T, atol=1e-8), "corr must be symmetric"
    k_groups = len(groups)
    assert k_groups < n, "the number of groups K must be smaller than n"

    # Step 1: leading eigenvector of each group, completed by zeros (Eq. 1).
    big_p = np.zeros((n, k_groups))
    for k, members in enumerate(groups):
        members = np.asarray(members, dtype=int)
        sub = corr[np.ix_(members, members)]
        big_p[members, k] = leading_eigenvector(sub)

    # Step 2: constrained eigenvectors (Eq. 2-4).
    big_g = big_p.T @ big_p
    big_h = big_p.T @ corr @ big_p
    g_inv_sqrt = _symmetric_inverse_sqrt(big_g)
    middle = g_inv_sqrt @ big_h @ g_inv_sqrt
    mu, omega = np.linalg.eigh(middle)
    order = np.argsort(mu)[::-1]  # descending: mu_1 >= ... >= mu_K
    mu = mu[order]
    omega = omega[:, order]
    z_matrix = big_p @ g_inv_sqrt @ omega

    # Step 3: completion (Eq. 5-6).
    delta = (n - mu.sum()) / (n - k_groups)
    assert delta >= -1e-8, "delta must be non-negative (Proposition 1(ii))"
    projector = z_matrix @ z_matrix.T
    f_matrix = z_matrix @ np.diag(mu) @ z_matrix.T + delta * (np.eye(n) - projector)

    # Step 4: normalisation to a correlation matrix (Eq. 7).
    diag = np.diag(f_matrix)
    assert np.all(diag > 0), "F must have a strictly positive diagonal"
    scale = np.sqrt(diag)
    f_hat = f_matrix / np.outer(scale, scale)
    np.fill_diagonal(f_hat, 1.0)
    return f_hat, mu, float(delta), f_matrix


def maxvar_estimator(corr: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Clean an empirical correlation matrix with the MaxVar estimator.

    Parameters
    ----------
    corr : (n, n) ndarray
        Empirical correlation matrix C.
    groups : list of list of int
        K groups G_1, ..., G_K of asset indices (0-based), as in Sec. 4.1
        (here, disjoint asset classes: stock indices, bonds, currencies).

    Returns
    -------
    (n, n) ndarray
        The MaxVar correlation matrix \\hat{F} of Eq. (7).
    """
    f_hat, _, _, _ = maxvar_components(corr, groups)
    return f_hat
