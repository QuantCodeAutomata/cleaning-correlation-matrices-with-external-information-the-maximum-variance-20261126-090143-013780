"""Unit tests for the MaxVar estimator (src/maxvar.py, Valeyre 2026 Sec. 2)."""

from __future__ import annotations

import numpy as np
import pytest

from src.maxvar import maxvar_estimator, maxvar_components, leading_eigenvector


def _random_corr(n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((n, n + 5))
    cov = a @ a.T
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return corr


def test_output_is_symmetric_and_unit_diagonal():
    rng = np.random.default_rng(0)
    corr = _random_corr(10, rng)
    groups = [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    cleaned = maxvar_estimator(corr, groups)
    assert np.allclose(cleaned, cleaned.T)
    assert np.allclose(np.diag(cleaned), 1.0)


def test_output_is_positive_definite():
    """Proposition 1 of the paper: F_hat is positive definite even when C is
    singular (n > T)."""
    rng = np.random.default_rng(1)
    n, t_obs = 20, 8  # T < n: a singular empirical correlation matrix
    sample = rng.standard_normal((t_obs, n))
    cov = np.cov(sample, rowvar=False, ddof=1)
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    assert np.linalg.eigvalsh(corr).min() < -1e-6 or np.linalg.matrix_rank(corr) < n

    groups = [list(range(0, 7)), list(range(7, 14)), list(range(14, 20))]
    cleaned = maxvar_estimator(corr, groups)
    eigvals = np.linalg.eigvalsh(cleaned)
    assert eigvals.min() > 0, "MaxVar output must be strictly positive definite"


def test_completion_trace_identity():
    """Proposition in Sec. 2 (Eq. 5-6): Tr[F] = sum_k mu_k + delta*(n-K) = n
    by construction of delta, for any input correlation matrix."""
    rng = np.random.default_rng(2)
    n = 9
    groups = [[0, 1, 2], [3, 4, 5, 6], [7, 8]]
    corr = _random_corr(n, rng)
    _, mu, delta, f_matrix = maxvar_components(corr, groups)
    assert np.isclose(np.trace(f_matrix), n)
    assert np.isclose(mu.sum() + delta * (n - len(groups)), n)
    assert np.all(np.diff(mu) <= 1e-10), "mu must be sorted in descending order"


def test_leading_eigenvector_is_unit_norm_and_deterministic_sign():
    rng = np.random.default_rng(3)
    corr = _random_corr(5, rng)
    p = leading_eigenvector(corr)
    assert np.isclose(np.linalg.norm(p), 1.0)
    assert p[np.argmax(np.abs(p))] > 0


def test_rejects_invalid_group_count():
    rng = np.random.default_rng(4)
    corr = _random_corr(3, rng)
    groups = [[0], [1], [2]]  # K = n, violates K < n
    with pytest.raises(AssertionError):
        maxvar_estimator(corr, groups)
