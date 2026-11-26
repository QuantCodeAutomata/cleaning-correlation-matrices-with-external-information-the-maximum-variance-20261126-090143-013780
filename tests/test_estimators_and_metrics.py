"""Unit tests for the RIE, EMA, metrics, Monte Carlo, cleaning and portfolio
modules, on small synthetic fixtures (Valeyre 2026)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_corr_series, effective_n_obs
from src.ema import ema_correlation_series, ema_volatility, normalise_returns, to_weekly_returns
from src.maxvar import maxvar_estimator
from src.metrics import annualized_sharpe_ratio, frobenius_distance
from src.montecarlo import run_monte_carlo, simulate_correlation_sample
from src.portfolio import backtest_risk_parity, risk_parity_weights
from src.rie import rie_estimator


def _random_corr(n: int, rng: np.random.Generator, t_obs: int | None = None) -> np.ndarray:
    t_obs = t_obs or n + 5
    a = rng.standard_normal((t_obs, n))
    cov = np.cov(a, rowvar=False, ddof=1)
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return corr


# --------------------------------------------------------------------- RIE


def test_rie_output_is_symmetric_unit_diagonal_and_pd():
    rng = np.random.default_rng(10)
    corr = _random_corr(12, rng, t_obs=50)
    cleaned = rie_estimator(corr, n_obs=50)
    assert np.allclose(cleaned, cleaned.T)
    assert np.allclose(np.diag(cleaned), 1.0)
    assert np.linalg.eigvalsh(cleaned).min() > 0


def test_rie_identity_input_stays_identity():
    """A perfectly uncorrelated (identity) input has no structure to clean:
    the RIE eigenvalues should all shrink towards 1 (the Marchenko-Pastur
    null case), leaving the matrix close to the identity."""
    n = 8
    cleaned = rie_estimator(np.eye(n), n_obs=1000)
    assert np.allclose(cleaned, np.eye(n), atol=1e-2)


# --------------------------------------------------------------------- EMA


def test_ema_volatility_matches_manual_recursion():
    returns = pd.DataFrame({"a": [0.1, -0.2, 0.3, 0.0]})
    eta = 0.5
    vol = ema_volatility(returns, eta)
    manual_var = returns["a"].iloc[0] ** 2
    for r in returns["a"].iloc[1:]:
        manual_var = (1 - eta) * manual_var + eta * r ** 2
    assert np.isclose(vol["a"].iloc[-1], np.sqrt(manual_var))


def test_normalise_returns_removes_scale():
    returns = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    vol = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    normalised = normalise_returns(returns, vol)
    assert np.allclose(normalised["a"], 1.0)


def test_ema_correlation_series_is_unit_diagonal_symmetric():
    dates = pd.date_range("2020-01-03", periods=30, freq="W-FRI")
    rng = np.random.default_rng(5)
    weekly = pd.DataFrame(rng.standard_normal((30, 4)), index=dates)
    series = ema_correlation_series(weekly, eta_prime=0.1)
    assert set(series) == set(dates)
    last = series[dates[-1]]
    assert np.allclose(last, last.T)
    assert np.allclose(np.diag(last), 1.0)


def test_to_weekly_returns_aggregates_calendar_weeks():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    daily = pd.DataFrame({"a": [1.0] * 10}, index=idx)
    weekly = to_weekly_returns(daily)
    assert weekly["a"].sum() == pytest.approx(daily["a"].sum())
    assert len(weekly) < len(daily)


# --------------------------------------------------------------------- metrics


def test_frobenius_distance_zero_for_identical_matrices():
    corr = _random_corr(5, np.random.default_rng(1))
    assert frobenius_distance(corr, corr) == pytest.approx(0.0, abs=1e-10)


def test_frobenius_distance_matches_hand_computation():
    a = np.eye(2)
    b = np.array([[1.0, 0.5], [0.5, 1.0]])
    expected = np.sqrt(2 * 0.5 ** 2)
    assert frobenius_distance(b, a) == pytest.approx(expected)


def test_annualized_sharpe_ratio_sign_and_scaling():
    positive = pd.Series([0.01, 0.02, 0.015, 0.01])
    negative = -positive
    sharpe_pos = annualized_sharpe_ratio(positive, periods_per_year=252)
    sharpe_neg = annualized_sharpe_ratio(negative, periods_per_year=252)
    assert sharpe_pos > 0 > sharpe_neg
    assert sharpe_pos == pytest.approx(-sharpe_neg)
    # Scaling by sqrt(periods_per_year): doubling the annualisation factor
    # scales the Sharpe ratio by sqrt(2).
    sharpe_double = annualized_sharpe_ratio(positive, periods_per_year=504)
    assert sharpe_double == pytest.approx(sharpe_pos * np.sqrt(2))


def test_annualized_sharpe_ratio_rejects_degenerate_series():
    with pytest.raises(AssertionError):
        annualized_sharpe_ratio(pd.Series([0.0, 0.0, 0.0]), periods_per_year=252)


# --------------------------------------------------------------------- Monte Carlo


def test_monte_carlo_maxvar_closer_than_empirical_on_block_reference():
    """Section 3: on a reference matrix with the assumed block structure, the
    MaxVar estimate should on average be closer to the reference than the raw
    empirical matrix (Table 1: MaxVar 2.09 < Empirical 3.24)."""
    rng = np.random.default_rng(42)
    n, groups = 9, [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    block = _random_corr(n, rng)
    reference = maxvar_estimator(block, groups)  # exact block structure by construction
    result = run_monte_carlo(reference, groups, n_samples=20, n_obs=60, seed=1)
    assert result["maxvar"].mean() < result["empirical"].mean()
    assert result["rie"].mean() < result["empirical"].mean()


def test_simulate_correlation_sample_shape_and_diagonal():
    reference = np.eye(4)
    rng = np.random.default_rng(2)
    corr = simulate_correlation_sample(reference, n_obs=50, rng=rng)
    assert corr.shape == (4, 4)
    assert np.allclose(np.diag(corr), 1.0)


# --------------------------------------------------------------------- cleaning


def test_effective_n_obs_grows_then_caps_at_inverse_eta():
    assert effective_n_obs(0, eta_prime=0.1) == 1
    assert effective_n_obs(5, eta_prime=0.1) == 6
    assert effective_n_obs(100, eta_prime=0.1) == 10  # capped at 1/eta' = 10


def test_clean_corr_series_returns_three_aligned_series():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-03", periods=5, freq="W-FRI")
    groups = [[0, 1], [2, 3], [4, 5]]
    corr_series = {d: _random_corr(6, rng) for d in dates}
    cleaned = clean_corr_series(corr_series, groups, eta_prime=0.1)
    assert set(cleaned) == {"empirical", "rie", "maxvar"}
    for key in cleaned:
        assert set(cleaned[key]) == set(dates)


# --------------------------------------------------------------------- portfolio


def test_risk_parity_weights_zero_for_zero_e_component():
    """Eq. 12: an asset with e_i = 0 (a currency) still receives a non-zero
    hedge weight through its correlations, but an uncorrelated zero-e asset
    gets exactly zero weight."""
    corr = np.eye(3)  # no correlations: no hedge demand
    vol = np.array([1.0, 1.0, 1.0])
    e = np.array([1.0, 1.0, 0.0])
    weights = risk_parity_weights(corr, vol, e)
    assert weights[2] == pytest.approx(0.0)
    assert weights[0] > 0 and weights[1] > 0


def test_backtest_risk_parity_has_no_lookahead():
    """The portfolio return on a date must use weights computed from strictly
    earlier correlation/volatility information (Sec. 4.1): shifting a future
    return should not change today's P&L once computed from past data only."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2020-01-01", periods=40, freq="D")
    tickers = ["a", "b", "c", "d"]
    raw_returns = pd.DataFrame(rng.standard_normal((40, 4)) * 0.01, index=idx, columns=tickers)
    vol = pd.DataFrame(1.0, index=idx, columns=tickers)
    dates = pd.date_range("2020-01-05", periods=4, freq="W-SUN")
    corr_series = {d: np.eye(4) for d in dates}
    e = np.array([1.0, 1.0, 0.0, 0.0])
    pnl_before = backtest_risk_parity(raw_returns, raw_returns, vol, corr_series, e)

    mutated = raw_returns.copy()
    mutated.iloc[-1] = mutated.iloc[-1] * 100  # perturb only the very last return
    pnl_after = backtest_risk_parity(mutated, mutated, vol, corr_series, e)
    assert np.allclose(pnl_before.iloc[:-1], pnl_after.iloc[:-1])
