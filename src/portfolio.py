"""Risk parity portfolio of Eq. (12) and its out-of-sample Sharpe ratio.

Custom implementation: the portfolio Pi_t propto Sigma_t^{-1} C_t^{-1} e is
specific to the paper (Sec. 4.1) and is not a named portfolio-construction
routine in pyportfolioopt or skfolio (it is not a mean-variance, risk-budget
or hierarchical-risk-parity optimisation, but a direct closed-form inverse-
correlation portfolio), so it is implemented directly with numpy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def risk_parity_weights(corr: np.ndarray, vol: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Pi_t propto Sigma_t^{-1} C_t^{-1} e  (Eq. 12).

    Parameters
    ----------
    corr : (n, n) ndarray
        Correlation matrix C_t (empirical, RIE- or MaxVar-cleaned).
    vol : (n,) ndarray
        Per-asset EMA volatilities v_t^j (the diagonal of Sigma_t).
    e : (n,) ndarray
        1 for stock indices and bonds, 0 for currencies (Sec. 4.1).
    """
    assert corr.shape[0] == corr.shape[1] == vol.shape[0] == e.shape[0]
    corr_inv = np.linalg.inv(corr)
    raw = (corr_inv @ e) / vol
    return raw


def backtest_risk_parity(
    normalised_returns: pd.DataFrame,
    raw_returns: pd.DataFrame,
    vol: pd.DataFrame,
    corr_series: dict[pd.Timestamp, np.ndarray],
    e: np.ndarray,
) -> pd.Series:
    """Daily P&L of the risk-parity portfolio (12) over the dates of
    ``corr_series``, rebalancing to the weights implied by the correlation
    matrix estimated through the previous rebalancing date -- the weights of
    Eq. (12) are applied to the following period's returns only, so that no
    future information enters the portfolio return at any date (preventing
    look-ahead).

    ``corr_series`` dates (weekly) define the rebalancing calendar; weights
    computed from C_t, v_t at date t are held over the daily returns strictly
    after t and up to and including the next rebalancing date.
    """
    dates = sorted(corr_series)
    daily_returns = raw_returns.reindex(columns=normalised_returns.columns)
    tickers = list(daily_returns.columns)
    pnl = pd.Series(0.0, index=daily_returns.index)
    weights = None
    for i, date in enumerate(dates):
        corr = corr_series[date]
        v = vol.reindex(columns=tickers).loc[:date].iloc[-1].to_numpy()
        v = np.where((v > 0) & np.isfinite(v), v, np.nan)
        if np.isnan(v).any():
            continue  # not enough history yet for all assets at this date
        weights = risk_parity_weights(corr, v, e)
        next_date = dates[i + 1] if i + 1 < len(dates) else daily_returns.index.max()
        window = daily_returns.loc[(daily_returns.index > date) & (daily_returns.index <= next_date)]
        pnl.loc[window.index] = window.fillna(0.0).to_numpy() @ weights
    return pnl
