"""Shared data pipeline: daily returns -> EMA volatility -> normalised
returns -> weekly returns -> EMA correlation series (Sec. 4.1, Eq. 10-11).

Used identically by exp_1 (to build the reference matrix C_0) and exp_2
(the full backtest), so the two experiments never diverge in how prices are
turned into correlation matrices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ema import ema_volatility, normalise_returns, to_weekly_returns, ema_correlation_series


def daily_returns(wide_close: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from a wide (date x ticker) close-price table."""
    return wide_close.pct_change()


def build_weekly_pipeline(
    wide_close: pd.DataFrame, vol_eta: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Eq. (10) and the weekly aggregation of Sec. 4.1.

    Returns (daily_returns, ema_vol, weekly_normalised_returns).
    """
    returns = daily_returns(wide_close)
    vol = ema_volatility(returns, vol_eta)
    normalised = normalise_returns(returns, vol)
    weekly = to_weekly_returns(normalised)
    return returns, vol, weekly


def build_corr_series(
    weekly_returns: pd.DataFrame, eta_prime: float
) -> dict[pd.Timestamp, np.ndarray]:
    """EMA correlation matrices of Eq. (11) over the weekly return series."""
    return ema_correlation_series(weekly_returns, eta_prime)
