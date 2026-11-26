"""Exponential-moving-average (EMA) volatility and correlation estimation.

Custom implementation of Eq. (10)-(11) of Valeyre (2026), Section 4.1. These
are plain scalar/matrix recursions specific to the paper (not a generic
estimator offered by a statistics library), so they are implemented directly
with pandas/numpy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema_volatility(returns: pd.DataFrame, eta: float) -> pd.DataFrame:
    """EMA volatility of daily returns (Eq. 10).

    [v_t^j]^2 = (1 - eta) [v_{t-1}^j]^2 + eta [r_t^j]^2

    ``pandas.ewm(alpha=eta, adjust=False)`` implements exactly this
    recursion (with v_0^2 initialised to the first squared return).
    """
    assert 0 < eta < 1, "eta must be in (0, 1)"
    variance = (returns ** 2).ewm(alpha=eta, adjust=False).mean()
    return np.sqrt(variance)


def normalise_returns(returns: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    """Rescale daily returns by their (lagged) EMA volatility.

    The volatility used to rescale the return of day t is the one estimated
    up to and including day t in Eq. (10) of the paper; no explicit lag is
    stated, so the same-day EMA volatility is used, consistent with Eq. (10)
    read literally. Days before the volatility is defined (NaN) are dropped.
    """
    normalised = returns / vol.replace(0.0, np.nan)
    return normalised.dropna(how="all")


def ema_correlation_series(
    weekly_returns: pd.DataFrame, eta_prime: float
) -> dict[pd.Timestamp, np.ndarray]:
    """Recursive EMA correlation matrices C_t (Eq. 11), one per date.

    \\hat{C}_t^{ij} = (1 - eta') \\hat{C}_{t-1}^{ij} + eta' \\hat{r}_t^i \\hat{r}_t^j
    C_t^{ij} = \\hat{C}_t^{ij} / sqrt(\\hat{C}_t^{ii} \\hat{C}_t^{jj})

    Returns a dict mapping each date in ``weekly_returns.index`` to the
    normalised correlation matrix C_t estimated up to and including that
    date. The initial raw EMA matrix \\hat{C}_0 is the identity, as the
    paper does not specify the starting value of the recursion.
    """
    assert 0 < eta_prime < 1, "eta' must be in (0, 1)"
    n = weekly_returns.shape[1]
    raw = np.eye(n)  # not specified in the paper; a neutral prior
    out: dict[pd.Timestamp, np.ndarray] = {}
    values = weekly_returns.to_numpy()
    for t, date in enumerate(weekly_returns.index):
        r = values[t]
        valid = ~np.isnan(r)
        if not valid.all():
            r = np.where(valid, r, 0.0)  # inactive assets contribute nothing this week
        outer = np.outer(r, r)
        raw = (1 - eta_prime) * raw + eta_prime * outer
        diag = np.diag(raw)
        diag_safe = np.where(diag > 0, diag, 1.0)
        scale = np.sqrt(diag_safe)
        corr = raw / np.outer(scale, scale)
        np.fill_diagonal(corr, 1.0)
        out[date] = corr
    return out


def to_weekly_returns(normalised_returns: pd.DataFrame) -> pd.DataFrame:
    """Aggregate normalised daily returns to weekly returns (Sec. 4.1).

    Weekly returns are the sum of the normalised daily returns within each
    calendar week (Friday-ending weeks), "to offset the different trading
    hours of the markets". The exact convention (last trading day vs.
    calendar week) is not specified in the paper; calendar weeks are used.
    """
    return normalised_returns.resample("W-FRI").sum(min_count=1)
