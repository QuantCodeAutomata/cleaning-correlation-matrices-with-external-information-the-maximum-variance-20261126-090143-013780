"""Evaluation metrics: Frobenius distance (Eq. 9) and annualized Sharpe ratio.

Both are elementary formulas defined by the paper (Eq. 9) or standard
portfolio-performance conventions (Sharpe ratio); no specialised library call
is warranted. quantstats was checked (Context7) but its Sharpe implementation
assumes a daily-return input with its own annualisation and risk-free
conventions that are not stated in the paper, so the ratio is computed
directly from the paper's definitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def frobenius_distance(estimate: np.ndarray, reference: np.ndarray) -> float:
    """d(C_hat, C_0) = sqrt(Tr[(C_hat - C_0)^dagger (C_hat - C_0)])  (Eq. 9)."""
    diff = estimate - reference
    return float(np.sqrt(np.trace(diff.T @ diff)))


def annualized_sharpe_ratio(returns: pd.Series, periods_per_year: int) -> float:
    """Annualized Sharpe ratio of a return series, assuming zero risk-free rate
    (not specified in the paper; the standard convention for futures excess
    returns, which already embed the financing cost, is used)."""
    returns = returns.dropna()
    assert len(returns) > 1, "need at least two return observations"
    mean, std = returns.mean(), returns.std(ddof=1)
    assert std > 0, "return series has zero variance"
    return float(mean / std * np.sqrt(periods_per_year))
