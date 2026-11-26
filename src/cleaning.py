"""Apply the MaxVar and RIE estimators to a time series of correlation
matrices (Sec. 4.1), producing the three parallel series ("empirical",
"rie", "maxvar") compared in Table 3 of the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.maxvar import maxvar_estimator
from src.rie import rie_estimator


def effective_n_obs(step_index: int, eta_prime: float) -> int:
    """Effective number of independent weekly observations behind an EMA
    correlation estimate at a given recursion step.

    The EMA of Eq. (11) is a continuous recursion, not a fixed rolling
    window, but its effective memory is of order 1/eta' once "warmed up"
    (the standard interpretation of an EMA half-life; not spelled out in
    the paper). Before that many steps have elapsed, the effective sample
    is simply the number of observations seen so far.
    """
    assert eta_prime > 0
    return int(min(step_index + 1, round(1.0 / eta_prime)))


def clean_corr_series(
    corr_series: dict[pd.Timestamp, np.ndarray],
    groups: list[list[int]],
    eta_prime: float,
    rie_eigenvalue_floor: float = 1e-8,
) -> dict[str, dict[pd.Timestamp, np.ndarray]]:
    """Clean every date of ``corr_series`` with MaxVar and RIE.

    Returns a dict with keys "empirical", "rie", "maxvar", each mapping to a
    dict of date -> (n, n) correlation matrix, aligned on the same dates.
    """
    dates = sorted(corr_series)
    empirical, rie, maxvar = {}, {}, {}
    for step, date in enumerate(dates):
        corr = corr_series[date]
        empirical[date] = corr
        n_obs = effective_n_obs(step, eta_prime)
        rie[date] = rie_estimator(corr, n_obs=n_obs, eigenvalue_floor=rie_eigenvalue_floor)
        maxvar[date] = maxvar_estimator(corr, groups)
    return {"empirical": empirical, "rie": rie, "maxvar": maxvar}
