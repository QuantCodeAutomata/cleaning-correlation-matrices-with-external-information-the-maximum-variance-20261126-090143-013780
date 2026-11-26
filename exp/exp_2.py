"""Empirical risk-parity backtest comparing MaxVar, RIE and the raw
empirical correlation matrix on a cross-asset futures-substitute universe
(Valeyre 2026, Section 4; expected result in Table 3).

For each of two EMA windows (eta'=1/750, eta'=1/100), builds the weekly
EMA correlation series (Eq. 11), cleans it with MaxVar and the RIE, builds
the risk-parity portfolio of Eq. (12) for each of the three correlation
estimates, and compares the out-of-sample annualized Sharpe ratio.

Run: python -m exp.exp_2
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_ohlcv, wide_close_prices
from src import config
from src.cleaning import clean_corr_series
from src.metrics import annualized_sharpe_ratio
from src.pipeline import build_weekly_pipeline
from src.portfolio import backtest_risk_parity

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp_2")

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def load_universe(start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Load the substitute universe and report the realized common start
    date (the latest first-available date across all tickers)."""
    bars, meta = load_ohlcv(config.RUN_TICKERS, start_date, end_date)
    if meta["failed"]:
        raise RuntimeError(f"Tickers failed to load: {meta['failed']}")
    log.info("non-Massive sources: %s", meta["non_massive_source"])
    wide = wide_close_prices(bars)[config.RUN_TICKERS]
    first_dates = wide.apply(lambda col: col.first_valid_index())
    realized_start = max(first_dates)
    log.info("Per-ticker first available date:\n%s", first_dates.sort_values().to_string())
    log.info("Realized common start date: %s", realized_start)
    return wide, realized_start


def run_one_window(
    wide: pd.DataFrame, realized_start: pd.Timestamp, eta_prime: float
) -> dict[str, float]:
    """Backtest the risk-parity portfolio for one EMA correlation window,
    returning the annualized Sharpe ratio of each of the three estimators."""
    returns, vol, weekly = build_weekly_pipeline(wide, config.EMA_VOL_ETA)
    e_vector = config.risk_parity_e_vector()

    from src.pipeline import build_corr_series
    corr_series = build_corr_series(weekly, eta_prime)
    cleaned = clean_corr_series(corr_series, config.RUN_GROUPS, eta_prime)

    sharpe = {}
    for estimator, series in cleaned.items():
        pnl = backtest_risk_parity(weekly, returns, vol, series, e_vector)
        pnl = pnl.loc[pnl.index >= realized_start]
        if pnl.abs().sum() == 0:
            sharpe[estimator] = float("nan")
            continue
        sharpe[estimator] = annualized_sharpe_ratio(pnl, config.TRADING_DAYS_PER_YEAR)
    return sharpe


def main(full: bool = False) -> None:
    start = config.BACKTEST_START_PAPER if full else config.PAPER_DATA_START
    end = config.BACKTEST_END_RUN
    wide, realized_start = load_universe(start, end)
    log.info("Loaded prices for %d tickers, %s .. %s (%d rows)",
              wide.shape[1], wide.index.min(), wide.index.max(), wide.shape[0])

    results = {}
    for label, eta_prime in [
        ("eta_prime_1_750", config.EMA_CORR_ETA_PRIME_LONG),
        ("eta_prime_1_100", config.EMA_CORR_ETA_PRIME_SHORT),
    ]:
        log.info("Running window %s (eta'=%.6f)", label, eta_prime)
        results[label] = run_one_window(wide, realized_start, eta_prime)

    table = pd.DataFrame(results).T[["empirical", "rie", "maxvar"]]
    table.index.name = "window"
    log.info("\n%s", table.to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "exp2_sharpe_ratios.csv")

    paper_table = pd.DataFrame(
        {"empirical": [1.17, np.nan], "rie": [1.24, 0.93], "maxvar": [1.28, 1.05]},
        index=["eta_prime_1_750", "eta_prime_1_100"],
    )
    paper_table.index.name = "window"
    paper_table.to_csv(RESULTS_DIR / "exp2_sharpe_ratios_paper_table3.csv")

    meta_out = {
        "n_assets": wide.shape[1],
        "tickers": config.RUN_TICKERS,
        "requested_start": start,
        "requested_end": end,
        "realized_common_start": str(realized_start),
        "realized_end": str(wide.index.max()),
    }
    with open(RESULTS_DIR / "exp2_run_metadata.json", "w") as fh:
        json.dump(meta_out, fh, indent=2, default=str)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    table.plot(kind="bar", ax=ax)
    ax.set_ylabel("Annualized Sharpe ratio")
    ax.set_title("Risk-parity portfolio Sharpe ratio by correlation estimator")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_sharpe_bars.png", dpi=150)
    plt.close(fig)

    log.info("Saved results to %s", RESULTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true",
        help="Request the paper's full 1993-01-01 start date (still bounded by the "
             "substitute universe's real inception dates logged at run time).",
    )
    args = parser.parse_args()
    main(full=args.full)
