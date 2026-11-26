"""Monte Carlo illustration of measurement-noise reduction by the MaxVar
estimator (Valeyre 2026, Section 3; expected result in Table 1).

Builds the reference correlation matrix C_0 from the cross-asset universe
of Section 4.1 (empirical EMA correlation on the reference date, cleaned by
MaxVar with the three asset-class groups), then draws 100 independent
samples of T=150 Gaussian vectors with covariance C_0, cleans each sample's
empirical correlation matrix with MaxVar and the RIE, and compares the
average Frobenius distance to C_0 (Eq. 9) across the three estimators.

Run: python -m exp.exp_1
"""

from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_ohlcv, wide_close_prices
from src import config
from src.maxvar import maxvar_estimator
from src.montecarlo import run_monte_carlo
from src.pipeline import build_corr_series, build_weekly_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("exp_1")

RESULTS_DIR = __import__("pathlib").Path(__file__).resolve().parents[1] / "results"


def build_reference_matrix() -> tuple[np.ndarray, pd.Timestamp]:
    """Reference correlation matrix C_0: EMA correlation (eta'=1/750) of the
    substitute universe up to the paper's reference date, cleaned by MaxVar
    with the three asset-class groups (Sec. 3, Sec. 4.1)."""
    bars, meta = load_ohlcv(
        config.RUN_TICKERS, config.PAPER_DATA_START, config.PAPER_REFERENCE_DATE
    )
    log.info("Loaded %d bars for %d tickers (%s .. %s)", len(bars),
              bars["ticker"].nunique(), bars["date"].min(), bars["date"].max())
    if meta["failed"]:
        raise RuntimeError(f"Tickers failed to load: {meta['failed']}")
    log.info("non-Massive sources: %s", meta["non_massive_source"])

    wide = wide_close_prices(bars)[config.RUN_TICKERS]
    _, _, weekly = build_weekly_pipeline(wide, config.EMA_VOL_ETA)
    corr_series = build_corr_series(weekly, config.EMA_CORR_ETA_PRIME_LONG)
    last_date = max(corr_series)
    empirical_c0 = corr_series[last_date]
    reference = maxvar_estimator(empirical_c0, config.RUN_GROUPS)
    return reference, last_date


def main() -> None:
    reference, ref_date = build_reference_matrix()
    log.info("Reference matrix C_0 built from data up to %s (n=%d)", ref_date, reference.shape[0])

    distances = run_monte_carlo(
        reference=reference,
        groups=config.RUN_GROUPS,
        n_samples=config.MC_N_SAMPLES,
        n_obs=config.MC_T_WEEKLY,
        seed=config.MC_SEED,
    )

    summary = pd.DataFrame({
        "estimator": ["maxvar", "rie", "empirical"],
        "mean_frobenius_distance": [
            distances["maxvar"].mean(), distances["rie"].mean(), distances["empirical"].mean(),
        ],
        "std_frobenius_distance": [
            distances["maxvar"].std(ddof=1), distances["rie"].std(ddof=1), distances["empirical"].std(ddof=1),
        ],
        "paper_table_1": [2.09, 2.99, 3.24],
    })
    log.info("\n%s", summary.to_string(index=False))

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "exp1_frobenius_distances.csv", index=False)

    meta_out = {
        "n_assets": int(reference.shape[0]),
        "n_groups": config.RUN_N_GROUPS,
        "n_samples": config.MC_N_SAMPLES,
        "n_obs_per_sample": config.MC_T_WEEKLY,
        "seed": config.MC_SEED,
        "reference_date_used": str(ref_date),
    }
    with open(RESULTS_DIR / "exp1_run_metadata.json", "w") as fh:
        json.dump(meta_out, fh, indent=2)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [distances["maxvar"], distances["rie"], distances["empirical"]]
    ax.boxplot(data, tick_labels=["MaxVar", "RIE", "Empirical"])
    ax.set_ylabel("Frobenius distance to $C_0$")
    ax.set_title("Monte Carlo measurement-noise reduction (100 samples, T=150)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_frobenius_boxplot.png", dpi=150)
    plt.close(fig)

    log.info("Saved results to %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
