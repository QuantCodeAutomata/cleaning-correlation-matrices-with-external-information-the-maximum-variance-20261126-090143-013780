"""Experiment parameters for the replication of Valeyre (2026), "Cleaning
correlation matrices with external information: the Maximum Variance
estimator" (arXiv:2611.30843v3).

All experiment parameters live here as module-level variables. Each has a
comment giving its meaning, unit and source (paper section/equation, or "not
specified in the paper").
"""

# ---------------------------------------------------------------------------
# Table 2: the 47 futures of the paper and their asset-class groups (Sec. 4.1)
# ---------------------------------------------------------------------------
# Order follows Table 2 exactly: stock indices (1-24), bonds (25-38),
# currencies (39-47). Kept for documentation of the paper's intended universe;
# these specific continuous futures contracts could not be loaded through the
# QuantX Dataloader (equities/ETFs only) or Massive REST (futures entitlement
# not available on the project's plan, confirmed by a live smoke test -- see
# results/RESULTS.md, "Deviations from the paper").
PAPER_STOCK_INDEX_FUTURES = [
    "AEX", "S&P Midcap 400", "Russell 2000", "CAC 40", "DAX", "FTSE 100",
    "STOXX Europe 600", "Hang Seng", "FTSE MIB", "Nikkei 225", "Topix",
    "Kospi 200", "MSCI EAFE", "IBEX 35", "MSCI Emerging Markets", "Nifty",
    "Nasdaq 100", "MSCI Singapore", "S&P 500", "MSCI Taiwan",
    "Euro Stoxx 50", "S&P Canada 60", "SPI 200", "Dow Jones",
]  # Table 2, 24 stock-index futures
PAPER_BOND_FUTURES = [
    "Bund", "Canada 10Y", "Bobl", "Schatz", "BTP", "Buxl", "Gilt", "OAT",
    "US T-note 5Y", "JGB", "US T-note 10Y", "US T-note 2Y",
    "US Ultra T-bond", "US T-bond 30Y",
]  # Table 2, 14 government-bond futures
PAPER_CURRENCY_FUTURES = [
    "AUD", "GBP", "CAD", "EUR", "US dollar index", "JPY", "MXN", "NZD", "CHF",
]  # Table 2, 9 currency futures (quoted against the US dollar)

PAPER_N_ASSETS = 47  # n in Sec. 2 and 4.1 (= 24 + 14 + 9)
PAPER_N_GROUPS = 3  # K in Sec. 4.1: stock indices, bonds, currencies

PAPER_SAMPLE_START = "1993-01-01"  # Sec. 4.1: statistics computed from 1 Jan 1993
PAPER_SAMPLE_END = "2018-12-31"  # Sec. 4.1: statistics computed to 31 Dec 2018
PAPER_DATA_START = "1985-05-08"  # Sec. 4.1: the futures data start on 8 May 1985
PAPER_REFERENCE_DATE = "2018-12-28"  # Sec. 3/4.2: matrices measured on 28 Dec 2018

# ---------------------------------------------------------------------------
# Substitute cross-asset universe actually loaded for exp_1 and exp_2
# ---------------------------------------------------------------------------
# The paper's 47 continuous futures contracts are not reachable through the
# QuantX Dataloader (which serves equities/ETFs, not futures) nor through
# Massive REST (the Futures product/contract/aggregate endpoints returned
# HTTP 403 NOT_AUTHORIZED for this project's entitlement on every symbol
# tried, i.e. a plan-level restriction, not a per-symbol error). As a
# documented substitute (see results/RESULTS.md, "Deviations from the
# paper"), three groups of liquid, Dataloader-accessible ETFs are used to
# stand in for the three asset classes of Table 2, in the same group roles
# (stock indices, government bonds, currencies).
RUN_STOCK_INDEX_TICKERS = [
    "SPY", "QQQ", "IWM", "EWJ", "EWG", "EWU", "EWQ", "EWA", "EWC", "EEM",
    "EWY", "EWT",
]  # 12 equity-index ETFs, substitute for the 24 stock-index futures
RUN_BOND_TICKERS = [
    "TLT", "IEF", "SHY", "IEI", "BWX",
]  # 5 government bond ETFs, substitute for the 14 bond futures. BNDX
# (international aggregate bond, inception 2013-06-04) and EDV (extended-
# duration Treasury strips, inception 2008-01-29) were excluded: both are
# the latest-starting candidates and BNDX is not a pure government-bond
# fund; dropping them widens the common backtest window (see
# results/RESULTS.md, "Deviations from the paper").
RUN_CURRENCY_TICKERS = [
    "FXE", "FXY", "FXB", "FXC", "FXF", "FXA", "UUP",
]  # 7 currency ETFs, substitute for the 9 currency futures

RUN_TICKERS = RUN_STOCK_INDEX_TICKERS + RUN_BOND_TICKERS + RUN_CURRENCY_TICKERS
RUN_N_ASSETS = len(RUN_TICKERS)  # realized n (24), vs. PAPER_N_ASSETS = 47
RUN_N_GROUPS = 3  # K is unchanged: stock indices, bonds, currencies

# Group index lists (0-based positions within RUN_TICKERS), mirroring the
# role of Table 2's column groups for the MaxVar estimator (Sec. 4.1).
RUN_GROUPS = [
    list(range(0, len(RUN_STOCK_INDEX_TICKERS))),
    list(range(len(RUN_STOCK_INDEX_TICKERS),
               len(RUN_STOCK_INDEX_TICKERS) + len(RUN_BOND_TICKERS))),
    list(range(len(RUN_STOCK_INDEX_TICKERS) + len(RUN_BOND_TICKERS), RUN_N_ASSETS)),
]
RUN_STOCK_INDEX_GROUP, RUN_BOND_GROUP, RUN_CURRENCY_GROUP = RUN_GROUPS

# e vector of Eq. (12): 1 for stock indices and bonds, 0 for currencies.
def risk_parity_e_vector():
    import numpy as np
    e = np.ones(RUN_N_ASSETS)
    e[RUN_CURRENCY_GROUP] = 0.0
    return e

# ---------------------------------------------------------------------------
# EMA estimation parameters (Sec. 4.1, Eq. 10-11)
# ---------------------------------------------------------------------------
EMA_VOL_ETA = 1.0 / 100  # eta in Eq. (10): EMA of squared daily returns, daily units
EMA_CORR_ETA_PRIME_LONG = 1.0 / 750  # eta' in Eq. (11), long window, ~150 weekly obs for n=47
EMA_CORR_ETA_PRIME_SHORT = 1.0 / 100  # eta' in Eq. (11), short window, ~20 weekly obs for n=47

TRADING_DAYS_PER_YEAR = 252  # not specified in the paper; standard annualization factor
WEEKS_PER_YEAR = 52  # not specified in the paper; used to annualize weekly-return statistics

# ---------------------------------------------------------------------------
# exp_1: Monte Carlo illustration (Sec. 3)
# ---------------------------------------------------------------------------
MC_N_SAMPLES = 100  # Sec. 3: "100 samples"
MC_T_WEEKLY = 150  # Sec. 3: "T=150 independent Gaussian vectors" (~150 weekly returns)
MC_SEED = 20261126  # not specified in the paper; fixed for reproducibility

# ---------------------------------------------------------------------------
# exp_2: empirical risk-parity backtest (Sec. 4)
# ---------------------------------------------------------------------------
# Full paper configuration: 47 futures, 1993-2018 (26 years). Realized
# (executed) configuration: the substitute universe above, over the longest
# common history available for all its members through the Dataloader. See
# results/RESULTS.md for the realized sample dates.
BACKTEST_START_PAPER = PAPER_SAMPLE_START
BACKTEST_END_PAPER = PAPER_SAMPLE_END
# The Dataloader/Massive history of the substitute ETFs does not reach back to
# 1993 (most inception dates are 2002-2007); the realized start is fixed once
# the data loader reports each ticker's first available date (data/data_loader.py).
BACKTEST_END_RUN = "2018-12-31"  # kept identical to the paper's end date

# RIE numerical-recipe regulator (Bun, Bouchaud & Potters 2016/2017, see
# src/rie.py for the citation of the exact formula used).
RIE_EEDGE_FLOOR = 1e-8  # floor applied to cleaned eigenvalues; not specified in the paper
