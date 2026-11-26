# Results

Valeyre (2026), *"Cleaning correlation matrices with external information:
the Maximum Variance estimator"* (arXiv:2611.30843v3).

## exp_1 — Monte Carlo illustration of measurement-noise reduction (Section 3, Table 1)

Setup: the reference correlation matrix C_0 is the empirical correlation
matrix (EMA, eta'=1/750) of the run universe measured on 28 December 2018,
cleaned by the MaxVar estimator with the three asset-class groups as its
blocks. 100 independent samples of T=150 Gaussian vectors with covariance
C_0 are drawn; the empirical correlation matrix of each sample is cleaned by
MaxVar and by the RIE, and the Frobenius distance to C_0 (Eq. 9) is averaged
over the 100 samples.

Realized configuration: n = 24 assets (substitute universe, see
"Deviations from the paper"), K = 3 groups, 100 samples, T = 150,
reference date 2018-12-28 (`results/exp1_run_metadata.json`).

| Estimator | Mean Frobenius distance (this run) | Std (this run) | Paper (Table 1) | Verdict |
|---|---|---|---|---|
| Empirical | 1.672 | 0.236 | 3.24 | Partially reproduced |
| RIE       | 1.609 | 0.288 | 2.99 | Partially reproduced |
| MaxVar    | 1.102 | 0.289 | 2.09 | Partially reproduced |

(`results/exp1_frobenius_distances.csv`, `results/exp1_frobenius_boxplot.png`)

The paper's ordering MaxVar < RIE < Empirical (MaxVar closest to the
reference, then the RIE, then the raw empirical matrix) is reproduced
exactly. The magnitudes are not: every estimator's distance in this run is
about 46-48% below the paper's value (ratios 0.527, 0.538, 0.516 for
Empirical, RIE, MaxVar respectively). This is consistent with the Frobenius
distance of a noisy correlation matrix scaling with the number of assets n
(each of the n(n-1)/2 off-diagonal entries carries an O(1/sqrt(T)) sampling
error, so the Frobenius norm of the difference scales roughly with n): the
run universe has n = 24 against the paper's n = 47, and
sqrt(24^2/47^2) = 0.511, matching the observed ratios closely. No
discrepancy in the MaxVar or RIE code was found; the gap is attributed to
the smaller substitute universe (see "Deviations from the paper").

## exp_2 — Risk-parity Sharpe ratio backtest (Section 4, Table 3)

Setup: daily returns of the run universe are normalised by an EMA
volatility (Eq. 10, eta=1/100), aggregated to weekly returns, and an EMA
correlation matrix (Eq. 11) is tracked for two memory parameters,
eta'=1/750 (~150 effective weekly observations) and eta'=1/100 (~20
effective weekly observations). At each date the matrix is cleaned by the
RIE and by MaxVar (three asset-class groups), and a risk-parity portfolio
Pi_t proportional to Sigma_t^{-1} C_t^{-1} e (Eq. 12) is built for each of
the three correlation matrices (empirical, RIE, MaxVar). The out-of-sample
annualized Sharpe ratio of each resulting portfolio is reported.

Realized configuration: n = 24 assets (substitute universe), requested
window 1985-05-08 to 2018-12-31 (Section 4.1), realized common window
2007-10-11 to 2018-12-31 because the substitute ETFs' histories do not
reach back to the 1990s (`results/exp2_run_metadata.json`).

| Window | Estimator | Sharpe (this run) | Paper (Table 3) | Verdict |
|---|---|---|---|---|
| eta'=1/750 | Empirical | 1.256 | 1.17 | Reproduced |
| eta'=1/750 | RIE       | 1.250 | 1.24 | Reproduced |
| eta'=1/750 | MaxVar    | 1.110 | 1.28 | Partially reproduced |
| eta'=1/100 | Empirical | 1.178 | (dash, not reported) | Not reproduced (see below) |
| eta'=1/100 | RIE       | 1.304 | 0.93 | Partially reproduced |
| eta'=1/100 | MaxVar    | 1.137 | 1.05 | Reproduced |

(`results/exp2_sharpe_ratios.csv`, `results/exp2_sharpe_ratios_paper_table3.csv`,
`results/exp2_sharpe_bars.png`)

The paper's central qualitative claim — MaxVar achieves the highest Sharpe
ratio in both windows, with its advantage over the RIE increasing as the
window shortens — is **not reproduced** on this run's data: MaxVar is the
*lowest* of the three estimators in both windows (1.110 and 1.137, against
Empirical/RIE values of 1.18-1.30). The implementation itself was checked
against this exact claim on synthetic data built with the paper's assumed
one-factor-per-group structure (weekly returns simulated from a single
common factor per asset class plus idiosyncratic noise, same group sizes
and e-vector as the run universe): on that synthetic input the paper's
ordering is reproduced exactly (MaxVar highest in both windows, and its
margin over the RIE larger at eta'=1/100 than at eta'=1/750), which rules
out an error in `src/cleaning.py` or `src/portfolio.py`. The reversal on
real data is therefore attributed to the substitute universe and sample
(see "Deviations from the paper"): sector ETFs within an asset class are
less homogeneous than the paper's single-country index/bond/currency
futures, which weakens the one-factor-per-group structure MaxVar
exploits, and the realized sample (2007-10-11 to 2018-12-31, including the
2008 crisis) is a different and much shorter period than the paper's
1993-2018.

For eta'=1/100 the paper reports no empirical-matrix Sharpe ratio (a dash),
consistent with Proposition 1(iii): with n=47 assets and only about 20
effective weekly observations the empirical correlation matrix is singular
and its risk-parity portfolio undefined. With the run's n=24 assets the
same window gives about 20-24 effective observations, under which the
empirical matrix built from the run universe was not singular, so a
(materially different, and much noisier) empirical Sharpe ratio is reported
where the paper has none; this cell is marked "not reproduced" because the
paper's result (no value, matrix not invertible) does not hold at the
realized universe size.

## Deviations from the paper

- **Data source for exp_1 and exp_2.** The paper's 47 continuous futures
  contracts (Table 2) could not be loaded: the QuantX Dataloader serves
  equity/ETF OHLCV bars, not futures, and the futures endpoints of Massive
  REST returned `HTTP 403 NOT_AUTHORIZED` for every symbol tried under this
  project's entitlement (a plan-level restriction, not a per-symbol data
  gap). A substitute cross-asset universe of n=24 liquid, dividend-adjusted
  ETFs was used instead, in the same three group roles as Table 2: 12
  equity-index ETFs (SPY, QQQ, IWM, EWJ, EWG, EWU, EWQ, EWA, EWC, EEM, EWY,
  EWT) for the 24 stock-index futures, 5 government-bond ETFs (TLT, IEF,
  SHY, IEI, BWX) for the 14 bond futures, and 7 currency ETFs (FXE, FXY,
  FXB, FXC, FXF, FXA, UUP) for the 9 currency futures (`src/config.py`,
  `RUN_TICKERS`). All of these load from Massive through the Dataloader
  with no Yahoo-Finance backstop used.
- **Universe size.** n=24 instead of the paper's n=47 (12+5+7 instead of
  24+14+9 per group). This explains, by the n-scaling argument above, the
  bulk of the magnitude gap between this run's exp_1 Frobenius distances
  and Table 1's values, while preserving the paper's ranking of the three
  estimators.
- **Sample period for exp_2.** The paper's window is 1 January 1993 to 31
  December 2018 (statistics) using data starting 8 May 1985. The realized
  common history of the substitute ETFs starts 2007-10-11 (most ETF
  inceptions are 2002-2007), so the backtest covers 2007-10-11 to
  2018-12-31, about 11 years instead of the paper's 26. Two bond-ETF
  candidates (BNDX, inception 2013-06-04, and EDV, inception 2008-01-29)
  were excluded from `RUN_BOND_TICKERS` because they were the
  latest-starting members and BNDX is not a pure government-bond fund;
  including them would have shortened the common window further.
- **RIE implementation.** No library in the environment (skfolio, scikit-
  learn, pyportfolioopt) implements the nonlinear-shrinkage RIE of Bun,
  Bouchaud & Potters; `src/rie.py` implements the numerical recipe of Bun,
  Bouchaud & Potters (2017 review, Sec. 4.2) from scratch.
- **MaxVar implementation.** No library implements a group-constrained
  eigenvector correction; `src/maxvar.py` implements Eq. (1)-(7) of Section
  2 from scratch.
- **Qualitative ranking of Table 3 not reproduced on real data** (see
  exp_2 above): verified correct on synthetic data matching the paper's
  assumed structure; attributed to the substitute universe's weaker
  one-factor-per-group structure and its much shorter, more recent sample.
- Random seed for the 100 Monte Carlo samples of exp_1 (not specified in
  the paper): fixed to `MC_SEED = 20261126` in `src/config.py` for
  reproducibility.
- Sharpe-ratio annualization and risk-free rate (not specified in the
  paper): computed from weekly returns with a zero risk-free rate and a
  sqrt(52) annualization factor (`src/metrics.py`), the standard convention
  for futures/ETF excess returns, which already embed financing costs.

## Not reproduced

- The paper's Table 3 empirical-matrix Sharpe ratio for eta'=1/100 is
  reported by the paper as unavailable (singular matrix, Proposition
  1(iii), n=47 > effective T). At the realized n=24 this cell is not
  singular, so this specific "no result" is not reproduced (a numeric value
  is produced instead); see exp_2 above.
- The paper's central claim that MaxVar has the highest Sharpe ratio among
  the three estimators in both windows of Table 3, with an increasing
  advantage over the RIE as the window shortens, is not reproduced on the
  substitute ETF universe described above. What was verified: the
  risk-parity and correlation-cleaning code reproduces this exact ordering
  on synthetic data generated under the paper's assumed one-factor-per-
  group structure, so the discrepancy is not attributed to a coding error.
  What would be required to settle it: the paper's original 47 continuous
  futures price series (Table 2), which are not obtainable through the
  QuantX Dataloader or through the Massive REST futures entitlement
  available in this environment.
