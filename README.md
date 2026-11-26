# Cleaning correlation matrices with external information: the Maximum Variance estimator

Replication of selected results from Valeyre (2026), *"Cleaning correlation
matrices with external information: the Maximum Variance estimator"*
(arXiv:2611.30843v3).

The paper introduces the **MaxVar** estimator, which cleans a sample
correlation matrix by imposing a block structure built from external
information (asset-class groups): one leading eigenvector per group is kept
and completed with a shrinkage term so that the result is positive definite
even when the sample is shorter than the number of assets. It is compared
with the rotationally invariant estimator (RIE) of Bun, Bouchaud & Potters
(2016, 2017) and with the raw empirical correlation matrix.

Two experiments are reproduced here:

* **exp_1** — a Monte Carlo illustration (Section 3, Table 1) of the
  measurement-noise reduction achieved by MaxVar and the RIE when the true
  correlation matrix has the block structure the MaxVar estimator assumes.
* **exp_2** — an empirical risk-parity backtest (Section 4, Table 3)
  comparing the out-of-sample Sharpe ratio of a risk-parity portfolio built
  from the empirical, RIE-cleaned and MaxVar-cleaned correlation matrices of
  a cross-asset futures universe, for two EMA estimation windows.

## Repository layout

```
src/            MaxVar and RIE estimators, EMA pipeline, risk-parity
                portfolio, Frobenius-distance and Sharpe-ratio metrics,
                Monte Carlo procedure, experiment configuration
exp/            exp_1.py (Monte Carlo illustration), exp_2.py (risk-parity
                backtest)
data/           data_loader.py (QuantX Dataloader / Massive REST loader),
                generate_synthetic.py (Gaussian Monte Carlo draws, Sec. 3)
tests/          pytest unit tests
results/        RESULTS.md, saved metrics (.csv/.json) and static plots (.png)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Running the tests

```bash
python -m pytest -m "not market_data"   # offline unit tests
python -m pytest                        # full suite (needs API keys for market_data tests)
```

## Running the experiments

```bash
python -m exp.exp_1     # Monte Carlo illustration (Table 1)
python -m exp.exp_2      # risk-parity backtest (Table 3), substitute universe
python -m exp.exp_2 --full   # request the paper's 1993-01-01 start date
```

Both commands overwrite the corresponding files in `results/`. The numbers
and verdicts in `results/RESULTS.md` were checked against the files produced
by the run described there; after a rerun, check and update them by hand.

## Data

Price history is loaded through the QuantX Dataloader REST API (built on
Massive market data), as described in `data/data_loader.py`. The paper's 47
continuous futures contracts (Table 2) are not reachable through this route
or through Massive REST futures entitlements available to this project; a
documented substitute universe of liquid ETFs is used instead for exp_2 and
for building the reference correlation matrix of exp_1. See
`results/RESULTS.md`, "Deviations from the paper", for the full
justification and the exact substitute tickers.

## Reproduce everything

```bash
bash reproduce.sh
```
