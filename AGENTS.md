# AGENTS.md

Guide for coding agents and contributors working on this repository.

## What this implements

A replication of two experiments from Valeyre (2026), *"Cleaning
correlation matrices with external information: the Maximum Variance
estimator"* (arXiv:2611.30843v3):

* `exp_1` — the Monte Carlo illustration of measurement-noise reduction by
  the MaxVar estimator (Section 3, Table 1).
* `exp_2` — the empirical risk-parity backtest comparing the empirical, RIE
  and MaxVar correlation estimators (Section 4, Table 3).

## Layout

* `src/` — flat library modules: `maxvar.py` (the MaxVar estimator, Sec. 2),
  `rie.py` (the rotationally invariant estimator), `ema.py` (EMA volatility
  and correlation recursions, Eq. 10-11), `pipeline.py` (shared data
  pipeline: returns -> EMA vol -> normalised returns -> weekly returns ->
  EMA correlation series), `cleaning.py` (applies MaxVar/RIE to a
  correlation-matrix time series), `portfolio.py` (risk-parity portfolio of
  Eq. 12), `metrics.py` (Frobenius distance, annualised Sharpe ratio),
  `montecarlo.py` (the Monte Carlo procedure of Section 3), `config.py`
  (every experiment parameter, as module-level variables with a source
  comment).
* `exp/` — `exp_1.py` and `exp_2.py`, calling only the `src/` functions
  above.
* `data/` — `data_loader.py` (QuantX Dataloader / Massive REST loader) and
  `generate_synthetic.py` (the Gaussian Monte Carlo draws of Section 3; the
  only synthetic-data generator used).
* `tests/` — pytest unit tests; `tests/conftest.py` defines the
  `market_data` marker and a session-scoped fixture that loads a small
  slice of the substitute universe when API keys are available.
* `results/` — `RESULTS.md` plus the metrics (`.csv`/`.json`) and static
  plots (`.png`) saved by the last run of each experiment.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"   # offline unit tests
python -m pytest                        # full suite (needs API keys)
python -m exp.exp_1
python -m exp.exp_2
python -m exp.exp_2 --full               # paper's 1993-01-01 start date
bash reproduce.sh                        # tests + both experiments
```

## Conventions

* All experiment parameters live in `src/config.py` as module-level
  UPPER_CASE variables, each with a one-line source comment (paper section
  or equation, or "not specified in the paper"). No parameters are
  hardcoded elsewhere.
* Market data is loaded only through `data/data_loader.py`; synthetic data
  only through `data/generate_synthetic.py`. No experiment defines its own
  loader or generator.
* `tests/` cover `src/` with small fixtures and synthetic inputs, and mark
  tests that need a live API call `@pytest.mark.market_data`; these are
  skipped automatically when `DATALOADER_API_KEY` / `MASSIVE_API_KEY` are
  unset. Run the full suite, including `market_data` tests, after any
  change to the data path; otherwise `python -m pytest -m "not market_data"`
  is enough.
* API keys are read from the environment via `python-dotenv` and kept only
  in an uncommitted `.env` file (see `.env.example` for the two expected
  variable names). They never appear in code, logs, or results.
* After a rerun, `python -m exp.exp_1` and `python -m exp.exp_2` overwrite
  the files in `results/`; the numbers and verdicts written by hand in
  `results/RESULTS.md` must then be checked against the new files and
  updated.
