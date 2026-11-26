#!/usr/bin/env bash
# Runs the test suite and both experiments with the commands given in README.md.
set -uo pipefail

cd "$(dirname "$0")"

python -m pytest -m "not market_data"

python -m exp.exp_1
python -m exp.exp_2
