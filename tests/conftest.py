"""Shared pytest fixtures.

Market-data tests load a small slice of the real substitute universe through
``data/data_loader.py`` once per session and are skipped automatically when
``DATALOADER_API_KEY`` is not set, keeping the unit-test suite runnable
offline.
"""

from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test requires a live Dataloader/Massive API call"
    )


HAS_API_KEYS = bool(os.environ.get("DATALOADER_API_KEY")) and bool(
    os.environ.get("MASSIVE_API_KEY")
)


@pytest.fixture(scope="session")
def market_slice():
    """A small, cached slice of the substitute universe: 4 tickers, ~2 years."""
    if not HAS_API_KEYS:
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from data.data_loader import load_ohlcv, wide_close_prices

    tickers = ["SPY", "TLT", "FXE", "EEM"]
    bars, meta = load_ohlcv(tickers, "2015-01-01", "2016-12-31")
    wide = wide_close_prices(bars)[tickers]
    return wide, meta
