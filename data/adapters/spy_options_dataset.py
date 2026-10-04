"""
Backward-compatible thin alias: this module was generalized into
data.adapters.options_dataset (ticker-parameterized for SPY/QQQ/IWM). Kept so
existing imports (scripts/run_real_data_2024_integration_test.py etc.) don't break.
"""
from data.adapters.options_dataset import (  # noqa: F401
    download_source_files as _download_source_files,
    fetch_historical_risk_free_rate,
    compute_trailing_dividend_yield,
    build_options_dataframe,
)


def download_source_files(year: int, cache_dir: str = "data/historical/raw_cache", ticker: str = "spy") -> tuple:
    """Old SPY-only signature (year first, ticker defaults to 'spy')."""
    return _download_source_files(ticker, year, cache_dir=cache_dir)


def build_spy_dataframe(year: int, cache_dir: str = "data/historical/raw_cache",
                         fallback_rate: float = 0.045, fallback_dividend_yield: float = 0.015) -> tuple:
    """Old SPY-only entry point; delegates to the generalized build_options_dataframe."""
    return build_options_dataframe(
        "spy", year, cache_dir=cache_dir,
        fallback_rate=fallback_rate, fallback_dividend_yield=fallback_dividend_yield,
    )
