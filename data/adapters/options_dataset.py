"""
Adapter for the public "options-dataset-hist" historical options mirror
(https://github.com/anahatsingh-ui/options-dataset-hist, MIT license,
anahatsingh-ui, a preservation mirror of a dataset originally published by
Philipp D. Dubach). Covers SPY, QQQ, IWM, all with identical schema
({ticker}/options_{year}.parquet + {ticker}/underlying_prices.parquet),
verified directly against the source for 2016 (QQQ, IWM) and 2024 (SPY).

This module ONLY prepares a flat DataFrame in the schema
data.dataset.import_historical_dataframe already expects (timestamp, strike,
expiry, option_type, bid, ask, lastPrice, volume, impliedVolatility,
spot_price, risk_free_rate, dividend_yield). It deliberately does NOT
duplicate any filtering, IV solving, or surface-construction logic --
that all happens in the existing pipeline (data/processor.py's
process_raw_snapshot -> apply_arbitrage_filters -> interpolate_to_grid, called
via data.dataset.import_historical_dataframe), per project decision: the
source's own precomputed `implied_volatility` is NOT treated as authoritative
and is re-solved from bid/ask independently -- it is only used as an initial
guess / fallback (see process_raw_snapshot).

Authoritative-field decisions (used as-is, not recomputed):
  - `close` (NOT `adjusted_close`) as the historical spot price. adjusted_close
    is retroactively recomputed using dividend/split events that postdate the
    row's own date, so using it would leak future corporate-action
    information into a historical price -- exactly the look-ahead bias this
    project must avoid.
  - `dividend_amount` as the factual basis for a computed trailing realized
    dividend yield (see compute_trailing_dividend_yield) -- it's a plain
    historical fact, not something we could or should recompute.
  - Risk-free rate has NO source column at all and is fetched externally via
    yfinance's ^IRX (13-week T-Bill), the same proxy data/collector.py already
    uses for live snapshots, aligned backward-only (never a future rate).
    ^IRX is the same series for every underlying, so callers building a
    multi-ticker/multi-year dataset should fetch it ONCE (see
    fetch_historical_risk_free_rate) and pass it into build_options_dataframe
    via `risk_free_rate_series` rather than re-fetching per ticker/year.

Dropped, not used anywhere in the pipeline: delta, gamma, theta, vega, rho,
mark, contract_id, open_interest, in_the_money, bid_size, ask_size, id,
created_at (the latter two appear in QQQ/IWM but not SPY's 2024 file --
harmless schema drift in the source, ignored either way).
"""
import os
import logging
import requests
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SOURCE_REPO = "anahatsingh-ui/options-dataset-hist"
SOURCE_REF = "main"
BASE_URL = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_REF}"


def download_source_files(ticker: str, year: int, cache_dir: str = "data/historical/raw_cache") -> tuple:
    """
    Download {ticker}/options_{year}.parquet and {ticker}/underlying_prices.parquet
    from the public mirror, caching under cache_dir. Idempotent: skips
    download if the file already exists locally.
    """
    ticker = ticker.lower()
    os.makedirs(cache_dir, exist_ok=True)
    options_path = os.path.join(cache_dir, f"{ticker}_options_{year}.parquet")
    underlying_path = os.path.join(cache_dir, f"{ticker}_underlying_prices.parquet")

    for local_path, remote_name in [
        (options_path, f"{ticker}/options_{year}.parquet"),
        (underlying_path, f"{ticker}/underlying_prices.parquet"),
    ]:
        if os.path.exists(local_path):
            logger.info(f"Using cached {local_path}")
            continue
        url = f"{BASE_URL}/{remote_name}"
        logger.info(f"Downloading {url} -> {local_path}")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with open(local_path, "wb") as f:
            f.write(resp.content)
        logger.info(f"Saved {local_path} ({len(resp.content)} bytes)")

    return options_path, underlying_path


def fetch_historical_risk_free_rate(start, end, fallback: float = 0.045) -> pd.Series:
    """
    Fetch historical 13-week T-Bill (^IRX) daily closes from yfinance for
    [start, end]. ^IRX is ticker-independent -- callers building a multi-year,
    multi-asset dataset should call this ONCE for the full date range and
    pass the result to build_options_dataframe via `risk_free_rate_series`,
    not re-fetch per ticker/year. Returns a Series indexed by date; alignment
    to specific trading dates (via an as-of BACKWARD merge, so a date can only
    ever receive a prior-or-same-day rate, never a future one) happens in
    build_options_dataframe.
    """
    try:
        import yfinance as yf
        irx = yf.Ticker("^IRX").history(start=start - pd.Timedelta(days=10), end=end + pd.Timedelta(days=1))
        if irx.empty:
            raise ValueError("Empty ^IRX history returned")
        irx = irx.reset_index()[["Date", "Close"]].rename(columns={"Date": "date", "Close": "rate_pct"})
        irx["date"] = pd.to_datetime(irx["date"])
        if irx["date"].dt.tz is not None:
            irx["date"] = irx["date"].dt.tz_localize(None)
        irx = irx.sort_values("date")
        series = (irx.set_index("date")["rate_pct"] / 100.0).rename("risk_free_rate")
        logger.info(f"Fetched historical ^IRX risk-free rate for {start.date()} to {end.date()} ({len(series)} points)")
        return series
    except Exception as e:
        logger.warning(f"Failed to fetch historical ^IRX rate ({e}). Using flat fallback {fallback}.")
        return pd.Series(fallback, index=pd.date_range(start, end, freq="D"), name="risk_free_rate")


def _align_risk_free_rate(dates: pd.Series, rf_series: pd.Series, fallback: float) -> pd.Series:
    """Backward as-of alignment of a (possibly cached, multi-year) risk-free
    rate series onto specific dates -- never picks a future rate for a past date."""
    unique_dates = pd.DataFrame({"date": sorted(pd.to_datetime(dates).unique())})
    rf_df = rf_series.reset_index()
    rf_df.columns = ["date", "risk_free_rate"]
    rf_df = rf_df.sort_values("date")
    merged = pd.merge_asof(unique_dates, rf_df, on="date", direction="backward")
    merged["risk_free_rate"] = merged["risk_free_rate"].fillna(fallback)
    return merged.set_index("date")["risk_free_rate"]


def compute_trailing_dividend_yield(underlying_df: pd.DataFrame, window_days: int = 365, fallback: float = 0.015) -> pd.Series:
    """
    For each date, sum dividend_amount over the trailing window
    (date - window_days, date] -- strictly backward-looking: only dividends
    already paid as of that date -- and divide by that date's own close price
    to get a trailing realized dividend yield. Avoids the look-ahead bias of
    a yield computed with knowledge of dividends that hadn't happened yet.
    Returns a Series indexed by date, covering every date in underlying_df.
    """
    df = underlying_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    dates = df["date"].to_numpy()
    div = df["dividend_amount"].astype(float).fillna(0.0).to_numpy()
    close = df["close"].to_numpy()

    window = np.timedelta64(window_days, "D")
    trailing_sum = np.zeros(len(df))
    start_idx = 0
    running = 0.0
    for i in range(len(df)):
        running += div[i]
        while dates[i] - dates[start_idx] > window:
            running -= div[start_idx]
            start_idx += 1
        trailing_sum[i] = running

    with np.errstate(divide="ignore", invalid="ignore"):
        yield_est = np.where(close > 0, trailing_sum / close, np.nan)
    yield_series = pd.Series(yield_est, index=pd.DatetimeIndex(df["date"]))
    return yield_series.fillna(fallback)


def build_options_dataframe(ticker: str, year: int, cache_dir: str = "data/historical/raw_cache",
                             fallback_rate: float = 0.045, fallback_dividend_yield: float = 0.015,
                             risk_free_rate_series: pd.Series = None) -> tuple:
    """
    Build a flat DataFrame for `ticker` options in `year`, in the schema
    data.dataset.import_historical_dataframe expects. Performs NO filtering
    or IV solving -- that is the existing pipeline's job.

    Args:
        risk_free_rate_series: optional pre-fetched multi-year ^IRX series
            (from fetch_historical_risk_free_rate) to align against instead
            of fetching fresh -- avoids redundant yfinance calls when
            building many ticker/year combinations (the rate doesn't depend
            on ticker at all).

    Returns (options_df, raw_options_df): raw_options_df is the untouched
    source frame, kept for quality-report checks (duplicates, suspicious
    values) against the *original* data before any renaming/joining.
    """
    ticker_upper = ticker.upper()
    options_path, underlying_path = download_source_files(ticker, year, cache_dir=cache_dir)

    raw_options = pd.read_parquet(options_path)
    underlying = pd.read_parquet(underlying_path)
    underlying = underlying[underlying["symbol"] == ticker_upper].copy()
    if underlying.empty:
        raise ValueError(f"No underlying price rows found for symbol == '{ticker_upper}' in {underlying_path}")
    underlying["date"] = pd.to_datetime(underlying["date"])

    options = raw_options.copy()
    options["date"] = pd.to_datetime(options["date"])

    # Spot price: raw `close`, not `adjusted_close` -- see module docstring.
    spot = underlying.set_index("date")["close"].rename("spot_price")
    options = options.join(spot, on="date")

    # Dividend yield: trailing realized yield, strictly backward-looking.
    div_yield = compute_trailing_dividend_yield(underlying, fallback=fallback_dividend_yield)
    options = options.join(div_yield.rename("dividend_yield"), on="date")
    options["dividend_yield"] = options["dividend_yield"].fillna(fallback_dividend_yield)

    # Risk-free rate: fetched externally (or reused if provided), backward-aligned only.
    if risk_free_rate_series is not None:
        rf_series = _align_risk_free_rate(options["date"], risk_free_rate_series, fallback_rate)
    else:
        raw_rf = fetch_historical_risk_free_rate(options["date"].min(), options["date"].max(), fallback=fallback_rate)
        rf_series = _align_risk_free_rate(options["date"], raw_rf, fallback_rate)
    options = options.join(rf_series.rename("risk_free_rate"), on="date")
    options["risk_free_rate"] = options["risk_free_rate"].fillna(fallback_rate)

    # Column mapping onto the standard schema (see module docstring for why
    # impliedVolatility is mapped straight across but NOT treated as
    # authoritative, and which columns are dropped).
    options = options.rename(columns={
        "date": "timestamp",
        "expiration": "expiry",
        "type": "option_type",
        "implied_volatility": "impliedVolatility",
        "last": "lastPrice",
    })
    options["timestamp"] = options["timestamp"].dt.strftime("%Y-%m-%d")
    options["expiry"] = pd.to_datetime(options["expiry"]).dt.strftime("%Y-%m-%d")

    keep_cols = [
        "timestamp", "strike", "expiry", "option_type", "bid", "ask", "lastPrice",
        "volume", "impliedVolatility", "spot_price", "risk_free_rate", "dividend_yield",
    ]
    options = options[keep_cols]

    logger.info(
        f"Built {ticker_upper} {year} source dataframe: {len(options)} rows, "
        f"{options['timestamp'].nunique()} unique dates, "
        f"spot range [{options['spot_price'].min():.2f}, {options['spot_price'].max():.2f}]"
    )

    return options, raw_options
