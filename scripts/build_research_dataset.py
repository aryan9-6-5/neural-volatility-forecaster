"""
Build the publication-grade research dataset: SPY + QQQ + IWM, 2016-2024.

For each ticker, downloads/processes each year through the EXISTING pipeline
(process_raw_snapshot -> apply_arbitrage_filters -> interpolate_to_grid, via
data.dataset.import_historical_dataframe), concatenates chronologically, and
writes a per-asset artifact + quality report + leakage verification. Per-asset
artifacts mean a crash partway through one asset doesn't lose the others.

Single command:
    python scripts/build_research_dataset.py

Resumable: an asset whose final artifact already exists is skipped entirely.
"""
import os
import sys
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.adapters.options_dataset import build_options_dataframe, fetch_historical_risk_free_rate
from data.dataset import import_historical_dataframe, create_sequences
from data.historical_quality_report import build_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger(__name__)

TICKERS = ["spy", "qqq", "iwm"]
YEARS = list(range(2016, 2025))  # 2016-2024 inclusive
OUT_DIR = "data/historical"


def verify_no_lookahead(surfaces: np.ndarray, timestamps: list, lookback: int, horizons: list) -> dict:
    """Hard gate: every input date must be strictly before every target date
    for every constructible sequence, and each horizon must land at the
    correct offset -- checked against actual calendar dates, not just array
    indices. Raises AssertionError on any violation."""
    dates = pd.to_datetime(pd.Series(timestamps))
    horizon = max(horizons)
    T = len(surfaces)
    num_samples = T - lookback - horizon + 1
    if num_samples <= 0:
        return {"num_samples_checked": 0, "violations": 0}

    violations = 0
    for i in range(num_samples):
        input_dates = dates.iloc[i:i + lookback]
        target_dates = dates.iloc[i + lookback:i + lookback + horizon]
        if not (input_dates.max() < target_dates.min()):
            violations += 1
        for h in horizons:
            target_idx = i + lookback + h - 1
            if target_idx >= T:
                continue
            if not (dates.iloc[i + lookback - 1] < dates.iloc[target_idx]):
                violations += 1

    assert violations == 0, f"Found {violations} look-ahead violations in sequence construction"
    return {"num_samples_checked": num_samples, "violations": 0}


YEAR_CACHE_DIR = os.path.join(OUT_DIR, "_year_cache")


def _year_cache_path(ticker: str, year: int) -> str:
    return os.path.join(YEAR_CACHE_DIR, f"{ticker}_{year}.pkl")


def _load_or_build_year(ticker: str, year: int, rf_series: pd.Series) -> tuple:
    """
    Per-year checkpoint: the expensive step (IV solving + filtering, ~2-4 min
    for a dense SPY year) is cached to disk separately from the final
    per-ticker artifact, so a killed/restarted process only has to redo the
    ONE year it was mid-way through, not every year already completed (raw
    parquet downloads are already cached by download_source_files; this adds
    the same caching for the processing step, which is the actual cost).
    """
    import pickle
    os.makedirs(YEAR_CACHE_DIR, exist_ok=True)
    cache_path = _year_cache_path(ticker, year)
    if os.path.exists(cache_path):
        logger.info(f"[{ticker.upper()}] {year}: using cached processed result.")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info(f"[{ticker.upper()}] Building {year}...")
    options_df, _ = build_options_dataframe(ticker, year, risk_free_rate_series=rf_series)
    surfaces, timestamps, per_day_stats = import_historical_dataframe(
        options_df, volume_filter=False, collect_stats=True
    )
    logger.info(f"[{ticker.upper()}] {year}: {len(surfaces)} valid surfaces out of {len(per_day_stats)} attempted dates.")

    result = (surfaces, timestamps, per_day_stats)
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    return result


def build_asset(ticker: str, rf_series: pd.Series) -> dict:
    artifact_path = os.path.join(OUT_DIR, f"{ticker}_2016_2024_surfaces.npz")
    if os.path.exists(artifact_path):
        logger.info(f"[{ticker.upper()}] Artifact already exists at {artifact_path} -- skipping (resumable run).")
        with np.load(artifact_path, allow_pickle=False) as d:
            return {"ticker": ticker, "num_surfaces": len(d["surfaces"]), "skipped": True}

    all_surfaces, all_timestamps, all_stats = [], [], []

    for year in YEARS:
        surfaces, timestamps, per_day_stats = _load_or_build_year(ticker, year, rf_series)
        all_surfaces.append(surfaces)
        all_timestamps.extend(timestamps)
        all_stats.extend(per_day_stats)

    surfaces = np.concatenate(all_surfaces, axis=0).astype(np.float32)
    timestamps = all_timestamps

    # Raw frames for the quality report: re-read from the already-downloaded
    # parquet cache (cheap) rather than holding all years in memory during
    # the expensive per-year loop above.
    raw_all = pd.concat(
        [pd.read_parquet(os.path.join("data/historical/raw_cache", f"{ticker}_options_{year}.parquet")) for year in YEARS],
        ignore_index=True,
    )

    assert list(timestamps) == sorted(timestamps), f"[{ticker}] Timestamps not chronologically ordered across years"
    assert np.all((surfaces >= 0.01) & (surfaces <= 5.00)), f"[{ticker}] Surface values outside Data Contract IV bounds"
    assert not np.any(np.isnan(surfaces)), f"[{ticker}] NaN in final surfaces"
    assert not np.any(np.isinf(surfaces)), f"[{ticker}] Inf in final surfaces"

    os.makedirs(OUT_DIR, exist_ok=True)
    metadata = {
        "data_contract_version": "v1.0",
        "ticker": ticker.upper(),
        "grid_kappas": [-0.30, -0.20, -0.10, 0.00, 0.10, 0.20, 0.30],
        "grid_taus": [1 / 52, 2 / 52, 1 / 12, 2 / 12, 3 / 12, 6 / 12, 1.0],
        "source_repo": "anahatsingh-ui/options-dataset-hist",
        "source_ref": "main",
        "build_date": datetime.now().isoformat(),
        "years": YEARS,
        "volume_filter": False,
        "spot_price_field": "close (not adjusted_close)",
    }
    np.savez(artifact_path, surfaces=surfaces, timestamps=np.array(timestamps, dtype="U32"), metadata=json.dumps(metadata))
    logger.info(f"[{ticker.upper()}] Saved artifact: {artifact_path} ({len(surfaces)} surfaces)")

    report_path = os.path.join(OUT_DIR, f"{ticker}_2016_2024_quality_report.md")
    build_report(raw_all, all_stats, surfaces, timestamps, report_path)
    logger.info(f"[{ticker.upper()}] Quality report: {report_path}")

    # Leakage gate on the standard 60/20/20 chronological split, lookback=20, horizons=[1,5,10]
    T = len(surfaces)
    train_end, val_end = int(T * 0.6), int(T * 0.8)
    splits = {"train": (0, train_end), "validation": (train_end, val_end), "test": (val_end, T)}
    split_report = {}
    for name, (s, e) in splits.items():
        sub_surfaces, sub_ts = surfaces[s:e], timestamps[s:e]
        check = verify_no_lookahead(sub_surfaces, sub_ts, lookback=20, horizons=[1, 5, 10])
        X, y = create_sequences(sub_surfaces, 20, 10) if (e - s) >= 30 else (np.empty((0,)), np.empty((0,)))
        split_report[name] = {
            "date_range": [sub_ts[0], sub_ts[-1]] if sub_ts else [None, None],
            "num_surfaces": e - s,
            "num_sequences_built": len(X),
            "leakage_check": check,
        }
        logger.info(f"[{ticker.upper()}] Split '{name}': {e-s} surfaces, {len(X)} sequences, 0 leakage violations, dates {split_report[name]['date_range']}")

    with open(os.path.join(OUT_DIR, f"{ticker}_2016_2024_split_report.json"), "w") as f:
        json.dump(split_report, f, indent=2, default=str)

    return {"ticker": ticker, "num_surfaces": len(surfaces), "skipped": False, "split_report": split_report}


def main():
    logger.info(f"Building research dataset: {[t.upper() for t in TICKERS]} x {YEARS[0]}-{YEARS[-1]}")

    # Fetch the risk-free rate ONCE for the full range -- it's the same series
    # regardless of ticker, so this avoids 27 redundant yfinance round-trips.
    rf_start = pd.Timestamp(f"{YEARS[0]}-01-01")
    rf_end = pd.Timestamp(f"{YEARS[-1]}-12-31")
    logger.info(f"Fetching historical risk-free rate for {rf_start.date()} to {rf_end.date()} (shared across all assets)...")
    rf_series = fetch_historical_risk_free_rate(rf_start, rf_end)

    results = {}
    for ticker in TICKERS:
        results[ticker] = build_asset(ticker, rf_series)

    logger.info("=" * 80)
    logger.info("RESEARCH DATASET BUILD COMPLETE")
    for ticker, r in results.items():
        logger.info(f"  {ticker.upper()}: {r['num_surfaces']} surfaces {'(reused existing)' if r.get('skipped') else '(newly built)'}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
