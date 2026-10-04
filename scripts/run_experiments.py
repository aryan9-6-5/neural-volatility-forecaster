"""
Publication-grade experiment sweep: for each asset (SPY, QQQ, IWM), trains
every existing DL model (LSTM, ConvLSTM, Transformer, Hybrid) across 5 seeds,
computes every baseline (Random Walk, Historical Mean, Exp. Smoothing, GARCH,
HAR-RV) once (deterministic), and runs an ablation (SPY only) isolating what
the smoothness/no-arbitrage loss terms actually contribute. No new model
architectures -- reuses training/train.py::train_model exactly as-is.

Writes to models/research/ (production models/ untouched). Resumable: a
(ticker, model, seed) combination whose prediction files already exist is
skipped.

Usage:
    python scripts/run_experiments.py              # full sweep
    python scripts/run_experiments.py --dry-run     # time ONE run, then exit
"""
import os
import sys
import copy
import logging
import argparse
import time

import numpy as np
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from training.train import train_model
from models.baselines import NaiveRandomWalk, HistoricalMean, ExponentialSmoothing, GARCHModel, HARRVModel
from data.dataset import create_sequences

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/real_data_config.yaml"
TICKERS = ["spy", "qqq", "iwm"]
MODELS = ["lstm", "convlstm", "transformer", "hybrid"]
SEEDS = [42, 43, 44, 45, 46]

ABLATION_TICKER = "spy"
ABLATION_MODELS = ["hybrid", "convlstm"]
ABLATION_VARIANTS = {
    "full_loss": {},
    "no_calendar": {"lambda_calendar": 0.0},
    "no_smoothness": {"lambda_strike": 0.0, "lambda_expiry": 0.0},
}


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_asset_surfaces(ticker):
    path = f"data/historical/{ticker}_2016_2024_surfaces.npz"
    with np.load(path, allow_pickle=False) as d:
        return d["surfaces"]


def already_done(out_dir, model_name):
    return os.path.exists(os.path.join(out_dir, "predictions", f"{model_name}_pred.npy"))


def run_baselines(ticker, surfaces):
    out_dir = f"models/research/{ticker}"
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    config = load_config()
    lookback = config["data"]["lookback"]
    horizon = max(config["data"]["forecast_horizons"])
    T = len(surfaces)
    train_end = int(T * config["data"]["train_ratio"])
    val_end = int(T * (config["data"]["train_ratio"] + config["data"]["val_ratio"]))
    train_data, test_data = surfaces[:train_end], surfaces[val_end:]
    X_train, y_train = create_sequences(train_data, lookback, horizon)
    X_test, y_test = create_sequences(test_data, lookback, horizon)

    baselines = {
        "randomwalk": NaiveRandomWalk(horizon=horizon),
        "historicalmean": HistoricalMean(horizon=horizon),
        "expsmoothing": ExponentialSmoothing(horizon=horizon),
        "garch": GARCHModel(horizon=horizon),
        "harrv": HARRVModel(horizon=horizon),
    }
    for name, model in baselines.items():
        pred_path = os.path.join(pred_dir, f"{name}_pred.npy")
        if os.path.exists(pred_path):
            logger.info(f"[{ticker.upper()}] Baseline {name} already done, skipping.")
            continue
        t0 = time.time()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        np.save(pred_path, pred)
        np.save(os.path.join(pred_dir, f"{name}_true.npy"), y_test)
        diag = getattr(model, "last_fit_diagnostics", None)
        extra = f" | diagnostics: {diag}" if diag else ""
        logger.info(f"[{ticker.upper()}] Baseline {name} done in {time.time()-t0:.1f}s{extra}")


def run_main_sweep(dry_run=False):
    for ticker in TICKERS:
        surfaces = load_asset_surfaces(ticker)
        logger.info(f"[{ticker.upper()}] Loaded {len(surfaces)} surfaces.")
        run_baselines(ticker, surfaces)

        for model_name in MODELS:
            for seed in SEEDS:
                out_dir = f"models/research/{ticker}/seed{seed}"
                if already_done(out_dir, model_name):
                    logger.info(f"[{ticker.upper()}/{model_name}/seed{seed}] Already done, skipping.")
                    continue

                config = load_config()
                config["training"]["seed"] = seed
                logger.info(f"=== {ticker.upper()} / {model_name} / seed {seed} ===")
                t0 = time.time()
                train_model(config, model_name=model_name, dataset=surfaces, output_dir=out_dir, log_model=False)
                logger.info(f"=== {ticker.upper()} / {model_name} / seed {seed} took {time.time()-t0:.1f}s ===")

                if dry_run:
                    logger.info("Dry run: stopping after one run.")
                    return


def run_ablation():
    surfaces = load_asset_surfaces(ABLATION_TICKER)
    for model_name in ABLATION_MODELS:
        for variant_name, overrides in ABLATION_VARIANTS.items():
            for seed in SEEDS:
                out_dir = f"models/research/ablation/{ABLATION_TICKER}/{model_name}/{variant_name}/seed{seed}"
                if already_done(out_dir, model_name):
                    logger.info(f"[ABLATION {model_name}/{variant_name}/seed{seed}] Already done, skipping.")
                    continue

                config = load_config()
                config["training"]["seed"] = seed
                config["training"]["loss"] = copy.deepcopy(config["training"]["loss"])
                config["training"]["loss"].update(overrides)
                logger.info(f"=== ABLATION {model_name} / {variant_name} / seed {seed} (overrides={overrides}) ===")
                t0 = time.time()
                train_model(config, model_name=model_name, dataset=surfaces, output_dir=out_dir, log_model=False)
                logger.info(f"=== ABLATION {model_name} / {variant_name} / seed {seed} took {time.time()-t0:.1f}s ===")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Time one run then exit, to project total sweep time.")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    run_main_sweep(dry_run=args.dry_run)
    if not args.dry_run and not args.skip_ablation:
        run_ablation()

    logger.info("Experiment sweep complete.")


if __name__ == "__main__":
    main()
