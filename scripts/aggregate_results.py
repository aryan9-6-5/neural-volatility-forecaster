"""
Aggregates scripts/run_experiments.py's per-(asset, model, seed) predictions
into publication-ready tables: mean+/-std across seeds, region decomposition,
ablation deltas, and Wilcoxon/Diebold-Mariano significance tests (per-seed and
on seed-averaged predictions). Writes documentation/results/.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from training.train import calculate_metrics, evaluate_regions, get_region_masks
from training.significance_tests import diebold_mariano_test
from scipy.stats import wilcoxon
from data.processor import GRID_KAPPAS, GRID_TAUS

TICKERS = ["spy", "qqq", "iwm"]
DL_MODELS = ["lstm", "convlstm", "transformer", "hybrid"]
BASELINE_MODELS = ["randomwalk", "historicalmean", "expsmoothing", "garch", "harrv"]
SEEDS = [42, 43, 44, 45, 46]
DISPLAY_NAMES = {
    "randomwalk": "Random Walk", "historicalmean": "Historical Mean", "expsmoothing": "Exp. Smoothing",
    "garch": "GARCH(1,1)", "harrv": "HAR-RV", "lstm": "LSTM", "convlstm": "ConvLSTM",
    "transformer": "Transformer", "hybrid": "Hybrid (HAR+LSTM)",
}
OUT_DIR = "documentation/results"


def _load(pred_dir, model_id):
    pred_path = os.path.join(pred_dir, "predictions", f"{model_id}_pred.npy")
    true_path = os.path.join(pred_dir, "predictions", f"{model_id}_true.npy")
    if not (os.path.exists(pred_path) and os.path.exists(true_path)):
        return None, None
    return np.load(pred_path), np.load(true_path)


def collect_asset_results(ticker: str) -> dict:
    """Returns {model_id: {"metrics": [...per-seed dicts...], "regions": [...], "pred": [...arrays...], "true": array}}"""
    masks = get_region_masks(GRID_KAPPAS, GRID_TAUS)
    results = {}

    for model_id in BASELINE_MODELS:
        pred, true = _load(f"models/research/{ticker}", model_id)
        if pred is None:
            continue
        results[model_id] = {
            "metrics": [calculate_metrics(pred, true)],
            "regions": [evaluate_regions(pred, true, masks)],
            "preds": [pred],
            "true": true,
        }

    for model_id in DL_MODELS:
        per_seed_metrics, per_seed_regions, per_seed_preds, true_ref = [], [], [], None
        for seed in SEEDS:
            pred, true = _load(f"models/research/{ticker}/seed{seed}", model_id)
            if pred is None:
                continue
            per_seed_metrics.append(calculate_metrics(pred, true))
            per_seed_regions.append(evaluate_regions(pred, true, masks))
            per_seed_preds.append(pred)
            true_ref = true
        if per_seed_preds:
            results[model_id] = {"metrics": per_seed_metrics, "regions": per_seed_regions, "preds": per_seed_preds, "true": true_ref}

    return results


def mean_std(values):
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std())


def build_main_results_table(all_results: dict) -> tuple:
    """all_results: {ticker: {model_id: {...}}}. Returns (markdown_str, dataframe)."""
    rows = []
    for ticker, results in all_results.items():
        for model_id, r in results.items():
            rmse_vals = [m["RMSE"] for m in r["metrics"]]
            mae_vals = [m["MAE"] for m in r["metrics"]]
            av_vals = [m["AV"] for m in r["metrics"]]
            atm_vals = [reg["ATM"] for reg in r["regions"]]
            otmp_vals = [reg["OTM Puts"] for reg in r["regions"]]
            rmse_mean, rmse_std = mean_std(rmse_vals)
            rows.append({
                "ticker": ticker.upper(), "model": DISPLAY_NAMES.get(model_id, model_id),
                "n_seeds": len(rmse_vals),
                "rmse_mean": rmse_mean, "rmse_std": rmse_std,
                "mae_mean": mean_std(mae_vals)[0], "mae_std": mean_std(mae_vals)[1],
                "av_mean": mean_std(av_vals)[0], "av_std": mean_std(av_vals)[1],
                "atm_rmse_mean": mean_std(atm_vals)[0], "otmp_rmse_mean": mean_std(otmp_vals)[0],
            })
    df = pd.DataFrame(rows)

    lines = ["# Main Results (mean +/- std across seeds; baselines are deterministic, n_seeds=1)\n"]
    for ticker in df["ticker"].unique():
        sub = df[df["ticker"] == ticker].sort_values("rmse_mean")
        lines.append(f"\n## {ticker}\n")
        lines.append("| Model | n | RMSE | MAE | AV (arbitrage) | ATM RMSE | OTM-Put RMSE |")
        lines.append("|---|---|---|---|---|---|---|")
        for _, row in sub.iterrows():
            rmse_str = f"{row['rmse_mean']:.5f}" + (f" +/- {row['rmse_std']:.5f}" if row["n_seeds"] > 1 else "")
            mae_str = f"{row['mae_mean']:.5f}" + (f" +/- {row['mae_std']:.5f}" if row["n_seeds"] > 1 else "")
            lines.append(
                f"| {row['model']} | {row['n_seeds']} | {rmse_str} | {mae_str} | "
                f"{row['av_mean']:.4%} | {row['atm_rmse_mean']:.5f} | {row['otmp_rmse_mean']:.5f} |"
            )
    return "\n".join(lines), df


def per_sample_squared_error(pred, true):
    return np.mean((pred - true) ** 2, axis=(1, 2, 3))


def run_significance_tests(all_results: dict) -> str:
    """Wilcoxon + DM per asset, both per-seed and on the seed-averaged prediction."""
    comparisons = [
        ("hybrid", "harrv"), ("hybrid", "randomwalk"), ("lstm", "harrv"), ("lstm", "randomwalk"),
        ("convlstm", "harrv"), ("transformer", "harrv"), ("harrv", "randomwalk"),
        ("hybrid", "historicalmean"), ("lstm", "historicalmean"), ("convlstm", "historicalmean"),
        ("transformer", "historicalmean"), ("harrv", "historicalmean"), ("historicalmean", "randomwalk"),
    ]
    lines = ["# Significance Tests (Wilcoxon signed-rank + Diebold-Mariano, HLN-corrected)\n"]

    for ticker, results in all_results.items():
        lines.append(f"\n## {ticker.upper()}\n")
        lines.append("| Comparison (A vs B) | Seeds sig. (DM, p<0.05) | Seed-avg DM p-value | Seed-avg Wilcoxon p-value |")
        lines.append("|---|---|---|---|")
        for a, b in comparisons:
            if a not in results or b not in results:
                continue
            true = results[a]["true"]
            n_sig = 0
            n_seeds = len(results[a]["preds"])
            for pred_a in results[a]["preds"]:
                pred_b = results[b]["preds"][0] if len(results[b]["preds"]) == 1 else results[b]["preds"][results[a]["preds"].index(pred_a) % len(results[b]["preds"])]
                err_a, err_b = per_sample_squared_error(pred_a, true), per_sample_squared_error(pred_b, true)
                dm_stat, p_val = diebold_mariano_test(err_a, err_b)
                if dm_stat < 0 and p_val < 0.05:
                    n_sig += 1

            avg_pred_a = np.mean(results[a]["preds"], axis=0)
            avg_pred_b = np.mean(results[b]["preds"], axis=0)
            err_a_avg, err_b_avg = per_sample_squared_error(avg_pred_a, true), per_sample_squared_error(avg_pred_b, true)
            dm_stat_avg, dm_p_avg = diebold_mariano_test(err_a_avg, err_b_avg)
            try:
                _, wilcoxon_p = wilcoxon(err_a_avg, err_b_avg)
            except Exception:
                wilcoxon_p = float("nan")

            label_a, label_b = DISPLAY_NAMES.get(a, a), DISPLAY_NAMES.get(b, b)
            lines.append(f"| {label_a} vs {label_b} | {n_sig}/{n_seeds} | {dm_p_avg:.4f} | {wilcoxon_p:.4f} |")

    return "\n".join(lines)


def build_ablation_table() -> str:
    masks = get_region_masks(GRID_KAPPAS, GRID_TAUS)
    lines = ["# Ablation: what does the smoothness/no-arbitrage loss contribute? (SPY only)\n"]
    lines.append("| Model | Variant | n | RMSE | AV (arbitrage) | TV (roughness) |")
    lines.append("|---|---|---|---|---|---|")

    for model_id in ["hybrid", "convlstm"]:
        for variant in ["full_loss", "no_calendar", "no_smoothness"]:
            rmse_vals, av_vals, tv_vals = [], [], []
            for seed in SEEDS:
                pred_dir = f"models/research/ablation/spy/{model_id}/{variant}/seed{seed}"
                pred, true = _load(pred_dir, model_id)
                if pred is None:
                    continue
                m = calculate_metrics(pred, true)
                rmse_vals.append(m["RMSE"]); av_vals.append(m["AV"]); tv_vals.append(m["TV"])
            if not rmse_vals:
                continue
            r_mean, r_std = mean_std(rmse_vals)
            lines.append(
                f"| {DISPLAY_NAMES.get(model_id, model_id)} | {variant} | {len(rmse_vals)} | "
                f"{r_mean:.5f} +/- {r_std:.5f} | {mean_std(av_vals)[0]:.4%} | {mean_std(tv_vals)[0]:.5f} |"
            )
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_results = {ticker: collect_asset_results(ticker) for ticker in TICKERS}

    main_md, main_df = build_main_results_table(all_results)
    with open(os.path.join(OUT_DIR, "results_main.md"), "w") as f:
        f.write(main_md)
    main_df.to_csv(os.path.join(OUT_DIR, "results_main.csv"), index=False)
    print(f"Wrote {OUT_DIR}/results_main.md (+.csv)")

    sig_md = run_significance_tests(all_results)
    with open(os.path.join(OUT_DIR, "results_significance.md"), "w") as f:
        f.write(sig_md)
    print(f"Wrote {OUT_DIR}/results_significance.md")

    ablation_md = build_ablation_table()
    with open(os.path.join(OUT_DIR, "results_ablation.md"), "w") as f:
        f.write(ablation_md)
    print(f"Wrote {OUT_DIR}/results_ablation.md")

    print("\n" + main_md)


if __name__ == "__main__":
    main()
