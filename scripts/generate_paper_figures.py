"""
Generates the two figures used in documentation/paper_multi_asset.tex, directly
from the real aggregated sweep results (no synthetic/placeholder data). Uses a
colorblind-safe categorical palette (Okabe-Ito) since IEEE papers are commonly
printed in grayscale, plus direct numeric labels so the finding reads without
relying on color alone.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.aggregate_results import collect_asset_results, DISPLAY_NAMES, mean_std, TICKERS, DL_MODELS, BASELINE_MODELS

OUT_DIR = "documentation/plots"
os.makedirs(OUT_DIR, exist_ok=True)

# Okabe-Ito colorblind-safe palette
GRAY = "#767676"
ORANGE = "#E69F00"
BLUE = "#0072B2"

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})


def fig_rmse_by_asset():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharex=False)
    for ax, ticker in zip(axes, TICKERS):
        results = collect_asset_results(ticker)
        rows = []
        for model_id in BASELINE_MODELS + DL_MODELS:
            if model_id not in results:
                continue
            rmse_mean, _ = mean_std([m["RMSE"] for m in results[model_id]["metrics"]])
            rows.append((DISPLAY_NAMES.get(model_id, model_id), rmse_mean))
        rows.sort(key=lambda r: r[1])
        labels = [r[0] for r in rows]
        values = [r[1] for r in rows]
        colors = [ORANGE if lab == "Historical Mean" else GRAY for lab in labels]

        y = np.arange(len(labels))
        ax.barh(y, values, color=colors, height=0.65)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE")
        ax.set_title(ticker.upper(), fontsize=10, fontweight="bold")
        for yi, v in zip(y, values):
            ax.text(v + max(values) * 0.015, yi, f"{v:.3f}", va="center", fontsize=6.5, color="#333333")
        ax.set_xlim(0, max(values) * 1.18)

    fig.suptitle("Historical Mean (orange) has the lowest RMSE on every asset", fontsize=9.5, y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig_rmse_by_asset.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Wrote {out}")


def fig_region_heatmap():
    results = collect_asset_results("spy")
    models = ["historicalmean", "harrv", "hybrid", "convlstm", "transformer", "lstm"]
    regions = ["ATM", "OTM Puts", "Short-dated", "Long-dated"]
    region_labels = ["ATM", "OTM Put", "Short", "Long"]

    matrix = np.zeros((len(models), len(regions)))
    for i, model_id in enumerate(models):
        r = results[model_id]
        for j, region in enumerate(regions):
            vals = [reg[region] for reg in r["regions"]]
            matrix[i, j] = mean_std(vals)[0]

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(regions)))
    ax.set_xticklabels(region_labels, fontsize=8)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([DISPLAY_NAMES.get(m, m) for m in models], fontsize=8)

    vmax = matrix.max()
    for i in range(len(models)):
        for j in range(len(regions)):
            val = matrix[i, j]
            color = "white" if val > vmax * 0.6 else "#222222"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7, color=color)

    ax.set_title("SPY: RMSE by surface region", fontsize=9.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig_region_heatmap.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    fig_rmse_by_asset()
    fig_region_heatmap()
