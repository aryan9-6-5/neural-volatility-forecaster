# Research Protocol: Multi-Asset Real-Data Evaluation (2016-2024)

This document records the methodology, data provenance, and limitations of the publication-grade
empirical evaluation, produced by `scripts/build_research_dataset.py` and `scripts/run_experiments.py`.
It is the honest companion to `documentation/results/`: every number in the results tables should be
traceable to a decision recorded here.

## 1. Data Provenance

**Source:** [`anahatsingh-ui/options-dataset-hist`](https://github.com/anahatsingh-ui/options-dataset-hist)
(MIT license). This is a **preservation mirror** — the dataset was originally created and published by
Philipp D. Dubach; the original repository and file host went offline in 2026, and this mirror was
recovered from the Git LFS storage of a surviving fork, verified byte-for-byte against LFS pointer hashes
before republication. End-of-day (4:00 PM ET) options chain snapshots for SPY, QQQ, and IWM, one row per
contract per trading day, spanning 2008/2011/2008-2025 respectively.

**Why this matters for a paper:** cite the mirror's provenance explicitly rather than linking the original
(offline) repository. The recovery process (LFS hash verification) is documented in the mirror's own
README; this project did not independently re-verify the byte-for-byte claim beyond spot-checking file
sizes against the GitHub API.

## 2. Research Period: SPY + QQQ + IWM, 2016-2024

**Why 2016, not further back:** QQQ's options data in this source begins in 2011 with comparatively thin
volume in its earliest years; 2016 was chosen as the common start for all three tickers where contract
density and liquidity are reasonably comparable, avoiding a period where one asset's chain is
structurally much sparser than the others' (see per-asset quality reports for actual contract-density
figures). **Why not later than 2024:** more recent data was available (through 2025) but 2024 was kept as
the endpoint to match the already-validated 2024 integration test and avoid a partial final year.

This is a **fixed choice, not an optimized one** — it was not selected by trying multiple windows and
picking the best-performing one (which would itself be a form of data snooping).

## 3. Pipeline

Every asset-year goes through the **identical, existing pipeline** used for live-collected snapshots:
`data/processor.py::process_raw_snapshot` (vectorized tau/moneyness calculation, independent
Newton-Raphson IV re-solving from bid/ask — the source's own precomputed `implied_volatility` is used
only as an initial guess/fallback, never trusted directly) -> `apply_arbitrage_filters` (liquidity,
spread, and calendar-spread arbitrage filtering) -> `interpolate_to_grid` (RBF thin-plate-spline
interpolation onto the standard 7x7 grid). See `data/adapters/options_dataset.py`'s module docstring for
the field-by-field authoritative-vs-recomputed decisions (spot price from raw `close` not
`adjusted_close`; dividend yield from a strictly backward-looking trailing realized calculation;
risk-free rate from historical ^IRX aligned backward-only).

## 4. Split Methodology

Chronological `TRAIN (60%) -> VALIDATION (20%) -> TEST (20%)`, computed independently **per asset** (not
pooled) as a single index slice on each asset's own chronologically-sorted surface array — identical
convention to the 2024 integration test, scaled up. See `data/historical/{ticker}_2016_2024_split_report.json`
for the exact per-asset date ranges and sequence counts.

*Note: sequences are built independently per split (train sequences only from train-slice data, etc.), so
the first `lookback=20` days of validation/test cannot be used as prediction targets within their own
split — a deliberate, conservative choice with zero leakage risk (verified by
`scripts/build_research_dataset.py::verify_no_lookahead`, a hard assertion gate, not a soft check) at the
cost of some usable samples near each split boundary.*

## 5. Seed Protocol

Each of the four existing DL architectures (LSTM, ConvLSTM, Transformer, Hybrid) is trained with **5
seeds** (42-46) per asset. Baselines (Random Walk, Historical Mean, Exponential Smoothing, GARCH(1,1),
HAR-RV) are deterministic given the data and are run once. All results in `results_main.md` report
**mean +/- std across seeds** for the DL models.

**GARCH note:** `arch` was not previously installed, so every historical run of this project's GARCH
baseline had silently degraded to Historical Mean (identical results to 5 decimal places). This is now
fixed (`arch` added to `requirements.txt`); `models/baselines.py::GARCHModel.last_fit_diagnostics` records
the real-fit-vs-fallback count for every run as a permanent, checkable record that GARCH actually ran.

**Known limitation of the GARCH baseline design (not fixed in this pass):** it fits a fresh GARCH(1,1) per
grid cell on only the `lookback=20`-day window immediately preceding each test sample, rather than fitting
once on a longer training history. This is fast (~45ms/fit) and uses no future information, but 20
observations is short for reliable GARCH parameter estimation — treat the GARCH numbers as directionally
indicative, not as a rigorously-tuned econometric benchmark.

## 6. Ablation

Run on **SPY only** (to bound compute) for the Hybrid and ConvLSTM architectures, 5 seeds each, comparing:
- `full_loss`: the project's default loss weights (λ_calendar=0.01, λ_strike=λ_expiry=0.0001).
- `no_calendar`: λ_calendar=0 (removes the calendar-spread no-arbitrage penalty).
- `no_smoothness`: λ_strike=λ_expiry=0 (removes the strike/expiry curvature penalty).

This isolates what the paper's central methodological claim (regularizing for financial consistency
during training, not post-hoc) actually contributes, rather than asserting it from the full-loss result alone.

## 7. Limitations (stated plainly, not buried)

- **Single fixed chronological split, not walk-forward/rolling-origin evaluation.** A single 60/20/20 split
  means the test-set conclusion reflects one particular period's market regime. Walk-forward evaluation
  (retraining on an expanding/rolling window and testing on successive out-of-sample periods) is the
  stronger standard for a forecasting paper and the most likely reviewer request — **explicitly deferred**
  here due to compute cost (roughly an order of magnitude more training runs), not overlooked.
- **Ablation is SPY-only**, not repeated across all three assets, again to bound compute.
- **The Hybrid (HAR-RV + gated LSTM) architecture's advantage over plain HAR-RV was marginal-to-nonexistent
  in the 2024-only pilot** (gate value stuck near its ~0.047 initialization). Whether more data changes
  this is an empirical question this multi-year run answers directly — report the actual result, including
  if it does not support the hybrid architecture's premise.
- **GARCH's 20-observation-per-fit design** (see Section 5) is a real methodological weakness of the
  existing baseline, not something this pass redesigned.
- Data provenance is a recovered mirror of an offline original (Section 1) — appropriate for research use
  under its MIT license, but should be stated as such in any resulting paper, not cited as if the original
  repository were still live.

## 8. Hardware / Environment

Local machine, CUDA-enabled GPU (model training used `torch.cuda` automatically when available, matching
`training/train.py`'s existing device-selection logic — no code change for this evaluation). Exact
per-run wall-clock times are logged in `models/research/` training logs and are not independently
reported here since they are a function of this specific machine, not a property of the method.
