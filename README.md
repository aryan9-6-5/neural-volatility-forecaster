# Smoothness-Regularized Deep Learning for Implied Volatility Surface Forecasting

## The finding: a historical average beat every neural network

On SPY and QQQ option surfaces, with five random seeds per network, the plain historical mean had the lowest overall error. Lower is better.

| Model | SPY RMSE | QQQ RMSE |
|---|---|---|
| **Historical mean** | **0.1610** | **0.1703** |
| Transformer | 0.1658 | 0.1748 |
| Hybrid (HAR + LSTM) | 0.1624 | 0.1766 |
| ConvLSTM | 0.1643 | 0.1793 |
| LSTM | 0.1692 | 0.1857 |
| Random walk | 0.2140 | 0.2307 |

- The networks clearly beat the random walk (0.214 and 0.231), which is the baseline such work is often judged against. Without the historical mean in the table, they would have looked like a success.
- In the Diebold-Mariano test, no network was significantly better than the historical mean on either index, in any of the five seeds.
- The arbitrage-aware loss made little difference: removing the smoothness term changed SPY RMSE from 0.1624 to 0.1621 for the hybrid model.

Full tables: [main results](documentation/results/results_main.md), [significance tests](documentation/results/results_significance.md), [ablation](documentation/results/results_ablation.md).

## 1. Project Identity

### One-Line Definition
> An end-to-end deep learning system that forecasts future implied volatility surfaces from options market data using smoothness-regularized ConvLSTM architectures, evaluated through region-specific error decomposition and served through an API.

### Executive Summary
This project develops a complete machine learning platform for multi-step-ahead forecasting of implied volatility surfaces derived from equity options chain data. Raw options snapshots are continuously collected via automated scripts, cleaned through arbitrage filtering, and interpolated onto standardized log-moneyness and time-to-expiry grids using radial basis function methods to produce discrete surface tensors. These tensors are fed as spatiotemporal sequences into ConvLSTM neural networks trained with a novel composite loss function that combines mean squared error reconstruction with spatial smoothness regularization penalties along both strike and expiry dimensions, which is meant to keep predicted surfaces financially consistent (the ablation found little effect). The system is evaluated against five baseline models including naive random walk, historical mean, and GARCH benchmarks using region-specific error metrics decomposed across ATM, OTM, and wing regions of the surface. The complete platform integrates automated data collection, MLflow experiment tracking, FastAPI inference serving, interactive Plotly three-dimensional visualizations, and drift-based automated retraining.

---

## 2. Problem Definition

### The Central Research Question
Options traders and risk managers need to know how market volatility will behave in the future. The implied volatility surface captures the market's collective expectation of future price movement across all available strike prices and expiration dates simultaneously. Forecasting how this entire surface evolves over time is critical for options pricing, portfolio hedging, and risk management.

### Mathematical Problem Formulation
The implied volatility surface at time $t$ is a bivariate function:

$$S_t : (\kappa, \tau) \rightarrow \sigma^{IV} \in \mathbb{R}^+$$

Where:

| Symbol | Definition | Description |
|---|---|---|
| $\kappa = \ln(K/F)$ | Log-moneyness | Normalized strike dimension |
| $K$ | Strike price | Contract exercise price |
| $F = S_0 e^{(r-q)\tau}$ | Forward price | Risk-adjusted current price |
| $\tau = (T-t)/252$ | Time to expiry | Annualized trading days |
| $\sigma^{IV}$ | Implied volatility | Market-embedded volatility expectation |

When discretized onto a uniform grid of $M$ moneyness levels and $N$ expiry buckets:

$$S_t \in \mathbb{R}^{M \times N}$$

The full historical dataset becomes a three-dimensional tensor:

$$\mathcal{D} = \{S_1, S_2, ..., S_T\} \in \mathbb{R}^{T \times M \times N}$$

The forecasting objective is to learn a parameterized mapping:

$$f_\theta : \mathbb{R}^{L \times M \times N} \rightarrow \mathbb{R}^{h \times M \times N}$$

$$\hat{S}_{t+1}, ..., \hat{S}_{t+h} = f_\theta(S_{t-L+1}, ..., S_t)$$

Optimized by minimizing:

$$\theta^* = \arg\min_\theta \sum_{t=L}^{T-h} \mathcal{L}(\hat{S}_{t+1:t+h}, S_{t+1:t+h})$$

### What Implied Volatility Actually Is
Implied volatility is not directly observable. It is extracted by numerically inverting the Black-Scholes-Merton call pricing formula:

$$C_{BS}(S_0, K, r, \tau, \sigma) = S_0 N(d_1) - K e^{-r\tau} N(d_2)$$

Where:

$$d_1 = \frac{\ln(S_0/K) + (r + \frac{\sigma^2}{2})\tau}{\sigma\sqrt{\tau}}, \quad d_2 = d_1 - \sigma\sqrt{\tau}$$

Given the observed market price $C_{mkt}$, implied volatility solves:

$$\sigma^{IV} = \arg\min_\sigma |C_{BS}(\sigma) - C_{mkt}|$$

Solved numerically via Newton-Raphson iteration:

$$\sigma_{n+1} = \sigma_n - \frac{C_{BS}(\sigma_n) - C_{mkt}}{\mathcal{V}(\sigma_n)}$$

Where Vega provides the derivative:

$$\mathcal{V} = S_0 \sqrt{\tau} \cdot \frac{e^{-d_1^2/2}}{\sqrt{2\pi}}$$

---

## 3. Documentation Navigation
- [System Design](documentation/System_Design.md): Architecture, software principles, and layer-by-layer details.
- [ML Pipeline](documentation/ML_Pipeline.md): Data engineering, custom losses, model architectures, and evaluation setups.
- [Operations](documentation/Operations.md): FastAPI serving, MLOps, drift detection, and the week-by-week roadmap.

---

## 4. Technology Stack
- **Data Gathering**: `yfinance` API (scheduled snapshots via `APScheduler`)
- **Data Engineering**: `scipy` (RBF Interpolation), `pandas`, `numpy`, `pyarrow` (Parquet)
- **Deep Learning**: `PyTorch` (ConvLSTM, LSTM, Transformer Encoder models)
- **Inference Serving**: `FastAPI` (REST endpoints for surface forecasts)
- **Experiment Tracking**: `MLflow`
- **Visualization**: `Plotly` (Interactive 3D surfaces and heatmaps)

---

## 5. Project Progress & Status

The core machine learning pipeline, econometric baselines, training scripts, unit tests, and production FastAPI serving endpoints are **100% complete** and fully verified.

### 5.1 Component Status Dashboard

| Component / Layer | Progress | Status | Completed Files |
|---|---|---|---|
| **Layer 1: Data Acquisition** | 100% | Complete | [collector.py](data/collector.py), [run_collector.py](data/run_collector.py) |
| **Layer 2: Data Engineering** | 100% | Complete | [processor.py](data/processor.py), [dataset.py](data/dataset.py) |
| **Layer 3: Feature Engineering** | 100% | Complete | Sequence builders & normalizers in [dataset.py](data/dataset.py) |
| **Layer 4: Model Training** | 100% | Complete | [architectures.py](models/architectures.py), [loss.py](models/loss.py) |
| **Layer 5: Evaluation** | 100% | Complete | [baselines.py](models/baselines.py), [train.py](training/train.py), [test_models.py](tests/test_models.py) |
| **Layer 6: Visualization** | 100% | Complete | [plotting.py](utils/plotting.py) (Plotly 3D surfaces, residuals heatmaps, cross-sections) |
| **Layer 7: Serving & Monitoring**| 100% | Complete | [app.py](inference/app.py), [monitor.py](inference/monitor.py) |
| **Infrastructure & CI/CD** | 100% | Complete | [Dockerfile](Dockerfile), [docker-compose.yaml](docker-compose.yaml), [.github/workflows/ci.yml](.github/workflows/ci.yml) |

### 5.2 Core Platform Capabilities

The system fully integrates the following advanced quantitative and engineering features:
1. **Econometric Baselines**: Includes Random Walk, Historical Mean, Exponential Smoothing, GARCH(1,1), and HAR-RV benchmarks for rigorous forecasting comparisons.
2. **Deep Learning Architectures**: Stacked LSTM, ConvLSTM, and Transformer Encoder PyTorch models designed for multi-step volatility surface forecasts.
3. **Financial Regularization**: Composite loss functions that enforce spatial smoothness constraints along log-moneyness and time-to-expiry dimensions alongside no-arbitrage bounds.
4. **Performance Benchmarking**: Unified training, validation, and test execution loop with region-specific error decomposition (ATM, OTM, wings) and MLflow tracking.
5. **Interactive UI Serving**: High-fidelity dark-theme serving engine mounted with Gzip payload compression, real-time drift monitor logs, and a vertical retraining timeline.


