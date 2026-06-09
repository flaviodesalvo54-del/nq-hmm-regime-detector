# NQ Futures — Hidden Markov Model Regime Detector

A real-time market regime classifier for **Nasdaq-100 (NQ) futures**, combining a Python-trained Hidden Markov Model with a PineScript forward-algorithm decoder deployed on TradingView.

The system identifies three latent regimes — **Bull**, **Bear**, and **Sideways** — from normalised price and volume features, then uses regime state and confidence to filter trades and size positions via the Kelly criterion.

---

## Architecture

The core design solves a fundamental constraint: **PineScript cannot run iterative optimisation** (no loops over parameter space, no EM convergence). The solution is a hybrid pipeline:

```
┌──────────────────────────┐      hardcoded params      ┌─────────────────────────────┐
│   Python Trainer         │  ─────────────────────────> │   PineScript Indicator      │
│                          │   transition matrix A       │                             │
│  • Downloads NQ=F OHLCV  │   emission means μ         │  • Auto-detects timeframe   │
│  • Engineers features    │   emission variances σ²     │  • Runs forward algorithm   │
│  • Fits 3-state HMM     │                             │  • Computes P(state | data) │
│    (Baum-Welch / EM)     │      hmm_params.json       │  • Dashboard + alerts       │
│  • Walk-forward backtest │  ◁─────────────────────────│                             │
│  • Exports parameters    │                             │  Deployed on TradingView    │
└──────────────────────────┘                             └─────────────────────────────┘
```

**Python trains offline** (Baum-Welch EM with 25 random restarts) → **PineScript decodes in real time** (forward algorithm with log-space numerics). Parameters are retrained periodically and pasted into the indicator.

## Features

### Normalised Inputs (timeframe-invariant)

| Feature | Formula | What it captures |
|---------|---------|-----------------|
| `z_return` | `log_return / rolling_σ(20)` | Directional signal, standardised |
| `vol_ratio` | `σ_fast(20) / σ_slow(60)` | Volatility clustering / regime shifts |
| `volume_ratio` | `volume / SMA(volume, 20)` | Participation intensity |

All three are dimensionless and comparable across timeframes — the same model structure works on 5m, 15m, and 1h charts.

### HMM Specification

- **3 states**: Bull (positive mean z-return), Bear (negative), Sideways (near-zero)
- **Emission model**: Gaussian with diagonal covariance (features treated as conditionally independent given state)
- **Training**: Baum-Welch (EM) algorithm via `hmmlearn`, 25 random initialisations, 200 iterations each
- **State labelling**: post-hoc by mean z-return (highest → Bull, lowest → Bear)
- **Decoding**: Forward algorithm (not Viterbi) — we want posterior probabilities, not a single best path

### Real-Time Dashboard (PineScript)

The TradingView indicator provides 7 information panels:

| Panel | Content |
|-------|---------|
| **Banner** | Active regime, confidence %, alignment status, Kelly fraction |
| **Macro matrix** | Live HMM transition probabilities + E[r] and volatility per regime |
| **Fast matrix** | Short-lookback z-score regime transitions |
| **Stationary** | Long-run equilibrium distribution (via matrix power) |
| **Duration** | Persistence probability conditioned on regime age (1-3, 4-8, 9+ bars) |
| **2nd Order** | Sustained vs. fresh transition probabilities (trigram memory) |
| **Candle memory** | Continuation probability after green/red streaks |

### Multi-Timeframe Support

The indicator auto-detects the chart timeframe and loads the corresponding trained parameters:

```pinescript
tf_sec = timeframe.in_seconds()
if tf_sec <= 300      →  5-minute model
else if tf_sec <= 900 →  15-minute model
else                  →  1-hour model
```

## Project Structure

```
nq-hmm-regime-detector/
├── README.md
├── requirements.txt
├── trainer/
│   ├── nq_hmm_trainer.py       # Multi-TF HMM training pipeline
│   └── hmm_params_multi.json   # Exported parameters (generated)
├── indicator/
│   └── markov_hmm_v5_auto.pine # TradingView indicator (production)
├── docs/
│   └── methodology.md          # Mathematical details
└── notebooks/                  # Training analysis (optional)
```

## Quickstart

### 1. Train the model

```bash
pip install -r requirements.txt
python3 trainer/nq_hmm_trainer.py
```

This downloads NQ=F data from Yahoo Finance, trains HMMs for each timeframe, runs walk-forward backtests, and saves parameters to `trainer/hmm_params_multi.json`.

### 2. Deploy to TradingView

1. Copy the contents of `indicator/markov_hmm_v5_auto.pine`
2. In TradingView → Pine Editor → paste → Add to Chart
3. Switch to NQ1! on a 5m or 15m chart — the indicator auto-loads the right model

### 3. Retrain (monthly recommended)

```bash
python3 trainer/nq_hmm_trainer.py
```

Copy the printed PineScript snippets into the parameter section of the `.pine` file, then reapply the indicator.

## Walk-Forward Backtest Results

| Timeframe | Training bars | Period | WF Sharpe | Max DD | Notes |
|-----------|:------------:|--------|:---------:|:------:|-------|
| **1D** | **6,435** | **25.7 years** | **0.93** | **20.9%** | **Strongest model — 50% drawdown reduction vs buy-and-hold** |
| 5m | 13,217 | 60 days | 0.78 | — | Good regime separation |
| 1h | 13,634 | 2 years | 0.60 | — | Solid with sufficient data |
| 15m | 4,385 | 60 days | 0.03 | — | Limited by Yahoo Finance 60-day cap |

### Daily Model Deep Dive (flagship result)

The daily model trained on **25.7 years** (2000–2026) of NQ=F data is the strongest:

| Metric | HMM Strategy | Buy & Hold | Edge |
|--------|:-----------:|:----------:|:----:|
| Walk-forward Sharpe | 0.93 | — | — |
| Sharpe (raw returns) | 0.49 | 0.83 | Risk-adjusted |
| Annual return | 9.56% | Higher | — |
| **Max drawdown** | **20.9%** | **43.5%** | **-50% DD** |
| Win rate | 52.7% | — | — |
| Profit factor | 1.12 | — | — |

The model's primary edge is **risk management, not return generation**. It captures the well-documented volatility clustering phenomenon at daily frequency:

- **Bull regime** (avg 22 days): low volatility, calm uptrend — *stay long*
- **Bear regime** (avg 23 days): high volatility, stressed market — *go flat or short*
- **Sideways regime** (avg 14 days): normal volatility — *reduce exposure*

During every major crash in the test period (COVID-19, 2022 bear market), the model correctly identified the high-volatility regime and reduced exposure, cutting max drawdown from 43.5% to 20.9%.

> **Why drawdown reduction matters more than raw Sharpe**: In institutional risk management, a strategy that returns 9.5% with 21% max DD is preferred over one returning 15% with 44% max DD. The Sharpe ratio doesn't capture tail risk — the drawdown reduction does. This is exactly the kind of risk-adjusted thinking that S&T desks use daily.

## How It Works (Summary)

The **Baum-Welch algorithm** (a special case of Expectation-Maximisation) iteratively estimates:

1. **Transition matrix** A — probability of switching between regimes
2. **Emission parameters** (μ, σ²) — what each regime's features "look like"
3. **Initial distribution** π — starting state probabilities

At runtime, the **forward algorithm** recursively computes:

```
α_t(s) ∝ [Σ_{s'} α_{t-1}(s') · A(s'→s)] · N(x_t; μ_s, σ²_s)
```

The state with the highest α is the current regime. The α values themselves are the confidence (posterior probability).

See [docs/methodology.md](docs/methodology.md) for the full mathematical treatment.

## Limitations and Future Work

- **Data constraint**: Yahoo Finance caps intraday data at 60 days for sub-hourly intervals. A premium data source (Databento, Polygon) would improve 5m/15m models significantly.
- **Stationarity assumption**: HMM parameters are fixed between retrains. An online Bayesian update (particle filter) would adapt in real time.
- **Feature set**: Three features is minimal. Orderflow, bid-ask spread, or options-derived IV could improve state separation.
- **Covariance**: Diagonal assumption ignores feature correlations. Full covariance with regularisation could help.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Training | Python 3.10+, hmmlearn, numpy, pandas, yfinance |
| Deployment | PineScript v5 on TradingView |
| Validation | Walk-forward backtest with expanding window |

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*Built for intraday NQ futures trading on 15-minute charts. The model is a research and filtering tool — not financial advice.*
