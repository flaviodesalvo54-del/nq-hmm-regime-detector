"""
NQ Futures — Multi-Timeframe Hidden Markov Model Trainer
=========================================================

Trains separate 3-state Gaussian HMMs on NQ=F price data at three
timeframes (5m, 15m, 1h). Each model learns latent Bull / Bear / Sideways
regimes from three normalised features:

    1. z_return   — bar log-return / rolling σ           (directional signal)
    2. vol_ratio  — short σ / long σ                     (volatility clustering)
    3. volume_ratio — bar volume / rolling mean volume    (participation)

Training uses the Baum-Welch (EM) algorithm via hmmlearn with 25 random
restarts to escape local optima. After fitting, states are labelled by
mean return (highest → Bull, lowest → Bear, middle → Sideways).

Walk-forward backtesting validates each model: the script splits data into
a train window and an expanding test window, refits every `retrain_every`
bars, and reports Sharpe ratio and max drawdown on unseen data.

The final output is `hmm_params_multi.json` — a JSON file containing all
transition matrices, emission means, and emission variances, which the
PineScript indicator reads at compile time.

Usage:
    python3 trainer/nq_hmm_trainer.py

Requirements:
    pip install -r requirements.txt

Author: Flavio De Salvo
"""

import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─── Configuration ───────────────────────────────────────────────

TICKER = "NQ=F"

TIMEFRAMES = {
    "5m":  {"interval": "5m",  "lookback_days": 60,  "min_bars": 2000},
    "15m": {"interval": "15m", "lookback_days": 60,  "min_bars": 1000},
    "1h":  {"interval": "1h",  "lookback_days": 730, "min_bars": 3000},
}

# Feature engineering windows
FAST_VOL_WINDOW = 20    # short-term volatility lookback
SLOW_VOL_WINDOW = 60    # long-term volatility lookback
VOLUME_MA_WINDOW = 20   # volume moving average lookback

# HMM configuration
N_STATES = 3            # Bull, Bear, Sideways
N_RESTARTS = 25         # random initialisations to find global optimum
MAX_ITER = 200          # EM iterations per restart
COV_TYPE = "diag"       # diagonal covariance (features treated as independent)

# Walk-forward backtest
TRAIN_FRACTION = 0.6    # initial train split
RETRAIN_EVERY = 200     # bars between refits

OUTPUT_PATH = Path(__file__).parent / "hmm_params_multi.json"


# ─── Data Download ───────────────────────────────────────────────

def download_data(interval: str, lookback_days: int) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""
    end = datetime.now()
    start = end - timedelta(days=lookback_days)

    print(f"  Downloading {TICKER} | {interval} | {lookback_days}d lookback...")
    df = yf.download(TICKER, start=start, end=end, interval=interval, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for {TICKER} @ {interval}")

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close", "Volume"])
    print(f"  Got {len(df)} bars")
    return df


# ─── Feature Engineering ────────────────────────────────────────

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute three normalised features from OHLCV data.

    All features are designed to be timeframe-invariant:
    - z_return: standardised return (dimensionless)
    - vol_ratio: relative volatility regime (dimensionless)
    - volume_ratio: relative participation (dimensionless)
    """
    close = df["Close"].values.flatten()
    volume = df["Volume"].values.flatten()

    # Log returns
    log_ret = np.log(close[1:] / close[:-1])
    log_ret = np.concatenate([[0.0], log_ret])

    # Rolling volatility (short and long windows)
    fast_vol = pd.Series(log_ret).rolling(FAST_VOL_WINDOW).std().values
    slow_vol = pd.Series(log_ret).rolling(SLOW_VOL_WINDOW).std().values

    # Rolling volume mean
    vol_ma = pd.Series(volume).rolling(VOLUME_MA_WINDOW).mean().values

    # Feature 1: z-scored return
    z_return = np.where(fast_vol > 0, log_ret / fast_vol, 0.0)

    # Feature 2: volatility ratio (short / long)
    vol_ratio = np.where(slow_vol > 0, fast_vol / slow_vol, 1.0)

    # Feature 3: volume ratio (current / average)
    volume_ratio = np.where(vol_ma > 0, volume / vol_ma, 1.0)

    # Clip outliers
    z_return = np.clip(z_return, -5.0, 5.0)
    vol_ratio = np.clip(vol_ratio, 0.0, 5.0)
    volume_ratio = np.clip(volume_ratio, 0.0, 15.0)

    features = pd.DataFrame({
        "z_return": z_return,
        "vol_ratio": vol_ratio,
        "volume_ratio": volume_ratio,
    }, index=df.index)

    # Drop warmup rows where rolling windows are NaN
    features = features.dropna()
    features = features.iloc[SLOW_VOL_WINDOW:]

    return features


# ─── HMM Training ───────────────────────────────────────────────

def train_hmm(X: np.ndarray) -> GaussianHMM:
    """
    Fit a 3-state Gaussian HMM with diagonal covariance.

    Uses multiple random restarts to escape local optima in the
    EM (Baum-Welch) algorithm. Returns the model with the highest
    log-likelihood.
    """
    best_model = None
    best_score = -np.inf

    for seed in range(N_RESTARTS):
        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type=COV_TYPE,
            n_iter=MAX_ITER,
            random_state=seed,
            verbose=False,
        )
        try:
            model.fit(X)
            score = model.score(X)
            if score > best_score:
                best_score = score
                best_model = model
        except Exception:
            continue

    if best_model is None:
        raise RuntimeError("All HMM restarts failed")

    print(f"  Best log-likelihood: {best_score:.2f} (from {N_RESTARTS} restarts)")
    return best_model


def label_states(model: GaussianHMM) -> dict:
    """
    Assign semantic labels to HMM states based on mean z_return.

    The state with the highest mean z_return → Bull
    The state with the lowest mean z_return  → Bear
    The remaining state                      → Sideways

    Returns a mapping: {hmm_state_index: semantic_index}
    where semantic indices are: 0=Sideways, 1=Bull, 2=Bear
    """
    mean_returns = model.means_[:, 0]  # z_return is feature 0
    sorted_states = np.argsort(mean_returns)

    # sorted_states[0] = lowest return = Bear
    # sorted_states[2] = highest return = Bull
    # sorted_states[1] = middle = Sideways
    label_map = {
        int(sorted_states[2]): 1,  # Bull
        int(sorted_states[1]): 0,  # Sideways
        int(sorted_states[0]): 2,  # Bear
    }
    return label_map


# ─── Parameter Extraction ───────────────────────────────────────

def extract_params(model: GaussianHMM, label_map: dict) -> dict:
    """
    Extract transition matrix, emission means, and emission variances,
    reordered to match semantic labels (0=Sideways, 1=Bull, 2=Bear).

    Returns plain Python lists for JSON serialisation.
    """
    n = N_STATES
    n_features = model.means_.shape[1]

    # Reorder indices: semantic_order[i] = raw HMM state for semantic state i
    semantic_order = [None] * n
    for raw, sem in label_map.items():
        semantic_order[sem] = raw

    # Transition matrix (reordered)
    raw_trans = model.transmat_
    trans = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            trans[i, j] = raw_trans[semantic_order[i], semantic_order[j]]

    # Emission means (reordered)
    raw_means = model.means_
    means = np.zeros((n, n_features))
    for i in range(n):
        means[i, :] = raw_means[semantic_order[i], :]

    # Emission variances (diagonal covariance)
    raw_covars = model.covars_
    variances = np.zeros((n, n_features))
    for i in range(n):
        cov = np.atleast_1d(raw_covars[semantic_order[i]]).ravel()
        if len(cov) == n_features:
            variances[i, :] = cov
        elif len(cov) == n_features * n_features:
            variances[i, :] = cov.reshape(n_features, n_features).diagonal()
        else:
            variances[i, :] = cov[:n_features]

    # Ensure minimum variance (numerical stability)
    variances = np.maximum(variances, 1e-6)

    # Starting probabilities (reordered)
    raw_start = model.startprob_
    start = [float(raw_start[semantic_order[i]]) for i in range(n)]

    return {
        "trans": trans.ravel().tolist(),
        "means": means.ravel().tolist(),
        "vars": variances.ravel().tolist(),
        "start": start,
    }


# ─── Walk-Forward Backtest ──────────────────────────────────────

def walk_forward_backtest(X: np.ndarray, label_map: dict, features_df: pd.DataFrame) -> dict:
    """
    Walk-forward validation: train on expanding window, predict on next chunk.

    Returns Sharpe ratio and max drawdown on out-of-sample predictions.
    """
    n_bars = len(X)
    train_end = int(n_bars * TRAIN_FRACTION)

    returns = features_df["z_return"].values
    equity = [0.0]
    predictions = []

    cursor = train_end
    while cursor < n_bars:
        # Retrain on all data up to cursor
        X_train = X[:cursor]
        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type=COV_TYPE,
            n_iter=MAX_ITER,
            random_state=42,
            verbose=False,
        )
        try:
            model.fit(X_train)
        except Exception:
            cursor += RETRAIN_EVERY
            continue

        # Predict forward
        end = min(cursor + RETRAIN_EVERY, n_bars)
        X_test = X[cursor:end]

        try:
            states = model.predict(X_test)
        except Exception:
            cursor += RETRAIN_EVERY
            continue

        current_label_map = label_states(model)

        for i, raw_state in enumerate(states):
            sem_state = current_label_map.get(int(raw_state), 0)
            bar_idx = cursor + i

            if bar_idx < len(returns):
                ret = returns[bar_idx]
                # Long in Bull, short in Bear, flat in Sideways
                if sem_state == 1:    # Bull
                    pnl = ret
                elif sem_state == 2:  # Bear
                    pnl = -ret
                else:                 # Sideways
                    pnl = 0.0

                equity.append(equity[-1] + pnl)
                predictions.append(pnl)

        cursor = end

    # Compute metrics
    if len(predictions) < 10:
        return {"sharpe": 0.0, "max_drawdown": 0.0, "n_test_bars": 0}

    pnl_arr = np.array(predictions)
    sharpe = float(np.mean(pnl_arr) / np.std(pnl_arr) * np.sqrt(252 * 78)) if np.std(pnl_arr) > 0 else 0.0

    equity_arr = np.array(equity)
    running_max = np.maximum.accumulate(equity_arr)
    drawdown = running_max - equity_arr
    max_dd = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    return {
        "sharpe": round(sharpe, 2),
        "max_drawdown": round(max_dd, 4),
        "n_test_bars": len(predictions),
    }


# ─── PineScript Formatter ──────────────────────────────────────

def format_for_pinescript(params: dict, tf_label: str, n_bars: int, sharpe: float) -> str:
    """Generate PineScript array literals for one timeframe."""
    def fmt_arr(arr):
        return ", ".join(f"{v:.6f}" for v in arr)

    lines = [
        f"        // {tf_label.upper()} parameters ({n_bars} bars, Sharpe {sharpe})",
        f"        trans := array.from({fmt_arr(params['trans'])})",
        f"        means := array.from({fmt_arr(params['means'])})",
        f"        vars  := array.from({fmt_arr(params['vars'])})",
        f'        tf_label := "{tf_label}"',
    ]
    return "\n".join(lines)


# ─── Main ───────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  NQ=F Multi-Timeframe HMM Trainer")
    print("=" * 60)

    all_params = {}

    for tf_label, cfg in TIMEFRAMES.items():
        print(f"\n{'─' * 50}")
        print(f"  Training {tf_label} model")
        print(f"{'─' * 50}")

        # Download and prepare data
        df = download_data(cfg["interval"], cfg["lookback_days"])
        features = compute_features(df)
        X = features[["z_return", "vol_ratio", "volume_ratio"]].values

        if len(X) < cfg["min_bars"]:
            print(f"  WARNING: Only {len(X)} bars (need {cfg['min_bars']})")

        # Train HMM
        model = train_hmm(X)
        label_map = label_states(model)

        # Extract parameters
        params = extract_params(model, label_map)

        # Print state summary
        state_names = {0: "Sideways", 1: "Bull", 2: "Bear"}
        for sem_idx in range(N_STATES):
            base = sem_idx * 3
            print(f"  {state_names[sem_idx]:>8s}: "
                  f"z_ret={params['means'][base]:+.4f}  "
                  f"vol_r={params['means'][base+1]:.4f}  "
                  f"vol_u={params['means'][base+2]:.4f}")

        # Walk-forward backtest
        print(f"\n  Walk-forward backtest ({TRAIN_FRACTION:.0%} train)...")
        backtest = walk_forward_backtest(X, label_map, features)
        print(f"  Sharpe: {backtest['sharpe']:.2f} | "
              f"MaxDD: {backtest['max_drawdown']:.4f} | "
              f"Test bars: {backtest['n_test_bars']}")

        # Store results
        all_params[tf_label] = {
            "params": params,
            "n_bars": len(X),
            "backtest": backtest,
        }

        # Print PineScript snippet
        print(f"\n  PineScript snippet:")
        print(format_for_pinescript(params, tf_label, len(X), backtest["sharpe"]))

    # Save to JSON
    output = {
        "ticker": TICKER,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_states": N_STATES,
        "features": ["z_return", "vol_ratio", "volume_ratio"],
        "feature_windows": {
            "fast_vol": FAST_VOL_WINDOW,
            "slow_vol": SLOW_VOL_WINDOW,
            "volume_ma": VOLUME_MA_WINDOW,
        },
        "timeframes": all_params,
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n{'=' * 60}")
    print(f"  Saved parameters to {OUTPUT_PATH}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
