"""
NQ Futures — Daily HMM Trainer
Train a 3-state Gaussian HMM on maximum available daily NQ=F data.
"""

import json
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")

# ─── Config ──────────────────────────────────────────────────
TICKER = "NQ=F"
N_STATES = 3
N_RESTARTS = 30       # more restarts for bigger dataset
MAX_ITER = 300
COV_TYPE = "diag"
FAST_VOL = 20
SLOW_VOL = 60
VOL_MA = 20
TRAIN_FRACTION = 0.6
RETRAIN_EVERY = 252   # ~1 year between refits for daily

# ─── Download ────────────────────────────────────────────────
print("=" * 60)
print("  NQ=F Daily HMM Trainer")
print("=" * 60)

print(f"\n  Downloading {TICKER} daily (max history)...")
df = yf.download(TICKER, period="max", interval="1d", progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df.dropna(subset=["Close", "Volume"])
print(f"  Got {len(df)} daily bars from {df.index[0].date()} to {df.index[-1].date()}")
print(f"  That's {(df.index[-1] - df.index[0]).days / 365.25:.1f} years")

# ─── Features ────────────────────────────────────────────────
close = df["Close"].values.flatten()
volume = df["Volume"].values.flatten()

log_ret = np.log(close[1:] / close[:-1])
log_ret = np.concatenate([[0.0], log_ret])

fast_vol = pd.Series(log_ret).rolling(FAST_VOL).std().values
slow_vol = pd.Series(log_ret).rolling(SLOW_VOL).std().values
vol_ma = pd.Series(volume).rolling(VOL_MA).mean().values

z_return = np.where(fast_vol > 0, log_ret / fast_vol, 0.0)
vol_ratio = np.where(slow_vol > 0, fast_vol / slow_vol, 1.0)
volume_ratio = np.where(vol_ma > 0, volume / vol_ma, 1.0)

z_return = np.clip(z_return, -5.0, 5.0)
vol_ratio = np.clip(vol_ratio, 0.0, 5.0)
volume_ratio = np.clip(volume_ratio, 0.0, 15.0)

features = pd.DataFrame({
    "z_return": z_return,
    "vol_ratio": vol_ratio,
    "volume_ratio": volume_ratio,
}, index=df.index)
features = features.iloc[SLOW_VOL:].dropna()
X = features[["z_return", "vol_ratio", "volume_ratio"]].values
print(f"  Features computed: {len(X)} bars after warmup")

# ─── Train HMM ───────────────────────────────────────────────
print(f"\n  Training {N_STATES}-state HMM ({N_RESTARTS} restarts, {MAX_ITER} iter)...")
best_model = None
best_score = -np.inf

for seed in range(N_RESTARTS):
    model = GaussianHMM(n_components=N_STATES, covariance_type=COV_TYPE,
                        n_iter=MAX_ITER, random_state=seed, verbose=False)
    try:
        model.fit(X)
        score = model.score(X)
        if score > best_score:
            best_score = score
            best_model = model
    except:
        continue

print(f"  Best log-likelihood: {best_score:.2f}")

# ─── Label states ────────────────────────────────────────────
mean_rets = best_model.means_[:, 0]
sorted_s = np.argsort(mean_rets)
label_map = {int(sorted_s[2]): 1, int(sorted_s[1]): 0, int(sorted_s[0]): 2}
state_names = {0: "Sideways", 1: "Bull", 2: "Bear"}

semantic_order = [None] * 3
for raw, sem in label_map.items():
    semantic_order[sem] = raw

print(f"\n  State summary:")
for sem_idx in range(3):
    raw = semantic_order[sem_idx]
    m = best_model.means_[raw]
    print(f"    {state_names[sem_idx]:>8s}: z_ret={m[0]:+.4f}  vol_r={m[1]:.4f}  vol_u={m[2]:.4f}")

# Transition matrix (reordered)
trans = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        trans[i, j] = best_model.transmat_[semantic_order[i], semantic_order[j]]

print(f"\n  Transition matrix (Sideways/Bull/Bear):")
for i in range(3):
    row = "    " + state_names[i].rjust(8) + ": "
    row += "  ".join(f"{trans[i,j]:.3f}" for j in range(3))
    print(row)

# Expected durations
for i in range(3):
    dur = 1.0 / (1.0 - trans[i, i]) if trans[i, i] < 1 else float('inf')
    print(f"    E[duration {state_names[i]}] = {dur:.1f} days")

# ─── Walk-Forward Backtest ───────────────────────────────────
print(f"\n  Walk-forward backtest ({TRAIN_FRACTION:.0%} initial train, refit every {RETRAIN_EVERY} bars)...")

returns = features["z_return"].values
raw_returns = log_ret[SLOW_VOL:]  # actual log returns for PnL

n_bars = len(X)
train_end = int(n_bars * TRAIN_FRACTION)

equity = [0.0]
raw_equity = [0.0]  # using actual returns not z-scored
predictions = []
raw_pnls = []
regime_calls = {0: 0, 1: 0, 2: 0}

cursor = train_end
n_refits = 0

while cursor < n_bars:
    X_train = X[:cursor]
    mdl = GaussianHMM(n_components=N_STATES, covariance_type=COV_TYPE,
                      n_iter=MAX_ITER, random_state=42, verbose=False)
    try:
        mdl.fit(X_train)
        n_refits += 1
    except:
        cursor += RETRAIN_EVERY
        continue

    # Re-label this model's states
    mr = mdl.means_[:, 0]
    ss = np.argsort(mr)
    lm = {int(ss[2]): 1, int(ss[1]): 0, int(ss[0]): 2}

    end = min(cursor + RETRAIN_EVERY, n_bars)
    X_test = X[cursor:end]

    try:
        states = mdl.predict(X_test)
    except:
        cursor += RETRAIN_EVERY
        continue

    for i, raw_state in enumerate(states):
        sem = lm.get(int(raw_state), 0)
        bar_idx = cursor + i
        regime_calls[sem] = regime_calls.get(sem, 0) + 1

        if bar_idx < len(returns):
            z_ret = returns[bar_idx]
            r_ret = raw_returns[bar_idx] if bar_idx < len(raw_returns) else 0

            if sem == 1:      # Bull → long
                pnl = z_ret
                rpnl = r_ret
            elif sem == 2:    # Bear → short
                pnl = -z_ret
                rpnl = -r_ret
            else:             # Sideways → flat
                pnl = 0.0
                rpnl = 0.0

            equity.append(equity[-1] + pnl)
            raw_equity.append(raw_equity[-1] + rpnl)
            predictions.append(pnl)
            raw_pnls.append(rpnl)

    cursor = end

# ─── Results ─────────────────────────────────────────────────
pnl_arr = np.array(predictions)
raw_arr = np.array(raw_pnls)

# Sharpe (annualised, 252 trading days)
sharpe_z = float(np.mean(pnl_arr) / np.std(pnl_arr) * np.sqrt(252)) if np.std(pnl_arr) > 0 else 0
sharpe_raw = float(np.mean(raw_arr) / np.std(raw_arr) * np.sqrt(252)) if np.std(raw_arr) > 0 else 0

# Max drawdown
eq = np.array(raw_equity)
running_max = np.maximum.accumulate(eq)
dd = running_max - eq
max_dd = float(np.max(dd))

# Win rate
wins = sum(1 for p in raw_pnls if p > 0)
trades = sum(1 for p in raw_pnls if p != 0)
win_rate = wins / trades if trades > 0 else 0

# Buy & hold comparison
bh_returns = raw_returns[train_end:]
bh_sharpe = float(np.mean(bh_returns) / np.std(bh_returns) * np.sqrt(252)) if np.std(bh_returns) > 0 else 0
bh_equity = np.cumsum(bh_returns)
bh_max = np.maximum.accumulate(np.concatenate([[0], bh_equity]))
bh_dd = bh_max - np.concatenate([[0], bh_equity])
bh_maxdd = float(np.max(bh_dd))

# Profit factor
gross_profit = sum(p for p in raw_pnls if p > 0)
gross_loss = abs(sum(p for p in raw_pnls if p < 0))
profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

# Annual return
n_years = len(raw_pnls) / 252
total_ret = eq[-1]
annual_ret = total_ret / n_years if n_years > 0 else 0

test_start_idx = train_end + SLOW_VOL
test_start_date = df.index[test_start_idx].date() if test_start_idx < len(df) else "?"
test_end_date = df.index[-1].date()

print(f"\n{'=' * 60}")
print(f"  WALK-FORWARD RESULTS (out-of-sample)")
print(f"{'=' * 60}")
print(f"  Test period:      {test_start_date} → {test_end_date}")
print(f"  Test bars:        {len(predictions)}")
print(f"  Refits:           {n_refits}")
print(f"  Regime calls:     Bull={regime_calls[1]}, Bear={regime_calls[2]}, Flat={regime_calls[0]}")
print(f"")
print(f"  ── HMM Strategy ──")
print(f"  Sharpe (raw ret): {sharpe_raw:.2f}")
print(f"  Sharpe (z-score): {sharpe_z:.2f}")
print(f"  Annual return:    {annual_ret*100:.2f}%")
print(f"  Total return:     {total_ret*100:.2f}%")
print(f"  Max drawdown:     {max_dd*100:.2f}%")
print(f"  Win rate:         {win_rate*100:.1f}%")
print(f"  Profit factor:    {profit_factor:.2f}")
print(f"")
print(f"  ── Buy & Hold ──")
print(f"  Sharpe:           {bh_sharpe:.2f}")
print(f"  Max drawdown:     {bh_maxdd*100:.2f}%")
print(f"")
print(f"  ── Edge vs B&H ──")
print(f"  Sharpe delta:     {sharpe_raw - bh_sharpe:+.2f}")
print(f"  DD reduction:     {(bh_maxdd - max_dd)*100:+.2f}%")

# ─── Extract params for PineScript ──────────────────────────
means_arr = np.zeros((3, 3))
vars_arr = np.zeros((3, 3))
for i in range(3):
    means_arr[i] = best_model.means_[semantic_order[i]]
    cov = np.atleast_1d(best_model.covars_[semantic_order[i]]).ravel()
    if len(cov) == 3:
        vars_arr[i] = cov
    elif len(cov) == 9:
        vars_arr[i] = cov.reshape(3, 3).diagonal()
    else:
        vars_arr[i] = cov[:3]
vars_arr = np.maximum(vars_arr, 1e-6)

start_probs = [float(best_model.startprob_[semantic_order[i]]) for i in range(3)]

def fmt(a): return ", ".join(f"{v:.6f}" for v in a.ravel())

print(f"\n{'=' * 60}")
print(f"  PINESCRIPT PARAMETERS (1D)")
print(f"{'=' * 60}")
print(f"  // 1-DAY parameters ({len(X)} bars, Sharpe {sharpe_raw:.2f})")
print(f"  trans := array.from({fmt(trans)})")
print(f"  means := array.from({fmt(means_arr)})")
print(f"  vars  := array.from({fmt(vars_arr)})")
print(f'  tf_label := "1D"')

# Save params
params = {
    "ticker": TICKER,
    "timeframe": "1D",
    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "n_bars": len(X),
    "date_range": f"{df.index[0].date()} to {df.index[-1].date()}",
    "params": {
        "trans": trans.ravel().tolist(),
        "means": means_arr.ravel().tolist(),
        "vars": vars_arr.ravel().tolist(),
        "start": start_probs,
    },
    "backtest": {
        "sharpe_raw": round(sharpe_raw, 2),
        "sharpe_z": round(sharpe_z, 2),
        "annual_return_pct": round(annual_ret * 100, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "win_rate": round(win_rate * 100, 1),
        "profit_factor": round(profit_factor, 2),
        "n_test_bars": len(predictions),
        "buy_hold_sharpe": round(bh_sharpe, 2),
    }
}

out_path = "/Users/flaviodesalvo/Desktop/hmm_params_daily.json"
with open(out_path, "w") as f:
    json.dump(params, f, indent=2)
print(f"\n  Saved to {out_path}")
print(f"{'=' * 60}")
