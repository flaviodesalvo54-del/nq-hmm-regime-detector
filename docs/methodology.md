# Mathematical Methodology

This document covers the statistical foundations of the HMM regime detector.

## 1. Hidden Markov Model Formulation

A Hidden Markov Model defines a joint distribution over a sequence of latent states **S** = (s_1, ..., s_T) and observed features **X** = (x_1, ..., x_T):

```
P(S, X) = π(s_1) · B(x_1 | s_1) · ∏_{t=2}^{T} A(s_t | s_{t-1}) · B(x_t | s_t)
```

### Components

| Symbol | Name | Our model |
|--------|------|-----------|
| K | Number of states | 3 (Bull, Bear, Sideways) |
| π | Initial distribution | Estimated by EM |
| A | Transition matrix (K×K) | `A[i,j] = P(s_t = j \| s_{t-1} = i)` |
| B | Emission distribution | Multivariate Gaussian, diagonal covariance |
| x_t | Observation vector | (z_return, vol_ratio, volume_ratio) ∈ ℝ³ |

### Emission Model

Each state k emits observations from a 3-dimensional Gaussian with diagonal covariance:

```
B(x | s = k) = ∏_{d=1}^{3} N(x_d; μ_{k,d}, σ²_{k,d})
```

The diagonal assumption means features are conditionally independent given the state. This is a simplification — in practice, z_return and vol_ratio are weakly correlated — but it reduces the parameter count from 3×(3+6) = 27 to 3×(3+3) = 18 emission parameters, which matters with limited training data.

## 2. Training: Baum-Welch Algorithm

The Baum-Welch algorithm is a special case of Expectation-Maximisation (EM) for HMMs.

### E-Step: Forward-Backward

**Forward variables** (used at runtime too):

```
α_1(k) = π(k) · B(x_1 | k)
α_t(k) = [Σ_{j} α_{t-1}(j) · A(j, k)] · B(x_t | k)
```

**Backward variables** (training only):

```
β_T(k) = 1
β_t(k) = Σ_{j} A(k, j) · B(x_{t+1} | j) · β_{t+1}(j)
```

**Posterior state probability**:

```
γ_t(k) = α_t(k) · β_t(k) / P(X)
```

**Posterior transition probability**:

```
ξ_t(i, j) = α_t(i) · A(i,j) · B(x_{t+1} | j) · β_{t+1}(j) / P(X)
```

### M-Step: Parameter Update

```
A(i, j) = Σ_t ξ_t(i, j) / Σ_t γ_t(i)

μ_k = Σ_t γ_t(k) · x_t / Σ_t γ_t(k)

σ²_k = Σ_t γ_t(k) · (x_t - μ_k)² / Σ_t γ_t(k)
```

### Multiple Restarts

EM is guaranteed to find a local maximum but not the global one. We run 25 random initialisations and keep the model with the highest log-likelihood:

```
LL = log P(X | θ) = log Σ_k α_T(k)
```

## 3. Decoding: Forward Algorithm (Runtime)

At runtime in PineScript, we only have the forward pass (no backward — we can't look into the future). The forward variables give us the **filtering distribution**:

```
P(s_t = k | x_1, ..., x_t) = α_t(k) / Σ_j α_t(j)
```

### Log-Space Implementation

To avoid numerical underflow (products of small probabilities), we work in log-space with a max-shift trick:

```pinescript
// Log emissions for each state
ls = log_gaussian(x, μ_sid, σ²_sid)
lb = log_gaussian(x, μ_bul, σ²_bul)
lr = log_gaussian(x, μ_ber, σ²_ber)

// Max-shift for numerical stability
mx = max(ls, lb, lr)
es = exp(ls - mx)
eb = exp(lb - mx)
er = exp(lr - mx)

// Multiply by predicted probability and normalise
raw_s = predicted_sid × es
raw_b = predicted_bul × eb
raw_r = predicted_ber × er
total = raw_s + raw_b + raw_r

α_sid = raw_s / total
α_bul = raw_b / total
α_ber = raw_r / total
```

The regime with the highest α is the current state. The α value itself is the **confidence** (posterior probability).

## 4. Feature Engineering

### Why these three features?

| Feature | Rationale | Normalisation |
|---------|-----------|---------------|
| z_return | Directional signal that's comparable across volatility regimes | Division by rolling σ makes it ~N(0,1) |
| vol_ratio | Captures volatility clustering (high vol_ratio = expanding vol) | Ratio of rolling windows, naturally bounded |
| volume_ratio | Participation signal (breakouts have high volume) | Ratio to moving average, bounded and stable |

### Clipping Bounds

Extreme outliers can destabilise the Gaussian likelihood computation. We clip:

- z_return ∈ [-5, 5] (beyond 5σ is noise)
- vol_ratio ∈ [0, 5] (5× long-term vol is extreme)
- volume_ratio ∈ [0, 15] (15× average volume is extreme)

## 5. State Labelling

HMM states are unordered — state 0 in one training run might be Bull, in another it might be Bear. After training, we label states by their mean z_return:

- **Highest** mean z_return → Bull (state 1)
- **Lowest** mean z_return → Bear (state 2)
- **Middle** → Sideways (state 0)

## 6. Alignment Signal

The indicator combines two regime signals:

1. **HMM macro regime** — the forward-algorithm posterior (slow, probabilistic)
2. **Fast z-score regime** — a simple threshold on short-lookback z-scored returns (fast, reactive)

**Alignment** occurs when both agree on a directional regime (Bull or Bear). This dual-confirmation is the highest-conviction signal.

## 7. Position Sizing: Kelly Criterion

For a continuous-valued return distribution, the Kelly fraction is:

```
f* = μ / σ²
```

where μ is the expected return and σ² is the variance, both computed from the running statistics of the current regime. The Kelly fraction is clamped to [0, 1] and only applied when aligned.

## 8. Stationary Distribution

The long-run regime distribution π* satisfies:

```
π* = π* · A
```

We compute this by matrix power: A^50 converges to a matrix where all rows equal π*. This tells you the "equilibrium" time spent in each regime.

## 9. Walk-Forward Validation

To avoid overfitting, we use **expanding-window walk-forward** backtesting:

1. Split data: first 60% for initial training
2. Train HMM on the training window
3. Predict on the next 200 bars (out-of-sample)
4. Expand the training window to include those 200 bars
5. Retrain and repeat until data is exhausted

Trading rule for backtest: long in Bull, short in Bear, flat in Sideways. Report Sharpe ratio and max drawdown on out-of-sample predictions only.

## 10. Additional Live Statistics

Beyond the core HMM, the PineScript indicator computes several live statistics:

- **EMA-decayed transition matrix**: recent transitions weighted more heavily (decay factor λ = 0.997, ~333-bar half-life)
- **2nd-order (trigram) transitions**: P(stay | sustained) vs P(stay | freshly entered) — tests whether regime persistence depends on how you got there
- **Duration-conditional persistence**: P(stay) bucketed by regime age (1-3 bars, 4-8 bars, 9+ bars)
- **Candle streak memory**: P(green | n consecutive greens) and vice versa

These provide additional context beyond the HMM's Markov assumption (which is memoryless by definition).
