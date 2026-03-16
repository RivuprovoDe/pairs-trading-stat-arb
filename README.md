# Statistical Pairs Trading Strategy — JPM / C

A Python implementation of a **market-neutral statistical arbitrage strategy** based on pairs trading, applied to JPMorgan (JPM) and Citigroup (C).

The strategy exploits the **cointegrated relationship** between the two stocks: when their spread deviates significantly from its fair value, the strategy goes long the underpriced leg and short the overpriced leg, profiting on mean reversion.

---

## Strategy Overview

| Property | Value |
|---|---|
| Asset pair | JPM / C (US bank equities) |
| Period | 2020-01-01 → 2021-03-08 |
| Rolling window | 252 trading days |
| Transaction cost | 0.1% per trade |
| ADF entry threshold | t-stat < −2.5 |

---

## How It Works

### 1. Cointegration Test (Engle-Granger)
Before trading, we verify that JPM and C are **cointegrated** — i.e., there exists a linear combination of their prices that is stationary (mean-reverting). This is the statistical foundation that makes the strategy valid.

```
H0: No cointegration (spread is a random walk → do not trade)
Reject H0 if p-value < 0.05
```

### 2. Rolling Hedge Ratio Estimation
At each time step `t`, we estimate the optimal **hedge ratio β** over a 252-day rolling window by minimizing the **ADF t-statistic** of the residual spread:

```
spread_t = stock2 - β * stock1
```

A more negative ADF t-statistic means the spread is more **stationary** (mean-reverting). We use **Nelder-Mead** optimization (SciPy) since the ADF t-stat is not smoothly differentiable.

This is more robust than a fixed β, as it adapts to structural shifts in the relationship between the two stocks over time.

### 3. Fair Value & Signal Generation

```
fair_value_t = α + β * stock1_t
```

Where `α` is the rolling mean intercept. The signal is:

```python
if t_opt > T_THRESHOLD:
    signal = 0           # Spread not stationary enough — stay flat

elif stock2 < fair_value:
    signal = +1          # stock2 underpriced → Long stock2, Short stock1

elif stock2 > fair_value:
    signal = -1          # stock2 overpriced  → Short stock2, Long stock1
```

### 4. Return Calculation
To avoid **look-ahead bias**, the signal is formed at the close of day `t` and earns the **next day's (t+1) return**:

```
gross_return = signal * r_stock2[t+1] − signal * β * r_stock1[t+1]
net_return   = gross_return − fee * |signal_t − signal_{t-1}|
```

### 5. Performance Metrics

| Metric | Formula |
|---|---|
| Sharpe Ratio | `mean(net_returns) / std(net_returns) * sqrt(252)` |
| Max Drawdown | `min(equity_curve / running_max − 1)` |
| Total Return | `(equity_curve[-1] − 1) * 100%` |

---

## Project Structure

```
pairs-trading/
│
├── pairs_trading.py    # Main script — full pipeline with detailed comments
├── requirements.txt
├── README.md
│
├── pair_data.csv       # Auto-generated price cache (created on first run)
│
└── outputs/            # Generated plots (created on run)
    ├── prices.png
    ├── zscore.png
    └── equity_curve.png
```

---

## Setup & Usage

### Requirements
```bash
pip install -r requirements.txt
```

### Run
```bash
python pairs_trading.py
```

On first run, data is downloaded from Yahoo Finance via `yfinance` and cached locally as `pair_data.csv`. Subsequent runs use the cache.

### Changing the Pair
Edit the parameters at the top of `pairs_trading.py`:

```python
STOCKS      = ["JPM", "C"]    # Change to any two tickers
START       = "2019-12-31"
END         = "2021-03-08"
WINDOW      = 252              # Rolling lookback in trading days
FEE         = 0.001            # Transaction cost (0.1%)
T_THRESHOLD = -2.5             # ADF entry threshold
```

---

## Requirements

```
numpy
pandas
matplotlib
scipy
statsmodels
yfinance
```

---

## Key Concepts Demonstrated

- Statistical arbitrage and market-neutral strategies
- Engle-Granger cointegration testing
- Rolling OLS regression for spread modeling
- ADF (Augmented Dickey-Fuller) unit root test
- Nelder-Mead derivative-free optimization (SciPy)
- Walk-forward backtesting with no look-ahead bias
- Transaction cost modeling
- Sharpe Ratio, max drawdown, equity curve analysis

---

## Disclaimer

This project is for **educational purposes only**. It is not financial advice. Past backtested performance does not guarantee future results. Always conduct thorough due diligence before trading real capital.
