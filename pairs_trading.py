"""
Statistical Pairs Trading Strategy — JPM / C
=============================================
A market-neutral quantitative trading strategy based on statistical arbitrage.

Core idea: two cointegrated stocks (JPM and Citigroup) tend to move together
in the long run. When their spread deviates significantly from fair value,
we go long the underpriced leg and short the overpriced leg, expecting
mean reversion.

Pipeline:
  1. Download / load historical price data
  2. Test for cointegration (Engle-Granger test)
  3. For each trading day, estimate the optimal hedge ratio (beta) by
     minimizing the ADF t-statistic of the residual spread via Nelder-Mead
  4. Compute fair value and generate long/short signals
  5. Backtest with transaction costs
  6. Report Sharpe Ratio, max drawdown, total return
  7. Plot spread z-score and equity curve

Reference period: 2020-01-01 to 2021-03-08
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import scipy.optimize as spop
import yfinance as yf
import os
from statsmodels.tsa.stattools import coint


# ─────────────────────────────────────────────
# PARAMETERS  (edit these to try other pairs)
# ─────────────────────────────────────────────

STOCKS      = ["JPM", "C"]       # Ticker symbols: [stock1, stock2]
START       = "2019-12-31"       # Data start date (buffer needed for warm-up window)
END         = "2021-03-08"       # Data end date
WINDOW      = 252                # Rolling lookback window (1 trading year)
FEE         = 0.001              # Transaction cost: 0.1% per trade (per leg)
T_THRESHOLD = -2.5               # ADF t-stat threshold — only trade if t_opt < this


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data(stocks, start, end, cache_file="data/pair_data.csv"):
    """
    Load historical adjusted close prices.
    Uses a local CSV cache to avoid repeated API calls.

    Args:
        stocks     (list): List of two ticker symbols, e.g. ["JPM", "C"]
        start      (str):  Start date "YYYY-MM-DD"
        end        (str):  End date   "YYYY-MM-DD"
        cache_file (str):  Path to local cache CSV

    Returns:
        data    (pd.DataFrame): Close prices, columns = tickers
        returns (pd.DataFrame): Daily % returns
    """
    if os.path.exists(cache_file):
        data = pd.read_csv(cache_file, index_col=0)
        data.index = pd.to_datetime(data.index)
        print(f"[Data] Loaded from cache: {cache_file}")
    else:
        print(f"[Data] Downloading {stocks} from Yahoo Finance...")
        data = yf.download(stocks, start=start, end=end)["Close"]
        data.to_csv(cache_file)
        print(f"[Data] Saved to cache: {cache_file}")

    returns = data.pct_change()
    print(f"[Data] Shape: {data.shape}  |  {data.index[0].date()} → {data.index[-1].date()}")
    return data, returns


# ─────────────────────────────────────────────
# 2. COINTEGRATION TEST
# ─────────────────────────────────────────────

def run_cointegration_test(data, stock1, stock2):
    """
    Run the Engle-Granger cointegration test on the two price series.

    Two series are cointegrated if there exists a linear combination
    that is stationary (i.e., mean-reverting). This is the prerequisite
    for pairs trading to make statistical sense.

    H0: No cointegration (the spread is a random walk)
    Reject H0 if p-value < 0.05

    Args:
        data   (pd.DataFrame): Price DataFrame
        stock1 (str): First ticker
        stock2 (str): Second ticker

    Returns:
        pvalue (float): Engle-Granger test p-value
    """
    score, pvalue, _ = coint(data[stock1], data[stock2])
    print(f"\n[Cointegration] {stock1} / {stock2}")
    print(f"  Test statistic : {score:.4f}")
    print(f"  p-value        : {pvalue:.4f}", end="  ")
    print("✓ Cointegrated" if pvalue < 0.05 else "✗ Not cointegrated at 5%")
    return pvalue


# ─────────────────────────────────────────────
# 3. HEDGE RATIO ESTIMATION (per timestep)
# ─────────────────────────────────────────────

def estimate_hedge_ratio(data, stock1, stock2, t, window):
    """
    Estimate the optimal hedge ratio β at time t using a rolling window.

    We find β that minimizes the ADF t-statistic of the spread
        spread_t = stock2 - β * stock1

    A lower (more negative) ADF t-statistic means the spread is more
    stationary — i.e., more mean-reverting — which is what we want.

    Optimization is done via Nelder-Mead (derivative-free) since the
    ADF t-statistic is not smoothly differentiable.

    Args:
        data   (pd.DataFrame): Price DataFrame
        stock1 (str): First ticker
        stock2 (str): Second ticker
        t      (int): Current time index
        window (int): Rolling lookback period

    Returns:
        b_opt  (float): Optimal hedge ratio β
        t_opt  (float): ADF t-statistic at optimal β (lower = more stationary)
    """
    def unit_root(b):
        """
        Objective function: returns the ADF t-statistic for hedge ratio b.
        We want to *minimize* this (find most negative t-stat = most stationary).
        """
        # Nelder-Mead passes b as a 1-element array; extract scalar
        b_val = float(b[0]) if hasattr(b, "__len__") else float(b)

        # Compute rolling intercept (mean of spread over the window)
        a = np.mean(
            data[stock2].iloc[t - window:t] - b_val * data[stock1].iloc[t - window:t]
        )

        # Residual spread: actual minus fair value
        fair_value = a + b_val * data[stock1].iloc[t - window:t]
        diff       = np.array(fair_value - data[stock2].iloc[t - window:t])

        # ADF regression: Δdiff_t = γ * diff_{t-1} + ε
        # γ < 0 and significant → mean-reverting → stationary
        diff_diff = diff[1:] - diff[:-1]
        reg = sm.OLS(diff_diff, diff[:-1])
        res = reg.fit()

        # Return t-statistic of γ (more negative = more stationary = better)
        return res.params[0] / res.bse[0]

    # Initial guess: naive price ratio at time t
    init_b = [data[stock2].iloc[t] / data[stock1].iloc[t]]

    result = spop.minimize(unit_root, init_b, method="Nelder-Mead")
    b_opt  = float(result.x[0])
    t_opt  = result.fun

    return b_opt, t_opt


# ─────────────────────────────────────────────
# 4. BACKTEST
# ─────────────────────────────────────────────

def run_backtest(data, returns, stock1, stock2, window, fee, t_threshold):
    """
    Walk-forward backtest of the pairs trading strategy.

    At each time step t (starting from t=window):
      1. Estimate optimal hedge ratio β via rolling Nelder-Mead
      2. Compute fair value of stock2 given stock1's price
      3. If ADF t-stat < threshold → spread is stationary enough to trade
         - signal = +1 if stock2 is underpriced (buy stock2, short stock1)
         - signal = −1 if stock2 is overpriced  (sell stock2, buy stock1)
      4. Gross return = signal * r_stock2 - signal * β * r_stock1
         (we earn next day's return — signal is formed at close of day t)
      5. Net return = gross return − transaction fee on position changes

    Args:
        data        (pd.DataFrame): Price DataFrame
        returns     (pd.DataFrame): Returns DataFrame
        stock1      (str): First ticker
        stock2      (str): Second ticker
        window      (int): Rolling lookback window
        fee         (float): Transaction cost per unit of position change
        t_threshold (float): ADF t-stat threshold to enter a trade

    Returns:
        gross_returns (np.ndarray): Daily gross returns
        net_returns   (np.ndarray): Daily net returns (after fees)
        t_stats       (list):       ADF t-stats at each step (for diagnostics)
    """
    gross_returns = []
    net_returns   = []
    t_stats       = []
    old_signal    = 0   # Track previous position to compute fee on changes

    print(f"\n[Backtest] Running from t={window} to t={len(data)-1}  ({len(data)-1-window} days)...")

    for t in range(window, len(data) - 1):

        # --- Estimate hedge ratio for this day ---
        b_opt, t_opt = estimate_hedge_ratio(data, stock1, stock2, t, window)

        # --- Compute intercept and fair value ---
        a_opt = np.mean(
            data[stock2].iloc[t - window:t] - b_opt * data[stock1].iloc[t - window:t]
        )
        fair_value = a_opt + b_opt * data[stock1].iloc[t]

        # --- Signal generation ---
        if t_opt > t_threshold:
            # Spread not stationary enough — stay flat
            signal       = 0
            gross_return = 0.0
        else:
            # Trade: go long/short based on deviation from fair value
            signal = np.sign(fair_value - data[stock2].iloc[t])

            # Return earned on next day (t+1) — avoids look-ahead bias
            # Long stock2, short β units of stock1 (or vice versa)
            gross_return = float(
                signal       * returns[stock2].iloc[t + 1]
                - signal * b_opt * returns[stock1].iloc[t + 1]
            )

        # --- Transaction costs ---
        # Fee is proportional to the absolute change in position
        fees       = fee * abs(signal - old_signal)
        net_return = gross_return - fees

        gross_returns.append(gross_return)
        net_returns.append(net_return)
        t_stats.append(t_opt)
        old_signal = signal

    return (
        np.array(gross_returns, dtype=float),
        np.array(net_returns,   dtype=float),
        t_stats
    )


# ─────────────────────────────────────────────
# 5. PERFORMANCE METRICS
# ─────────────────────────────────────────────

def compute_metrics(net_returns, gross_returns):
    """
    Compute standard performance metrics for the strategy.

    Args:
        net_returns   (np.ndarray): Daily net returns
        gross_returns (np.ndarray): Daily gross returns

    Returns:
        metrics (dict): Sharpe Ratio, max drawdown, total return, active periods
    """
    equity_curve = np.cumprod(1 + net_returns)

    # Annualized Sharpe Ratio (risk-free rate = 0)
    std    = np.std(net_returns)
    sharpe = (np.mean(net_returns) / std * np.sqrt(252)) if std > 0 else 0.0

    # Maximum Drawdown: largest peak-to-trough decline in equity curve
    running_max  = np.maximum.accumulate(equity_curve)
    drawdown     = equity_curve / running_max - 1
    max_drawdown = np.min(drawdown)

    # Total return and active periods
    total_return    = (equity_curve[-1] - 1) * 100
    active_periods  = int(np.sum(gross_returns != 0))

    metrics = {
        "sharpe":         sharpe,
        "max_drawdown":   max_drawdown,
        "total_return":   total_return,
        "active_periods": active_periods,
        "total_periods":  len(net_returns),
        "equity_curve":   equity_curve,
    }
    return metrics


def print_metrics(metrics):
    """Pretty-print performance metrics."""
    print("\n[Performance Metrics]")
    print("─" * 35)
    print(f"  Sharpe Ratio   : {metrics['sharpe']:.4f}")
    print(f"  Max Drawdown   : {metrics['max_drawdown'] * 100:.2f}%")
    print(f"  Total Return   : {metrics['total_return']:.2f}%")
    print(f"  Active Periods : {metrics['active_periods']} / {metrics['total_periods']}")
    print("─" * 35)


# ─────────────────────────────────────────────
# 6. PLOTTING
# ─────────────────────────────────────────────

def plot_prices(data, stock1, stock2):
    """Plot raw price series for both stocks."""
    os.makedirs("outputs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(data[stock1], label=stock1, color="steelblue")
    ax.plot(data[stock2], label=stock2, color="tomato")
    ax.set_title(f"Historical Prices: {stock1} vs {stock2}")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/prices.png", dpi=150)
    plt.show()


def plot_zscore(data, stock1, stock2):
    """
    Plot the spread z-score between the two stocks.
    ±2σ lines indicate typical entry/exit thresholds for a simple z-score strategy.
    Note: this strategy uses ADF-based hedge ratio, not fixed z-score.
    """
    spread = data[stock2] - data[stock1]
    zscore = (spread - spread.mean()) / spread.std()

    plt.figure(figsize=(12, 4))
    plt.plot(zscore, color="steelblue", linewidth=0.8, label="Z-score")
    plt.axhline( 2,  color="red",   linestyle="--", linewidth=1, label="+2σ")
    plt.axhline(-2,  color="green", linestyle="--", linewidth=1, label="-2σ")
    plt.axhline( 0,  color="black", linestyle="-",  linewidth=0.6)
    plt.title(f"Spread Z-score  ({stock2} − {stock1})")
    plt.ylabel("Z-score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/zscore.png", dpi=150)
    plt.show()


def plot_equity_curve(gross_returns, net_returns):
    """Plot gross vs net equity curves over the backtest period."""
    plt.figure(figsize=(12, 5))
    plt.plot(np.append(1, np.cumprod(1 + gross_returns)), label="Gross Returns", color="steelblue")
    plt.plot(np.append(1, np.cumprod(1 + net_returns)),   label="Net Returns (after fees)", color="tomato")
    plt.axhline(1, color="black", linestyle="--", linewidth=0.8)
    plt.title("Pairs Trading Strategy — Equity Curve")
    plt.xlabel("Trading Day")
    plt.ylabel("Portfolio Value (Starting = 1.0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/equity_curve.png", dpi=150)
    plt.show()


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    print("=" * 55)
    print("  Statistical Pairs Trading Strategy — JPM / C")
    print("=" * 55)
    print(f"  Window      : {WINDOW} days")
    print(f"  Fee         : {FEE * 100:.1f}% per trade")
    print(f"  t-threshold : {T_THRESHOLD}")

    stock1, stock2 = STOCKS[0], STOCKS[1]

    # 1. Load data
    data, returns = load_data(STOCKS, START, END)

    # 2. Plot prices
    plot_prices(data, stock1, stock2)

    # 3. Cointegration test
    run_cointegration_test(data, stock1, stock2)

    # 4. Plot spread z-score
    plot_zscore(data, stock1, stock2)

    # 5. Run backtest
    gross_returns, net_returns, t_stats = run_backtest(
        data, returns, stock1, stock2, WINDOW, FEE, T_THRESHOLD
    )

    # 6. Compute and print metrics
    metrics = compute_metrics(net_returns, gross_returns)
    print_metrics(metrics)

    # 7. Plot equity curve
    plot_equity_curve(gross_returns, net_returns)

    print("\nDone! Plots saved to outputs/")
