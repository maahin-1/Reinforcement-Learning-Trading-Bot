"""
Backtesting utilities
---------------------
* walk_forward_split  — generate expanding-window train/test index slices
* compute_metrics     — Sharpe, Sortino, max drawdown, win rate, profit factor
* print_metrics       — formatted console summary
* plot_results        — equity curve + per-asset trade markers
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Walk-forward split
# ---------------------------------------------------------------------------

def walk_forward_split(
    n_steps: int,
    n_splits: int = 4,
) -> List[Tuple[slice, slice]]:
    """
    Expanding-window walk-forward split.

    The data is divided into (n_splits + 1) equal folds.  Each fold i uses
    folds [0 .. i] for training and fold [i+1] for out-of-sample testing.

    Example with n_steps=500, n_splits=4 → fold_size=100:
        fold 0: train [0, 100)   test [100, 200)
        fold 1: train [0, 200)   test [200, 300)
        fold 2: train [0, 300)   test [300, 400)
        fold 3: train [0, 400)   test [400, 500)
    """
    fold_size = n_steps // (n_splits + 1)
    splits = []
    for i in range(n_splits):
        train_end = (i + 1) * fold_size
        test_start = train_end
        test_end = (i + 2) * fold_size
        splits.append((slice(0, train_end), slice(test_start, test_end)))
    return splits


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    equity_curve: List[float],
    trade_log: List[dict] | None = None,
    periods_per_year: int = 252,
) -> dict:
    curve = np.array(equity_curve, dtype=float)
    returns = np.diff(curve) / (curve[:-1] + 1e-8)

    total_return = (curve[-1] - curve[0]) / (curve[0] + 1e-8)
    ann_factor = np.sqrt(periods_per_year)

    # Sharpe (excess return vs 0 risk-free rate)
    sharpe = (returns.mean() / (returns.std() + 1e-8)) * ann_factor

    # Sortino — only penalises downside volatility
    downside = returns[returns < 0]
    sortino = (returns.mean() / (downside.std() + 1e-8)) * ann_factor if len(downside) > 0 else 0.0

    # Max drawdown
    peak = np.maximum.accumulate(curve)
    drawdown = (curve - peak) / (peak + 1e-8)
    max_dd = float(drawdown.min())

    # Calmar ratio
    calmar = total_return / (abs(max_dd) + 1e-8)

    # Trade statistics from log
    win_rate: float | None = None
    profit_factor: float | None = None
    n_trades: int = 0
    if trade_log:
        closed = [t for t in trade_log if "pnl" in t]
        n_trades = len(closed)
        if n_trades > 0:
            wins = [t["pnl"] for t in closed if t["pnl"] > 0]
            losses = [t["pnl"] for t in closed if t["pnl"] <= 0]
            win_rate = len(wins) / n_trades
            gross_profit = sum(wins) if wins else 0.0
            gross_loss = abs(sum(losses)) if losses else 0.0
            profit_factor = gross_profit / (gross_loss + 1e-8)

    return {
        "total_return": total_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "n_trades": n_trades,
        "final_equity": float(curve[-1]),
    }


def print_metrics(metrics: dict, label: str = "") -> None:
    header = f"  {'=' * 38}"
    if label:
        print(f"\n{label}")
    print(header)
    print(f"  {'Final equity':<22} ${metrics['final_equity']:>10,.2f}")
    print(f"  {'Total return':<22} {metrics['total_return'] * 100:>9.2f} %")
    print(f"  {'Sharpe ratio':<22} {metrics['sharpe_ratio']:>10.3f}")
    print(f"  {'Sortino ratio':<22} {metrics['sortino_ratio']:>10.3f}")
    print(f"  {'Max drawdown':<22} {metrics['max_drawdown'] * 100:>9.2f} %")
    print(f"  {'Calmar ratio':<22} {metrics['calmar_ratio']:>10.3f}")
    if metrics["win_rate"] is not None:
        print(f"  {'Win rate':<22} {metrics['win_rate'] * 100:>9.2f} %")
        print(f"  {'Profit factor':<22} {metrics['profit_factor']:>10.3f}")
        print(f"  {'# closed trades':<22} {metrics['n_trades']:>10}")
    print(header)


def aggregate_metrics(all_metrics: List[dict]) -> None:
    """Print mean ± std across all walk-forward folds."""
    keys = ["total_return", "sharpe_ratio", "sortino_ratio", "max_drawdown", "win_rate"]
    print("\n  Walk-forward summary (mean ± std across folds)")
    print(f"  {'=' * 50}")
    for k in keys:
        vals = [m[k] for m in all_metrics if m[k] is not None]
        if not vals:
            continue
        scale = 100 if k in ("total_return", "max_drawdown", "win_rate") else 1
        unit = " %" if scale == 100 else ""
        print(
            f"  {k:<22}  {np.mean(vals) * scale:>8.3f}{unit}  ±  {np.std(vals) * scale:.3f}{unit}"
        )
    print(f"  {'=' * 50}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(
    equity_curve: List[float],
    data: Dict[str, pd.DataFrame],
    trade_log: List[dict],
    title: str = "Backtest Results",
) -> None:
    tickers = list(data.keys())
    n = len(tickers)
    fig, axes = plt.subplots(n + 1, 1, figsize=(14, 4 * (n + 1)))
    # subplots() only returns a bare (non-indexable) Axes when nrows==1, i.e.
    # n == 0 — which can't happen since every env has >= 1 ticker. For every
    # real n >= 1, axes is already an indexable array, so no special-casing
    # is needed here.

    # Equity curve
    ax_eq = axes[0]
    ax_eq.plot(equity_curve, color="steelblue", linewidth=1.5, label="Portfolio equity")
    ax_eq.set_title(title)
    ax_eq.set_ylabel("Equity ($)")
    ax_eq.legend()
    ax_eq.grid(alpha=0.3)

    # Per-asset price + trade markers
    for i, ticker in enumerate(tickers):
        ax = axes[i + 1]
        prices = data[ticker]["Close"].values
        ax.plot(prices, color="black", linewidth=0.8, label=ticker)

        ticker_trades = [t for t in trade_log if t["ticker"] == ticker]
        buys = [t["step"] for t in ticker_trades if t["action"] == "open_long"]
        shorts = [t["step"] for t in ticker_trades if t["action"] == "open_short"]
        closes = [t["step"] for t in ticker_trades if t["action"].startswith("close")]

        if buys:
            ax.scatter(buys, prices[buys], marker="^", color="green", s=60, zorder=5, label="Long")
        if shorts:
            ax.scatter(shorts, prices[shorts], marker="v", color="red", s=60, zorder=5, label="Short")
        if closes:
            ax.scatter(closes, prices[closes], marker="x", color="orange", s=40, zorder=5, label="Close")

        ax.set_ylabel("Price ($)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time step")
    plt.tight_layout()
    plt.show()
