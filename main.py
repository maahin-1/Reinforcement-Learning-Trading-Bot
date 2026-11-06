"""
Reinforcement Learning Multi-Asset Trading Bot
===============================================
Features
--------
* Real market data via yfinance
* Technical indicators: RSI, MACD, Bollinger Bands, ATR, SMA deviations
* Multi-asset portfolio (equal-weight allocation)
* Short selling (actions: hold / long / short / close)
* Transaction costs: commission + slippage on every fill
* Walk-forward validation (expanding window, 4 folds)
* Backtesting metrics: Sharpe, Sortino, max drawdown, Calmar, win rate

Usage
-----
    python main.py
"""

import copy
from typing import Dict, List

from rl_trader.data import fetch_data
from rl_trader.indicators import add_indicators, FEATURE_COLS
from rl_trader.environment import MultiAssetTradingEnvironment
from rl_trader.agent import QLearningAgent
from rl_trader.backtest import (
    walk_forward_split,
    compute_metrics,
    print_metrics,
    aggregate_metrics,
    plot_results,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TICKERS = ["AAPL", "MSFT", "GOOGL", "SPY"]
DATA_START = "2018-01-01"
DATA_END = "2023-12-31"

TRAIN_EPISODES = 100        # episodes per training fold
N_SPLITS = 4                # walk-forward folds

COMMISSION = 0.001          # 0.10 % per trade side
SLIPPAGE = 0.0005           # 0.05 % adverse fill
INITIAL_CAPITAL = 10_000.0


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    env: MultiAssetTradingEnvironment,
    agents: Dict[str, QLearningAgent],
    episodes: int,
) -> None:
    tickers = env.tickers
    for ep in range(episodes):
        states = env.reset()
        total_rewards = {t: 0.0 for t in tickers}
        while not env.done:
            actions = {t: agents[t].act(states[t]) for t in tickers}
            next_states, rewards, done, _ = env.step(actions)
            for t in tickers:
                agents[t].learn(states[t], actions[t], rewards[t], next_states[t], done)
            states = next_states
            for t in tickers:
                total_rewards[t] += rewards[t]

        if (ep + 1) % 25 == 0:
            eq = env.equity_curve[-1]
            avg_r = sum(total_rewards.values()) / len(tickers)
            eps = next(iter(agents.values())).epsilon
            print(f"    ep {ep+1:>3}/{episodes}  equity={eq:>9,.2f}  avg_reward={avg_r:.4f}  eps={eps:.3f}")


# ---------------------------------------------------------------------------
# Evaluation loop (greedy, no learning)
# ---------------------------------------------------------------------------

def evaluate(
    env: MultiAssetTradingEnvironment,
    agents: Dict[str, QLearningAgent],
) -> dict:
    tickers = env.tickers
    states = env.reset()
    while not env.done:
        actions = {t: agents[t].act_greedy(states[t]) for t in tickers}
        next_states, _, done, _ = env.step(actions)
        states = next_states
    return compute_metrics(env.equity_curve, env.trade_log)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- 1. Fetch and prepare data ---
    print("Fetching market data ...")
    raw = fetch_data(TICKERS, start=DATA_START, end=DATA_END)
    tickers = list(raw.keys())          # may be fewer if any ticker failed

    print("Computing indicators ...")
    data: Dict = {}
    for ticker in tickers:
        data[ticker] = add_indicators(raw[ticker])

    # Align all DataFrames to the same length (shortest after indicator warmup)
    min_len = min(len(df) for df in data.values())
    data = {t: df.iloc[-min_len:].reset_index(drop=True) for t, df in data.items()}
    print(f"  {len(tickers)} assets × {min_len} time steps  |  features: {FEATURE_COLS}\n")

    # --- 2. Walk-forward validation ---
    splits = walk_forward_split(min_len, n_splits=N_SPLITS)
    all_metrics: List[dict] = []

    for fold_idx, (train_sl, test_sl) in enumerate(splits):
        print(f"{'='*55}")
        print(f"  Fold {fold_idx + 1}/{N_SPLITS}   train={train_sl}   test={test_sl}")
        print(f"{'='*55}")

        train_data = {t: df.iloc[train_sl].reset_index(drop=True) for t, df in data.items()}
        test_data = {t: df.iloc[test_sl].reset_index(drop=True) for t, df in data.items()}

        train_env = MultiAssetTradingEnvironment(
            train_data, FEATURE_COLS,
            commission=COMMISSION, slippage=SLIPPAGE,
            initial_capital=INITIAL_CAPITAL,
        )

        # One agent per asset — independent Q-learners sharing no weights
        agents = {
            t: QLearningAgent(
                state_size=train_env.state_size,
                action_size=MultiAssetTradingEnvironment.N_ACTIONS,
            )
            for t in tickers
        }

        print(f"  Training ({TRAIN_EPISODES} episodes) ...")
        train(train_env, agents, TRAIN_EPISODES)

        # Deep-copy agents so evaluation doesn't mutate Q-tables
        eval_agents = {t: copy.deepcopy(a) for t, a in agents.items()}

        test_env = MultiAssetTradingEnvironment(
            test_data, FEATURE_COLS,
            commission=COMMISSION, slippage=SLIPPAGE,
            initial_capital=INITIAL_CAPITAL,
        )
        metrics = evaluate(test_env, eval_agents)
        all_metrics.append(metrics)
        print_metrics(metrics, label=f"  Fold {fold_idx + 1} test results")

    # --- 3. Aggregate walk-forward results ---
    aggregate_metrics(all_metrics)

    # --- 4. Final full-data run + plot ---
    print("\nRunning final evaluation on full dataset ...")
    full_env = MultiAssetTradingEnvironment(
        data, FEATURE_COLS,
        commission=COMMISSION, slippage=SLIPPAGE,
        initial_capital=INITIAL_CAPITAL,
    )
    final_agents = {
        t: QLearningAgent(
            state_size=full_env.state_size,
            action_size=MultiAssetTradingEnvironment.N_ACTIONS,
        )
        for t in tickers
    }
    train(full_env, final_agents, TRAIN_EPISODES)

    full_eval_env = MultiAssetTradingEnvironment(
        data, FEATURE_COLS,
        commission=COMMISSION, slippage=SLIPPAGE,
        initial_capital=INITIAL_CAPITAL,
    )
    final_metrics = evaluate(full_eval_env, final_agents)
    print_metrics(final_metrics, label="  Full-period results")

    plot_results(
        full_eval_env.equity_curve,
        data,
        full_eval_env.trade_log,
        title="RL Trading Bot — Full Period",
    )


if __name__ == "__main__":
    main()
