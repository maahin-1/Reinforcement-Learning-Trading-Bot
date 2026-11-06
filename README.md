# Reinforcement Learning Trading Bot: multi-asset tabular Q-Learning with short selling and walk-forward backtesting

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-28%20passing-brightgreen)

**This is an open-source Python trading agent that uses tabular Q-Learning to decide long, short, hold or close on each asset of a multi-stock portfolio.** It trains on real `yfinance` data, models commission and slippage on every fill, and evaluates with expanding-window walk-forward validation, reporting Sharpe, Sortino, max drawdown, Calmar, win rate and profit factor. Technical indicators (RSI, MACD, Bollinger Bands, ATR, SMA deviations, volume ratio) form an 11-dimensional state.

It is an educational reinforcement learning project, not a trading system or financial advice. As the results below show, its full-period numbers are in-sample and its genuine out-of-sample performance is close to flat — see [Proof that it runs](#proof-that-it-runs).

![Full-period equity curve and per-asset trade markers for AAPL, MSFT and SPY](docs/images/full-period-backtest.png)

---

## Contents

- [What it does](#what-it-does)
- [Screenshots](#screenshots)
- [Proof that it runs](#proof-that-it-runs)
- [Quick start](#quick-start)
- [Project layout](#project-layout)
- [How it works](#how-it-works)
- [Tests](#tests)
- [Honest status](#honest-status)
- [Learn more](#learn-more)
- [FAQ](#faq)
- [License](#license)

---

## What it does

- **Real market data** (`rl_trader/data.py`): downloads OHLCV data via `yfinance` for any list of tickers.
- **Technical indicators** (`rl_trader/indicators.py`): RSI, MACD histogram, Bollinger Bands, ATR, SMA20/50 deviation, volume ratio — 9 normalized features plus position direction and unrealised PnL form an 11-dimensional state.
- **Multi-asset portfolio** (`rl_trader/environment.py`): one independent tabular Q-Learning agent per ticker, equal-weight capital allocation, long/short/hold/close actions.
- **Transaction costs**: 0.1% commission and 0.05% slippage applied on every fill, both sides.
- **Walk-forward validation** (`rl_trader/backtest.py`): expanding-window out-of-sample evaluation, plus Sharpe, Sortino, max drawdown, Calmar ratio, win rate and profit factor.

## Screenshots

### Full-period backtest: AAPL, MSFT, SPY (in-sample)

![Full-period equity curve and per-asset trade markers for AAPL, MSFT and SPY](docs/images/full-period-backtest.png)

### Single-asset backtest: AAPL

![Single-asset AAPL equity curve and trade markers](docs/images/single-asset-aapl.png)

*Both are real output from this code, run headlessly with matplotlib's Agg backend against live `yfinance` data for 2021-01-01 to 2023-12-31.*

---

## Proof that it runs

Everything below was run on **Python 3.11.15, Windows 11**, in a fresh virtual environment built from `requirements.txt`.

```text
$ python -m pytest tests/ -q
............................                                              [100%]
28 passed in ~2s
```

The full `main.py` pipeline was then run end to end against live `yfinance` data (AAPL, MSFT, SPY, 2021–2023) — fetch, indicators, 3-fold walk-forward training/evaluation, and a final full-period run — and the figures above are its real saved output. One real bug was found and fixed in the process:

- **`plot_results` crashed on any single-ticker run.** `plt.subplots(n + 1, 1, ...)` already returns an indexable array of Axes whenever `n >= 1` (`n + 1 >= 2`), but the code additionally wrapped that array into `[axes, axes]` whenever `n == 1`, turning `axes[0]` into the *whole original array* instead of an `Axes` object. The very first call, `axes[0].plot(...)`, then raised `AttributeError: 'numpy.ndarray' object has no attribute 'plot'`. Fixed in `rl_trader/backtest.py` by removing the incorrect special case — subplots are indexable for every real value of `n` (every environment has at least one ticker). Covered by `tests/test_backtest.py::test_plot_results_single_asset_builds_a_figure_without_crashing`.

Running the backtest also reproduced, concretely, the generalization limitation the project already called out in its design: all 3 walk-forward test folds closed **zero trades and showed exactly 0.00% return**, because the 11-dimensional continuous state space, rounded to 2 decimals for the Q-table lookup, almost never repeats an exact key between training and test data — so `act_greedy` falls back to hold on effectively every out-of-sample step. This is now pinned down by `tests/test_agent.py::test_greedy_defaults_to_action_zero_on_a_never_seen_state`, and is the reason the in-sample full-period numbers below should not be read as realistic performance.

---

## Quick start

**Verified on Python 3.11 on Windows.**

```bash
git clone https://github.com/maahin-1/Reinforcement-Learning-Trading-Bot.git
cd Reinforcement-Learning-Trading-Bot

python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python main.py
```

### Configuration

Edit the top of `main.py` to customise:

```python
TICKERS          = ["AAPL", "MSFT", "GOOGL", "SPY"]   # assets to trade
DATA_START       = "2018-01-01"
DATA_END         = "2023-12-31"
TRAIN_EPISODES   = 100      # RL episodes per fold
N_SPLITS         = 4        # walk-forward folds
COMMISSION       = 0.001    # 0.10 % per side
SLIPPAGE         = 0.0005   # 0.05 % adverse fill
INITIAL_CAPITAL  = 10_000.0
```

## Project layout

```text
main.py                      Entry point — configure tickers, dates, hyperparameters here
requirements.txt
rl_trader/
    data.py                  yfinance downloader (multi-ticker)
    indicators.py            RSI, MACD, Bollinger Bands, ATR, normalised features
    environment.py           Multi-asset gym-style env with short selling & costs
    agent.py                 Tabular Q-Learning agent (train + greedy eval modes)
    backtest.py              Walk-forward splits, metrics, aggregate summary, plots
tests/                       28 unit tests covering the environment, agent, indicators and backtest utilities
docs/images/                 Real screenshots from an actual backtest run
```

## How it works

### Agent & actions

One independent Q-Learning agent is trained per asset. Each agent selects from 4 actions at every time step:

| Action | Meaning |
|---|---|
| `0` | Hold current position |
| `1` | Go long (buy; flips short → long if currently short) |
| `2` | Go short (sell; flips long → short if currently long) |
| `3` | Close position (flatten to neutral) |

### State representation

Each agent observes an 11-dimensional state vector:

| Feature | Description |
|---|---|
| `Return` | Daily % price change |
| `RSI_Norm` | RSI / 100 → [0, 1] |
| `BB_Position` | Price position within Bollinger Band |
| `BB_Width` | Band width / midline (volatility proxy) |
| `ATR_Pct` | ATR / Close price |
| `SMA20_Dev` | (Close − SMA20) / SMA20 |
| `SMA50_Dev` | (Close − SMA50) / SMA50 |
| `MACD_Norm` | MACD histogram / ATR |
| `Volume_Ratio` | Volume / 20-day average volume |
| `direction` | Current position: −1 short, 0 flat, +1 long |
| `unrealised_pnl_pct` | Unrealised PnL as fraction of entry price |

### Walk-forward validation

Data is split into expanding windows to prevent look-ahead bias — `walk_forward_split` divides the series into `N_SPLITS + 1` equal folds and expands the training window by one fold each time:

```
Fold 1: train [0 → 20%]    test [20% → 40%]
Fold 2: train [0 → 40%]    test [40% → 60%]
Fold 3: train [0 → 60%]    test [60% → 80%]
Fold 4: train [0 → 80%]    test [80% → 100%]
```

### Transaction cost model

Every trade incurs:
- **Slippage**: entry/exit price worsened by 0.05% (buy higher, sell lower)
- **Commission**: 0.1% of trade value on open and again on close

### Backtesting metrics

| Metric | Formula |
|---|---|
| Total return | (final − initial) / initial |
| Sharpe ratio | mean(returns) / std(returns) × √252 |
| Sortino ratio | mean(returns) / std(negative returns) × √252 |
| Max drawdown | max peak-to-trough decline |
| Calmar ratio | total return / \|max drawdown\| |
| Win rate | % of closed trades with positive PnL |
| Profit factor | gross profit / gross loss |

## Tests

```bash
pip install -r requirements.txt pytest
python -m pytest tests/ -q
```

The suite is offline and headless (no network, no display — synthetic price data is used throughout except in `main.py` itself). It covers:

- the trading environment: long/short PnL correctness, commission drag, position flips, flat-close no-ops, forced close on the last bar, and the state vector's direction/unrealised-PnL fields
- the Q-Learning agent: Q-table initialization, greedy action selection, the Bellman update, epsilon decay, and the unseen-state fallback behaviour documented above
- the indicator pipeline: all feature columns present, no leftover NaNs after warmup, RSI bounds
- the backtest utilities: walk-forward split correctness, all metric formulas, and both the multi-asset and single-asset plotting paths (the latter being a regression test for the bug described above)

---

## Honest status

- **Educational, not a trading system.** Tabular Q-Learning with a 2-decimal-rounded continuous state space barely generalizes beyond the exact states it was trained on — walk-forward (genuinely out-of-sample) testing in this run closed **zero trades across all 3 folds**.
- **The full-period and single-asset headline numbers are in-sample** (the agent is evaluated on the same data it trained on) and are not a realistic estimate of future performance.
- **No overnight / funding costs** are modeled for held short positions.
- **Independent per-asset agents** ignore cross-asset correlations; a joint policy would capture portfolio effects.
- **Verified on one setup:** Python 3.11 on Windows, against live `yfinance` data.

---

## Learn more

- [Reinforcement Learning (Wikipedia)](https://en.wikipedia.org/wiki/Reinforcement_learning)
- [Q-Learning (Wikipedia)](https://en.wikipedia.org/wiki/Q-learning)
- [Sharpe Ratio](https://en.wikipedia.org/wiki/Sharpe_ratio)
- [RSI](https://en.wikipedia.org/wiki/Relative_strength_index)
- [MACD](https://en.wikipedia.org/wiki/MACD)
- [Bollinger Bands](https://en.wikipedia.org/wiki/Bollinger_Bands)
- [Average True Range](https://en.wikipedia.org/wiki/Average_true_range)

## FAQ

### What is this project?
A reinforcement learning trading bot in Python. One tabular Q-Learning agent per asset chooses hold, long, short or close, and the portfolio is backtested with transaction costs and walk-forward validation.

### Which assets does it trade?
By default AAPL, MSFT, GOOGL and SPY with equal-weight allocation. Change `TICKERS` at the top of `main.py`.

### Does it model trading costs?
Yes. 0.1% commission and 0.05% slippage are applied on every fill, on both sides.

### Are the sample results realistic?
No. The full-period and single-asset results shown above are in-sample and look unrealistically strong. Genuine walk-forward (out-of-sample) testing closed zero trades in this run because tabular Q-Learning with a rounded continuous state almost never sees the same state twice between training and test data. A function-approximation agent (DQN, PPO) would be the fix, and is out of scope for this project.

### Why does the walk-forward summary show 0% for every fold?
This isn't a bug — it's reproduced and pinned down by `tests/test_agent.py::test_greedy_defaults_to_action_zero_on_a_never_seen_state`. With an 11-dimensional state rounded to 2 decimal places, the out-of-sample test data essentially never produces a state the agent saw during training, so its greedy policy defaults to "hold" (action 0) almost everywhere.

### Which libraries does it need?
numpy, pandas, matplotlib and yfinance.

### Is this investment advice?
No. It is an educational project and has not been validated for real trading.

## License

MIT. See [LICENSE](LICENSE).

*Keywords: reinforcement learning, Q-Learning, algorithmic trading, walk-forward validation, technical indicators, RSI, MACD, Bollinger Bands, backtesting, Python, open source.*
