import pandas as pd

from rl_trader.backtest import walk_forward_split, compute_metrics, plot_results


def test_walk_forward_split_produces_expanding_non_overlapping_windows():
    splits = walk_forward_split(500, n_splits=4)
    assert len(splits) == 4
    assert splits[0] == (slice(0, 100), slice(100, 200))
    assert splits[-1] == (slice(0, 400), slice(400, 500))
    for train_sl, test_sl in splits:
        assert train_sl.stop == test_sl.start


def test_compute_metrics_on_a_rising_equity_curve():
    curve = [1000, 1010, 1020, 1030, 1040]
    m = compute_metrics(curve)
    assert m["total_return"] > 0
    assert m["final_equity"] == 1040
    assert m["max_drawdown"] <= 0


def test_compute_metrics_max_drawdown_detects_the_dip():
    curve = [1000, 1100, 800, 900]
    m = compute_metrics(curve)
    # drawdown from peak 1100 down to 800 is about -27.3%
    assert m["max_drawdown"] < -0.25


def test_compute_metrics_trade_stats_from_log():
    curve = [1000, 1000, 1000]
    trades = [
        {"pnl": 50.0}, {"pnl": -20.0}, {"pnl": 30.0},
    ]
    m = compute_metrics(curve, trade_log=trades)
    assert m["n_trades"] == 3
    assert abs(m["win_rate"] - 2 / 3) < 1e-9
    assert abs(m["profit_factor"] - (50.0 + 30.0) / 20.0) < 1e-6


def test_compute_metrics_without_trade_log_leaves_trade_stats_none():
    m = compute_metrics([1000, 1010])
    assert m["win_rate"] is None
    assert m["profit_factor"] is None
    assert m["n_trades"] == 0


def test_plot_results_multi_asset_builds_a_figure():
    data = {
        "A": pd.DataFrame({"Close": [100.0, 101.0, 99.0, 102.0]}),
        "B": pd.DataFrame({"Close": [50.0, 49.0, 51.0, 52.0]}),
    }
    trade_log = [
        {"step": 0, "ticker": "A", "action": "open_long", "price": 100.0},
        {"step": 2, "ticker": "A", "action": "close_long", "price": 99.0, "pnl": -1.0},
    ]
    equity_curve = [1000, 1000, 1000, 990, 1010]
    plot_results(equity_curve, data, trade_log, title="test")


def test_plot_results_single_asset_builds_a_figure_without_crashing():
    # Regression test: plot_results used to crash with a single ticker because
    # it wrapped the whole 2-element axes array into itself instead of leaving
    # it indexable (`axes = [axes, axes]`), so axes[0].plot(...) failed with
    # AttributeError: 'numpy.ndarray' object has no attribute 'plot'.
    data = {"X": pd.DataFrame({"Close": [100.0, 101.0, 99.0, 102.0]})}
    trade_log = [
        {"step": 0, "ticker": "X", "action": "open_long", "price": 100.0},
        {"step": 2, "ticker": "X", "action": "close_long", "price": 99.0, "pnl": -1.0},
    ]
    equity_curve = [1000, 1000, 1000, 990, 1010]
    plot_results(equity_curve, data, trade_log, title="test")
