import pandas as pd

from rl_trader.environment import MultiAssetTradingEnvironment


def _make_env(prices, commission=0.0, slippage=0.0, initial_capital=1000.0):
    df = pd.DataFrame({"Close": prices, "F1": [0.0] * len(prices)})
    env = MultiAssetTradingEnvironment(
        {"X": df}, ["F1"], commission=commission, slippage=slippage,
        initial_capital=initial_capital,
    )
    env.reset()
    return env


def test_long_profit_with_zero_costs():
    env = _make_env([100.0, 100.0, 110.0, 110.0])
    env.step({"X": 1})       # open long at 100
    env.step({"X": 0})       # hold
    _, rewards, done, _ = env.step({"X": 3})   # close at 110
    assert env.cash == 1100.0
    assert rewards["X"] > 0


def test_short_profit_with_zero_costs():
    env = _make_env([100.0, 100.0, 90.0, 90.0])
    env.step({"X": 2})       # open short at 100
    env.step({"X": 0})       # hold
    _, rewards, done, _ = env.step({"X": 3})   # close at 90
    assert env.cash == 1100.0
    assert rewards["X"] > 0


def test_short_loss_when_price_rises():
    env = _make_env([100.0, 100.0, 120.0, 120.0])
    env.step({"X": 2})
    env.step({"X": 0})
    _, rewards, done, _ = env.step({"X": 3})
    assert env.cash < 1000.0
    assert rewards["X"] < 0


def test_commission_reduces_cash_on_round_trip():
    env = _make_env([100.0, 100.0, 100.0, 100.0], commission=0.01)
    env.step({"X": 1})
    env.step({"X": 0})
    env.step({"X": 3})
    # flat round trip at an unchanged price should still lose money to commission
    assert env.cash < 1000.0
    assert env.total_commission > 0


def test_flip_long_to_short_closes_and_reopens():
    env = _make_env([100.0, 100.0, 100.0, 100.0])
    env.step({"X": 1})                      # open long
    assert env.positions["X"]["direction"] == 1
    env.step({"X": 2})                      # flip to short
    assert env.positions["X"]["direction"] == -1
    # exactly one close_long trade should have been logged by the flip
    closes = [t for t in env.trade_log if t["action"] == "close_long"]
    assert len(closes) == 1


def test_hold_on_flat_position_is_a_no_op():
    env = _make_env([100.0, 100.0, 100.0, 100.0])
    env.step({"X": 0})
    assert env.positions["X"]["direction"] == 0
    assert env.cash == 1000.0
    assert env.trade_log == []


def test_closing_a_flat_position_returns_zero_reward():
    env = _make_env([100.0, 100.0, 100.0, 100.0])
    _, rewards, _, _ = env.step({"X": 3})
    assert rewards["X"] == 0.0


def test_env_force_closes_open_position_on_last_step():
    env = _make_env([100.0, 110.0, 120.0])
    env.step({"X": 1})       # open long at step 0
    _, _, done, _ = env.step({"X": 0})   # hold into the final bar — should force-close
    assert done
    assert env.positions["X"]["direction"] == 0


def test_state_includes_position_direction_and_unrealized_pnl():
    env = _make_env([100.0, 100.0, 110.0, 110.0])
    states = env.reset()
    assert states["X"][-2] == 0.0   # flat: no direction
    assert states["X"][-1] == 0.0   # flat: no unrealised pnl
    env.step({"X": 1})
    states, _, _, _ = env.step({"X": 0})
    assert states["X"][-2] == 1.0   # now long
    assert states["X"][-1] > 0.0    # price rose since entry: positive unrealised pnl
