import numpy as np
import pandas as pd

from rl_trader.indicators import add_indicators, FEATURE_COLS


def _make_df(n=80, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0, 1, n)
    low = close - rng.uniform(0, 1, n)
    volume = rng.uniform(1_000, 2_000, n)
    return pd.DataFrame({
        "Open": close, "High": high, "Low": low, "Close": close, "Volume": volume,
    })


def test_adds_all_declared_feature_columns():
    df = add_indicators(_make_df())
    for col in FEATURE_COLS:
        assert col in df.columns


def test_drops_warmup_nan_rows():
    df = add_indicators(_make_df())
    assert not df[FEATURE_COLS].isna().any().any()


def test_rsi_norm_is_bounded_zero_to_one():
    df = add_indicators(_make_df(n=200))
    assert (df["RSI_Norm"] >= 0.0).all()
    assert (df["RSI_Norm"] <= 1.0).all()


def test_bb_position_tracks_price_inside_bands():
    df = add_indicators(_make_df(n=200))
    # not a hard guarantee (price can pierce the bands) but should mostly sit in [0, 1]
    inside = df["BB_Position"].between(-0.5, 1.5)
    assert inside.mean() > 0.9


def test_constant_price_series_yields_zero_return_and_deviation():
    n = 80
    flat = pd.DataFrame({
        "Open": [100.0] * n, "High": [100.0] * n, "Low": [100.0] * n,
        "Close": [100.0] * n, "Volume": [1000.0] * n,
    })
    df = add_indicators(flat)
    assert np.allclose(df["Return"].iloc[1:], 0.0)
    assert np.allclose(df["SMA20_Dev"], 0.0, atol=1e-6)
