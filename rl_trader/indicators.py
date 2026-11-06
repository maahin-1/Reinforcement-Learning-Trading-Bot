import numpy as np
import pandas as pd

# Features fed to the agent — all are normalized to roughly [-1, 2] range
FEATURE_COLS = [
    "Return",        # daily % return
    "RSI_Norm",      # RSI / 100  → [0, 1]
    "BB_Position",   # price position within Bollinger Band → [0, 1]
    "BB_Width",      # band width / mid (volatility proxy)
    "ATR_Pct",       # ATR / Close
    "SMA20_Dev",     # (Close - SMA20) / SMA20
    "SMA50_Dev",     # (Close - SMA50) / SMA50
    "MACD_Norm",     # MACD histogram / ATR
    "Volume_Ratio",  # Volume / 20-day avg volume
]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # --- Moving averages ---
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    # --- RSI (Wilder smoothing) ---
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=13, min_periods=14).mean()
    avg_loss = loss.ewm(com=13, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))

    # --- MACD histogram ---
    macd_hist = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    # --- Bollinger Bands ---
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std

    # --- ATR ---
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(com=13, min_periods=14).mean()

    # --- Normalized features ---
    df["Return"] = close.pct_change()
    df["RSI_Norm"] = rsi / 100.0
    df["BB_Position"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)
    df["BB_Width"] = (bb_upper - bb_lower) / (bb_mid + 1e-8)
    df["ATR_Pct"] = atr / (close + 1e-8)
    df["SMA20_Dev"] = (close - sma20) / (sma20 + 1e-8)
    df["SMA50_Dev"] = (close - sma50) / (sma50 + 1e-8)
    df["MACD_Norm"] = macd_hist / (atr + 1e-8)
    df["Volume_Ratio"] = volume / (volume.rolling(20).mean() + 1e-8)

    df = df.dropna()
    return df
