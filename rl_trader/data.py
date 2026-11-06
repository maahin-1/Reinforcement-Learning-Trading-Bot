import pandas as pd
import yfinance as yf
from typing import Dict, List


def fetch_data(
    tickers: List[str],
    start: str,
    end: str,
    interval: str = "1d",
) -> Dict[str, pd.DataFrame]:
    """Download OHLCV data for each ticker via yfinance."""
    data = {}
    for ticker in tickers:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
        if df.empty:
            print(f"Warning: no data returned for {ticker}, skipping.")
            continue
        # yfinance sometimes returns MultiIndex columns — flatten them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        data[ticker] = df
    if not data:
        raise ValueError("No valid data fetched for any ticker.")
    return data
