import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class MultiAssetTradingEnvironment:
    """
    Multi-asset trading environment with:
      - Short selling  (action 2)
      - Transaction costs: commission charged on entry AND exit
      - Slippage: adverse price fill on every trade
      - Per-asset equal capital allocation

    Actions per asset
    -----------------
    0 : hold current position
    1 : go long  (opens long if flat; flips short→long if currently short)
    2 : go short (opens short if flat; flips long→short if currently long)
    3 : close    (flatten to neutral)

    Position accounting
    -------------------
    When a position is opened, `cost` (cash) is reserved from the portfolio
    and shares are calculated net of the opening commission.  On close, the
    exit commission is deducted from proceeds (long) or from PnL (short).
    The equity formula therefore shows a small drop at every trade close,
    accurately reflecting round-trip transaction costs.
    """

    N_ACTIONS = 4

    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        feature_cols: List[str],
        commission: float = 0.001,   # 0.1 % per side
        slippage: float = 0.0005,    # 0.05 % adverse fill
        initial_capital: float = 10_000.0,
    ):
        self.tickers = list(data.keys())
        self.n_assets = len(self.tickers)
        self.feature_cols = feature_cols
        self.commission = commission
        self.slippage = slippage
        self.initial_capital = initial_capital
        # Equal allocation per asset (fixed-fractional sizing)
        self.allocation = initial_capital / self.n_assets

        # Reset-friendly index; all series aligned to same integer index
        self.data = {t: df.reset_index(drop=True) for t, df in data.items()}
        self.n_steps = min(len(df) for df in self.data.values())
        self.reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state_size(self) -> int:
        # feature cols + position direction + unrealised PnL %
        return len(self.feature_cols) + 2

    def reset(self) -> Dict[str, np.ndarray]:
        self.step_idx = 0
        self.cash = float(self.initial_capital)
        self.positions: Dict[str, dict] = {
            t: {"direction": 0, "shares": 0.0, "entry_price": 0.0, "cost": 0.0}
            for t in self.tickers
        }
        self.realized_pnl: Dict[str, float] = {t: 0.0 for t in self.tickers}
        self.total_commission: float = 0.0
        self.equity_curve: List[float] = [self.initial_capital]
        self.trade_log: List[dict] = []
        self.done: bool = False
        return self._get_states()

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, dict]:
        rewards: Dict[str, float] = {t: 0.0 for t in self.tickers}

        for ticker, action in actions.items():
            if action == 1:
                self._open_long(ticker)
            elif action == 2:
                self._open_short(ticker)
            elif action == 3:
                rewards[ticker] = self._close(ticker)
            # action == 0: hold — no operation

        self.step_idx += 1
        equity = self._equity()
        self.equity_curve.append(equity)

        if self.step_idx >= self.n_steps - 1:
            self.done = True
            # Force-close all open positions at the last bar
            for ticker in self.tickers:
                if self.positions[ticker]["direction"] != 0:
                    rewards[ticker] = rewards.get(ticker, 0.0) + self._close(ticker)
            self.equity_curve[-1] = self._equity()

        info = {
            "equity": self.equity_curve[-1],
            "step": self.step_idx,
            "positions": {t: p["direction"] for t, p in self.positions.items()},
        }
        return self._get_states(), rewards, self.done, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _price(self, ticker: str) -> float:
        return float(self.data[ticker]["Close"].iloc[self.step_idx])

    def _get_state(self, ticker: str) -> np.ndarray:
        features = (
            self.data[ticker][self.feature_cols]
            .iloc[self.step_idx]
            .values.astype(np.float32)
        )
        pos = self.positions[ticker]
        direction = float(pos["direction"])
        if pos["direction"] != 0 and pos["entry_price"] > 0:
            cp = self._price(ticker)
            upnl_pct = pos["direction"] * (cp - pos["entry_price"]) / pos["entry_price"]
        else:
            upnl_pct = 0.0
        return np.append(features, [direction, float(upnl_pct)])

    def _get_states(self) -> Dict[str, np.ndarray]:
        return {t: self._get_state(t) for t in self.tickers}

    def _equity(self) -> float:
        total = self.cash
        for t in self.tickers:
            pos = self.positions[t]
            if pos["direction"] == 0:
                continue
            cp = self._price(t)
            if pos["direction"] == 1:
                # Long: unreserved cash already deducted; add current market value
                total += pos["shares"] * cp
            else:
                # Short: margin reserved; add margin + unrealised PnL
                # shares * entry_price = cost - commission_open (net notional)
                total += pos["shares"] * pos["entry_price"] + pos["shares"] * (
                    pos["entry_price"] - cp
                )
        return total

    def _open_long(self, ticker: str) -> None:
        pos = self.positions[ticker]
        if pos["direction"] == -1:
            self._close(ticker)         # flip: close short first
        if pos["direction"] == 1:
            return                      # already long — ignore
        price = self._price(ticker) * (1.0 + self.slippage)
        cost = min(self.allocation, self.cash)
        if cost <= 0:
            return
        commission = cost * self.commission
        self.total_commission += commission
        shares = (cost - commission) / price
        self.positions[ticker] = {
            "direction": 1,
            "shares": shares,
            "entry_price": price,
            "cost": cost,
        }
        self.cash -= cost
        self.trade_log.append(
            {"step": self.step_idx, "ticker": ticker, "action": "open_long", "price": price}
        )

    def _open_short(self, ticker: str) -> None:
        pos = self.positions[ticker]
        if pos["direction"] == 1:
            self._close(ticker)         # flip: close long first
        if pos["direction"] == -1:
            return                      # already short — ignore
        price = self._price(ticker) * (1.0 - self.slippage)
        cost = min(self.allocation, self.cash)
        if cost <= 0:
            return
        commission = cost * self.commission
        self.total_commission += commission
        shares = (cost - commission) / price
        self.positions[ticker] = {
            "direction": -1,
            "shares": shares,
            "entry_price": price,
            "cost": cost,
        }
        self.cash -= cost               # reserve margin
        self.trade_log.append(
            {"step": self.step_idx, "ticker": ticker, "action": "open_short", "price": price}
        )

    def _close(self, ticker: str) -> float:
        """Close an open position. Returns normalised reward (PnL / allocation)."""
        pos = self.positions[ticker]
        if pos["direction"] == 0:
            return 0.0

        if pos["direction"] == 1:
            exit_price = self._price(ticker) * (1.0 - self.slippage)
            proceeds = pos["shares"] * exit_price
            commission = proceeds * self.commission
            net = proceeds - commission
            pnl = net - pos["cost"]
            self.cash += net
        else:  # short
            exit_price = self._price(ticker) * (1.0 + self.slippage)
            buy_cost = pos["shares"] * exit_price
            commission = buy_cost * self.commission
            pnl = pos["shares"] * (pos["entry_price"] - exit_price) - commission
            self.cash += pos["cost"] + pnl

        self.total_commission += commission
        self.realized_pnl[ticker] += pnl
        self.trade_log.append(
            {
                "step": self.step_idx,
                "ticker": ticker,
                "action": f'close_{"long" if pos["direction"] == 1 else "short"}',
                "price": exit_price,
                "pnl": pnl,
            }
        )
        self.positions[ticker] = {
            "direction": 0,
            "shares": 0.0,
            "entry_price": 0.0,
            "cost": 0.0,
        }
        # Normalise reward so it's a return fraction, not raw dollar amount
        return pnl / (self.allocation + 1e-8)
